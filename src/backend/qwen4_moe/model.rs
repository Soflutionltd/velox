//! Native Rust + Apple MLX forward pass and Metal worker for `qwen4_moe`.
//!
//! Pre-binds all 40 decoder layers into typed structs at load time (zero
//! per-token string allocations or HashMap lookups), fuses RMSNorm and
//! DeltaNet L2-norm via `fast::rms_norm`, pipelines token decode with
//! `async_eval`, and caches prefix KV/SSM/PLE states for instant multi-turn
//! and shared-system-prompt TTFT.

use anyhow::{anyhow, Context, Result};
use mlx_rs::{
    fast, memory, nn,
    ops::{
        self,
        indexing::{IndexOp, TryIndexMutOp},
    },
    transforms::{async_eval, compile::compile, eval},
    with_device, Array, Device, Dtype,
};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use tokio::sync::mpsc as tokio_mpsc;

use crate::backend::traits::{GenerateRequest, StreamChunk};

use super::config::Qwen4Config;
use super::tokenizer::{Qwen4Tokenizer, StreamingByteDecoder};

type CompiledFn = RefCell<Box<dyn FnMut(&[Array]) -> mlx_rs::error::Result<Vec<Array>>>>;

fn make_compiled(f: fn(&[Array]) -> mlx_rs::error::Result<Vec<Array>>) -> CompiledFn {
    RefCell::new(Box::new(compile(f, true)))
}

thread_local! {
    /// Fused SwiGLU: `silu(gate) * up` (80x/token).
    static C_SWIGLU: CompiledFn = make_compiled(|a| {
        Ok(vec![a[0].multiply(ops::sigmoid(&a[0])?)?.multiply(&a[1])?])
    });
    /// Fused SiLU: `x * sigmoid(x)`.
    static C_SILU: CompiledFn = make_compiled(|a| {
        Ok(vec![a[0].multiply(ops::sigmoid(&a[0])?)?])
    });
    /// Fused DeltaNet decay: `exp(neg_exp_a_log * softplus(in_a.f32 + dt_bias_f32))` (30x/token).
    static C_DECAY: CompiledFn = make_compiled(|a| {
        Ok(vec![a[0]
            .multiply(nn::softplus(a[1].as_dtype(Dtype::Float32)?.add(&a[2])?)?)?
            .exp()?])
    });
    /// Fused HC down-scale + SiLU: `silu(down * inv_hc)` (81x/token).
    static C_HC_DOWN_SILU: CompiledFn = make_compiled(|a| {
        let s = a[0].multiply(&a[1])?;
        Ok(vec![s.multiply(ops::sigmoid(&s)?)?])
    });
    /// Fused HC injection weight: `sigmoid(raw * inv_hc) * two` (80x/token).
    static C_HC_INJ_W: CompiledFn = make_compiled(|a| {
        Ok(vec![ops::sigmoid(a[0].multiply(&a[1])?)?.multiply(&a[2])?])
    });
    /// Fused sigmoid gate multiply: `x * sigmoid(gate)` (80x/token).
    static C_SIGMOID_MUL: CompiledFn = make_compiled(|a| {
        Ok(vec![a[0].multiply(ops::sigmoid(&a[1])?)?])
    });
    /// Fused HC stream mix: `mean(sigmoid(up).reshape([1,-1,4,2048]) * normed.reshape([1,-1,4,2048]), axis=-2)` (81x/pass).
    static C_HC_MIX: CompiledFn = make_compiled(|a| {
        let mix_w = ops::sigmoid(&a[0])?.reshape(&[1, -1, 4, 2048])?;
        let streams = a[1].reshape(&[1, -1, 4, 2048])?;
        Ok(vec![mix_w.multiply(streams)?.mean_axis(-2, false)?])
    });
    /// Fused HC residual inject: `hyper_input + (branch[1,-1,1,2048] * inj_w[1,-1,4,1]).reshape([1,-1,8192])` (80x/pass).
    static C_HC_INJECT: CompiledFn = make_compiled(|a| {
        let b = a[1].reshape(&[1, -1, 1, 2048])?;
        let w = a[2].reshape(&[1, -1, 4, 1])?;
        let inj = b.multiply(w)?.reshape(&[1, -1, 8192])?;
        Ok(vec![a[0].add(inj)?])
    });
    /// Fused MoE weighted sum across top-8 routed experts (41x/pass when unsorted).
    static C_MOE_WEIGHTED_SUM: CompiledFn = make_compiled(|a| {
        let proj = a[0].reshape(&[1, -1, 8, 2048])?;
        let sc = a[1].reshape(&[1, -1, 8, 1])?;
        Ok(vec![proj.multiply(sc)?.sum_axis(-2, false)?])
    });
    /// Fused `routed + sh_down * sigmoid(sh_gate)` (41x/pass).
    static C_MOE_ADD_SHARED: CompiledFn = make_compiled(|a| {
        Ok(vec![a[0].add(a[1].multiply(ops::sigmoid(&a[2])?)?)?])
    });
    /// Register-only 6-bit affine QMV for `lm_head` (`2 <= M <= 4`, `gs == 64`, 2 rows/simdgroup).
    static QMV_6B_M4: fast::MetalKernel = fast::MetalKernel::new(
        "qwen4_qmv_6b_m4",
        &["x", "w", "scales", "biases"],
        &["out"],
        include_str!("qmv_6b_m4.metal"),
        fast::MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    ).expect("qmv_6b_m4 kernel");
    /// Register-only 8-bit affine QMV for verify (`2 <= M <= 4`, `gs in {64, 128}`, 2 rows/simdgroup).
    static QMV_8B_M4: fast::MetalKernel = fast::MetalKernel::new(
        "qwen4_qmv_8b_m4",
        &["x", "w", "scales", "biases"],
        &["out"],
        include_str!("qmv_8b_m4.metal"),
        fast::MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    ).expect("qmv_8b_m4 kernel");
}

#[inline]
fn fused_swiglu_split(gate_up: &Array) -> Result<Array> {
    let parts = gate_up.split_equal(2, -1)?;
    fused_swiglu(&parts[0], &parts[1])
}

#[inline]
fn fused_moe_weighted_sum(projected: &Array, scores: &Array) -> Result<Array> {
    Ok(C_MOE_WEIGHTED_SUM.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(f(&[projected.clone(), scores.clone()])?.remove(0))
    })?)
}

#[inline]
fn fused_moe_add_shared(routed: &Array, sh_down: &Array, sh_gate: &Array) -> Result<Array> {
    Ok(C_MOE_ADD_SHARED.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(
            f(&[routed.clone(), sh_down.clone(), sh_gate.clone()])?.remove(0),
        )
    })?)
}

#[inline]
fn fused_hc_mix(up: &Array, normed: &Array) -> Result<Array> {
    Ok(C_HC_MIX.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(f(&[up.clone(), normed.clone()])?.remove(0))
    })?)
}

#[inline]
fn fused_hc_inject(hyper_input: &Array, branch: &Array, inj_w: &Array) -> Result<Array> {
    Ok(C_HC_INJECT.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(
            f(&[hyper_input.clone(), branch.clone(), inj_w.clone()])?.remove(0),
        )
    })?)
}

#[inline]
fn fused_swiglu(gate: &Array, up: &Array) -> Result<Array> {
    Ok(C_SWIGLU.with_borrow_mut(|f| Ok::<_, mlx_rs::error::Exception>(f(&[gate.clone(), up.clone()])?.remove(0)))?)
}

#[inline]
fn fused_silu(x: &Array) -> Result<Array> {
    Ok(C_SILU.with_borrow_mut(|f| Ok::<_, mlx_rs::error::Exception>(f(&[x.clone()])?.remove(0)))?)
}

#[inline]
fn fused_decay(neg_exp_a_log: &Array, in_a: &Array, dt_bias_f32: &Array) -> Result<Array> {
    Ok(C_DECAY.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(
            f(&[neg_exp_a_log.clone(), in_a.clone(), dt_bias_f32.clone()])?.remove(0),
        )
    })?)
}

#[inline]
fn fused_hc_down_silu(down: &Array, inv_hc: &Array) -> Result<Array> {
    Ok(C_HC_DOWN_SILU.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(f(&[down.clone(), inv_hc.clone()])?.remove(0))
    })?)
}

#[inline]
fn fused_hc_inj_w(raw: &Array, inv_hc: &Array, two: &Array) -> Result<Array> {
    Ok(C_HC_INJ_W.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(f(&[raw.clone(), inv_hc.clone(), two.clone()])?.remove(0))
    })?)
}

#[inline]
fn fused_sigmoid_mul(x: &Array, gate: &Array) -> Result<Array> {
    Ok(C_SIGMOID_MUL.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(f(&[x.clone(), gate.clone()])?.remove(0))
    })?)
}

// ---------------------------------------------------------------------------
// Pre-bound weight structures (zero HashMap / String overhead during decode)
// ---------------------------------------------------------------------------

enum LinearWeight {
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        bits: i32,
        group_size: i32,
    },
    Dense {
        /// Pre-transposed weight `[in_features, out_features]` for single matmul.
        weight_t: Array,
    },
}

impl LinearWeight {
    fn load(weights: &HashMap<String, Array>, config: &Qwen4Config, prefix: &str) -> Result<Self> {
        let w = take_weight(weights, &format!("{prefix}.weight"))?;
        let scales_key = format!("{prefix}.scales");
        if let Some(s) = weights.get(&scales_key) {
            let b = take_weight(weights, &format!("{prefix}.biases"))?;
            let q = config.quant_for(prefix);
            Ok(Self::Quantized {
                weight: w,
                scales: s.clone(),
                biases: b,
                bits: q.bits,
                group_size: q.group_size,
            })
        } else {
            Ok(Self::Dense {
                weight_t: w.t().clone(),
            })
        }
    }

    /// Concatenate sibling linear projections sharing identical quantization `(bits, group_size)`
    /// along the output dimension so one `quantized_matmul` replaces N launches.
    /// If `align_rows > 1`, zero-pads the output dimension to a multiple of `align_rows`
    /// so MLX stays on its fast aligned `qmv`/`qmm_t` Metal kernels.
    /// Returns `(fused_weight, split_indices)` (prefix sums for `.split_at_indices(..., -1)`).
    fn try_concat_aligned(
        parts: &[LinearWeight],
        align_rows: i32,
    ) -> Result<Option<(Self, Vec<i32>, i32)>> {
        if parts.len() < 2 {
            return Ok(None);
        }
        match &parts[0] {
            Self::Quantized { bits, group_size, .. } => {
                let b0 = *bits;
                let gs0 = *group_size;
                let mut ws = Vec::with_capacity(parts.len() + 1);
                let mut ss = Vec::with_capacity(parts.len() + 1);
                let mut bs = Vec::with_capacity(parts.len() + 1);
                let mut splits = Vec::with_capacity(parts.len() - 1);
                let mut acc = 0i32;
                let mut w_cols = 0i32;
                let mut s_cols = 0i32;
                let mut w_dtype = Dtype::Uint32;
                let mut s_dtype = Dtype::Bfloat16;
                for (i, p) in parts.iter().enumerate() {
                    let Self::Quantized {
                        weight,
                        scales,
                        biases,
                        bits,
                        group_size,
                    } = p
                    else {
                        return Ok(None);
                    };
                    if *bits != b0 || *group_size != gs0 {
                        return Ok(None);
                    }
                    acc += weight.shape()[0];
                    w_cols = weight.shape()[1];
                    s_cols = scales.shape()[1];
                    w_dtype = weight.dtype();
                    s_dtype = scales.dtype();
                    if i + 1 < parts.len() {
                        splits.push(acc);
                    }
                    ws.push(weight.clone());
                    ss.push(scales.clone());
                    bs.push(biases.clone());
                }
                let rem = if align_rows > 1 { acc % align_rows } else { 0 };
                if rem != 0 {
                    let pad = align_rows - rem;
                    ws.push(ops::zeros_dtype(&[pad, w_cols], w_dtype)?);
                    ss.push(ops::zeros_dtype(&[pad, s_cols], s_dtype)?);
                    bs.push(ops::zeros_dtype(&[pad, s_cols], s_dtype)?);
                }
                let weight = ops::concatenate(&ws, 0)?;
                let scales = ops::concatenate(&ss, 0)?;
                let biases = ops::concatenate(&bs, 0)?;
                eval([&weight, &scales, &biases])?;
                Ok(Some((
                    Self::Quantized {
                        weight,
                        scales,
                        biases,
                        bits: b0,
                        group_size: gs0,
                    },
                    splits,
                    acc,
                )))
            }
            Self::Dense { .. } => {
                let mut wts = Vec::with_capacity(parts.len());
                let mut splits = Vec::with_capacity(parts.len() - 1);
                let mut acc = 0i32;
                for (i, p) in parts.iter().enumerate() {
                    let Self::Dense { weight_t } = p else {
                        return Ok(None);
                    };
                    acc += weight_t.shape()[1];
                    if i + 1 < parts.len() {
                        splits.push(acc);
                    }
                    wts.push(weight_t.clone());
                }
                let weight_t = ops::concatenate(&wts, 1)?;
                eval([&weight_t])?;
                Ok(Some((Self::Dense { weight_t }, splits, acc)))
            }
        }
    }

    fn try_concat(parts: &[LinearWeight]) -> Result<Option<(Self, Vec<i32>)>> {
        Ok(Self::try_concat_aligned(parts, 1)?.map(|(w, s, _)| (w, s)))
    }

    #[inline]
    fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
            } => {
                // Fast register-only multi-token QMV for speculative verify (`2 <= M <= 4`).
                let shape = x.shape();
                let k = *shape.last().unwrap_or(&0);
                let total = x.size() as i32;
                let m = if k > 0 { total / k } else { 0 };
                let n = weight.shape()[0];
                if x.dtype() == Dtype::Bfloat16
                    && (2..=4).contains(&m)
                    && k > 0
                    && k % 256 == 0
                {
                    let use_6b = *bits == 6
                        && *group_size == 64
                        && std::env::var("VELOX_DISABLE_QMV_6B").as_deref() != Ok("1");
                    let use_8b = *bits == 8
                        && (*group_size == 64 || *group_size == 128)
                        && std::env::var("VELOX_ENABLE_QMV_8B").as_deref() == Ok("1");
                    if use_6b || use_8b {
                        let x2 = x.reshape(&[m, k])?;
                        let rows_per_sg = if use_6b { 4 } else { 2 };
                        let num_groups = (n + rows_per_sg - 1) / rows_per_sg;
                        let tg_y = num_groups.min(4).max(1);
                        let grid_y = ((num_groups + tg_y - 1) / tg_y) * tg_y;
                        let outputs = [fast::MetalKernelOutput {
                            shape: vec![m, n],
                            dtype: Dtype::Bfloat16,
                        }];
                        let inputs = [x2, weight.clone(), scales.clone(), biases.clone()];
                        let out = if use_6b {
                            QMV_6B_M4.with(|kern| unsafe {
                                kern.apply(
                                    &inputs,
                                    &outputs,
                                    (32, grid_y, 1),
                                    (32, tg_y, 1),
                                    Default::default(),
                                )
                            })
                        } else {
                            QMV_8B_M4.with(|kern| unsafe {
                                kern.apply(
                                    &inputs,
                                    &outputs,
                                    (32, grid_y, 1),
                                    (32, tg_y, 1),
                                    Default::default(),
                                )
                            })
                        }
                        .map_err(|e| anyhow!("qmv_{bits}b_m4: {e}"))?
                        .remove(0);
                        let mut out_shape = shape.to_vec();
                        *out_shape.last_mut().unwrap() = n;
                        return Ok(out.reshape(&out_shape)?);
                    }
                }

                ops::quantized_matmul(
                    x,
                    weight,
                    scales,
                    biases,
                    ops::QuantizedMatmulOptions {
                        transpose: true,
                        group_size: Some(*group_size),
                        bits: Some(*bits),
                        ..Default::default()
                    },
                )
                .map_err(|e| anyhow!("quantized_matmul: {e}"))
            }
            Self::Dense { weight_t } => Ok(ops::matmul(x, weight_t)?),
        }
    }
}

struct GatherQuantWeight {
    weight: Array,
    scales: Array,
    biases: Array,
    bits: i32,
    group_size: i32,
}

impl GatherQuantWeight {
    fn load(weights: &HashMap<String, Array>, config: &Qwen4Config, prefix: &str) -> Result<Self> {
        let q = config.quant_for(prefix);
        Ok(Self {
            weight: take_weight(weights, &format!("{prefix}.weight"))?,
            scales: take_weight(weights, &format!("{prefix}.scales"))?,
            biases: take_weight(weights, &format!("{prefix}.biases"))?,
            bits: q.bits,
            group_size: q.group_size,
        })
    }

    /// Concatenate `[E, N, K]` sibling expert weights (`switch_gate` + `switch_up`)
    /// along axis 1 -> `[E, 2*N, K]` so ONE `gather_qmm` replaces two.
    fn try_concat_axis1(a: &Self, b: &Self) -> Result<Option<Self>> {
        let align = |p: &Array, q: &Array| {
            p.ndim() == q.ndim() && p.ndim() >= 2 && p.shape()[1] == q.shape()[1]
        };
        if a.bits != b.bits
            || a.group_size != b.group_size
            || !align(&a.weight, &b.weight)
            || !align(&a.scales, &b.scales)
            || !align(&a.biases, &b.biases)
        {
            return Ok(None);
        }
        let weight = ops::concatenate(&[a.weight.clone(), b.weight.clone()], 1)?;
        let scales = ops::concatenate(&[a.scales.clone(), b.scales.clone()], 1)?;
        let biases = ops::concatenate(&[a.biases.clone(), b.biases.clone()], 1)?;
        eval([&weight, &scales, &biases])?;
        Ok(Some(Self {
            weight,
            scales,
            biases,
            bits: a.bits,
            group_size: a.group_size,
        }))
    }

    #[inline]
    fn forward(&self, x: &Array, rhs_indices: &Array) -> Result<Array> {
        ops::gather_qmm(
            x,
            &self.weight,
            &self.scales,
            &self.biases,
            ops::GatherQmmOptions {
                rhs_indices: Some(rhs_indices),
                sorted_indices: rhs_indices.ndim() == 1,
                group_size: Some(self.group_size),
                bits: Some(self.bits),
                ..Default::default()
            },
        )
        .map_err(|e| anyhow!("gather_qmm: {e}"))
    }
}

struct QuantEmbedding {
    weight: Array,
    scales: Array,
    biases: Array,
    bits: i32,
    group_size: i32,
}

impl QuantEmbedding {
    fn load(weights: &HashMap<String, Array>, config: &Qwen4Config, prefix: &str) -> Result<Self> {
        let q = config.quant_for(prefix);
        Ok(Self {
            weight: take_weight(weights, &format!("{prefix}.weight"))?,
            scales: take_weight(weights, &format!("{prefix}.scales"))?,
            biases: take_weight(weights, &format!("{prefix}.biases"))?,
            bits: q.bits,
            group_size: q.group_size,
        })
    }

    #[inline]
    fn take_dequant(&self, indices: &Array) -> Result<Array> {
        let w = self.weight.take_axis(indices, 0)?;
        let s = self.scales.take_axis(indices, 0)?;
        let b = self.biases.take_axis(indices, 0)?;
        ops::dequantize(
            w,
            s,
            &b,
            ops::DequantizeOptions {
                bits: Some(self.bits),
                group_size: Some(self.group_size),
                ..Default::default()
            },
        )
        .map_err(|e| anyhow!("dequantize embedding: {e}"))
    }
}

/// Pre-shifted `1.0 + weight` for Qwen4 zero-centered RMSNorm.
struct ShiftedNorm {
    /// Pre-computed `(1.0 + weight)` in BF16.
    /// For grouped norms (`hc_count * hidden`), shape is `[hc_count, hidden]`.
    /// For standard norms, shape is `[D]`.
    w_plus_one: Array,
    group_size: Option<i32>,
}

impl ShiftedNorm {
    fn load(weights: &HashMap<String, Array>, name: &str, group_size: Option<i32>) -> Result<Self> {
        let raw = take_weight(weights, &format!("{name}.weight"))?;
        let shifted = raw
            .as_dtype(Dtype::Float32)?
            .add(Array::from_f32(1.0))?
            .as_dtype(Dtype::Bfloat16)?;
        let w_plus_one = if let Some(gs) = group_size {
            shifted.reshape(&[-1, gs])?
        } else {
            shifted
        };
        eval([&w_plus_one])?;
        Ok(Self {
            w_plus_one,
            group_size,
        })
    }

    #[inline]
    fn forward(&self, x: &Array, eps: f32) -> Result<Array> {
        if let Some(gs) = self.group_size {
            let orig_shape = x.shape();
            let last = *orig_shape.last().unwrap();
            let mut grouped = Vec::with_capacity(orig_shape.len() + 1);
            grouped.extend_from_slice(&orig_shape[..orig_shape.len() - 1]);
            grouped.push(last / gs);
            grouped.push(gs);
            let y = fast::rms_norm(x.reshape(&grouped)?, None::<&Array>, eps)?;
            Ok(y.multiply(&self.w_plus_one)?.reshape(orig_shape)?)
        } else {
            Ok(fast::rms_norm(x, Some(&self.w_plus_one), eps)?)
        }
    }
}

enum HcDownInject {
    Fused {
        weight: LinearWeight,
        split_at: i32,
        total_unpadded: i32,
    },
    Separate {
        down: LinearWeight,
        inject: Option<LinearWeight>,
    },
}

struct HyperConnWeights {
    hc_norm: ShiftedNorm,
    down_inject: HcDownInject,
    up: LinearWeight,
}

impl HyperConnWeights {
    fn load(
        weights: &HashMap<String, Array>,
        config: &Qwen4Config,
        prefix: &str,
        use_combine: bool,
    ) -> Result<Self> {
        let h = config.text.hidden_size as i32;
        let down = LinearWeight::load(weights, config, &format!("{prefix}.input_mix_weight_down"))?;
        let inject = if use_combine {
            Some(LinearWeight::load(
                weights,
                config,
                &format!("{prefix}.block_inject_weight"),
            )?)
        } else {
            None
        };
        let fuse_hc = std::env::var("VELOX_NO_FUSE_HC").as_deref() != Ok("1");
        let down_inject = match inject {
            Some(inj) if fuse_hc => match LinearWeight::try_concat_aligned(&[down, inj], 32)? {
                Some((fused, splits, total_unpadded)) => HcDownInject::Fused {
                    weight: fused,
                    split_at: splits[0],
                    total_unpadded,
                },
                None => HcDownInject::Separate {
                    down: LinearWeight::load(
                        weights,
                        config,
                        &format!("{prefix}.input_mix_weight_down"),
                    )?,
                    inject: Some(LinearWeight::load(
                        weights,
                        config,
                        &format!("{prefix}.block_inject_weight"),
                    )?),
                },
            },
            Some(inj) => HcDownInject::Separate {
                down,
                inject: Some(inj),
            },
            None => HcDownInject::Separate { down, inject: None },
        };
        Ok(Self {
            hc_norm: ShiftedNorm::load(weights, &format!("{prefix}.hc_norm"), Some(h))?,
            down_inject,
            up: LinearWeight::load(weights, config, &format!("{prefix}.input_mix_weight_up"))?,
        })
    }
}

enum LinearInProj {
    /// Fused `[qkv, z, a, b]` (12352 rows) -> 1 matmul instead of 4.
    Fused {
        weight: LinearWeight,
        splits: [i32; 3],
    },
    Separate {
        qkv: LinearWeight,
        z: LinearWeight,
        a: LinearWeight,
        b: LinearWeight,
    },
}

struct LinearAttnWeights {
    in_proj: LinearInProj,
    out_proj: LinearWeight,
    conv1d_weight: Array,
    /// Pre-computed `-exp(A_log.f32)`.
    neg_exp_a_log: Array,
    /// Pre-cast `dt_bias.f32`.
    dt_bias_f32: Array,
    norm_weight: Array,
}

impl LinearAttnWeights {
    fn load(weights: &HashMap<String, Array>, config: &Qwen4Config, prefix: &str) -> Result<Self> {
        let neg_exp_a_log = take_weight(weights, &format!("{prefix}.A_log"))?
            .as_dtype(Dtype::Float32)?
            .exp()?
            .negative()?;
        let dt_bias_f32 = take_weight(weights, &format!("{prefix}.dt_bias"))?
            .as_dtype(Dtype::Float32)?;
        eval([&neg_exp_a_log, &dt_bias_f32])?;
        let qkv = LinearWeight::load(weights, config, &format!("{prefix}.in_proj_qkv"))?;
        let z = LinearWeight::load(weights, config, &format!("{prefix}.in_proj_z"))?;
        let a = LinearWeight::load(weights, config, &format!("{prefix}.in_proj_a"))?;
        let b = LinearWeight::load(weights, config, &format!("{prefix}.in_proj_b"))?;
        let fuse_lin = std::env::var("VELOX_NO_FUSE_LIN").as_deref() != Ok("1");
        let in_proj = if fuse_lin {
            match LinearWeight::try_concat(&[qkv, z, a, b])? {
                Some((fused, s)) => LinearInProj::Fused {
                    weight: fused,
                    splits: [s[0], s[1], s[2]],
                },
                None => LinearInProj::Separate {
                    qkv: LinearWeight::load(weights, config, &format!("{prefix}.in_proj_qkv"))?,
                    z: LinearWeight::load(weights, config, &format!("{prefix}.in_proj_z"))?,
                    a: LinearWeight::load(weights, config, &format!("{prefix}.in_proj_a"))?,
                    b: LinearWeight::load(weights, config, &format!("{prefix}.in_proj_b"))?,
                },
            }
        } else {
            LinearInProj::Separate { qkv, z, a, b }
        };
        Ok(Self {
            in_proj,
            out_proj: LinearWeight::load(weights, config, &format!("{prefix}.out_proj"))?,
            conv1d_weight: take_weight(weights, &format!("{prefix}.conv1d.weight"))?,
            neg_exp_a_log,
            dt_bias_f32,
            norm_weight: take_weight(weights, &format!("{prefix}.norm.weight"))?,
        })
    }

    /// Fused `[qkv | z | a | b]` row `[1, T, 12352]`, read in place by the DeltaNet kernels.
    #[inline]
    fn project_fused_raw(&self, x: &Array) -> Result<Option<Array>> {
        if let LinearInProj::Fused {
            weight,
            splits: [8192, 12288, 12320],
        } = &self.in_proj
        {
            return Ok(Some(weight.forward(x)?));
        }
        Ok(None)
    }

    #[inline]
    fn project_inputs(&self, x: &Array) -> Result<(Array, Array, Array, Array)> {
        match &self.in_proj {
            LinearInProj::Fused { weight, splits } => {
                let all = weight.forward(x)?;
                let mut parts = all.split_at_indices(splits, -1)?;
                let b = parts.pop().unwrap();
                let a = parts.pop().unwrap();
                let z = parts.pop().unwrap();
                let qkv = parts.pop().unwrap();
                Ok((qkv, z, a, b))
            }
            LinearInProj::Separate { qkv, z, a, b } => {
                Ok((qkv.forward(x)?, z.forward(x)?, a.forward(x)?, b.forward(x)?))
            }
        }
    }
}

enum FullInProj {
    /// Fused `[q, k, v, index_qk]` -> 1 matmul instead of 4.
    Fused {
        weight: LinearWeight,
        splits: [i32; 3],
    },
    Separate {
        q: LinearWeight,
        k: LinearWeight,
        v: LinearWeight,
        index_qk: LinearWeight,
    },
}

struct FullAttnWeights {
    in_proj: FullInProj,
    o_proj: LinearWeight,
    q_norm: ShiftedNorm,
    k_norm: ShiftedNorm,
    index_q_norm: ShiftedNorm,
    index_k_norm: ShiftedNorm,
}

impl FullAttnWeights {
    fn load(weights: &HashMap<String, Array>, config: &Qwen4Config, prefix: &str) -> Result<Self> {
        let idx_prefix = format!("{prefix}.indexer");
        let q = LinearWeight::load(weights, config, &format!("{prefix}.q_proj"))?;
        let k = LinearWeight::load(weights, config, &format!("{prefix}.k_proj"))?;
        let v = LinearWeight::load(weights, config, &format!("{prefix}.v_proj"))?;
        let idx_qk = LinearWeight::load(weights, config, &format!("{idx_prefix}.index_qk_proj"))?;
        let fuse_full = std::env::var("VELOX_NO_FUSE_FULL").as_deref() != Ok("1");
        let in_proj = if fuse_full {
            match LinearWeight::try_concat(&[q, k, v, idx_qk])? {
                Some((fused, s)) => FullInProj::Fused {
                    weight: fused,
                    splits: [s[0], s[1], s[2]],
                },
                None => FullInProj::Separate {
                    q: LinearWeight::load(weights, config, &format!("{prefix}.q_proj"))?,
                    k: LinearWeight::load(weights, config, &format!("{prefix}.k_proj"))?,
                    v: LinearWeight::load(weights, config, &format!("{prefix}.v_proj"))?,
                    index_qk: LinearWeight::load(
                        weights,
                        config,
                        &format!("{idx_prefix}.index_qk_proj"),
                    )?,
                },
            }
        } else {
            FullInProj::Separate {
                q,
                k,
                v,
                index_qk: idx_qk,
            }
        };
        Ok(Self {
            in_proj,
            o_proj: LinearWeight::load(weights, config, &format!("{prefix}.o_proj"))?,
            q_norm: ShiftedNorm::load(weights, &format!("{prefix}.q_norm"), None)?,
            k_norm: ShiftedNorm::load(weights, &format!("{prefix}.k_norm"), None)?,
            index_q_norm: ShiftedNorm::load(weights, &format!("{idx_prefix}.q_layernorm"), None)?,
            index_k_norm: ShiftedNorm::load(weights, &format!("{idx_prefix}.k_layernorm"), None)?,
        })
    }

    #[inline]
    fn project_inputs(&self, x: &Array) -> Result<(Array, Array, Array, Array)> {
        match &self.in_proj {
            FullInProj::Fused { weight, splits } => {
                let all = weight.forward(x)?;
                let mut parts = all.split_at_indices(splits, -1)?;
                let idx_qk = parts.pop().unwrap();
                let v = parts.pop().unwrap();
                let k = parts.pop().unwrap();
                let q = parts.pop().unwrap();
                Ok((q, k, v, idx_qk))
            }
            FullInProj::Separate { q, k, v, index_qk } => Ok((
                q.forward(x)?,
                k.forward(x)?,
                v.forward(x)?,
                index_qk.forward(x)?,
            )),
        }
    }
}

enum AttnWeights {
    Linear(LinearAttnWeights),
    Full(FullAttnWeights),
}

enum SwitchGateUp {
    Fused(GatherQuantWeight),
    Separate(GatherQuantWeight, GatherQuantWeight),
}

enum SharedGateUp {
    Fused(LinearWeight),
    Separate(LinearWeight, LinearWeight),
}

struct MoeWeights {
    gate: LinearWeight,
    switch_gate_up: SwitchGateUp,
    switch_down: GatherQuantWeight,
    shared_gate_up: SharedGateUp,
    shared_down: LinearWeight,
    shared_expert_gate: LinearWeight,
}

impl MoeWeights {
    fn load(weights: &HashMap<String, Array>, config: &Qwen4Config, prefix: &str) -> Result<Self> {
        let sw_g = GatherQuantWeight::load(weights, config, &format!("{prefix}.switch_mlp.gate_proj"))?;
        let sw_u = GatherQuantWeight::load(weights, config, &format!("{prefix}.switch_mlp.up_proj"))?;
        // One gather_qmm for gate+up. oMLX does the same: 2 launches per layer instead of 3.
        let switch_gate_up = if let Some(fused) = GatherQuantWeight::try_concat_axis1(&sw_g, &sw_u)? {
            if prefix.ends_with(".mlp") && prefix.contains("layers.0.") {
                tracing::info!(
                    "moe gate+up fused: weight {:?} scales {:?}",
                    fused.weight.shape(),
                    fused.scales.shape()
                );
            }
            SwitchGateUp::Fused(fused)
        } else {
            SwitchGateUp::Separate(sw_g, sw_u)
        };
        let sh_g = LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.gate_proj"))?;
        let sh_u = LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.up_proj"))?;
        let fuse_sh = std::env::var("VELOX_NO_FUSE_SH").as_deref() != Ok("1");
        let shared_gate_up = if fuse_sh {
            match LinearWeight::try_concat(&[sh_g, sh_u])? {
                Some((fused, _)) => SharedGateUp::Fused(fused),
                None => SharedGateUp::Separate(
                    LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.gate_proj"))?,
                    LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.up_proj"))?,
                ),
            }
        } else {
            SharedGateUp::Separate(sh_g, sh_u)
        };
        Ok(Self {
            gate: LinearWeight::load(weights, config, &format!("{prefix}.gate"))?,
            switch_gate_up,
            switch_down: GatherQuantWeight::load(
                weights,
                config,
                &format!("{prefix}.switch_mlp.down_proj"),
            )?,
            shared_gate_up,
            shared_down: LinearWeight::load(
                weights,
                config,
                &format!("{prefix}.shared_expert.down_proj"),
            )?,
            shared_expert_gate: LinearWeight::load(
                weights,
                config,
                &format!("{prefix}.shared_expert_gate"),
            )?,
        })
    }
}

struct PleWeights {
    layer_idx: usize,
    shard_offsets: Vec<i64>,
    shards: Vec<QuantEmbedding>,
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: i64,
    short_conv_state_len: usize,
    conv_dilation: i32,
    key_proj: LinearWeight,
    value_proj: LinearWeight,
    norm_key: ShiftedNorm,
    norm_query: ShiftedNorm,
    norm_conv: ShiftedNorm,
    conv1d_weight: Array,
}

struct DecoderLayerWeights {
    attn_hc: HyperConnWeights,
    attn: AttnWeights,
    mlp_hc: HyperConnWeights,
    mlp: MoeWeights,
}

/// 1-layer Multi-Token Prediction (MTP) speculative drafter (`mtp.*`).
struct MtpWeights {
    pre_fc_norm_embedding: ShiftedNorm,
    pre_fc_norm_hidden: ShiftedNorm,
    fc_embedding: LinearWeight,
    fc_hidden: LinearWeight,
    layer: DecoderLayerWeights,
    final_mixer: HyperConnWeights,
}

impl MtpWeights {
    fn try_load(weights: &HashMap<String, Array>, config: &Qwen4Config) -> Result<Option<Self>> {
        if !weights.contains_key("mtp.fc_embedding.weight") {
            return Ok(None);
        }
        let h = config.text.hidden_size as i32;
        let p = "mtp.layers.0";
        let layer = DecoderLayerWeights {
            attn_hc: HyperConnWeights::load(
                weights,
                config,
                &format!("{p}.attn_hyper_connection"),
                true,
            )?,
            attn: AttnWeights::Full(FullAttnWeights::load(
                weights,
                config,
                &format!("{p}.self_attn"),
            )?),
            mlp_hc: HyperConnWeights::load(
                weights,
                config,
                &format!("{p}.mlp_hyper_connection"),
                true,
            )?,
            mlp: MoeWeights::load(weights, config, &format!("{p}.mlp"))?,
        };
        Ok(Some(Self {
            pre_fc_norm_embedding: ShiftedNorm::load(weights, "mtp.pre_fc_norm_embedding", None)?,
            // Global RMSNorm across all `hc_count * hidden_size` (8192) dims before splitting streams.
            pre_fc_norm_hidden: ShiftedNorm::load(weights, "mtp.pre_fc_norm_hidden", None)?,
            fc_embedding: LinearWeight::load(weights, config, "mtp.fc_embedding")?,
            fc_hidden: LinearWeight::load(weights, config, "mtp.fc_hidden")?,
            layer,
            final_mixer: HyperConnWeights::load(
                weights,
                config,
                "mtp.hyper_connection_mixer",
                false,
            )?,
        }))
    }
}

fn take_weight(weights: &HashMap<String, Array>, key: &str) -> Result<Array> {
    weights
        .get(key)
        .cloned()
        .ok_or_else(|| anyhow!("missing Qwen4 tensor: {key}"))
}

// ---------------------------------------------------------------------------
// Custom Metal kernels
// ---------------------------------------------------------------------------

struct Qwen4Kernels {
    delta_decode: fast::MetalKernel,
    delta_verify: fast::MetalKernel,
    delta_prefill: fast::MetalKernel,
    delta_conv_qkv: fast::MetalKernel,
    rms_norm_gated: fast::MetalKernel,
    routed_sum: fast::MetalKernel,
    hc_norm: fast::MetalKernel,
    hc_inject_norm: fast::MetalKernel,
    hc_down_inj_8b: fast::MetalKernel,
    hc_up_mix_8b: fast::MetalKernel,
    moe_router_topk: fast::MetalKernel,
    moe_combine: fast::MetalKernel,
}

impl Qwen4Kernels {
    fn new() -> Result<Self> {
        let make = |name: &str, inputs: &[&str], outputs: &[&str], src: &str| {
            fast::MetalKernel::new(
                name,
                inputs,
                outputs,
                src,
                fast::MetalKernelOptions {
                    ensure_row_contiguous: true,
                    ..Default::default()
                },
            )
            .map_err(|e| anyhow!("MetalKernel({name}): {e}"))
        };
        Ok(Self {
            delta_decode: make(
                "qwen4_delta_decode",
                &["q", "k", "v", "all_proj", "neg_exp_a", "dt_bias", "state"],
                &["out", "next"],
                include_str!("delta.metal"),
            )?,
            delta_verify: make(
                "qwen4_delta_verify",
                &["q", "k", "v", "all_proj", "neg_exp_a", "dt_bias", "state"],
                &["out", "snaps"],
                include_str!("delta_verify.metal"),
            )?,
            delta_prefill: make(
                "qwen4_delta_prefill",
                &["q", "k", "v", "g", "beta", "state_in"],
                &["y", "state_out"],
                include_str!("prefill.metal"),
            )?,
            delta_conv_qkv: make(
                "qwen4_delta_conv_qkv",
                &["conv_state", "all_proj", "conv_w"],
                &["q_out", "k_out", "v_out"],
                include_str!("delta_conv_qkv.metal"),
            )?,
            rms_norm_gated: make(
                "qwen4_rms_norm_gated",
                &["y", "z_src", "weight"],
                &["out"],
                include_str!("rms_norm_gated.metal"),
            )?,
            routed_sum: make(
                "qwen4_routed_sum",
                &["projected", "order", "scores"],
                &["result"],
                include_str!("routed_sum.metal"),
            )?,
            hc_norm: make(
                "qwen4_hc_norm",
                &["x", "w"],
                &["out"],
                include_str!("hc_norm.metal"),
            )?,
            hc_inject_norm: make(
                "qwen4_hc_inject_norm",
                &["prev_hidden", "branch", "inj_w", "norm_w"],
                &["new_hidden", "normed"],
                include_str!("hc_inject_norm.metal"),
            )?,
            hc_down_inj_8b: make(
                "qwen4_hc_down_inj_8b",
                &["x", "w", "scales", "biases"],
                &["down_out", "inj_out"],
                include_str!("hc_down_inj_8b.metal"),
            )?,
            hc_up_mix_8b: make(
                "qwen4_hc_up_mix_8b",
                &["down", "normed", "w", "scales", "biases"],
                &["out"],
                include_str!("hc_up_mix_8b.metal"),
            )?,
            moe_router_topk: make(
                "qwen4_moe_router_topk",
                &["logits"],
                &["indices", "scores"],
                include_str!("moe_router_topk.metal"),
            )?,
            moe_combine: make(
                "qwen4_moe_combine",
                &["projected", "scores", "sh_down", "sh_gate"],
                &["out"],
                include_str!("moe_combine.metal"),
            )?,
        })
    }
}

// ---------------------------------------------------------------------------
// Cache & O(1) Prefix Checkpoints
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum LayerState {
    Linear {
        conv_state: Array,
        ssm_state: Array,
    },
    Full {
        /// Preallocated `[1, n_kv, cap, head_dim]`. Valid tokens are `..offset`.
        keys: Option<Array>,
        values: Option<Array>,
        /// Preallocated `[1, cap, indexer_head_dim]`.
        index_keys: Option<Array>,
        /// Preallocated rotated indexer blocks `[1, 1, block_cap, indexer_head_dim]`.
        pooled_rot: Option<Array>,
        /// Complete indexer blocks already stored in `pooled_rot`.
        cached_blocks: i32,
        offset: i32,
    },
}

#[derive(Clone)]
struct Qwen4Cache {
    layers: Vec<LayerState>,
    ple_token_history: Vec<i64>,
    ple_conv_state: Option<Array>,
    /// 1-layer Full Attention KV cache for MTP speculative drafting.
    mtp_state: LayerState,
    /// Target pre-mixer hidden state `[1, 1, hc * H]` for the most recently processed token.
    prev_target_hidden: Option<Array>,
}

fn ensure_seq(
    buf: &mut Option<Array>,
    need: i32,
    valid: i32,
    seq_axis: usize,
    shape_for: impl Fn(i32) -> Vec<i32>,
    dtype: Dtype,
) -> Result<()> {
    let have = buf.as_ref().map(|a| a.shape()[seq_axis]).unwrap_or(0);
    if have >= need {
        return Ok(());
    }
    let cap = ((need + 255) / 256) * 256;
    let mut next = ops::zeros_dtype(&shape_for(cap), dtype)?;
    if valid > 0 {
        if let Some(prev) = buf.take() {
            if seq_axis == 1 {
                next.try_index_mut((.., ..valid, ..), &prev.index((.., ..valid, ..)))?;
            } else {
                next.try_index_mut((.., .., ..valid, ..), &prev.index((.., .., ..valid, ..)))?;
            }
        }
    }
    *buf = Some(next);
    Ok(())
}

/// Rewind a preallocated `LayerState::Full` cache to `keep_len` tokens.
/// The buffers stay allocated. Only the valid length moves, so rejection is O(1).
fn truncate_full_state(state: &mut LayerState, keep_len: i32) {
    if let LayerState::Full {
        offset,
        cached_blocks,
        ..
    } = state
    {
        if *offset <= keep_len {
            return;
        }
        *offset = keep_len.max(0);
        // Qwen4 indexer_compress_ratio is 4: a block stays valid only while its 4 tokens are kept.
        *cached_blocks = (*cached_blocks).min(*offset / 4);
    }
}

/// Per-step rollback snapshots captured during a batched `T = K + 1` verification
/// forward pass so partial rejection commits the exact state at index `m` in O(1)
/// with ZERO target model replay!
struct VerifyRollback {
    /// Original PLE history before the verify batch + conv input `[1, keep_n + T, 8192]`.
    ple_prev_history: Vec<i64>,
    ple_conv_in: Option<Array>,
    ple_keep_n: i32,
    ple_ctx_len: usize,
    /// For each linear layer `(layer_idx, prev_conv [1, 3, 8192], qkv [1, T, 8192], ssm_snaps [T, 32, 128, 128])`.
    linear_snaps: Vec<(usize, Array, Array, Array)>,
    /// For each full attention layer `(layer_idx, offset_before_verify)`.
    full_prev_offsets: Vec<(usize, i32)>,
}

impl VerifyRollback {
    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(ref c) = self.ple_conv_in {
            out.push(c);
        }
        for (_, prev_conv, qkv, ssm_snaps) in &self.linear_snaps {
            out.push(prev_conv);
            out.push(qkv);
            out.push(ssm_snaps);
        }
    }

    /// Commit exact target state after accepting `m + 1` tokens (`token_ids[..=m]`).
    fn commit(self, cache: &mut Qwen4Cache, token_ids: &[u32], m: usize) {
        let committed_len = (m + 1) as i32;
        if let Some(conv_in) = self.ple_conv_in {
            let start = committed_len;
            let end = start + self.ple_keep_n;
            cache.ple_conv_state = Some(conv_in.index((.., start..end, ..)));
            let mut hist = self.ple_prev_history;
            for &id in &token_ids[..=m] {
                hist.push(id as i64);
            }
            let s = hist.len().saturating_sub(self.ple_ctx_len);
            cache.ple_token_history = hist[s..].to_vec();
        }
        for (layer_idx, prev_conv, proj, ssm_snaps) in self.linear_snaps {
            if let LayerState::Linear {
                conv_state,
                ssm_state,
            } = &mut cache.layers[layer_idx]
            {
                let qkv = if proj.shape().last().copied().unwrap_or(8192) > 8192 {
                    proj.index((.., .., ..8192))
                } else {
                    proj
                };
                if committed_len >= 3 {
                    *conv_state = qkv.index((.., (committed_len - 3)..committed_len, ..));
                } else if let Ok(cat) = ops::concatenate(
                    &[
                        prev_conv.index((.., committed_len.., ..)),
                        qkv.index((.., ..committed_len, ..)),
                    ],
                    1,
                ) {
                    *conv_state = cat;
                }
                *ssm_state = ssm_snaps.index((m as i32, .., .., ..));
            }
        }
        for (layer_idx, prev_offset) in self.full_prev_offsets {
            truncate_full_state(&mut cache.layers[layer_idx], prev_offset + committed_len);
        }
    }
}

impl Qwen4Cache {
    fn new(config: &Qwen4Config, ple: Option<&PleWeights>) -> Result<Self> {
        let mut layers = Vec::with_capacity(config.text.num_hidden_layers);
        for i in 0..config.text.num_hidden_layers {
            let is_linear = config
                .text
                .layer_types
                .get(i)
                .map(|s| s == "linear_attention")
                .unwrap_or(i % 4 != 3);
            if is_linear {
                let conv_dim = config.text.linear_num_key_heads * config.text.linear_key_head_dim * 2
                    + config.text.linear_num_value_heads * config.text.linear_value_head_dim;
                let conv_hist = config.text.linear_conv_kernel_dim.saturating_sub(1);
                let conv_state =
                    ops::zeros_dtype(&[1, conv_hist as i32, conv_dim as i32], Dtype::Bfloat16)?;
                let ssm_state = ops::zeros_dtype(
                    &[
                        config.text.linear_num_value_heads as i32,
                        config.text.linear_value_head_dim as i32,
                        config.text.linear_key_head_dim as i32,
                    ],
                    Dtype::Float32,
                )?;
                layers.push(LayerState::Linear {
                    conv_state,
                    ssm_state,
                });
            } else {
                layers.push(LayerState::Full {
                    keys: None,
                    values: None,
                    index_keys: None,
                    pooled_rot: None,
                    cached_blocks: 0,
                    offset: 0,
                });
            }
        }
        let ple_token_history = if let Some(p) = ple {
            vec![p.eos_token_id; p.ngram_size.saturating_sub(1)]
        } else {
            Vec::new()
        };
        Ok(Self {
            layers,
            ple_token_history,
            ple_conv_state: None,
            mtp_state: LayerState::Full {
                keys: None,
                values: None,
                index_keys: None,
                pooled_rot: None,
                cached_blocks: 0,
                offset: 0,
            },
            prev_target_hidden: None,
        })
    }

    fn mtp_offset(&self) -> i32 {
        match &self.mtp_state {
            LayerState::Full { offset, .. } => *offset,
            _ => 0,
        }
    }

    /// Collect all live GPU arrays in this cache so `eval` / `async_eval`
    /// materializes them cleanly and prevents lazy graph accumulation.
    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(ref s) = self.ple_conv_state {
            out.push(s);
        }
        if let Some(ref h) = self.prev_target_hidden {
            out.push(h);
        }
        if let LayerState::Full {
            keys,
            values,
            index_keys,
            pooled_rot,
            ..
        } = &self.mtp_state
        {
            if let Some(k) = keys {
                out.push(k);
            }
            if let Some(v) = values {
                out.push(v);
            }
            if let Some(ik) = index_keys {
                out.push(ik);
            }
            if let Some(p) = pooled_rot {
                out.push(p);
            }
        }
        for l in &self.layers {
            match l {
                LayerState::Linear {
                    conv_state,
                    ssm_state,
                } => {
                    out.push(conv_state);
                    out.push(ssm_state);
                }
                LayerState::Full {
                    keys,
                    values,
                    index_keys,
                    pooled_rot,
                    ..
                } => {
                    if let Some(k) = keys {
                        out.push(k);
                    }
                    if let Some(v) = values {
                        out.push(v);
                    }
                    if let Some(ik) = index_keys {
                        out.push(ik);
                    }
                    if let Some(p) = pooled_rot {
                        out.push(p);
                    }
                }
            }
        }
    }

    fn eval_all(&self) -> Result<()> {
        let mut arrs = Vec::with_capacity(self.layers.len() * 3 + 1);
        self.collect_arrays(&mut arrs);
        if !arrs.is_empty() {
            eval(arrs)?;
        }
        Ok(())
    }
}

struct PrefixEntry {
    tokens: Vec<u32>,
    cache: Qwen4Cache,
}

/// Small LRU pool of evaluated `Qwen4Cache` prefix snapshots (O(1) CoW clone).
struct Qwen4PrefixPool {
    entries: VecDeque<PrefixEntry>,
    max_entries: usize,
}

impl Qwen4PrefixPool {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_entries),
            max_entries,
        }
    }

    /// Find the longest cached prefix strictly shorter than `prompt_tokens`
    /// (we leave at least 1 token to run forward and produce logits).
    fn best_match(&mut self, prompt_tokens: &[u32]) -> Option<(usize, Qwen4Cache)> {
        if prompt_tokens.len() <= 1 {
            return None;
        }
        let max_usable = prompt_tokens.len() - 1;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let n = entry.tokens.len();
            if n <= max_usable && n > best_len && prompt_tokens[..n] == entry.tokens[..] {
                best_len = n;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            let entry = self.entries.remove(idx).unwrap();
            let cloned = entry.cache.clone();
            self.entries.push_back(entry);
            Some((best_len, cloned))
        } else {
            None
        }
    }

    fn store(&mut self, tokens: Vec<u32>, cache: Qwen4Cache) {
        if tokens.len() < 16 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == tokens) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(PrefixEntry { tokens, cache });
    }
}

// ---------------------------------------------------------------------------
// Pre-bound Qwen4Model
// ---------------------------------------------------------------------------

struct Qwen4Model {
    config: Qwen4Config,
    kernels: Qwen4Kernels,
    embed_tokens: QuantEmbedding,
    layers: Vec<DecoderLayerWeights>,
    ple: Option<PleWeights>,
    final_mixer: HyperConnWeights,
    lm_head: LinearWeight,
    mtp: Option<MtpWeights>,
    /// Pre-computed constant scalars & L2-norm weights for fused `fast::rms_norm`.
    inv_hc_bf16: Array,
    two_bf16: Array,
    q_l2_weight_bf16: Array,
    k_l2_weight_bf16: Array,
    q_l2_eps: f32,
}

impl Qwen4Model {
    fn load(model_dir: &Path) -> Result<Self> {
        let config = Qwen4Config::from_dir(model_dir)?;
        let kernels = Qwen4Kernels::new()?;

        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_files: Vec<PathBuf> = if index_path.is_file() {
            let idx_text = std::fs::read_to_string(&index_path)?;
            let idx_json: serde_json::Value = serde_json::from_str(&idx_text)?;
            let wm = idx_json
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| anyhow!("invalid model.safetensors.index.json"))?;
            let mut files: Vec<String> = wm
                .iter()
                .filter(|(k, _)| k.starts_with("language_model.") || k.starts_with("mtp."))
                .filter_map(|(_, f)| f.as_str().map(String::from))
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            files.sort();
            files.into_iter().map(|f| model_dir.join(f)).collect()
        } else {
            vec![model_dir.join("model.safetensors")]
        };

        let mut weights: HashMap<String, Array> = HashMap::with_capacity(3200);
        for shard in &shard_files {
            tracing::info!("Loading Qwen4 shard {:?}", shard.file_name().unwrap_or_default());
            let loaded = mlx_rs::with_stream(&mlx_rs::Stream::cpu(), || {
                Array::load_safetensors(shard)
            })
            .with_context(|| format!("load safetensors {:?}", shard))?;
            for (k, v) in loaded {
                if k.starts_with("language_model.") || k.starts_with("mtp.") {
                    weights.insert(k, v);
                }
            }
        }
        let tensor_count = weights.len();

        let embed_tokens =
            QuantEmbedding::load(&weights, &config, "language_model.model.embed_tokens")?;
        let ple = Self::build_ple_weights(&config, &weights)?;

        let mut layers = Vec::with_capacity(config.text.num_hidden_layers);
        for i in 0..config.text.num_hidden_layers {
            let p = format!("language_model.model.layers.{i}");
            let is_linear = config
                .text
                .layer_types
                .get(i)
                .map(|s| s == "linear_attention")
                .unwrap_or(i % 4 != 3);
            let attn_hc =
                HyperConnWeights::load(&weights, &config, &format!("{p}.attn_hyper_connection"), true)?;
            let attn = if is_linear {
                AttnWeights::Linear(LinearAttnWeights::load(
                    &weights,
                    &config,
                    &format!("{p}.linear_attn"),
                )?)
            } else {
                AttnWeights::Full(FullAttnWeights::load(
                    &weights,
                    &config,
                    &format!("{p}.self_attn"),
                )?)
            };
            let mlp_hc =
                HyperConnWeights::load(&weights, &config, &format!("{p}.mlp_hyper_connection"), true)?;
            let mlp = MoeWeights::load(&weights, &config, &format!("{p}.mlp"))?;
            layers.push(DecoderLayerWeights {
                attn_hc,
                attn,
                mlp_hc,
                mlp,
            });
            // Immediately release this layer's original un-concatenated shard references
            // so fused GPU buffers don't double peak wired memory during load.
            let layer_prefix = format!("{p}.");
            weights.retain(|k, _| !k.starts_with(&layer_prefix));
            if i % 4 == 3 {
                let _ = memory::clear_cache();
            }
        }

        let final_mixer = HyperConnWeights::load(
            &weights,
            &config,
            "language_model.model.hyper_connection_mixer",
            false,
        )?;
        let lm_head = LinearWeight::load(&weights, &config, "language_model.lm_head")?;
        let mtp = MtpWeights::try_load(&weights, &config)?;
        drop(weights);
        let _ = memory::clear_cache();

        let hc = config.text.hc_count as f32;
        let inv_hc_bf16 = Array::from_f32(1.0 / hc).as_dtype(Dtype::Bfloat16)?;
        let two_bf16 = Array::from_f32(2.0).as_dtype(Dtype::Bfloat16)?;

        // Fused DeltaNet L2-norm via fast::rms_norm(x, weight, eps / D):
        // fast::rms_norm(x, w, 1e-6/128) = x * sqrt(128) / sqrt(sum(x^2) + 1e-6) * w
        // -> for K (scale=1): w = 1/sqrt(128)
        // -> for Q (scale=1/sqrt(128)): w = 1/128
        let dk = config.text.linear_key_head_dim as i32;
        let q_scale = 1.0f32 / (dk as f32);
        let k_scale = (dk as f32).sqrt().recip();
        let q_l2_weight_bf16 =
            ops::full::<f32>(&[dk], Array::from_f32(q_scale))?.as_dtype(Dtype::Bfloat16)?;
        let k_l2_weight_bf16 =
            ops::full::<f32>(&[dk], Array::from_f32(k_scale))?.as_dtype(Dtype::Bfloat16)?;
        let q_l2_eps = 1e-6 / (dk as f32);
        eval([
            &inv_hc_bf16,
            &two_bf16,
            &q_l2_weight_bf16,
            &k_l2_weight_bf16,
        ])?;

        tracing::info!(
            "Qwen4-MoE pre-bound: {} tensors, layers={}, ple_layer={:?}, mtp={}",
            tensor_count,
            config.text.num_hidden_layers,
            ple.as_ref().map(|p| p.layer_idx),
            mtp.is_some()
        );

        Ok(Self {
            config,
            kernels,
            embed_tokens,
            layers,
            ple,
            final_mixer,
            lm_head,
            mtp,
            inv_hc_bf16,
            two_bf16,
            q_l2_weight_bf16,
            k_l2_weight_bf16,
            q_l2_eps,
        })
    }

    fn build_ple_weights(
        config: &Qwen4Config,
        weights: &HashMap<String, Array>,
    ) -> Result<Option<PleWeights>> {
        let Some(&ple_id_1based) = config.text.ple_layer_ids.first() else {
            return Ok(None);
        };
        let layer_idx = ple_id_1based.saturating_sub(1);
        let p = format!("language_model.model.layers.{layer_idx}.ple");
        let base = format!("{p}.ple_embedding");
        let mult_key = format!("{base}.layer_multipliers");
        if !weights.contains_key(&mult_key) {
            return Ok(None);
        }

        let read_i64_vec = |key: &str| -> Result<Vec<i64>> {
            let arr = weights
                .get(key)
                .ok_or_else(|| anyhow!("missing PLE tensor {key}"))?
                .as_dtype(Dtype::Int64)?;
            eval([&arr])?;
            Ok(arr.as_slice::<i64>().to_vec())
        };

        let multipliers = read_i64_vec(&mult_key)?;
        let head_vocab_sizes = read_i64_vec(&format!("{base}.ngram_heads_vocab_sizes"))?;
        let head_offsets = read_i64_vec(&format!("{base}.ngram_heads_offsets"))?;

        let shard_prefix = format!("{base}.ngram_embedding.shards");
        let mut shard_offsets = Vec::with_capacity(config.text.split_ngram_parts + 1);
        let mut shards = Vec::with_capacity(config.text.split_ngram_parts);
        let mut running = 0i64;
        shard_offsets.push(0);
        for s in 0..config.text.split_ngram_parts {
            let sp = format!("{shard_prefix}.{s}");
            let emb = QuantEmbedding::load(weights, config, &sp)?;
            running += emb.weight.shape()[0] as i64;
            shard_offsets.push(running);
            shards.push(emb);
        }

        let h = config.text.hidden_size as i32;
        let conv_dilation = config.text.ngram_size as i32;
        let short_conv_state_len =
            config.text.ple_conv_kernel_size.saturating_sub(1) * config.text.ngram_size;

        Ok(Some(PleWeights {
            layer_idx,
            shard_offsets,
            shards,
            multipliers,
            head_vocab_sizes,
            head_offsets,
            ngram_size: config.text.ngram_size,
            heads_per_ngram: config.text.heads_per_ngram,
            eos_token_id: config.text.eos_token_id as i64,
            short_conv_state_len,
            conv_dilation,
            key_proj: LinearWeight::load(weights, config, &format!("{p}.key_proj"))?,
            value_proj: LinearWeight::load(weights, config, &format!("{p}.value_proj"))?,
            norm_key: ShiftedNorm::load(weights, &format!("{p}.norm_key"), Some(h))?,
            norm_query: ShiftedNorm::load(weights, &format!("{p}.norm_query"), Some(h))?,
            norm_conv: ShiftedNorm::load(weights, &format!("{p}.norm_conv"), Some(h))?,
            conv1d_weight: take_weight(weights, &format!("{p}.conv1d.weight"))?,
        }))
    }

    #[inline]
    fn rms_norm_gated(&self, x: &Array, gate: &Array, weight: &Array) -> Result<Array> {
        let eps = self.config.text.rms_norm_eps;
        if self.config.text.output_gate_type == "sigmoid"
            && (eps - 1e-6).abs() < 1e-9
            && x.dtype() == Dtype::Bfloat16
            && gate.dtype() == Dtype::Bfloat16
            && x.shape().len() == 3
            && x.shape()[1] == 32
            && x.shape()[2] == 128
        {
            let t = x.shape()[0];
            let out_spec = [fast::MetalKernelOutput {
                shape: vec![1, t, 4096],
                dtype: Dtype::Bfloat16,
            }];
            return Ok(unsafe {
                self.kernels.rms_norm_gated.apply(
                    &[x.clone(), gate.clone(), weight.clone()],
                    &out_spec,
                    (128, 32, t),
                    (128, 1, 1),
                    Default::default(),
                )
            }
            .map_err(|e| anyhow!("rms_norm_gated: {e}"))?
            .remove(0));
        }
        let y = fast::rms_norm(x, Some(weight), eps)?;
        if self.config.text.output_gate_type == "sigmoid" {
            fused_sigmoid_mul(&y, gate)?.reshape(&[1, x.shape()[0], 4096]).map_err(Into::into)
        } else {
            Ok(y.multiply(fused_silu(gate)?)?.reshape(&[1, x.shape()[0], 4096])?)
        }
    }

    /// Hyper-connection stream mixer (`Qwen4ExpGatedResidual`) given already-normed `[1, T, 8192]`.
    #[inline]
    fn hyper_connection_from_normed(
        &self,
        normed: &Array,
        hc_w: &HyperConnWeights,
    ) -> Result<(Array, Option<Array>)> {
        // Ultra-fast 2-kernel fused Hyper-Connection path for T in 1..=4:
        // replaces 6 separate kernels (down, split, silu, up, mix, inj_w) with 2 zero-intermediate kernels!
        let t_seq = normed.size() as i32 / 8192;
        if let (
            HcDownInject::Fused {
                weight:
                    LinearWeight::Quantized {
                        weight: dw,
                        scales: ds,
                        biases: db,
                        bits: 8,
                        group_size: 64,
                    },
                split_at: 256,
                total_unpadded: 260,
            },
            LinearWeight::Quantized {
                weight: uw,
                scales: us,
                biases: ub,
                bits: 8,
                group_size: 64,
            },
        ) = (&hc_w.down_inject, &hc_w.up)
        {
            if (1..=4).contains(&t_seq)
                && normed.dtype() == Dtype::Bfloat16
                && normed.shape().last() == Some(&8192)
                && std::env::var("VELOX_DISABLE_HC_FUSED").as_deref() != Ok("1")
            {
                let normed_2d = normed.reshape(&[t_seq, 8192])?;
                let di_outs = [
                    fast::MetalKernelOutput {
                        shape: vec![t_seq, 256],
                        dtype: Dtype::Bfloat16,
                    },
                    fast::MetalKernelOutput {
                        shape: vec![1, t_seq, 4],
                        dtype: Dtype::Bfloat16,
                    },
                ];
                let mut di_res = unsafe {
                    self.kernels.hc_down_inj_8b.apply(
                        &[normed_2d.clone(), dw.clone(), ds.clone(), db.clone()],
                        &di_outs,
                        (128, 260, 1),
                        (128, 1, 1),
                        Default::default(),
                    )
                }
                .map_err(|e| anyhow!("hc_down_inj_8b: {e}"))?;
                let down_silu = di_res.remove(0);
                let inj_w = di_res.remove(0);

                let mix_out = [fast::MetalKernelOutput {
                    shape: vec![1, t_seq, 2048],
                    dtype: Dtype::Bfloat16,
                }];
                let mixed = unsafe {
                    self.kernels.hc_up_mix_8b.apply(
                        &[down_silu, normed_2d, uw.clone(), us.clone(), ub.clone()],
                        &mix_out,
                        (32, 2048, 1),
                        (32, 4, 1),
                        Default::default(),
                    )
                }
                .map_err(|e| anyhow!("hc_up_mix_8b: {e}"))?
                .remove(0);

                return Ok((mixed, Some(inj_w)));
            }
        }

        let (down, raw_inj) = match &hc_w.down_inject {
            HcDownInject::Fused {
                weight,
                split_at,
                total_unpadded,
            } => {
                let di = weight.forward(normed)?;
                let mut parts = di.split_at_indices(&[*split_at, *total_unpadded], -1)?;
                let _pad = parts.pop();
                let raw_inj = parts.pop().unwrap();
                let down = parts.pop().unwrap();
                (down, Some(raw_inj))
            }
            HcDownInject::Separate { down, inject } => {
                let d = down.forward(normed)?;
                let r = match inject {
                    Some(inj) => Some(inj.forward(normed)?),
                    None => None,
                };
                (d, r)
            }
        };

        let up = hc_w
            .up
            .forward(&fused_hc_down_silu(&down, &self.inv_hc_bf16)?)?;
        let mixed = fused_hc_mix(&up, normed)?;
        let inj_w = match raw_inj {
            Some(raw) => Some(fused_hc_inj_w(&raw, &self.inv_hc_bf16, &self.two_bf16)?),
            None => None,
        };
        Ok((mixed, inj_w))
    }

    /// Hyper-connection stream mixer (`Qwen4ExpGatedResidual`).
    #[inline]
    fn hyper_connection(
        &self,
        hyper_input: &Array,
        hc_w: &HyperConnWeights,
    ) -> Result<(Array, Option<Array>)> {
        let eps = self.config.text.rms_norm_eps;

        let normed = if hyper_input.dtype() == Dtype::Bfloat16
            && hc_w.hc_norm.group_size == Some(2048)
            && hyper_input.shape().last() == Some(&8192)
            && (eps - 1e-6).abs() < 1e-9
        {
            let t = hyper_input.size() as i32 / 8192;
            let out_spec = [fast::MetalKernelOutput {
                shape: hyper_input.shape().to_vec(),
                dtype: Dtype::Bfloat16,
            }];
            // SAFETY: x is [1, T, 8192] bf16, w is [4, 2048] bf16, 256 threads * 8 = 2048.
            unsafe {
                self.kernels.hc_norm.apply(
                    &[hyper_input.clone(), hc_w.hc_norm.w_plus_one.clone()],
                    &out_spec,
                    (256, 4, t),
                    (256, 1, 1),
                    Default::default(),
                )
            }
            .map_err(|e| anyhow!("hc_norm kernel: {e}"))?
            .remove(0)
        } else {
            hc_w.hc_norm.forward(hyper_input, eps)?
        };

        self.hyper_connection_from_normed(&normed, hc_w)
    }

    /// Fused previous-block `inject_residual` + next-block `hyper_connection` (`hc_inject_norm`).
    /// Saves 79 full-width Metal kernel launches and 79 x 64 KB DRAM round-trips per pass!
    #[inline]
    fn inject_and_hc(
        &self,
        prev_hidden: &Array,
        branch: &Array,
        inj_w: &Array,
        next_hc: &HyperConnWeights,
    ) -> Result<(Array, Array, Option<Array>)> {
        let eps = self.config.text.rms_norm_eps;
        if prev_hidden.dtype() == Dtype::Bfloat16
            && branch.dtype() == Dtype::Bfloat16
            && inj_w.dtype() == Dtype::Bfloat16
            && next_hc.hc_norm.group_size == Some(2048)
            && prev_hidden.shape().last() == Some(&8192)
            && (eps - 1e-6).abs() < 1e-9
        {
            let t = prev_hidden.size() as i32 / 8192;
            let out_specs = [
                fast::MetalKernelOutput {
                    shape: prev_hidden.shape().to_vec(),
                    dtype: Dtype::Bfloat16,
                },
                fast::MetalKernelOutput {
                    shape: prev_hidden.shape().to_vec(),
                    dtype: Dtype::Bfloat16,
                },
            ];
            let mut res = unsafe {
                self.kernels.hc_inject_norm.apply(
                    &[
                        prev_hidden.clone(),
                        branch.clone(),
                        inj_w.clone(),
                        next_hc.hc_norm.w_plus_one.clone(),
                    ],
                    &out_specs,
                    (256, 4, t),
                    (256, 1, 1),
                    Default::default(),
                )
            }
            .map_err(|e| anyhow!("hc_inject_norm: {e}"))?;
            let new_hidden = res.remove(0);
            let normed = res.remove(0);
            let (mixed, next_inj) = self.hyper_connection_from_normed(&normed, next_hc)?;
            return Ok((new_hidden, mixed, next_inj));
        }

        let new_hidden = fused_hc_inject(prev_hidden, branch, inj_w)?;
        let (mixed, next_inj) = self.hyper_connection(&new_hidden, next_hc)?;
        Ok((new_hidden, mixed, next_inj))
    }

    #[inline]
    fn inject_residual(
        hyper_input: &Array,
        branch: &Array,
        injection_weights: &Array,
        _hc: i32,
        _h: i32,
    ) -> Result<Array> {
        fused_hc_inject(hyper_input, branch, injection_weights)
    }

    /// Layer-1 Sharded N-gram PLE (`Qwen4ExpPLELayer`).
    fn ple_layer(
        &self,
        hidden_states: &Array,
        token_ids_host: &[u32],
        ple: &PleWeights,
        cache: &mut Qwen4Cache,
    ) -> Result<(Array, Array)> {
        let t = token_ids_host.len();
        let hc = self.config.text.hc_count as i32;
        let h = self.config.text.hidden_size as i32;
        let eps = self.config.text.rms_norm_eps;

        // 1) Update token history & compute shifted 2-gram / 3-gram global indices on CPU.
        let mut history: Vec<i64> = Vec::with_capacity(cache.ple_token_history.len() + t);
        history.extend_from_slice(&cache.ple_token_history);
        for &id in token_ids_host {
            history.push(id as i64);
        }
        let ctx_len = ple.ngram_size.saturating_sub(1);
        let hist_start = history.len().saturating_sub(ctx_len);
        cache.ple_token_history = history[hist_start..].to_vec();

        let hlen = history.len();
        let mut prev_eos = vec![-1isize; hlen];
        let mut last_eos = -1isize;
        for (i, &tok) in history.iter().enumerate() {
            prev_eos[i] = last_eos;
            if tok == ple.eos_token_id {
                last_eos = i as isize;
            }
        }
        let mut shifted: Vec<Vec<i64>> = Vec::with_capacity(ple.ngram_size);
        for shift in 0..ple.ngram_size {
            if shift == 0 {
                shifted.push(history.clone());
            } else {
                let mut s = vec![ple.eos_token_id; hlen];
                for i in 0..hlen {
                    let seg_start = prev_eos[i] + 1;
                    let pos_in_seg = (i as isize) - seg_start;
                    if pos_in_seg >= shift as isize && i >= shift {
                        s[i] = history[i - shift];
                    }
                }
                shifted.push(s);
            }
        }

        let num_heads = ple.head_vocab_sizes.len();
        let tail_start = hlen - t;
        let mut flat_indices: Vec<i64> = Vec::with_capacity(t * num_heads);
        for pos in tail_start..hlen {
            for ngram in 2..=ple.ngram_size {
                let start_h = (ngram - 2) * ple.heads_per_ngram;
                let end_h = start_h + ple.heads_per_ngram;
                let mut mixed = shifted[0][pos].wrapping_mul(ple.multipliers[0]);
                for k in 1..ngram {
                    mixed ^= shifted[k][pos].wrapping_mul(ple.multipliers[k]);
                }
                for h_idx in start_h..end_h {
                    let vsize = ple.head_vocab_sizes[h_idx];
                    let rem = mixed.rem_euclid(vsize);
                    flat_indices.push(rem + ple.head_offsets[h_idx]);
                }
            }
        }

        // 2) Gather & dequantize touched rows.
        // Fast path for T == 1 decode: just 16 single-row dequants + one concat (no zeros/scatter).
        let embeddings = if t == 1 {
            let mut rows = Vec::with_capacity(num_heads);
            for &global_idx in &flat_indices {
                let shard_idx = ple
                    .shard_offsets
                    .partition_point(|&off| off <= global_idx)
                    .saturating_sub(1);
                let local_idx = (global_idx - ple.shard_offsets[shard_idx]) as i32;
                let idx_arr = Array::from_slice(&[local_idx], &[1]);
                let row = ple.shards[shard_idx]
                    .take_dequant(&idx_arr)?
                    .as_dtype(Dtype::Bfloat16)?;
                rows.push(row);
            }
            ops::concatenate(&rows, 0)?
                .reshape(&[1, 1, self.config.text.ple_embed_dim as i32])?
        } else {
            let mut by_shard: HashMap<usize, (Vec<i32>, Vec<i32>)> = HashMap::new();
            for (flat_pos, &global_idx) in flat_indices.iter().enumerate() {
                let shard_idx = ple
                    .shard_offsets
                    .partition_point(|&off| off <= global_idx)
                    .saturating_sub(1);
                let local_idx = (global_idx - ple.shard_offsets[shard_idx]) as i32;
                let entry = by_shard.entry(shard_idx).or_default();
                entry.0.push(flat_pos as i32);
                entry.1.push(local_idx);
            }
            let row_dim = (self.config.text.ple_embed_dim / num_heads) as i32;
            let total_rows = flat_indices.len() as i32;
            let mut gathered = ops::zeros_dtype(&[total_rows, row_dim], Dtype::Bfloat16)?;
            for (shard_idx, (positions_vec, local_vec)) in by_shard {
                let local_arr = Array::from_slice(&local_vec, &[local_vec.len() as i32]);
                let vals = ple.shards[shard_idx]
                    .take_dequant(&local_arr)?
                    .as_dtype(Dtype::Bfloat16)?;
                let pos_arr = Array::from_slice(&positions_vec, &[positions_vec.len() as i32]);
                let mut idx_col = pos_arr.reshape(&[positions_vec.len() as i32, 1])?;
                idx_col = ops::broadcast_to(&idx_col, &[positions_vec.len() as i32, row_dim])?;
                gathered = ops::indexing::put_along_axis(&gathered, &idx_col, &vals, 0)?;
            }
            gathered.reshape(&[1, t as i32, self.config.text.ple_embed_dim as i32])?
        };

        // 3) Gated PLE projection + dilated short causal conv1d.
        let keys = ple
            .norm_key
            .forward(&ple.key_proj.forward(&embeddings)?, eps)?
            .reshape(&[1, t as i32, hc, h])?;
        let values = ple.value_proj.forward(&embeddings)?;
        let queries = ple
            .norm_query
            .forward(hidden_states, eps)?
            .reshape(&[1, t as i32, hc, h])?;

        let inv_sqrt_h = Array::from_f32((h as f32).sqrt().recip());
        let gate_raw = keys
            .as_dtype(Dtype::Float32)?
            .multiply(queries.as_dtype(Dtype::Float32)?)?
            .sum_axis(-1, true)?
            .multiply(inv_sqrt_h)?;
        let gate_abs = ops::maximum(gate_raw.abs()?, Array::from_f32(1e-6))?.sqrt()?;
        let gate = ops::sign(&gate_raw)?.multiply(gate_abs)?;
        let gated_values = ops::sigmoid(gate)?
            .multiply(values.as_dtype(Dtype::Float32)?.reshape(&[1, t as i32, 1, h])?)?
            .reshape(&[1, t as i32, hc * h])?
            .as_dtype(hidden_states.dtype())?;

        let normed = ple.norm_conv.forward(&gated_values, eps)?;

        let prev_conv = match cache.ple_conv_state.take() {
            Some(s) => s,
            None => ops::zeros_dtype(
                &[1, ple.short_conv_state_len as i32, hc * h],
                hidden_states.dtype(),
            )?,
        };
        let conv_in = ops::concatenate(&[prev_conv, normed], 1)?;
        let keep_n = ple.short_conv_state_len as i32;
        cache.ple_conv_state = Some(conv_in.index((.., -keep_n.., ..)));

        let conv_out = fused_silu(&ops::conv1d(
            &conv_in,
            &ple.conv1d_weight,
            1,
            0,
            ple.conv_dilation,
            hc * h,
        )?)?;

        Ok((gated_values.add(conv_out)?, conv_in))
    }

    /// 30x Gated DeltaNet layers (`Qwen4ExpGatedDeltaNet`).
    #[inline]
    fn linear_attention(
        &self,
        x: &Array,
        w: &LinearAttnWeights,
        conv_state: Array,
        ssm_state: Array,
    ) -> Result<((Array, Array), Array)> {
        let t = x.shape()[1];
        if t == 1 && x.dtype() == Dtype::Bfloat16 {
            let all_proj = match w.project_fused_raw(x)? {
                Some(p) => p,
                None => {
                    let (qkv, z, a, b) = w.project_inputs(x)?;
                    ops::concatenate(&[qkv, z, a, b], -1)?
                }
            };
            let conv_outs = [
                fast::MetalKernelOutput {
                    shape: vec![1, 16, 128],
                    dtype: Dtype::Bfloat16,
                },
                fast::MetalKernelOutput {
                    shape: vec![1, 16, 128],
                    dtype: Dtype::Bfloat16,
                },
                fast::MetalKernelOutput {
                    shape: vec![1, 32, 128],
                    dtype: Dtype::Bfloat16,
                },
            ];
            let mut qkv_res = unsafe {
                self.kernels.delta_conv_qkv.apply(
                    &[conv_state.clone(), all_proj.clone(), w.conv1d_weight.clone()],
                    &conv_outs,
                    (128, 64, 1),
                    (128, 1, 1),
                    Default::default(),
                )
            }
            .map_err(|e| anyhow!("delta_conv_qkv: {e}"))?;
            let q = qkv_res.remove(0);
            let k = qkv_res.remove(0);
            let v = qkv_res.remove(0);

            let qkv = all_proj.index((.., .., ..8192));
            let next_conv = ops::concatenate(&[conv_state.index((.., 1.., ..)), qkv], 1)?;

            let outputs = [
                fast::MetalKernelOutput {
                    shape: vec![1, 32, 128],
                    dtype: Dtype::Bfloat16,
                },
                fast::MetalKernelOutput {
                    shape: ssm_state.shape().to_vec(),
                    dtype: Dtype::Float32,
                },
            ];
            let mut res = unsafe {
                self.kernels.delta_decode.apply(
                    &[
                        q,
                        k,
                        v,
                        all_proj.clone(),
                        w.neg_exp_a_log.clone(),
                        w.dt_bias_f32.clone(),
                        ssm_state,
                    ],
                    &outputs,
                    (32, 128, 32),
                    (32, 4, 1),
                    Default::default(),
                )
            }
            .map_err(|e| anyhow!("delta_decode: {e}"))?;
            let y = res.remove(0);
            let next_ssm = res.remove(0);

            let u = self.rms_norm_gated(&y, &all_proj, &w.norm_weight)?;
            let out = w.out_proj.forward(&u)?;
            return Ok(((next_conv, next_ssm), out));
        }

        let (qkv, z_raw, in_a, in_b) = w.project_inputs(x)?;

        // Prefill path (t > 1)
        let conv = ops::concatenate(&[conv_state, qkv], 1)?;
        let next_conv = conv.index((.., -3.., ..));

        let conv_out = fused_silu(&ops::conv1d(&conv, &w.conv1d_weight, 1, 0, 1, 8192)?)?;
        let parts = conv_out.split_at_indices(&[2048, 4096], -1)?;

        // Fused L2-norm via fast::rms_norm (single Metal kernel each for Q and K!).
        let q = fast::rms_norm(
            parts[0].reshape(&[t, 16, 128])?,
            Some(&self.q_l2_weight_bf16),
            self.q_l2_eps,
        )?;
        let k = fast::rms_norm(
            parts[1].reshape(&[t, 16, 128])?,
            Some(&self.k_l2_weight_bf16),
            self.q_l2_eps,
        )?;
        let v = parts[2].reshape(&[t, 32, 128])?;

        let g = fused_decay(&w.neg_exp_a_log, &in_a, &w.dt_bias_f32)?.reshape(&[t, 32])?;

        let beta = ops::sigmoid(in_b)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[t, 32])?;

        let outputs = [
            fast::MetalKernelOutput {
                shape: v.shape().to_vec(),
                dtype: x.dtype(),
            },
            fast::MetalKernelOutput {
                shape: ssm_state.shape().to_vec(),
                dtype: Dtype::Float32,
            },
        ];

        // SAFETY: dimensions match prefill.metal (Hk=16, Hv=32, Dk=Dv=128).
        let mut res = unsafe {
            self.kernels.delta_prefill.apply(
                &[q, k, v, g, beta, ssm_state],
                &outputs,
                (32, 16, 32),
                (32, 1, 1),
                Default::default(),
            )
        }
        .map_err(|e| anyhow!("delta_prefill kernel: {e}"))?;

        let y = res.remove(0);
        let next_ssm = res.remove(0);

        let z = z_raw.reshape(&[t, 32, 128])?;
        let u = self.rms_norm_gated(&y, &z, &w.norm_weight)?;
        let out = w.out_proj.forward(&u)?;
        Ok(((next_conv, next_ssm), out))
    }

    /// DeltaNet verification pass for small `T = K + 1` (speculative decoding):
    /// runs all projections batched across `T`, then executes fused `delta_conv_qkv`
    /// + fused `delta_verify` + fused `rms_norm_gated` (eliminating 270 launches across 30 layers!).
    /// Returns `(prev_conv [1, 3, 8192], qkv [1, T, 8192], ssm_snaps [T, 32, 128, 128], out [1, T, 2048])`.
    #[inline]
    fn linear_attention_verify(
        &self,
        x: &Array,
        w: &LinearAttnWeights,
        conv_state: Array,
        ssm_state: Array,
    ) -> Result<(Array, Array, Array, Array)> {
        let t = x.shape()[1];
        let all_proj = match w.project_fused_raw(x)? {
            Some(p) => p,
            None => {
                let (qkv, z, a, b) = w.project_inputs(x)?;
                ops::concatenate(&[qkv, z, a, b], -1)?
            }
        };

        let conv_outs = [
            fast::MetalKernelOutput {
                shape: vec![t, 16, 128],
                dtype: Dtype::Bfloat16,
            },
            fast::MetalKernelOutput {
                shape: vec![t, 16, 128],
                dtype: Dtype::Bfloat16,
            },
            fast::MetalKernelOutput {
                shape: vec![t, 32, 128],
                dtype: Dtype::Bfloat16,
            },
        ];
        let mut qkv_res = unsafe {
            self.kernels.delta_conv_qkv.apply(
                &[conv_state.clone(), all_proj.clone(), w.conv1d_weight.clone()],
                &conv_outs,
                (128, 64, t),
                (128, 1, 1),
                Default::default(),
            )
        }
        .map_err(|e| anyhow!("delta_conv_qkv: {e}"))?;
        let q = qkv_res.remove(0);
        let k = qkv_res.remove(0);
        let v = qkv_res.remove(0);

        let outputs = [
            fast::MetalKernelOutput {
                shape: vec![t, 32, 128],
                dtype: x.dtype(),
            },
            fast::MetalKernelOutput {
                shape: vec![t, 32, 128, 128],
                dtype: Dtype::Float32,
            },
        ];

        // SAFETY: dimensions match delta_verify.metal (Hk=16, Hv=32, Dk=Dv=128).
        let mut res = unsafe {
            self.kernels.delta_verify.apply(
                &[
                    q,
                    k,
                    v,
                    all_proj.clone(),
                    w.neg_exp_a_log.clone(),
                    w.dt_bias_f32.clone(),
                    ssm_state,
                ],
                &outputs,
                (32, 128, 32),
                (32, 4, 1),
                Default::default(),
            )
        }
        .map_err(|e| anyhow!("delta_verify kernel: {e}"))?;

        let y = res.remove(0);
        let ssm_snaps = res.remove(0);

        let u = self.rms_norm_gated(&y, &all_proj, &w.norm_weight)?;
        let out = w.out_proj.forward(&u)?;
        Ok((conv_state, all_proj, ssm_snaps, out))
    }

    /// 10x Full Attention + QSA Sparse Indexer layers (`Qwen4ExpAttention`).
    #[inline]
    fn full_attention(
        &self,
        x: &Array,
        w: &FullAttnWeights,
        layer_state: &mut LayerState,
    ) -> Result<Array> {
        let LayerState::Full {
            keys: cached_k,
            values: cached_v,
            index_keys: cached_idx_k,
            pooled_rot,
            cached_blocks,
            offset,
        } = layer_state
        else {
            anyhow::bail!("expected Full cache state");
        };

        let t = x.shape()[1];
        let n_heads = self.config.text.num_attention_heads as i32;
        let n_kv = self.config.text.num_key_value_heads as i32;
        let head_dim = self.config.text.head_dim as i32;
        let rope_dims = self.config.rope_dims();
        let rope_theta = self.config.text.rope_theta;
        let eps = self.config.text.rms_norm_eps;
        let cur_offset = *offset;

        let (q_proj_out, k_proj_out, v_proj_out, idx_qk_out) = w.project_inputs(x)?;
        let qg = q_proj_out
            .reshape(&[1, t, n_heads, head_dim * 2])?
            .split_equal(2, -1)?;

        let q = fast::rope(
            w.q_norm.forward(&qg[0], eps)?.transpose_axes(&[0, 2, 1, 3])?,
            rope_dims,
            false,
            rope_theta,
            1.0,
            cur_offset,
            None,
        )?;

        let k_raw = k_proj_out.reshape(&[1, t, n_kv, head_dim])?;
        let k_new = fast::rope(
            w.k_norm.forward(&k_raw, eps)?.transpose_axes(&[0, 2, 1, 3])?,
            rope_dims,
            false,
            rope_theta,
            1.0,
            cur_offset,
            None,
        )?;

        let v_new = v_proj_out
            .reshape(&[1, t, n_kv, head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let new_off = cur_offset + t;
        ensure_seq(
            cached_k,
            new_off,
            cur_offset,
            2,
            |cap| vec![1, n_kv, cap, head_dim],
            k_new.dtype(),
        )?;
        ensure_seq(
            cached_v,
            new_off,
            cur_offset,
            2,
            |cap| vec![1, n_kv, cap, head_dim],
            v_new.dtype(),
        )?;
        cached_k
            .as_mut()
            .unwrap()
            .try_index_mut((.., .., cur_offset..new_off, ..), &k_new)?;
        cached_v
            .as_mut()
            .unwrap()
            .try_index_mut((.., .., cur_offset..new_off, ..), &v_new)?;
        let k_all = cached_k.as_ref().unwrap().index((.., .., ..new_off, ..));
        let v_all = cached_v.as_ref().unwrap().index((.., .., ..new_off, ..));
        let key_len = new_off;

        let idx_nh = self.config.text.indexer_n_heads as i32;
        let idx_kvh = self.config.text.indexer_kv_heads as i32;
        let idx_hd = self.config.text.indexer_head_dim as i32;
        let ratio = self.config.text.indexer_compress_ratio as i32;
        let block_topk =
            (self.config.text.indexer_budget / self.config.text.indexer_compress_ratio) as i32;

        let idx_qk = idx_qk_out.reshape(&[1, t, idx_nh + idx_kvh, idx_hd])?;
        let idx_q_raw = idx_qk.index((.., .., ..idx_nh, ..));
        let idx_k_raw = idx_qk.index((.., .., idx_nh.., ..)).reshape(&[1, t, idx_hd])?;
        ensure_seq(
            cached_idx_k,
            new_off,
            cur_offset,
            1,
            |cap| vec![1, cap, idx_hd],
            idx_k_raw.dtype(),
        )?;
        cached_idx_k
            .as_mut()
            .unwrap()
            .try_index_mut((.., cur_offset..new_off, ..), &idx_k_raw)?;
        let all_idx_k = cached_idx_k.as_ref().unwrap().index((.., ..new_off, ..));

        let max_blocks = key_len / ratio;
        let scale = (head_dim as f32).sqrt().recip();

        let attn_out = if max_blocks <= block_topk {
            let mask = if t > 1 {
                Some(fast::ScaledDotProductAttentionMask::Causal)
            } else {
                None
            };
            fast::scaled_dot_product_attention(q, &k_all, &v_all, scale, mask, None)?
        } else {
            let idx_q = fast::rope(
                w.index_q_norm
                    .forward(&idx_q_raw, eps)?
                    .transpose_axes(&[0, 2, 1, 3])?,
                rope_dims,
                false,
                rope_theta,
                1.0,
                cur_offset,
                None,
            )?;

            if max_blocks > *cached_blocks {
                let start_b = *cached_blocks;
                let count = max_blocks - start_b;
                let start_tok = start_b * ratio;
                let end_tok = max_blocks * ratio;
                let pooled = all_idx_k
                    .index((.., start_tok..end_tok, ..))
                    .reshape(&[1, count, ratio, idx_hd])?
                    .as_dtype(Dtype::Float32)?
                    .mean_axis(2, false)?
                    .as_dtype(all_idx_k.dtype())?;
                let pooled_norm = w
                    .index_k_norm
                    .forward(&pooled, eps)?
                    .reshape(&[1, 1, count, idx_hd])?;
                let rot = fast::rope(
                    pooled_norm,
                    rope_dims,
                    false,
                    rope_theta,
                    1.0 / (ratio as f32),
                    start_b,
                    None,
                )?;
                ensure_seq(
                    pooled_rot,
                    max_blocks,
                    start_b,
                    2,
                    |cap| vec![1, 1, cap, idx_hd],
                    rot.dtype(),
                )?;
                pooled_rot.as_mut().unwrap().try_index_mut(
                    (.., .., start_b..max_blocks, ..),
                    &rot,
                )?;
                *cached_blocks = max_blocks;
            }
            let pooled_view = pooled_rot
                .as_ref()
                .unwrap()
                .index((.., .., ..max_blocks, ..));

            let scores = ops::matmul(
                idx_q.as_dtype(Dtype::Float32)?,
                pooled_view
                    .as_dtype(Dtype::Float32)?
                    .transpose_axes(&[0, 1, 3, 2])?,
            )?;
            let scores = ops::maximum(scores, Array::from_f32(0.0))?
                .sum_axis(1, false)?
                .multiply(Array::from_f32((idx_hd as f32).sqrt().recip()))?;

            let block_ids =
                ops::arange::<_, i32>(0, max_blocks, 1)?.reshape(&[1, 1, max_blocks])?;
            let q_ends = ops::arange::<_, i32>(cur_offset + 1, cur_offset + t + 1, 1)?
                .reshape(&[1, t, 1])?;
            let complete_counts = q_ends.floor_divide(Array::from_int(ratio))?;
            let valid_blocks = block_ids.lt(&complete_counts)?;
            let masked_scores =
                ops::select(valid_blocks, scores, Array::from_f32(f32::NEG_INFINITY))?;
            let topk_blocks = ops::argpartition_axis(&masked_scores, -block_topk, -1)?
                .index((.., .., -block_topk..))
                .as_dtype(Dtype::Int32)?;
            let topk_blocks = ops::select(
                topk_blocks.lt(&complete_counts)?,
                topk_blocks,
                Array::from_int(-1),
            )?;

            let offsets_in_block =
                ops::arange::<_, i32>(0, ratio, 1)?.reshape(&[1, 1, 1, ratio])?;
            let sel_tok = topk_blocks
                .reshape(&[1, t, block_topk, 1])?
                .multiply(Array::from_int(ratio))?
                .add(offsets_in_block)?
                .reshape(&[1, t, block_topk * ratio])?;
            let valid_tok = sel_tok
                .ge(Array::from_int(0))?
                .logical_and(sel_tok.lt(Array::from_int(key_len))?)?;
            // Gather the selected blocks plus the incomplete tail, then run SDPA
            // on that short list. A boolean mask over the full cache makes the
            // Metal kernel scan every key past 2048.
            let tail_starts = complete_counts.multiply(Array::from_int(ratio))?;
            let tail_off = ops::arange::<_, i32>(0, ratio, 1)?.reshape(&[1, 1, ratio])?;
            let tail_idx = tail_starts.add(&tail_off)?;
            let tail_len = q_ends.subtract(&tail_starts)?;
            let tail_ok = tail_off.lt(&tail_len)?;
            let idx = ops::concatenate(&[sel_tok, tail_idx], -1)?;
            let keep = ops::concatenate(&[valid_tok, tail_ok], -1)?;
            let safe = ops::select(&keep, &idx, Array::from_int(0))?;
            let sel_count = safe.shape()[2];
            let gather = safe.reshape(&[1, 1, t * sel_count, 1])?;
            let k_g = k_all
                .take_axis(&gather, 2)?
                .reshape(&[t, n_kv, sel_count, head_dim])?;
            let v_g = v_all
                .take_axis(&gather, 2)?
                .reshape(&[t, n_kv, sel_count, head_dim])?;
            let q_b = q
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[t, n_heads, 1, head_dim])?;
            let mask_b = keep.reshape(&[t, 1, 1, sel_count])?;
            fast::scaled_dot_product_attention(
                q_b,
                &k_g,
                &v_g,
                scale,
                Some(fast::ScaledDotProductAttentionMask::Array(&mask_b)),
                None,
            )?
            .reshape(&[1, t, n_heads, head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?
        };

        *offset = new_off;
        let _ = all_idx_k;

        let out_flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, t, n_heads * head_dim])?;
        let gate_flat = qg[1].reshape(&[1, t, n_heads * head_dim])?;
        let gated = fused_sigmoid_mul(&out_flat, &gate_flat)?;
        w.o_proj.forward(&gated)
    }

    /// 40x 256-expert Top-8 MoE + Shared Expert (`Qwen4ExpSparseMoeBlock`).
    #[inline]
    fn moe_block(&self, x: &Array, w: &MoeWeights) -> Result<Array> {
        let h = self.config.text.hidden_size as i32;
        let topk = self.config.text.num_experts_per_tok as i32;
        let t = x.shape()[1];

        let router_logits = w.gate.forward(x)?;

        let fast_router = (1..=4).contains(&t)
            && topk == 8
            && h == 2048
            && x.dtype() == Dtype::Bfloat16
            && router_logits.shape().last() == Some(&256)
            && std::env::var("VELOX_DISABLE_MOE_ROUTER").as_deref() != Ok("1");

        let (indices, scores) = if fast_router {
            let outs = [
                fast::MetalKernelOutput {
                    shape: vec![1, t, 8],
                    dtype: Dtype::Int32,
                },
                fast::MetalKernelOutput {
                    shape: vec![1, t, 8],
                    dtype: Dtype::Bfloat16,
                },
            ];
            let mut routed = unsafe {
                self.kernels.moe_router_topk.apply(
                    &[router_logits],
                    &outs,
                    (256, t, 1),
                    (256, 1, 1),
                    Default::default(),
                )
            }
            .map_err(|e| anyhow!("moe_router_topk: {e}"))?;
            let indices = routed.remove(0);
            let scores = routed.remove(0);
            (indices, scores)
        } else {
            let probs = ops::softmax_axis(router_logits, -1, true)?;
            let indices = ops::argpartition_axis(&probs, -topk, -1)?.index((.., .., -topk..));
            let scores = probs.take_along_axis(&indices, -1)?;
            let scores = scores.divide(scores.sum_axis(-1, true)?)?;
            (indices, scores)
        };

        let routed_out = {
            let sort_min = std::env::var("VELOX_MOE_SORT_MIN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            let (expanded, routes, restore) = if indices.size() >= sort_min {
                let flat = indices.reshape(&[-1])?;
                let order = ops::argsort_axis(&flat, 0)?;
                (
                    x.reshape(&[-1, 1, h])?.take_axis(
                        order.floor_divide(Array::from_slice(&[topk as u32], &[]))?,
                        0,
                    )?,
                    flat.take_axis(&order, 0)?,
                    Some(ops::argsort_axis(order, 0)?),
                )
            } else {
                (x.reshape(&[1, -1, 1, 1, h])?, indices.clone(), None)
            };

            let selected = match &w.switch_gate_up {
                SwitchGateUp::Fused(gu) => fused_swiglu_split(&gu.forward(&expanded, &routes)?)?,
                SwitchGateUp::Separate(sg, su) => {
                    let gate_out = sg.forward(&expanded, &routes)?;
                    let up_out = su.forward(&expanded, &routes)?;
                    fused_swiglu(&gate_out, &up_out)?
                }
            };
            let projected = w.switch_down.forward(&selected, &routes)?;

            if let Some(order) = restore {
                let output = fast::MetalKernelOutput {
                    shape: x.shape().to_vec(),
                    dtype: x.dtype(),
                };
                // SAFETY: each lane reduces 8 routed expert outputs per token channel (H=2048).
                unsafe {
                    self.kernels.routed_sum.apply(
                        &[projected, order, scores],
                        &[output],
                        (h, x.shape()[1], 1),
                        (128, 1, 1),
                        Default::default(),
                    )
                }
                .map_err(|e| anyhow!("routed_sum: {e}"))?
                .remove(0)
            } else if fast_router {
                let sh_act = match &w.shared_gate_up {
                    SharedGateUp::Fused(gu) => fused_swiglu_split(&gu.forward(x)?)?,
                    SharedGateUp::Separate(sg, su) => {
                        let sh_gate = sg.forward(x)?;
                        let sh_up = su.forward(x)?;
                        fused_swiglu(&sh_gate, &sh_up)?
                    }
                };
                let sh_down = w.shared_down.forward(&sh_act)?;
                let sh_gate_logits = w.shared_expert_gate.forward(x)?;
                let out_spec = [fast::MetalKernelOutput {
                    shape: vec![1, t, 2048],
                    dtype: Dtype::Bfloat16,
                }];
                return Ok(unsafe {
                    self.kernels.moe_combine.apply(
                        &[projected.reshape(&[t, 8, 2048])?, scores, sh_down, sh_gate_logits],
                        &out_spec,
                        (2048, t, 1),
                        (256, 1, 1),
                        Default::default(),
                    )
                }
                .map_err(|e| anyhow!("moe_combine: {e}"))?
                .remove(0));
            } else if topk == 8 && h == 2048 {
                fused_moe_weighted_sum(&projected, &scores)?
            } else {
                projected
                    .reshape(&[1, -1, topk, h])?
                    .multiply(scores.reshape(&[1, -1, topk, 1])?)?
                    .sum_axis(-2, false)?
            }
        };

        let sh_act = match &w.shared_gate_up {
            SharedGateUp::Fused(gu) => fused_swiglu_split(&gu.forward(x)?)?,
            SharedGateUp::Separate(sg, su) => {
                let sh_gate = sg.forward(x)?;
                let sh_up = su.forward(x)?;
                fused_swiglu(&sh_gate, &sh_up)?
            }
        };
        let sh_down = w.shared_down.forward(&sh_act)?;
        let sh_gate_logits = w.shared_expert_gate.forward(x)?;

        fused_moe_add_shared(&routed_out, &sh_down, &sh_gate_logits)
    }

    /// Run one forward step (prefill chunk or single decode token).
    /// When `compute_logits` is false (intermediate prefill chunks), skips `lm_head`.
    fn forward(
        &self,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
        compute_logits: bool,
    ) -> Result<Option<Array>> {
        let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let ids_arr = Array::from_slice(&ids_i32, &[1, ids_i32.len() as i32]);
        let hc = self.config.text.hc_count as i32;
        let h = self.config.text.hidden_size as i32;

        let emb = self
            .embed_tokens
            .take_dequant(&ids_arr)?
            .reshape(&[1, ids_i32.len() as i32, h])?;
        let mut hidden = ops::tile(emb, &[1, 1, hc])?;

        let mut pending: Option<(Array, Array)> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = self.ple.as_ref().filter(|p| p.layer_idx == i) {
                if let Some((br, iw)) = pending.take() {
                    hidden = Self::inject_residual(&hidden, &br, &iw, hc, h)?;
                }
                let (ple_out, _) = self.ple_layer(&hidden, token_ids, ple, cache)?;
                hidden = hidden.add(ple_out)?;
            }

            let (mixed, inj_w) = match pending.take() {
                Some((br, iw)) => {
                    let (nh, m, niw) = self.inject_and_hc(&hidden, &br, &iw, &layer.attn_hc)?;
                    hidden = nh;
                    (m, niw)
                }
                None => self.hyper_connection(&hidden, &layer.attn_hc)?,
            };
            let attn_branch = match (&layer.attn, &mut cache.layers[i]) {
                (
                    AttnWeights::Linear(lw),
                    LayerState::Linear {
                        conv_state,
                        ssm_state,
                    },
                ) => {
                    let prev_c = std::mem::replace(conv_state, Array::from_f32(0.0));
                    let prev_s = std::mem::replace(ssm_state, Array::from_f32(0.0));
                    let ((nc, ns), out) = self.linear_attention(&mixed, lw, prev_c, prev_s)?;
                    *conv_state = nc;
                    *ssm_state = ns;
                    out
                }
                (AttnWeights::Full(fw), state @ LayerState::Full { .. }) => {
                    self.full_attention(&mixed, fw, state)?
                }
                _ => anyhow::bail!("layer {i} weight/cache mismatch"),
            };

            let (nh, mixed_mlp, inj_mlp) =
                self.inject_and_hc(&hidden, &attn_branch, inj_w.as_ref().unwrap(), &layer.mlp_hc)?;
            hidden = nh;
            let mlp_branch = self.moe_block(&mixed_mlp, &layer.mlp)?;
            pending = Some((mlp_branch, inj_mlp.unwrap()));
        }

        if !compute_logits {
            return Ok(None);
        }

        let (final_hidden, _) = match pending.take() {
            Some((br, iw)) => {
                let (nh, fh, _) = self.inject_and_hc(&hidden, &br, &iw, &self.final_mixer)?;
                hidden = nh;
                (fh, None)
            }
            None => self.hyper_connection(&hidden, &self.final_mixer)?,
        };
        let _ = hidden;
        let last_token = final_hidden.index((.., -1.., ..));
        let logits = self.lm_head.forward(&last_token)?;
        Ok(Some(logits.reshape(&[self.config.text.vocab_size as i32])?))
    }

    /// Forward pass returning `(Option<last_logits>, pre_mixer_hidden [1, T, hc*h])`
    /// so prompt prefill can warm the MTP KV cache alongside target prefill.
    fn forward_with_hidden(
        &self,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
        compute_logits: bool,
    ) -> Result<(Option<Array>, Array)> {
        let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let ids_arr = Array::from_slice(&ids_i32, &[1, ids_i32.len() as i32]);
        let hc = self.config.text.hc_count as i32;
        let h = self.config.text.hidden_size as i32;

        let emb = self
            .embed_tokens
            .take_dequant(&ids_arr)?
            .reshape(&[1, ids_i32.len() as i32, h])?;
        let mut hidden = ops::tile(emb, &[1, 1, hc])?;

        let mut pending: Option<(Array, Array)> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = self.ple.as_ref().filter(|p| p.layer_idx == i) {
                if let Some((br, iw)) = pending.take() {
                    hidden = Self::inject_residual(&hidden, &br, &iw, hc, h)?;
                }
                let (ple_out, _) = self.ple_layer(&hidden, token_ids, ple, cache)?;
                hidden = hidden.add(ple_out)?;
            }

            let (mixed, inj_w) = match pending.take() {
                Some((br, iw)) => {
                    let (nh, m, niw) = self.inject_and_hc(&hidden, &br, &iw, &layer.attn_hc)?;
                    hidden = nh;
                    (m, niw)
                }
                None => self.hyper_connection(&hidden, &layer.attn_hc)?,
            };
            let attn_branch = match (&layer.attn, &mut cache.layers[i]) {
                (
                    AttnWeights::Linear(lw),
                    LayerState::Linear {
                        conv_state,
                        ssm_state,
                    },
                ) => {
                    let prev_c = std::mem::replace(conv_state, Array::from_f32(0.0));
                    let prev_s = std::mem::replace(ssm_state, Array::from_f32(0.0));
                    let ((nc, ns), out) = self.linear_attention(&mixed, lw, prev_c, prev_s)?;
                    *conv_state = nc;
                    *ssm_state = ns;
                    out
                }
                (AttnWeights::Full(fw), state @ LayerState::Full { .. }) => {
                    self.full_attention(&mixed, fw, state)?
                }
                _ => anyhow::bail!("layer {i} weight/cache mismatch"),
            };

            let (nh, mixed_mlp, inj_mlp) =
                self.inject_and_hc(&hidden, &attn_branch, inj_w.as_ref().unwrap(), &layer.mlp_hc)?;
            hidden = nh;
            let mlp_branch = self.moe_block(&mixed_mlp, &layer.mlp)?;
            pending = Some((mlp_branch, inj_mlp.unwrap()));
        }

        if !compute_logits {
            if let Some((br, iw)) = pending.take() {
                hidden = Self::inject_residual(&hidden, &br, &iw, hc, h)?;
            }
            return Ok((None, hidden));
        }

        let (final_hidden, _) = match pending.take() {
            Some((br, iw)) => {
                let (nh, fh, _) = self.inject_and_hc(&hidden, &br, &iw, &self.final_mixer)?;
                hidden = nh;
                (fh, None)
            }
            None => self.hyper_connection(&hidden, &self.final_mixer)?,
        };
        let last_token = final_hidden.index((.., -1.., ..));
        let logits = self.lm_head.forward(&last_token)?;
        Ok((
            Some(logits.reshape(&[self.config.text.vocab_size as i32])?),
            hidden,
        ))
    }

    /// Batched target verification pass for `T = K + 1` candidate tokens.
    /// Returns `(all_logits [T, vocab], all_hidden [1, T, hc*h], VerifyRollback)`
    /// enabling O(1) exact rollback on partial rejection with ZERO replay!
    fn forward_verify(
        &self,
        token_ids: &[u32],
        cache: &mut Qwen4Cache,
    ) -> Result<(Array, Array, VerifyRollback)> {
        let t = token_ids.len();
        let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let ids_arr = Array::from_slice(&ids_i32, &[1, t as i32]);
        let hc = self.config.text.hc_count as i32;
        let h = self.config.text.hidden_size as i32;

        let emb = self
            .embed_tokens
            .take_dequant(&ids_arr)?
            .reshape(&[1, t as i32, h])?;
        let mut hidden = ops::tile(emb, &[1, 1, hc])?;

        let mut ple_conv_in = None;
        let mut ple_keep_n = 0i32;
        let mut ple_prev_history = Vec::new();
        let mut ple_ctx_len = 0usize;
        let mut linear_snaps = Vec::with_capacity(30);
        let mut full_prev_offsets = Vec::with_capacity(10);

        let mut pending: Option<(Array, Array)> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = self.ple.as_ref().filter(|p| p.layer_idx == i) {
                if let Some((br, iw)) = pending.take() {
                    hidden = Self::inject_residual(&hidden, &br, &iw, hc, h)?;
                }
                ple_prev_history = cache.ple_token_history.clone();
                ple_keep_n = ple.short_conv_state_len as i32;
                ple_ctx_len = ple.ngram_size.saturating_sub(1);
                let (ple_out, conv_in) = self.ple_layer(&hidden, token_ids, ple, cache)?;
                ple_conv_in = Some(conv_in);
                hidden = hidden.add(ple_out)?;
            }

            let (mixed, inj_w) = match pending.take() {
                Some((br, iw)) => {
                    let (nh, m, niw) = self.inject_and_hc(&hidden, &br, &iw, &layer.attn_hc)?;
                    hidden = nh;
                    (m, niw)
                }
                None => self.hyper_connection(&hidden, &layer.attn_hc)?,
            };
            let attn_branch = match (&layer.attn, &mut cache.layers[i]) {
                (
                    AttnWeights::Linear(lw),
                    LayerState::Linear {
                        conv_state,
                        ssm_state,
                    },
                ) => {
                    let prev_c = std::mem::replace(conv_state, Array::from_f32(0.0));
                    let prev_s = std::mem::replace(ssm_state, Array::from_f32(0.0));
                    let (prev_conv, proj, ssm_snaps, out) =
                        self.linear_attention_verify(&mixed, lw, prev_c, prev_s)?;
                    linear_snaps.push((i, prev_conv, proj, ssm_snaps));
                    let _ = (conv_state, ssm_state);
                    out
                }
                (AttnWeights::Full(fw), state @ LayerState::Full { .. }) => {
                    if let LayerState::Full { offset, .. } = state {
                        full_prev_offsets.push((i, *offset));
                    }
                    self.full_attention(&mixed, fw, state)?
                }
                _ => anyhow::bail!("layer {i} weight/cache mismatch"),
            };

            let (nh, mixed_mlp, inj_mlp) =
                self.inject_and_hc(&hidden, &attn_branch, inj_w.as_ref().unwrap(), &layer.mlp_hc)?;
            hidden = nh;
            let mlp_branch = self.moe_block(&mixed_mlp, &layer.mlp)?;
            pending = Some((mlp_branch, inj_mlp.unwrap()));
        }

        let (final_hidden, _) = match pending.take() {
            Some((br, iw)) => {
                let (nh, fh, _) = self.inject_and_hc(&hidden, &br, &iw, &self.final_mixer)?;
                hidden = nh;
                (fh, None)
            }
            None => self.hyper_connection(&hidden, &self.final_mixer)?,
        };
        let logits = self
            .lm_head
            .forward(&final_hidden)?
            .reshape(&[t as i32, self.config.text.vocab_size as i32])?;

        let rollback = VerifyRollback {
            ple_conv_in,
            ple_keep_n,
            ple_prev_history,
            ple_ctx_len,
            linear_snaps,
            full_prev_offsets,
        };
        Ok((logits, hidden, rollback))
    }

    /// 1-layer Multi-Token Prediction (MTP) drafter forward pass (`mtp.*`).
    /// Accepts a lazy GPU `ids_arr` (`[1, T]`) so chained draft steps stay 100% on GPU
    /// with ZERO intermediate CPU<->GPU syncs!
    fn forward_mtp_arr(
        &self,
        mtp: &MtpWeights,
        ids_arr: &Array,
        target_hidden: &Array,
        mtp_state: &mut LayerState,
        compute_logits: bool,
    ) -> Result<(Option<Array>, Array)> {
        let t = ids_arr.shape()[1];
        let hc = self.config.text.hc_count as i32;
        let h = self.config.text.hidden_size as i32;
        let eps = self.config.text.rms_norm_eps;

        let emb = self
            .embed_tokens
            .take_dequant(ids_arr)?
            .reshape(&[1, t, h])?;

        let norm_emb = mtp.pre_fc_norm_embedding.forward(&emb, eps)?;
        let proj_emb = mtp.fc_embedding.forward(&norm_emb)?;

        let norm_h = mtp
            .pre_fc_norm_hidden
            .forward(target_hidden, eps)?
            .reshape(&[1, t, hc, h])?;
        let proj_h = mtp.fc_hidden.forward(&norm_h)?;

        let fused = proj_emb
            .reshape(&[1, t, 1, h])?
            .add(proj_h)?
            .reshape(&[1, t, hc * h])?;

        let (mixed, inj_w) = self.hyper_connection(&fused, &mtp.layer.attn_hc)?;
        let attn_branch = match &mtp.layer.attn {
            AttnWeights::Full(fw) => self.full_attention(&mixed, fw, mtp_state)?,
            _ => anyhow::bail!("MTP layer expects full attention"),
        };
        let (hidden, mixed_mlp, inj_mlp) =
            self.inject_and_hc(&fused, &attn_branch, inj_w.as_ref().unwrap(), &mtp.layer.mlp_hc)?;
        let mlp_branch = self.moe_block(&mixed_mlp, &mtp.layer.mlp)?;

        if !compute_logits {
            let out_hidden =
                Self::inject_residual(&hidden, &mlp_branch, inj_mlp.as_ref().unwrap(), hc, h)?;
            return Ok((None, out_hidden));
        }

        let (out_hidden, final_hidden, _) =
            self.inject_and_hc(&hidden, &mlp_branch, inj_mlp.as_ref().unwrap(), &mtp.final_mixer)?;
        let last_token = final_hidden.index((.., -1.., ..));
        let logits = self.lm_head.forward(&last_token)?;
        Ok((
            Some(logits.reshape(&[self.config.text.vocab_size as i32])?),
            out_hidden,
        ))
    }

    fn profile_breakdown(&self) -> Result<()> {
        let hc = self.config.text.hc_count as i32;
        let h = self.config.text.hidden_size as i32;

        // First touch all layers & warmup thoroughly so everything is warm in RAM/L2/Metal pipelines!
        {
            let mut wcache = Qwen4Cache::new(&self.config, self.ple.as_ref())?;
            for step in 0..25 {
                let toks = vec![100u32 + step; 4];
                let (l, hi, rb) = self.forward_verify(&toks, &mut wcache)?;
                let mut a = vec![&l, &hi];
                wcache.collect_arrays(&mut a);
                rb.collect_arrays(&mut a);
                eval(a)?;
                rb.commit(&mut wcache, &toks, 1);
            }
        }

        for &t in &[1i32, 3i32, 4i32] {
            let x_hc = ops::full::<f32>(&[1, t, hc * h], Array::from_f32(0.05))?.as_dtype(Dtype::Bfloat16)?;
            let x_h = ops::full::<f32>(&[1, t, h], Array::from_f32(0.05))?.as_dtype(Dtype::Bfloat16)?;
            let mut cache = Qwen4Cache::new(&self.config, self.ple.as_ref())?;
            let toks = vec![100u32; t as usize];
            eval([&x_hc, &x_h])?;
            cache.eval_all()?;

            // 5 warm iters per T
            for _ in 0..5 {
                if t == 1 {
                    let l = self.forward(&toks, &mut cache, true)?.unwrap();
                    let mut a = vec![&l];
                    cache.collect_arrays(&mut a);
                    eval(a)?;
                } else {
                    let (l, hi, rb) = self.forward_verify(&toks, &mut cache)?;
                    let mut a = vec![&l, &hi];
                    cache.collect_arrays(&mut a);
                    rb.collect_arrays(&mut a);
                    eval(a)?;
                    rb.commit(&mut cache, &toks, 0);
                }
            }

            let iters = 15;
            // 1) Full pass
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                if t == 1 {
                    let l = self.forward(&toks, &mut cache, true)?.unwrap();
                    let mut a = vec![&l];
                    cache.collect_arrays(&mut a);
                    eval(a)?;
                } else {
                    let (l, hi, rb) = self.forward_verify(&toks, &mut cache)?;
                    let mut a = vec![&l, &hi];
                    cache.collect_arrays(&mut a);
                    rb.collect_arrays(&mut a);
                    eval(a)?;
                    rb.commit(&mut cache, &toks, 0);
                }
            }
            let full_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // 2) 80x fused inject_and_hc
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let mut cur = x_hc.clone();
                let (mut br, iw) = self.hyper_connection(&cur, &self.layers[0].attn_hc)?;
                let mut prev_iw = iw.unwrap();
                for l in &self.layers {
                    let (nh, m1, i1) = self.inject_and_hc(&cur, &br, &prev_iw, &l.mlp_hc)?;
                    cur = nh;
                    let (nh2, m2, i2) = self.inject_and_hc(&cur, &m1, i1.as_ref().unwrap(), &l.attn_hc)?;
                    cur = nh2;
                    br = m2;
                    prev_iw = i2.unwrap();
                }
                eval([&cur])?;
            }
            let hc_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // 3) 40x moe_block
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let mut cur = x_h.clone();
                for l in &self.layers {
                    cur = self.moe_block(&cur, &l.mlp)?;
                }
                eval([&cur])?;
            }
            let moe_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // 4) 30x linear_attention (feed constant x_h to avoid NaN explosion across unnormed layers)
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let mut outs = Vec::with_capacity(30);
                for (i, l) in self.layers.iter().enumerate() {
                    if let (
                        AttnWeights::Linear(lw),
                        LayerState::Linear {
                            conv_state,
                            ssm_state,
                        },
                    ) = (&l.attn, &cache.layers[i])
                    {
                        if t == 1 {
                            let ((_, _), out) = self.linear_attention(
                                &x_h,
                                lw,
                                conv_state.clone(),
                                ssm_state.clone(),
                            )?;
                            outs.push(out);
                        } else {
                            let (_, _, _, out) = self.linear_attention_verify(
                                &x_h,
                                lw,
                                conv_state.clone(),
                                ssm_state.clone(),
                            )?;
                            outs.push(out);
                        }
                    }
                }
                eval(outs.iter())?;
            }
            let lin_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // 5) 10x full_attention
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let mut cur = x_h.clone();
                for (i, l) in self.layers.iter().enumerate() {
                    if let AttnWeights::Full(fw) = &l.attn {
                        let mut st = cache.layers[i].clone();
                        cur = self.full_attention(&cur, fw, &mut st)?;
                    }
                }
                eval([&cur])?;
            }
            let attn_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // 6) lm_head
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let l = self.lm_head.forward(&x_h)?;
                eval([&l])?;
            }
            let head_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            tracing::info!(
                "WARM PROFILE T={t}: full={full_ms:.2}ms | hc80={hc_ms:.2}ms | moe40={moe_ms:.2}ms | lin30={lin_ms:.2}ms | full_attn10={attn_ms:.2}ms | lm_head={head_ms:.2}ms | sum={:.2}ms",
                hc_ms + moe_ms + lin_ms + attn_ms + head_ms
            );
        }
        Ok(())
    }

    fn forward_mtp(
        &self,
        mtp: &MtpWeights,
        token_ids: &[u32],
        target_hidden: &Array,
        mtp_state: &mut LayerState,
        compute_logits: bool,
    ) -> Result<(Option<Array>, Array)> {
        let ids_i32: Vec<i32> = token_ids.iter().map(|&id| id as i32).collect();
        let ids_arr = Array::from_slice(&ids_i32, &[1, ids_i32.len() as i32]);
        self.forward_mtp_arr(mtp, &ids_arr, target_hidden, mtp_state, compute_logits)
    }
}

/// Build the lazy next-token selection graph (greedy argmax stays on GPU for
/// zero-stall `async_eval` pipelining; stochastic sampling returns logits/probs).
fn sample_token_lazy(logits: &Array, temperature: f32) -> Result<Array> {
    if temperature <= 0.0 {
        Ok(ops::indexing::argmax(logits, false)?)
    } else {
        let scaled = logits
            .as_dtype(Dtype::Float32)?
            .divide(Array::from_f32(temperature))?;
        Ok(ops::softmax_axis(scaled, -1, true)?)
    }
}

fn finish_sample(arr: &Array, temperature: f32, top_p: f32, top_k: u32) -> Result<u32> {
    eval([arr])?;
    if temperature <= 0.0 {
        return Ok(arr.item_cast::<u32>());
    }

    let slice = arr.as_slice::<f32>();
    let mut pairs: Vec<(usize, f32)> = slice
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, p)| p.is_finite() && p > 0.0)
        .collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    if top_k > 0 && (top_k as usize) < pairs.len() {
        pairs.truncate(top_k as usize);
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &pairs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        pairs.truncate(keep.max(1));
    }

    let total: f32 = pairs.iter().map(|&(_, p)| p).sum();
    if total <= 0.0 {
        return Ok(pairs.first().map(|&(i, _)| i as u32).unwrap_or(0));
    }
    let mut r = rand::random::<f32>() * total;
    for &(idx, p) in &pairs {
        r -= p;
        if r <= 0.0 {
            return Ok(idx as u32);
        }
    }
    Ok(pairs.last().map(|&(i, _)| i as u32).unwrap_or(0))
}

// ---------------------------------------------------------------------------
// Dedicated GPU Worker Thread
// ---------------------------------------------------------------------------

pub enum Qwen4Command {
    Generate {
        request: GenerateRequest,
        tx: tokio_mpsc::UnboundedSender<StreamChunk>,
    },
    Shutdown,
}

pub struct Qwen4Worker {
    pub cmd_tx: SyncSender<Qwen4Command>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for Qwen4Worker {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(Qwen4Command::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub fn is_qwen4_moe_dir(model_dir: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    matches!(
        v.get("model_type").and_then(|s| s.as_str()),
        Some("qwen4_moe" | "qwen4_exp" | "qwen4_moe_text")
    )
}

pub fn spawn_qwen4_worker(path: PathBuf) -> Result<Qwen4Worker> {
    let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Qwen4Command>(16);
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let handle = thread::Builder::new()
        .name("velox-qwen4-mlx".into())
        .spawn(move || {
            with_device(Device::gpu(), || {
                // Keep Metal wired memory limit aligned with recommended working set
                // so large MoE checkpoints (e.g. 33 GB Qwen4-35B) stay pinned on GPU.
                if let Ok(limit) = memory::memory_limit() {
                    if limit > 0 {
                        let _ = memory::set_wired_limit(limit);
                    }
                }
                let tokenizer = match Qwen4Tokenizer::from_dir(&path) {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("Qwen4Tokenizer failed: {e:#}")));
                        return;
                    }
                };
                let model = match Qwen4Model::load(&path) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("Qwen4Model::load failed: {e:#}")));
                        return;
                    }
                };
                if std::env::var("VELOX_PROFILE_BREAKDOWN").as_deref() == Ok("1") {
                    if let Err(e) = model.profile_breakdown() {
                        tracing::error!("profile_breakdown failed: {e:#}");
                    }
                }
                if ready_tx.send(Ok(())).is_err() {
                    return;
                }

                let mut prefix_pool = Qwen4PrefixPool::new(8);

                for cmd in cmd_rx {
                    match cmd {
                        Qwen4Command::Generate { request, tx } => {
                            if let Err(e) =
                                serve_qwen4(&model, &tokenizer, &mut prefix_pool, request, &tx)
                            {
                                let _ = tx.send(StreamChunk::Error(format!("Qwen4 error: {e:#}")));
                            }
                        }
                        Qwen4Command::Shutdown => break,
                    }
                }
            });
        })?;

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(Qwen4Worker {
            cmd_tx,
            handle: Some(handle),
        }),
        Ok(Err(msg)) => {
            let _ = handle.join();
            anyhow::bail!("{msg}");
        }
        Err(_) => {
            let _ = handle.join();
            anyhow::bail!("Qwen4 MLX worker exited before finishing load");
        }
    }
}

/// Compute checkpoint boundaries (system prompt end + pre-last-turn end) for
/// instant prefix KV/SSM/PLE cache reuse on multi-turn & shared system prompts.
fn compute_qwen4_boundaries(
    tokenizer: &Qwen4Tokenizer,
    messages: &[crate::backend::traits::ChatMessage],
    full_len: usize,
) -> Vec<usize> {
    if messages.is_empty() || full_len < 32 {
        return Vec::new();
    }
    let mut bounds = Vec::new();
    if messages[0].role == "system" {
        let sys_toks = tokenizer.render_chat_tokens(&messages[..1]);
        // Strip the trailing `<|im_start|>assistant\n` (3 tokens) from single-system render.
        let sys_end = sys_toks.len().saturating_sub(3);
        if sys_end >= 16 && sys_end < full_len {
            bounds.push(sys_end);
        }
    }
    if messages.len() >= 3 {
        let hist_toks = tokenizer.render_chat_tokens(&messages[..messages.len() - 1]);
        let hist_end = hist_toks.len().saturating_sub(3);
        if hist_end >= 16 && hist_end < full_len && !bounds.contains(&hist_end) {
            bounds.push(hist_end);
        }
    }
    bounds.sort_unstable();
    bounds
}

fn serve_qwen4(
    model: &Qwen4Model,
    tokenizer: &Qwen4Tokenizer,
    prefix_pool: &mut Qwen4PrefixPool,
    request: GenerateRequest,
    tx: &tokio_mpsc::UnboundedSender<StreamChunk>,
) -> Result<()> {
    let prompt_ids: Vec<u32> = if !request.messages.is_empty() {
        tokenizer.render_chat_tokens(&request.messages)
    } else {
        request.prompt_tokens.clone()
    };
    if prompt_ids.is_empty() {
        anyhow::bail!("empty prompt");
    }

    let prompt_count = prompt_ids.len() as u32;
    let max_tokens = request.max_tokens.max(1);

    let mtp_active = model
        .mtp
        .as_ref()
        .filter(|_| std::env::var("VELOX_DISABLE_MTP").as_deref() != Ok("1"));
    let draft_k: usize = std::env::var("VELOX_MTP_K")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 6);

    // 1) Restore longest matching cached prefix (system prompt or prior turn).
    let (mut pos, mut cache) = match prefix_pool.best_match(&prompt_ids) {
        Some((matched, cached)) => {
            tracing::debug!("Qwen4 prefix cache HIT: {matched}/{prompt_count} tokens skipped");
            (matched, cached)
        }
        None => (0, Qwen4Cache::new(&model.config, model.ple.as_ref())?),
    };

    // 2) Chunked prefill with checkpoint saves at system/turn boundaries.
    const CHUNK: usize = 512;
    let boundaries = compute_qwen4_boundaries(tokenizer, &request.messages, prompt_ids.len());
    let mut stop_points: Vec<usize> = boundaries
        .into_iter()
        .filter(|&b| b > pos && b < prompt_ids.len())
        .collect();
    stop_points.push(prompt_ids.len());

    let mut logits_opt: Option<Array> = None;
    for target in stop_points {
        while pos < target {
            let end = (pos + CHUNK).min(target);
            let is_final_chunk = end == prompt_ids.len();
            let chunk_ids = &prompt_ids[pos..end];

            if let Some(mtp) = mtp_active {
                let (l_opt, chunk_hidden) =
                    model.forward_with_hidden(chunk_ids, &mut cache, is_final_chunk)?;
                logits_opt = l_opt;

                let l = chunk_ids.len() as i32;
                let prev_h = cache.prev_target_hidden.take();
                if let Some(ph) = prev_h {
                    let mtp_h = if l == 1 {
                        ph
                    } else {
                        ops::concatenate(&[ph, chunk_hidden.index((.., ..(l - 1), ..))], 1)?
                    };
                    let _ = model.forward_mtp(mtp, chunk_ids, &mtp_h, &mut cache.mtp_state, false)?;
                } else if l > 1 {
                    let mtp_h = chunk_hidden.index((.., ..(l - 1), ..));
                    let _ = model.forward_mtp(
                        mtp,
                        &chunk_ids[1..],
                        &mtp_h,
                        &mut cache.mtp_state,
                        false,
                    )?;
                }
                cache.prev_target_hidden = Some(chunk_hidden.index((.., -1.., ..)));
            } else {
                logits_opt = model.forward(chunk_ids, &mut cache, is_final_chunk)?;
            }

            if is_final_chunk {
                if let Some(ref l) = logits_opt {
                    let mut arrs = Vec::with_capacity(cache.layers.len() * 3 + 8);
                    arrs.push(l);
                    cache.collect_arrays(&mut arrs);
                    eval(arrs)?;
                }
            } else {
                cache.eval_all()?;
            }
            pos = end;
        }
        if target < prompt_ids.len() {
            prefix_pool.store(prompt_ids[..target].to_vec(), cache.clone());
        }
    }

    // Save end-of-prompt checkpoint so immediate follow-up turns reuse 100% of this prompt!
    prefix_pool.store(prompt_ids.clone(), cache.clone());

    let logits = logits_opt.ok_or_else(|| anyhow!("prefill produced no logits"))?;

    // 3) Decode loop:
    //    - If MTP drafter is available, run Zero-Replay Speculative Decoding (up to K+1 tokens/pass)
    //    - Otherwise fall back to pipelined 1-token-per-pass `async_eval` decode.
    let mut decoder = StreamingByteDecoder::default();
    let mut generated_text = String::new();
    let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(4096) as usize);
    let mut completion_tokens = 0u32;
    let mut finish_reason = String::from("length");

    if let Some(mtp) = mtp_active.filter(|_| max_tokens >= 2) {
        let first_sample = sample_token_lazy(&logits, request.temperature)?;
        let y0 = finish_sample(
            &first_sample,
            request.temperature,
            request.top_p,
            request.top_k,
        )?;

        if tokenizer.is_eos(y0) {
            finish_reason = "stop".into();
        } else {
            completion_tokens += 1;
            generated_ids.push(y0);
            let delta = if tokenizer.is_special(y0) {
                String::from_utf8_lossy(tokenizer.token_bytes(y0)).into_owned()
            } else {
                decoder.push(tokenizer.token_bytes(y0))
            };
            generated_text.push_str(&delta);
            let hit_stop = request
                .stop_sequences
                .iter()
                .any(|s| !s.is_empty() && generated_text.ends_with(s));
            if hit_stop {
                finish_reason = "stop".into();
            } else {
                if !delta.is_empty()
                    && tx
                        .send(StreamChunk::Token {
                            token_id: y0,
                            text_delta: delta,
                        })
                        .is_err()
                {
                    return Ok(());
                }

                let mut sync_tokens: Vec<u32> = vec![y0];
                let mut sync_hidden: Array = cache
                    .prev_target_hidden
                    .clone()
                    .ok_or_else(|| anyhow!("missing prev_target_hidden for MTP"))?;
                let mut cur_tok = y0;
                let mut total_drafted = 0usize;
                let mut total_accepted = 0usize;
                let mut total_rounds = 0usize;
                let mut total_draft_us = 0u128;
                let mut total_verify_us = 0u128;
                let mut accept_hist = [0usize; 8];

                'spec_loop: while completion_tokens < max_tokens {
                    let rem = (max_tokens - completion_tokens) as usize;
                    if rem == 1 {
                        // Only 1 token left: single target pass directly.
                        let last_logits = model
                            .forward(&[cur_tok], &mut cache, true)?
                            .ok_or_else(|| anyhow!("final step produced no logits"))?;
                        let samp = sample_token_lazy(&last_logits, request.temperature)?;
                        let tok = finish_sample(
                            &samp,
                            request.temperature,
                            request.top_p,
                            request.top_k,
                        )?;
                        if tokenizer.is_eos(tok) {
                            finish_reason = "stop".into();
                        } else {
                            completion_tokens += 1;
                            generated_ids.push(tok);
                            let delta = if tokenizer.is_special(tok) {
                                String::from_utf8_lossy(tokenizer.token_bytes(tok)).into_owned()
                            } else {
                                decoder.push(tokenizer.token_bytes(tok))
                            };
                            generated_text.push_str(&delta);
                            if request
                                .stop_sequences
                                .iter()
                                .any(|s| !s.is_empty() && generated_text.ends_with(s))
                            {
                                finish_reason = "stop".into();
                            } else if !delta.is_empty()
                                && tx
                                    .send(StreamChunk::Token {
                                        token_id: tok,
                                        text_delta: delta,
                                    })
                                    .is_err()
                            {
                                return Ok(());
                            }
                        }
                        break;
                    }

                    let k = draft_k.min(rem - 1).max(1);
                    let mut draft_ids: Vec<u32> = Vec::with_capacity(k);
                    let mut draft_probs_list: Vec<Vec<f32>> = if request.temperature > 0.0 {
                        Vec::with_capacity(k)
                    } else {
                        Vec::new()
                    };

                    // Step A: Fused MTP KV sync (exact target hidden states) + K lazy GPU drafts!
                    let t_draft0 = std::time::Instant::now();
                    let (d1_logits_opt, d1_h_all) = model.forward_mtp(
                        mtp,
                        &sync_tokens,
                        &sync_hidden,
                        &mut cache.mtp_state,
                        true,
                    )?;
                    // Save exact MTP KV state after sync_tokens (all entries used true target hidden).
                    let exact_mtp_state = cache.mtp_state.clone();
                    let d1_logits = d1_logits_opt.unwrap();

                    if request.temperature <= 0.0 {
                        // Fast path: chain ALL K greedy draft steps lazily on GPU -> 1 single eval!
                        let mut draft_arrs: Vec<Array> = Vec::with_capacity(k);
                        let mut d_tok_arr =
                            ops::indexing::argmax(&d1_logits, false)?.reshape(&[1, 1])?;
                        let mut d_h = d1_h_all.index((.., -1.., ..));
                        draft_arrs.push(d_tok_arr.clone());

                        for _ in 1..k {
                            let (dj_logits_opt, dj_h) = model.forward_mtp_arr(
                                mtp,
                                &d_tok_arr,
                                &d_h,
                                &mut cache.mtp_state,
                                true,
                            )?;
                            d_tok_arr = ops::indexing::argmax(&dj_logits_opt.unwrap(), false)?
                                .reshape(&[1, 1])?;
                            draft_arrs.push(d_tok_arr.clone());
                            d_h = dj_h;
                        }

                        // Restore exact MTP state before eval so only exact KV is kept materialized.
                        cache.mtp_state = exact_mtp_state;
                        let all_drafts_u32 = if draft_arrs.len() == 1 {
                            draft_arrs[0].reshape(&[1])?.as_dtype(Dtype::Uint32)?
                        } else {
                            ops::concatenate(&draft_arrs, 1)?
                                .reshape(&[k as i32])?
                                .as_dtype(Dtype::Uint32)?
                        };
                        {
                            let mut to_eval = Vec::with_capacity(6);
                            to_eval.push(&all_drafts_u32);
                            if let LayerState::Full {
                                keys,
                                values,
                                index_keys,
                                ..
                            } = &cache.mtp_state
                            {
                                if let Some(a) = keys {
                                    to_eval.push(a);
                                }
                                if let Some(a) = values {
                                    to_eval.push(a);
                                }
                                if let Some(a) = index_keys {
                                    to_eval.push(a);
                                }
                            }
                            eval(to_eval)?;
                        }
                        for &id in all_drafts_u32.as_slice::<u32>() {
                            draft_ids.push(id);
                            if tokenizer.is_eos(id) {
                                break;
                            }
                        }
                    } else {
                        let d1_samp = sample_token_lazy(&d1_logits, request.temperature)?;
                        let mut d_h = d1_h_all.index((.., -1.., ..));
                        {
                            let mut to_eval = Vec::with_capacity(8);
                            to_eval.push(&d1_samp);
                            if k > 1 {
                                to_eval.push(&d_h);
                            }
                            if let LayerState::Full {
                                keys,
                                values,
                                index_keys,
                                ..
                            } = &cache.mtp_state
                            {
                                if let Some(a) = keys {
                                    to_eval.push(a);
                                }
                                if let Some(a) = values {
                                    to_eval.push(a);
                                }
                                if let Some(a) = index_keys {
                                    to_eval.push(a);
                                }
                            }
                            eval(to_eval)?;
                        }
                        let probs = d1_samp.as_slice::<f32>().to_vec();
                        let d1 = finish_sample(
                            &d1_samp,
                            request.temperature,
                            request.top_p,
                            request.top_k,
                        )?;
                        draft_probs_list.push(probs);
                        draft_ids.push(d1);
                        let mut d_tok = d1;

                        for j in 1..k {
                            if tokenizer.is_eos(d_tok) {
                                break;
                            }
                            let (dj_logits_opt, dj_h) = model.forward_mtp(
                                mtp,
                                &[d_tok],
                                &d_h,
                                &mut cache.mtp_state,
                                true,
                            )?;
                            let dj_samp =
                                sample_token_lazy(&dj_logits_opt.unwrap(), request.temperature)?;
                            {
                                let mut to_eval = Vec::with_capacity(8);
                                to_eval.push(&dj_samp);
                                if j + 1 < k {
                                    to_eval.push(&dj_h);
                                }
                                if let LayerState::Full {
                                    keys,
                                    values,
                                    index_keys,
                                    ..
                                } = &cache.mtp_state
                                {
                                    if let Some(a) = keys {
                                        to_eval.push(a);
                                    }
                                    if let Some(a) = values {
                                        to_eval.push(a);
                                    }
                                    if let Some(a) = index_keys {
                                        to_eval.push(a);
                                    }
                                }
                                eval(to_eval)?;
                            }
                            let probs = dj_samp.as_slice::<f32>().to_vec();
                            let dj = finish_sample(
                                &dj_samp,
                                request.temperature,
                                request.top_p,
                                request.top_k,
                            )?;
                            draft_probs_list.push(probs);
                            draft_ids.push(dj);
                            d_tok = dj;
                            d_h = dj_h;
                        }
                        cache.mtp_state = exact_mtp_state;
                    }

                    // Step B: Single batched 40-layer target verify of `[cur_tok, d1..d_keff]`.
                    total_draft_us += t_draft0.elapsed().as_micros();
                    let t_verify0 = std::time::Instant::now();
                    let mut cand = Vec::with_capacity(1 + draft_ids.len());
                    cand.push(cur_tok);
                    cand.extend_from_slice(&draft_ids);

                    let (all_logits, all_hidden, rollback) =
                        model.forward_verify(&cand, &mut cache)?;
                    let build_us = t_verify0.elapsed().as_micros();

                    let (accepted_m, bonus_tok, eval_us) = if request.temperature <= 0.0 {
                        let target_argmax = ops::indexing::argmax_axis(&all_logits, -1, false)?
                            .as_dtype(Dtype::Uint32)?;
                        let t_eval = std::time::Instant::now();
                        {
                            let mut to_eval = Vec::with_capacity(cache.layers.len() * 4 + 16);
                            to_eval.push(&target_argmax);
                            to_eval.push(&all_hidden);
                            cache.collect_arrays(&mut to_eval);
                            rollback.collect_arrays(&mut to_eval);
                            eval(to_eval)?;
                        }
                        let eval_us = t_eval.elapsed().as_micros();
                        let target_ids = target_argmax.as_slice::<u32>();
                        let mut m = 0usize;
                        while m < draft_ids.len() && target_ids[m] == draft_ids[m] {
                            m += 1;
                        }
                        (m, target_ids[m], eval_us)
                    } else {
                        let scaled = all_logits
                            .as_dtype(Dtype::Float32)?
                            .divide(Array::from_f32(request.temperature))?;
                        let target_probs = ops::softmax_axis(scaled, -1, true)?;
                        let t_eval = std::time::Instant::now();
                        {
                            let mut to_eval = Vec::with_capacity(cache.layers.len() * 4 + 16);
                            to_eval.push(&target_probs);
                            to_eval.push(&all_hidden);
                            cache.collect_arrays(&mut to_eval);
                            rollback.collect_arrays(&mut to_eval);
                            eval(to_eval)?;
                        }
                        let eval_us = t_eval.elapsed().as_micros();
                        let vocab = model.config.text.vocab_size;
                        let all_p = target_probs.as_slice::<f32>();
                        let mut m = 0usize;
                        let mut bonus = None;
                        for (i, &d_id) in draft_ids.iter().enumerate() {
                            let row = &all_p[i * vocab..(i + 1) * vocab];
                            let q_row = &draft_probs_list[i];
                            let p = row[d_id as usize];
                            let q = q_row[d_id as usize].max(1e-12);
                            if rand::random::<f32>() < (p / q).min(1.0) {
                                m += 1;
                            } else {
                                // Residual distribution: normalize max(0, p - q).
                                let mut res_sum = 0.0f32;
                                let mut res: Vec<f32> = row
                                    .iter()
                                    .zip(q_row.iter())
                                    .map(|(&pi, &qi)| {
                                        let diff = (pi - qi).max(0.0);
                                        res_sum += diff;
                                        diff
                                    })
                                    .collect();
                                if res_sum > 0.0 {
                                    let mut r = rand::random::<f32>() * res_sum;
                                    let mut picked = 0u32;
                                    for (idx, &v) in res.iter().enumerate() {
                                        r -= v;
                                        if r <= 0.0 {
                                            picked = idx as u32;
                                            break;
                                        }
                                    }
                                    bonus = Some(picked);
                                } else {
                                    res.clear();
                                    let row_arr = Array::from_slice(row, &[vocab as i32]);
                                    bonus = Some(finish_sample(
                                        &row_arr,
                                        request.temperature,
                                        request.top_p,
                                        request.top_k,
                                    )?);
                                }
                                break;
                            }
                        }
                        let bonus_tok = match bonus {
                            Some(b) => b,
                            None => {
                                let last_row = &all_p[m * vocab..(m + 1) * vocab];
                                let row_arr = Array::from_slice(last_row, &[vocab as i32]);
                                finish_sample(
                                    &row_arr,
                                    request.temperature,
                                    request.top_p,
                                    request.top_k,
                                )?
                            }
                        };
                        (m, bonus_tok, eval_us)
                    };

                    let verify_us = t_verify0.elapsed().as_micros();
                    total_verify_us += verify_us;
                    if total_rounds.is_multiple_of(40) {
                        tracing::info!(
                            "verify_split round={total_rounds} build_ms={:.2} eval_ms={:.2}",
                            build_us as f64 / 1000.0,
                            eval_us as f64 / 1000.0
                        );
                    }
                    total_drafted += draft_ids.len();
                    total_accepted += accepted_m;
                    total_rounds += 1;
                    accept_hist[accepted_m.min(7)] += 1;

                    // Step C: O(1) zero-replay rollback of target state (`cache.mtp_state` is already exact).
                    rollback.commit(&mut cache, &cand, accepted_m);

                    // Emit the `accepted_m + 1` verified tokens `[d1..d_m, bonus_tok]`.
                    for tok in draft_ids[..accepted_m]
                        .iter()
                        .copied()
                        .chain(std::iter::once(bonus_tok))
                    {
                        if tokenizer.is_eos(tok) {
                            finish_reason = "stop".into();
                            break 'spec_loop;
                        }
                        completion_tokens += 1;
                        generated_ids.push(tok);

                        let delta = if tokenizer.is_special(tok) {
                            String::from_utf8_lossy(tokenizer.token_bytes(tok)).into_owned()
                        } else {
                            decoder.push(tokenizer.token_bytes(tok))
                        };
                        generated_text.push_str(&delta);
                        if request
                            .stop_sequences
                            .iter()
                            .any(|s| !s.is_empty() && generated_text.ends_with(s))
                        {
                            finish_reason = "stop".into();
                            break 'spec_loop;
                        }
                        if !delta.is_empty()
                            && tx
                                .send(StreamChunk::Token {
                                    token_id: tok,
                                    text_delta: delta,
                                })
                                .is_err()
                        {
                            return Ok(());
                        }
                        if completion_tokens >= max_tokens {
                            break 'spec_loop;
                        }
                    }

                    // Prepare next round's fused MTP sync (`[d1..d_m, bonus_tok]` + true target hidden).
                    sync_tokens.clear();
                    sync_tokens.extend_from_slice(&draft_ids[..accepted_m]);
                    sync_tokens.push(bonus_tok);
                    sync_hidden = all_hidden.index((.., ..((accepted_m + 1) as i32), ..));
                    cur_tok = bonus_tok;
                }

                if total_rounds > 0 {
                    let avg_tok_per_round =
                        (total_accepted + total_rounds) as f64 / total_rounds as f64;
                    let accept_rate = if total_drafted > 0 {
                        (total_accepted as f64 / total_drafted as f64) * 100.0
                    } else {
                        0.0
                    };
                    tracing::info!(
                        "Qwen4 MTP stats: K={} rounds={} accepted={}/{} ({:.1}%) avg_tok/pass={:.2} draft={:.2}ms/rnd verify={:.2}ms/rnd hist={:?}",
                        draft_k,
                        total_rounds,
                        total_accepted,
                        total_drafted,
                        accept_rate,
                        avg_tok_per_round,
                        (total_draft_us as f64) / 1000.0 / (total_rounds as f64),
                        (total_verify_us as f64) / 1000.0 / (total_rounds as f64),
                        &accept_hist[..=(draft_k.min(7))]
                    );
                }
            }
        }
    } else {
        // Standard pipelined 1-token-per-pass `async_eval` decode loop.
        let mut pending_sample = sample_token_lazy(&logits, request.temperature)?;
        async_eval([&pending_sample])?;

        for step in 0..max_tokens {
            let next_id = finish_sample(
                &pending_sample,
                request.temperature,
                request.top_p,
                request.top_k,
            )?;

            if tokenizer.is_eos(next_id) {
                finish_reason = "stop".into();
                break;
            }

            completion_tokens += 1;
            generated_ids.push(next_id);

            let will_continue = step + 1 < max_tokens;
            let next_pending = if will_continue {
                let next_logits = model
                    .forward(&[next_id], &mut cache, true)?
                    .ok_or_else(|| anyhow!("decode step produced no logits"))?;
                let samp = sample_token_lazy(&next_logits, request.temperature)?;
                let mut to_eval = Vec::with_capacity(cache.layers.len() * 3 + 2);
                to_eval.push(&samp);
                cache.collect_arrays(&mut to_eval);
                async_eval(to_eval)?;
                Some(samp)
            } else {
                None
            };

            let delta = if tokenizer.is_special(next_id) {
                String::from_utf8_lossy(tokenizer.token_bytes(next_id)).into_owned()
            } else {
                decoder.push(tokenizer.token_bytes(next_id))
            };

            generated_text.push_str(&delta);
            if request
                .stop_sequences
                .iter()
                .any(|s| !s.is_empty() && generated_text.ends_with(s))
            {
                finish_reason = "stop".into();
                break;
            }

            if !delta.is_empty()
                && tx
                    .send(StreamChunk::Token {
                        token_id: next_id,
                        text_delta: delta,
                    })
                    .is_err()
            {
                return Ok(());
            }

            if let Some(np) = next_pending {
                pending_sample = np;
            }
        }
    }

    let tail = decoder.flush();
    if !tail.is_empty() {
        let _ = tx.send(StreamChunk::Token {
            token_id: 0,
            text_delta: tail,
        });
    }

    let _ = tx.send(StreamChunk::Done {
        finish_reason,
        prompt_tokens: prompt_count,
        completion_tokens,
    });
    Ok(())
}
