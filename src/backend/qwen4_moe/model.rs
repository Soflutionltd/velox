//! Native Rust + Apple MLX forward pass and Metal worker for `qwen4_moe`.
//!
//! Pre-binds all 40 decoder layers into typed structs at load time (zero
//! per-token string allocations or HashMap lookups), fuses RMSNorm and
//! DeltaNet L2-norm via `fast::rms_norm`, pipelines token decode with
//! `async_eval`, and caches prefix KV/SSM/PLE states for instant multi-turn
//! and shared-system-prompt TTFT.

use anyhow::{anyhow, Context, Result};
use mlx_rs::{
    fast, memory,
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
use super::exact::{self, ExactKernels, QuantRef, MAX_DECODE_ROWS, MAX_ROUTER_ROWS};
use super::gguf;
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
    /// Fused HC down-scale + SiLU: `silu(down * inv_hc)` (81x/token).
    static C_HC_DOWN_SILU: CompiledFn = make_compiled(|a| {
        let s = a[0].multiply(&a[1])?;
        Ok(vec![s.multiply(ops::sigmoid(&s)?)?])
    });
    /// Prefill stream mix of the final mixer: the four gated streams summed one at a time,
    /// rounding to BF16 after every product and partial sum.
    static C_HC_MIX: CompiledFn = make_compiled(|a| {
        let gate = ops::sigmoid(&a[0])?;
        let streams = gate.split_equal(4, -1)?;
        let normed = a[1].split_equal(4, -1)?;
        let mut acc = streams[0].multiply(&normed[0])?;
        for (g, n) in streams.iter().zip(&normed).skip(1) {
            acc = acc.add(g.multiply(n)?)?;
        }
        Ok(vec![acc.multiply(&a[2])?])
    });
    /// Fused HC residual inject: `hyper_input + (branch[1,-1,1,2048] * inj_w[1,-1,4,1]).reshape([1,-1,8192])` (80x/pass).
    static C_HC_INJECT: CompiledFn = make_compiled(|a| {
        let b = a[1].reshape(&[1, -1, 1, 2048])?;
        let w = a[2].reshape(&[1, -1, 4, 1])?;
        let inj = b.multiply(w)?.reshape(&[1, -1, 8192])?;
        Ok(vec![a[0].add(inj)?])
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
fn fused_hc_mix(up: &Array, normed: &Array, inv_hc: &Array) -> Result<Array> {
    Ok(C_HC_MIX.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(f(&[up.clone(), normed.clone(), inv_hc.clone()])?.remove(0))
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
    Ok(C_SILU.with_borrow_mut(|f| Ok::<_, mlx_rs::error::Exception>(f(std::slice::from_ref(x))?.remove(0)))?)
}

#[inline]
fn fused_hc_down_silu(down: &Array, inv_hc: &Array) -> Result<Array> {
    Ok(C_HC_DOWN_SILU.with_borrow_mut(|f| {
        Ok::<_, mlx_rs::error::Exception>(f(&[down.clone(), inv_hc.clone()])?.remove(0))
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

    /// Output rows `start..end` as a view of this weight.
    fn rows(&self, start: i32, end: i32) -> Result<Self> {
        let part = match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
            } => Self::Quantized {
                weight: weight.index((start..end, ..)),
                scales: scales.index((start..end, ..)),
                biases: biases.index((start..end, ..)),
                bits: *bits,
                group_size: *group_size,
            },
            Self::Dense { weight_t } => Self::Dense {
                weight_t: weight_t.index((.., start..end)),
            },
        };
        match &part {
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => eval([weight, scales, biases])?,
            Self::Dense { weight_t } => eval([weight_t])?,
        }
        Ok(part)
    }

    fn quant_ref(&self) -> Option<QuantRef<'_>> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
            } => Some(QuantRef {
                weight,
                scales,
                biases,
                bits: *bits,
                group_size: *group_size,
            }),
            Self::Dense { .. } => None,
        }
    }

    /// Projection of a prompt chunk. Unlike [`Self::forward`], a row may round differently
    /// from the same row projected alone, exactly as in the reference prefill.
    fn forward_prompt(&self, x: &Array) -> Result<Array> {
        if let Some(w) = self.quant_ref() {
            if let Some(product) = exact::wide_rows_matmul(x, w)? {
                return Ok(product);
            }
        }
        self.matmul(x)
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
                        let tg_y = num_groups.clamp(1, 4);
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

                self.matmul(x)
            }
            Self::Dense { .. } => self.matmul(x),
        }
    }

    #[inline]
    fn matmul(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
            } => {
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
    /// Pre-computed `(1.0 + weight)`, kept in FP32: rounding it to BF16 costs up to
    /// half a ULP on every norm, enough to flip MoE routing and the greedy token.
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
            .add(Array::from_f32(1.0))?;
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
            let y = fast::rms_norm(
                x.as_dtype(Dtype::Float32)?.reshape(&grouped)?,
                None::<&Array>,
                eps,
            )?;
            Ok(y.multiply(&self.w_plus_one)?
                .reshape(orig_shape)?
                .as_dtype(x.dtype())?)
        } else {
            Ok(fast::rms_norm(x, Some(&self.w_plus_one), eps)?.as_dtype(x.dtype())?)
        }
    }
}

struct HyperConnWeights {
    /// Zero-centered norm weight `[8192]`, as stored: the kernels add the 1.0 in FP32.
    norm_weight: Array,
    down: LinearWeight,
    up: LinearWeight,
    inject: Option<LinearWeight>,
}

impl HyperConnWeights {
    fn load(
        weights: &HashMap<String, Array>,
        config: &Qwen4Config,
        prefix: &str,
        use_combine: bool,
    ) -> Result<Self> {
        let load = |name: &str| LinearWeight::load(weights, config, &format!("{prefix}.{name}"));
        Ok(Self {
            norm_weight: take_weight(weights, &format!("{prefix}.hc_norm.weight"))?,
            down: load("input_mix_weight_down")?,
            up: load("input_mix_weight_up")?,
            inject: if use_combine {
                Some(load("block_inject_weight")?)
            } else {
                None
            },
        })
    }

    /// `(down, up, inject)` as the hyper-connection kernels read them.
    fn quantized(&self) -> Result<(QuantRef<'_>, QuantRef<'_>, Option<QuantRef<'_>>)> {
        let quantized = |w: &LinearWeight| w.quant_ref().is_some_and(|q| {
            matches!(q.bits, 4 | 5 | 6 | 8) && matches!(q.group_size, 32 | 64)
        });
        if !quantized(&self.down)
            || !quantized(&self.up)
            || self.inject.as_ref().is_some_and(|w| !quantized(w))
        {
            anyhow::bail!("unsupported hyper-connection weights: affine 4/5/6/8-bit, group size 32/64 expected");
        }
        let (Some(down), Some(up)) = (self.down.quant_ref(), self.up.quant_ref()) else {
            anyhow::bail!("hyper-connection weights are not quantized");
        };
        Ok((down, up, self.inject.as_ref().and_then(LinearWeight::quant_ref)))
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
    /// The four projections of a prompt chunk, as views of `in_proj` when it is fused.
    prompt_proj: [LinearWeight; 4],
    out_proj: LinearWeight,
    conv1d_weight: Array,
    a_log: Array,
    dt_bias: Array,
    norm_weight: Array,
}

impl LinearAttnWeights {
    fn load(weights: &HashMap<String, Array>, config: &Qwen4Config, prefix: &str) -> Result<Self> {
        let a_log = take_weight(weights, &format!("{prefix}.A_log"))?;
        let dt_bias = take_weight(weights, &format!("{prefix}.dt_bias"))?;
        eval([&a_log, &dt_bias])?;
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
        let prompt_proj = match &in_proj {
            LinearInProj::Fused { weight, splits } => [
                weight.rows(0, splits[0])?,
                weight.rows(splits[0], splits[1])?,
                weight.rows(splits[1], splits[2])?,
                weight.rows(splits[2], splits[2] + (splits[2] - splits[1]))?,
            ],
            LinearInProj::Separate { .. } => [
                LinearWeight::load(weights, config, &format!("{prefix}.in_proj_qkv"))?,
                LinearWeight::load(weights, config, &format!("{prefix}.in_proj_z"))?,
                LinearWeight::load(weights, config, &format!("{prefix}.in_proj_a"))?,
                LinearWeight::load(weights, config, &format!("{prefix}.in_proj_b"))?,
            ],
        };
        Ok(Self {
            in_proj,
            prompt_proj,
            out_proj: LinearWeight::load(weights, config, &format!("{prefix}.out_proj"))?,
            conv1d_weight: take_conv_weight(weights, &format!("{prefix}.conv1d.weight"))?,
            a_log,
            dt_bias,
            norm_weight: take_weight(weights, &format!("{prefix}.norm.weight"))?,
        })
    }

    /// `[qkv | z | a | b]` rows `[1, T, 12352]`, each with the bits of a one-token projection.
    #[inline]
    fn project_rows(&self, x: &Array) -> Result<Array> {
        match &self.in_proj {
            LinearInProj::Fused { weight, .. } => weight.forward(x),
            LinearInProj::Separate { qkv, z, a, b } => Ok(ops::concatenate(
                &[qkv.forward(x)?, z.forward(x)?, a.forward(x)?, b.forward(x)?],
                -1,
            )?),
        }
    }

    /// `[qkv, z, a, b]` of a prompt chunk, projected one weight at a time.
    #[inline]
    fn project_prompt(&self, x: &Array) -> Result<[Array; 4]> {
        let [qkv, z, a, b] = &self.prompt_proj;
        Ok([
            qkv.forward_prompt(x)?,
            z.forward_prompt(x)?,
            a.forward_prompt(x)?,
            b.forward_prompt(x)?,
        ])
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
    /// `[q, k, v, index_qk]` on their own: prompt chunks round each product separately.
    prompt_proj: [LinearWeight; 4],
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
        let prompt_proj = match &in_proj {
            FullInProj::Fused { weight, splits } => {
                let text = &config.text;
                let index_rows =
                    (text.indexer_n_heads + text.indexer_kv_heads) * text.indexer_head_dim;
                [
                    weight.rows(0, splits[0])?,
                    weight.rows(splits[0], splits[1])?,
                    weight.rows(splits[1], splits[2])?,
                    weight.rows(splits[2], splits[2] + index_rows as i32)?,
                ]
            }
            FullInProj::Separate { .. } => [
                LinearWeight::load(weights, config, &format!("{prefix}.q_proj"))?,
                LinearWeight::load(weights, config, &format!("{prefix}.k_proj"))?,
                LinearWeight::load(weights, config, &format!("{prefix}.v_proj"))?,
                LinearWeight::load(weights, config, &format!("{idx_prefix}.index_qk_proj"))?,
            ],
        };
        Ok(Self {
            in_proj,
            prompt_proj,
            o_proj: LinearWeight::load(weights, config, &format!("{prefix}.o_proj"))?,
            q_norm: ShiftedNorm::load(weights, &format!("{prefix}.q_norm"), None)?,
            k_norm: ShiftedNorm::load(weights, &format!("{prefix}.k_norm"), None)?,
            index_q_norm: ShiftedNorm::load(weights, &format!("{idx_prefix}.q_layernorm"), None)?,
            index_k_norm: ShiftedNorm::load(weights, &format!("{idx_prefix}.k_layernorm"), None)?,
        })
    }

    /// `(q, k, v, index_qk)` of `x`; rows outside a prompt chunk get the bits of a
    /// one-token projection.
    #[inline]
    fn project_inputs(&self, x: &Array, prompt: bool) -> Result<(Array, Array, Array, Array)> {
        if prompt {
            let [q, k, v, index_qk] = &self.prompt_proj;
            return Ok((
                q.forward_prompt(x)?,
                k.forward_prompt(x)?,
                v.forward_prompt(x)?,
                index_qk.forward_prompt(x)?,
            ));
        }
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

/// Whether the one-token passes seeing `first` to `last` keys all take the MLX attention
/// kernel that a single `last - first + 1` row pass takes. MLX switches kernel above eight
/// rows, and its key partitioning at these lengths (`sdpa_vector_2pass`, MLX 0.32).
fn sdpa_rows_share_a_plan(first: i32, last: i32) -> bool {
    const BOUNDARIES: [i32; 8] = [1024, 1025, 4096, 8193, 16384, 32769, 65536, 65537];
    last - first < 8 && !BOUNDARIES.iter().any(|&b| first < b && b <= last)
}

/// Qwen Sparse Attention: each query reads its best complete key blocks plus the tail.
struct SparseSelection<'a> {
    /// Rotated index queries `[1, heads, T, D]`.
    index_queries: &'a Array,
    /// FP32 rotated block keys `[1, blocks, D]`.
    pooled: &'a Array,
    ratio: i32,
    block_topk: i32,
}

impl SparseSelection<'_> {
    /// FP32 block scores `[1, rows, blocks]` of rows `start..end`.
    fn scores(&self, start: i32, end: i32, blocks: i32) -> Result<Array> {
        let shape = self.index_queries.shape();
        let (heads, dim, rows) = (shape[1], shape[3], end - start);
        let queries = self
            .index_queries
            .index((.., .., start..end, ..))
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, rows * heads, dim])?
            .as_dtype(Dtype::Float32)?;
        let keys = self
            .pooled
            .index((.., ..blocks, ..))
            .transpose_axes(&[0, 2, 1])?;
        let scores = ops::matmul(queries, keys)?.reshape(&[1, rows, heads, blocks])?;
        Ok(ops::maximum(scores, Array::from_f32(0.0))?
            .sum_axis(2, false)?
            .divide(Array::from_f32((dim as f32).sqrt()))?)
    }

    /// The `block_topk` best blocks of each row in key order, `[1, rows, block_topk]`.
    fn best_blocks(&self, scores: &Array) -> Result<Array> {
        let best = ops::argpartition_axis(scores, -self.block_topk, -1)?
            .index((.., .., -self.block_topk..))
            .as_dtype(Dtype::Int32)?;
        Ok(ops::sort_axis(best, -1)?)
    }

    /// Tokens of `blocks` `[1, rows, n]` as `[1, rows, n * ratio]`.
    fn tokens(&self, blocks: &Array) -> Result<Array> {
        let (rows, n) = (blocks.shape()[1], blocks.shape()[2]);
        Ok(blocks
            .reshape(&[1, rows, n, 1])?
            .multiply(Array::from_int(self.ratio))?
            .add(ops::arange::<_, i32>(0, self.ratio, 1)?)?
            .reshape(&[1, rows, n * self.ratio])?)
    }

    /// Attention of one-token row `row` over its own prefix, `[1, H, 1, D]`.
    fn decode_row(
        &self,
        exact: &ExactKernels,
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        row: i32,
    ) -> Result<Array> {
        let visible = k.shape()[2] - q.shape()[2] + row + 1;
        let blocks = visible / self.ratio;
        let query = q.index((.., .., row..row + 1, ..));
        let keys = k.index((.., .., ..visible, ..));
        let values = v.index((.., .., ..visible, ..));
        if blocks <= self.block_topk {
            return Ok(fast::scaled_dot_product_attention(
                query, keys, values, scale, None, None,
            )?);
        }
        let scores = self.head_scores(row, row + 1, blocks)?;
        let head_dim = self.index_queries.shape()[3];
        let mask =
            match exact.qsa_select_mask(&scores, head_dim, visible, self.ratio, self.block_topk)? {
                Some(mask) => mask,
                None => self.key_mask(&scores, visible - 1, visible)?,
            };
        Ok(fast::scaled_dot_product_attention(
            query,
            keys,
            values,
            scale,
            Some(fast::ScaledDotProductAttentionMask::Array(&mask)),
            None,
        )?)
    }

    /// Attention of a narrow prompt chunk, every key read under one mask, `[1, H, T, D]`.
    fn masked_rows(&self, q: &Array, k: &Array, v: &Array, scale: f32) -> Result<Array> {
        let (rows, key_len) = (q.shape()[2], k.shape()[2]);
        let scores = self.head_scores(0, rows, self.pooled.shape()[1])?;
        let mask = self.key_mask(&scores, key_len - rows, key_len)?;
        Ok(fast::scaled_dot_product_attention(
            q,
            k,
            v,
            scale,
            Some(fast::ScaledDotProductAttentionMask::Array(&mask)),
            None,
        )?)
    }

    /// FP32 products `[1, heads, rows, blocks]` of rows `start..end`, as one product per head.
    fn head_scores(&self, start: i32, end: i32, blocks: i32) -> Result<Array> {
        let queries = self
            .index_queries
            .index((.., .., start..end, ..))
            .as_dtype(Dtype::Float32)?;
        let keys = self
            .pooled
            .index((.., ..blocks, ..))
            .reshape(&[1, 1, blocks, -1])?
            .transpose_axes(&[0, 1, 3, 2])?;
        Ok(ops::matmul(&queries, &keys)?)
    }

    /// Keys `[1, 1, rows, key_len]` read by the rows at positions `past..`.
    fn key_mask(&self, head_scores: &Array, past: i32, key_len: i32) -> Result<Array> {
        let (rows, blocks) = (head_scores.shape()[2], head_scores.shape()[3]);
        let head_dim = self.index_queries.shape()[3];
        let ends =
            ops::arange::<_, i32>(past + 1, past + 1 + rows, 1)?.reshape(&[1, rows, 1])?;
        let complete = ends.floor_divide(Array::from_int(self.ratio))?;
        let scores = ops::maximum(head_scores, Array::from_f32(0.0))?
            .sum_axis(1, false)?
            .divide(Array::from_f32((head_dim as f32).sqrt()))?;
        let block_ids = ops::arange::<_, i32>(0, blocks, 1)?.reshape(&[1, 1, blocks])?;
        let scores = ops::select(
            block_ids.lt(&complete)?,
            scores,
            Array::from_f32(f32::NEG_INFINITY),
        )?;
        let best = ops::argpartition_axis(scores, -self.block_topk, -1)?
            .index((.., .., -self.block_topk..));
        let hits = ops::zeros_dtype(&[1, rows, blocks], Dtype::Bool)?.put_along_axis(
            &best,
            Array::from_bool(true),
            -1,
        )?;
        let keys = ops::arange::<_, i32>(0, key_len, 1)?.reshape(&[1, 1, key_len])?;
        let block_of_key = ops::minimum(
            keys.floor_divide(Array::from_int(self.ratio))?,
            Array::from_int(blocks - 1),
        )?;
        let in_block = hits
            .take_axis(&block_of_key.reshape(&[-1])?, 2)?
            .logical_and(&keys.lt(Array::from_int(blocks * self.ratio))?)?;
        let causal = keys.lt(&ends)?;
        let tail = keys
            .ge(&complete.multiply(Array::from_int(self.ratio))?)?
            .logical_and(&causal)?;
        let sparse = complete.gt(Array::from_int(self.block_topk))?;
        Ok(ops::select(&sparse, in_block.logical_or(&tail)?, &causal)?
            .reshape(&[1, 1, rows, key_len])?)
    }

    /// Attention of prompt rows `start..`, `[1, H, rows, D]`.
    fn prompt_rows(
        &self,
        exact: &ExactKernels,
        q: &Array,
        k: &Array,
        v: &Array,
        start: i32,
    ) -> Result<Array> {
        let (end, key_len) = (q.shape()[2], k.shape()[2]);
        // Long prompts run in fewer rows at a time, to bound the FP32 score sheet.
        let step = match key_len {
            ..=32_768 => 4096,
            32_769..=65_536 => 2048,
            _ => 1024,
        };
        let mut parts = Vec::new();
        let mut from = start;
        while from < end {
            let to = (from + step).min(end);
            let first = key_len - end + from;
            let query = q.index((.., .., from..to, ..));
            let blocks = self.prompt_blocks(from, to, first)?;
            parts.push(if to - from >= exact::QSA_KERNEL_MIN_ROWS {
                exact.qsa_attention(&query, k, v, &blocks.as_dtype(Dtype::Uint32)?, first)?
            } else {
                self.gathered_rows(&query, k, v, &blocks, first)?
            });
            from = to;
        }
        Ok(ops::concatenate(&parts, 2)?)
    }

    /// Blocks read by prompt rows `start..end`, whose first row sits at position `first`.
    fn prompt_blocks(&self, start: i32, end: i32, first: i32) -> Result<Array> {
        let (rows, blocks) = (end - start, self.pooled.shape()[1]);
        let complete = ops::arange::<_, i32>(first + 1, first + 1 + rows, 1)?
            .reshape(&[1, rows, 1])?
            .floor_divide(Array::from_int(self.ratio))?;
        let block_ids = ops::arange::<_, i32>(0, blocks, 1)?.reshape(&[1, 1, blocks])?;
        self.best_blocks(&ops::select(
            block_ids.lt(&complete)?,
            self.scores(start, end, blocks)?,
            Array::from_f32(f32::NEG_INFINITY),
        )?)
    }

    /// Attention of a handful of prompt rows over a gathered copy of their keys, with the
    /// FP32 scores and softmax and the BF16 output of the reference.
    fn gathered_rows(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        blocks: &Array,
        first: i32,
    ) -> Result<Array> {
        let (heads, rows, dim) = (q.shape()[1], q.shape()[2], q.shape()[3]);
        let n_kv = k.shape()[1];
        let visible =
            ops::arange::<_, i32>(first + 1, first + 1 + rows, 1)?.reshape(&[1, rows, 1])?;
        let tokens = self.tokens(blocks)?;
        let tail = visible
            .floor_divide(Array::from_int(self.ratio))?
            .multiply(Array::from_int(self.ratio))?
            .add(ops::arange::<_, i32>(0, self.ratio - 1, 1)?)?;
        let keep = ops::concatenate(
            &[
                ops::ones_dtype(tokens.shape(), Dtype::Bool)?,
                tail.lt(&visible)?,
            ],
            -1,
        )?;
        let picked = ops::select(
            &keep,
            ops::concatenate(&[tokens, tail], -1)?,
            Array::from_int(0),
        )?;
        let count = picked.shape()[2];
        let flat = picked.reshape(&[-1])?;
        let gather = |cache: &Array| -> Result<Array> {
            Ok(cache
                .take_axis(&flat, 2)?
                .reshape(&[n_kv, rows, count, dim])?
                .transpose_axes(&[1, 0, 2, 3])?)
        };
        let query = q
            .index(0)
            .transpose_axes(&[1, 0, 2])?
            .reshape(&[rows, n_kv, heads / n_kv, dim])?
            .as_dtype(Dtype::Float32)?;
        let keys = gather(k)?
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[0, 1, 3, 2])?;
        let scores = ops::matmul(&query, &keys)?.divide(Array::from_f32((dim as f32).sqrt()))?;
        let scores = ops::select(
            &keep.reshape(&[rows, 1, 1, count])?,
            &scores,
            Array::from_f32(f32::MIN),
        )?;
        let weights = ops::softmax_axis(&scores, -1, false)?.as_dtype(q.dtype())?;
        Ok(ops::matmul(&weights, &gather(v)?)?
            .reshape(&[1, rows, heads, dim])?
            .transpose_axes(&[0, 2, 1, 3])?)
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
    /// `[experts, hidden]` weight of a dense BF16 router, read row by row in decode passes.
    gate_rows: Option<Array>,
    switch_gate_up: SwitchGateUp,
    switch_down: GatherQuantWeight,
    shared_gate_up: SharedGateUp,
    /// Shared-expert gate and up projections of a prompt chunk, as views of the fused weight.
    shared_prompt: [LinearWeight; 2],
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
        let mut shared_split = 0;
        let shared_gate_up = if fuse_sh {
            match LinearWeight::try_concat(&[sh_g, sh_u])? {
                Some((fused, splits)) => {
                    shared_split = splits[0];
                    SharedGateUp::Fused(fused)
                }
                None => SharedGateUp::Separate(
                    LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.gate_proj"))?,
                    LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.up_proj"))?,
                ),
            }
        } else {
            SharedGateUp::Separate(sh_g, sh_u)
        };
        let shared_prompt = match &shared_gate_up {
            SharedGateUp::Fused(fused) => [
                fused.rows(0, shared_split)?,
                fused.rows(shared_split, 2 * shared_split)?,
            ],
            SharedGateUp::Separate(..) => [
                LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.gate_proj"))?,
                LinearWeight::load(weights, config, &format!("{prefix}.shared_expert.up_proj"))?,
            ],
        };
        let gate = LinearWeight::load(weights, config, &format!("{prefix}.gate"))?;
        let gate_rows = match &gate {
            LinearWeight::Dense { .. } => {
                let weight = take_weight(weights, &format!("{prefix}.gate.weight"))?;
                (weight.dtype() == Dtype::Bfloat16).then_some(weight)
            }
            LinearWeight::Quantized { .. } => None,
        };
        Ok(Self {
            gate,
            gate_rows,
            switch_gate_up,
            switch_down: GatherQuantWeight::load(
                weights,
                config,
                &format!("{prefix}.switch_mlp.down_proj"),
            )?,
            shared_gate_up,
            shared_prompt,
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

enum NgramRows {
    /// Safetensors shards, loaded in GPU memory.
    Shards {
        offsets: Vec<i64>,
        shards: Vec<QuantEmbedding>,
    },
    /// Table of a GGUF file, read from the disk cache.
    File(gguf::NgramTable),
}

impl NgramRows {
    /// Rows `indices` as BF16, `[indices, row_dim]`.
    fn rows(&self, indices: &[i64], num_heads: usize, row_dim: i32) -> Result<Array> {
        let (offsets, shards) = match self {
            Self::File(table) => return table.rows(indices),
            Self::Shards { offsets, shards } => (offsets, shards),
        };
        // Fast path for T == 1 decode: just 16 single-row dequants + one concat (no zeros/scatter).
        if indices.len() == num_heads {
            let mut rows = Vec::with_capacity(num_heads);
            for &global_idx in indices {
                let shard_idx = offsets
                    .partition_point(|&off| off <= global_idx)
                    .saturating_sub(1);
                let local_idx = (global_idx - offsets[shard_idx]) as i32;
                let idx_arr = Array::from_slice(&[local_idx], &[1]);
                let row = shards[shard_idx]
                    .take_dequant(&idx_arr)?
                    .as_dtype(Dtype::Bfloat16)?;
                rows.push(row);
            }
            Ok(ops::concatenate(&rows, 0)?)
        } else {
            let mut by_shard: HashMap<usize, (Vec<i32>, Vec<i32>)> = HashMap::new();
            for (flat_pos, &global_idx) in indices.iter().enumerate() {
                let shard_idx = offsets
                    .partition_point(|&off| off <= global_idx)
                    .saturating_sub(1);
                let local_idx = (global_idx - offsets[shard_idx]) as i32;
                let entry = by_shard.entry(shard_idx).or_default();
                entry.0.push(flat_pos as i32);
                entry.1.push(local_idx);
            }
            let total_rows = indices.len() as i32;
            let mut gathered = ops::zeros_dtype(&[total_rows, row_dim], Dtype::Bfloat16)?;
            for (shard_idx, (positions_vec, local_vec)) in by_shard {
                let local_arr = Array::from_slice(&local_vec, &[local_vec.len() as i32]);
                let vals = shards[shard_idx]
                    .take_dequant(&local_arr)?
                    .as_dtype(Dtype::Bfloat16)?;
                let pos_arr = Array::from_slice(&positions_vec, &[positions_vec.len() as i32]);
                let mut idx_col = pos_arr.reshape(&[positions_vec.len() as i32, 1])?;
                idx_col = ops::broadcast_to(&idx_col, &[positions_vec.len() as i32, row_dim])?;
                gathered = ops::indexing::put_along_axis(&gathered, &idx_col, &vals, 0)?;
            }
            Ok(gathered)
        }
    }
}

struct PleWeights {
    layer_idx: usize,
    table: NgramRows,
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

/// A depthwise convolution as MLX lays it out, `(channels, kernel, 1)`. Some conversions keep
/// the PyTorch order `(channels, 1, kernel)`; MLX's own loader turns those around too.
fn take_conv_weight(weights: &HashMap<String, Array>, key: &str) -> Result<Array> {
    let weight = take_weight(weights, key)?;
    match weight.shape() {
        [_, 1, kernel] if *kernel > 1 => Ok(weight.transpose_axes(&[0, 2, 1])?.contiguous()?),
        _ => Ok(weight),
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
    delta_prefill: fast::MetalKernel,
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
            delta_prefill: make(
                "qwen4_delta_prefill",
                &["q", "k", "v", "g", "beta", "state_in"],
                &["y", "state_out"],
                include_str!("prefill.metal"),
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
    exact: ExactKernels,
    /// `1 / theta^(2i / rope_dims)`, rounded by the same GPU ops as the reference.
    inv_freq: Array,
    embed_tokens: QuantEmbedding,
    layers: Vec<DecoderLayerWeights>,
    ple: Option<PleWeights>,
    final_mixer: HyperConnWeights,
    lm_head: LinearWeight,
    mtp: Option<MtpWeights>,
    /// `1 / hc_count`.
    inv_hc_bf16: Array,
}

impl Qwen4Model {
    fn load(path: &Path) -> Result<Self> {
        let (config, weights, ngrams) = if gguf::is_gguf(path) {
            let checkpoint = gguf::load(path)?;
            (checkpoint.config, checkpoint.weights, checkpoint.ngrams)
        } else {
            let config = Qwen4Config::from_dir(path)?;
            exact::check_layout(&config.text)?;
            (config, Self::read_safetensors(path)?, None)
        };
        Self::bind(config, weights, ngrams)
    }

    fn bind(
        config: Qwen4Config,
        mut weights: HashMap<String, Array>,
        ngrams: Option<gguf::NgramTable>,
    ) -> Result<Self> {
        let kernels = Qwen4Kernels::new()?;
        let exact = ExactKernels::new()?;
        let rope_dims = config.rope_dims();
        let exponents = ops::arange::<_, i32>(0, rope_dims, 2)?
            .as_dtype(Dtype::Float32)?
            .divide(Array::from_f32(rope_dims as f32))?;
        let inv_freq = Array::from_f32(1.0)
            .divide(Array::from_f32(config.text.rope_theta).power(exponents)?)?;
        eval([&inv_freq])?;
        let tensor_count = weights.len();
        // Safetensors are read on first use. Left alone, that is one tensor at a time during
        // the first prompt; asked for together, the disk serves them in parallel.
        async_eval(weights.values())?;

        let embed_tokens =
            QuantEmbedding::load(&weights, &config, "language_model.model.embed_tokens")?;
        let ple = Self::build_ple_weights(&config, &weights, ngrams)?;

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
        eval([&inv_hc_bf16])?;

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
            exact,
            inv_freq,
            embed_tokens,
            layers,
            ple,
            final_mixer,
            lm_head,
            mtp,
            inv_hc_bf16,
        })
    }

    fn read_safetensors(model_dir: &Path) -> Result<HashMap<String, Array>> {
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
        Ok(weights)
    }

    fn build_ple_weights(
        config: &Qwen4Config,
        weights: &HashMap<String, Array>,
        ngrams: Option<gguf::NgramTable>,
    ) -> Result<Option<PleWeights>> {
        let Some(&ple_id_1based) = config.text.ple_layer_ids.first() else {
            return Ok(None);
        };
        let layer_idx = ple_id_1based.saturating_sub(1);
        let p = format!("language_model.model.layers.{layer_idx}.ple");
        let base = format!("{p}.ple_embedding");
        let mult_key = format!("{base}.layer_multipliers");
        if ngrams.is_none() && !weights.contains_key(&mult_key) {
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

        let (table, multipliers, head_vocab_sizes, head_offsets) = match ngrams {
            Some(mut table) => {
                let multipliers = std::mem::take(&mut table.multipliers);
                let vocab_sizes = std::mem::take(&mut table.head_vocab_sizes);
                let offsets = std::mem::take(&mut table.head_offsets);
                (NgramRows::File(table), multipliers, vocab_sizes, offsets)
            }
            None => {
                let parts = config.text.split_ngram_parts;
                let mut offsets = vec![0i64];
                let mut shards = Vec::with_capacity(parts);
                let mut running = 0i64;
                for s in 0..parts {
                    let prefix = format!("{base}.ngram_embedding.shards.{s}");
                    let emb = QuantEmbedding::load(weights, config, &prefix)?;
                    running += emb.weight.shape()[0] as i64;
                    offsets.push(running);
                    shards.push(emb);
                }
                (
                    NgramRows::Shards { offsets, shards },
                    read_i64_vec(&mult_key)?,
                    read_i64_vec(&format!("{base}.ngram_heads_vocab_sizes"))?,
                    read_i64_vec(&format!("{base}.ngram_heads_offsets"))?,
                )
            }
        };

        let h = config.text.hidden_size as i32;
        let conv_dilation = config.text.ngram_size as i32;
        let short_conv_state_len =
            config.text.ple_conv_kernel_size.saturating_sub(1) * config.text.ngram_size;

        Ok(Some(PleWeights {
            layer_idx,
            table,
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
            conv1d_weight: take_conv_weight(weights, &format!("{p}.conv1d.weight"))?,
        }))
    }

    /// Hyper-connection stream mixer (`Qwen4ExpGatedResidual`) of `[1, T, 8192]`, after the
    /// previous block's pending `(branch, inj_w)` residual write.
    /// Returns `(written_stream, mixed, inj_w)`.
    #[inline]
    fn hyper_connection(
        &self,
        stream: &Array,
        write: Option<(&Array, &Array)>,
        w: &HyperConnWeights,
    ) -> Result<(Array, Array, Option<Array>)> {
        let (down, up, inject) = w.quantized()?;
        if stream.shape()[1] <= MAX_DECODE_ROWS {
            return self
                .exact
                .hc_decode(stream, write, &w.norm_weight, down, up, inject);
        }
        let (written, normed) = self.exact.hc_prefill_norm(stream, write, &w.norm_weight)?;
        let act = fused_hc_down_silu(&w.down.forward_prompt(&normed)?, &self.inv_hc_bf16)?;
        let up = w.up.forward_prompt(&act)?;
        match inject {
            Some(inject) => {
                let (mixed, inj_w) = self.exact.hc_tail_inject(&up, &normed, inject)?;
                Ok((written, mixed, Some(inj_w)))
            }
            None => Ok((written, fused_hc_mix(&up, &normed, &self.inv_hc_bf16)?, None)),
        }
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
        prompt: bool,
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
        let row_dim = (self.config.text.ple_embed_dim / num_heads) as i32;
        let embeddings = ple
            .table
            .rows(&flat_indices, num_heads, row_dim)?
            .reshape(&[1, t as i32, self.config.text.ple_embed_dim as i32])?;

        // 3) Gated PLE projection + dilated short causal conv1d, every step rounded to BF16.
        let project = |w: &LinearWeight| {
            if prompt {
                w.forward_prompt(&embeddings)
            } else {
                w.forward(&embeddings)
            }
        };
        let keys = ple
            .norm_key
            .forward(&project(&ple.key_proj)?, eps)?
            .reshape(&[1, t as i32, hc, h])?;
        let values = project(&ple.value_proj)?;
        let queries = ple
            .norm_query
            .forward(hidden_states, eps)?
            .reshape(&[1, t as i32, hc, h])?;

        let dtype = hidden_states.dtype();
        let sqrt_h = Array::from_f32((h as f32).sqrt()).as_dtype(dtype)?;
        let floor = Array::from_f32(1e-6).as_dtype(dtype)?;
        let gate = keys
            .multiply(queries)?
            .sum_axis(-1, true)?
            .divide(sqrt_h)?;
        let gate = ops::sign(&gate)?.multiply(ops::maximum(gate.abs()?, floor)?.sqrt()?)?;
        let gated_values = ops::sigmoid(gate)?
            .multiply(values.reshape(&[1, t as i32, 1, h])?)?
            .reshape(&[1, t as i32, hc * h])?;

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
        if t == 1 {
            let step = self.linear_step(&w.project_rows(x)?, w, &conv_state, &ssm_state)?;
            let out = w.out_proj.forward(&step.out)?;
            return Ok(((step.conv_state, step.states), out));
        }

        let [qkv, z, a, b] = w.project_prompt(x)?;
        if t <= MAX_DECODE_ROWS {
            let proj = ops::concatenate(&[qkv, z, a, b], -1)?;
            let step = self.linear_step(&proj, w, &conv_state, &ssm_state)?;
            let out = w.out_proj.forward_prompt(&step.out)?;
            return Ok(((step.conv_state, step.states.index((-1.., .., .., ..))), out));
        }

        let [q, k, v, next_conv] =
            self.exact.gdn_prework(&qkv, &conv_state, &w.conv1d_weight)?;
        let [g, beta] = self.exact.gdn_gates(&a, &b, &w.a_log, &w.dt_bias)?;

        let [y, next_ssm] = if t >= exact::PIPELINED_MIN_ROWS {
            self.exact.gdn_pipelined([&q, &k, &v], [&g, &beta], &ssm_state)?
        } else {
            self.short_chunk_recurrence([&q, &k, &v], [&g, &beta], &ssm_state)?
        };

        let gated = self.exact.gdn_norm_gate(&y, &z, &w.norm_weight)?;
        let out = w.out_proj.forward_prompt(&gated)?;
        Ok(((next_conv, next_ssm), out))
    }

    /// Recurrence of a prompt chunk below [`exact::PIPELINED_MIN_ROWS`]: `(y, next_state)`.
    fn short_chunk_recurrence(
        &self,
        [q, k, v]: [&Array; 3],
        [g, beta]: [&Array; 2],
        state: &Array,
    ) -> Result<[Array; 2]> {
        let outputs = [
            fast::MetalKernelOutput {
                shape: v.shape().to_vec(),
                dtype: v.dtype(),
            },
            fast::MetalKernelOutput {
                shape: state.shape().to_vec(),
                dtype: Dtype::Float32,
            },
        ];
        // SAFETY: dimensions match prefill.metal (Hk=16, Hv=32, Dk=Dv=128).
        unsafe {
            self.kernels.delta_prefill.apply(
                &[q, k, v, g, beta, state],
                &outputs,
                (32, 16, 32),
                (32, 1, 1),
                Default::default(),
            )
        }
        .map_err(|e| anyhow!("delta_prefill kernel: {e}"))?
        .try_into()
        .map_err(|_| anyhow!("delta_prefill kernel: unexpected output count"))
    }

    #[inline]
    fn linear_step(
        &self,
        proj: &Array,
        w: &LinearAttnWeights,
        conv_state: &Array,
        ssm_state: &Array,
    ) -> Result<exact::GdnStep> {
        self.exact.gdn_step(
            proj,
            conv_state,
            ssm_state,
            [&w.conv1d_weight, &w.a_log, &w.dt_bias, &w.norm_weight],
        )
    }

    /// DeltaNet verification pass for `T = K + 1`: each row gets the bits of a one-token
    /// decode step. Returns `(prev_conv [1, 3, 8192], proj [1, T, 12352],
    /// ssm_snaps [T, 32, 128, 128], out [1, T, 2048])`.
    #[inline]
    fn linear_attention_verify(
        &self,
        x: &Array,
        w: &LinearAttnWeights,
        conv_state: Array,
        ssm_state: Array,
    ) -> Result<(Array, Array, Array, Array)> {
        let proj = w.project_rows(x)?;
        let step = self.linear_step(&proj, w, &conv_state, &ssm_state)?;
        let out = w.out_proj.forward(&step.out)?;
        Ok((conv_state, proj, step.states, out))
    }

    /// 10x Full Attention + QSA Sparse Indexer layers (`Qwen4ExpAttention`).
    ///
    /// `prompt` marks a multi-token prompt chunk; otherwise every row gets the bits of a
    /// one-token step over its own prefix.
    #[inline]
    fn full_attention(
        &self,
        x: &Array,
        w: &FullAttnWeights,
        layer_state: &mut LayerState,
        prompt: bool,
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

        let text = &self.config.text;
        let t = x.shape()[1];
        let prompt = prompt && t > 1;
        let n_heads = text.num_attention_heads as i32;
        let n_kv = text.num_key_value_heads as i32;
        let head_dim = text.head_dim as i32;
        let eps = text.rms_norm_eps;
        let past = *offset;
        let key_len = past + t;

        let (q_proj_out, k_proj_out, v_proj_out, idx_qk_out) = w.project_inputs(x, prompt)?;
        let qg = q_proj_out
            .reshape(&[t, n_heads, head_dim * 2])?
            .split_equal(2, -1)?;
        let q = self
            .exact
            .rope(&w.q_norm.forward(&qg[0], eps)?, past, 1, &self.inv_freq)?;
        let k_raw = k_proj_out.reshape(&[t, n_kv, head_dim])?;
        let k_new = self
            .exact
            .rope(&w.k_norm.forward(&k_raw, eps)?, past, 1, &self.inv_freq)?;
        let v_new = v_proj_out
            .reshape(&[1, t, n_kv, head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        for (cache, fresh) in [(&mut *cached_k, &k_new), (&mut *cached_v, &v_new)] {
            ensure_seq(
                cache,
                key_len,
                past,
                2,
                |cap| vec![1, n_kv, cap, head_dim],
                fresh.dtype(),
            )?;
            cache
                .as_mut()
                .unwrap()
                .try_index_mut((.., .., past..key_len, ..), fresh)?;
        }
        let k_all = cached_k.as_ref().unwrap().index((.., .., ..key_len, ..));
        let v_all = cached_v.as_ref().unwrap().index((.., .., ..key_len, ..));

        let idx_nh = text.indexer_n_heads as i32;
        let idx_hd = text.indexer_head_dim as i32;
        let ratio = text.indexer_compress_ratio as i32;
        let block_topk = (text.indexer_budget / text.indexer_compress_ratio) as i32;

        let idx_qk = idx_qk_out.reshape(&[t, -1, idx_hd])?;
        let idx_k_raw = idx_qk.index((.., idx_nh.., ..)).reshape(&[1, t, idx_hd])?;
        ensure_seq(
            cached_idx_k,
            key_len,
            past,
            1,
            |cap| vec![1, cap, idx_hd],
            idx_k_raw.dtype(),
        )?;
        let index_keys = cached_idx_k.as_mut().unwrap();
        index_keys.try_index_mut((.., past..key_len, ..), &idx_k_raw)?;

        let blocks = key_len / ratio;
        let scale = (head_dim as f32).sqrt().recip();
        let attn_out = if blocks <= block_topk {
            self.dense_attention(&q, &k_all, &v_all, scale, past, prompt)?
        } else {
            let idx_q = self.exact.rope(
                &w.index_q_norm.forward(&idx_qk.index((.., ..idx_nh, ..)), eps)?,
                past,
                1,
                &self.inv_freq,
            )?;
            if blocks > *cached_blocks {
                let first = *cached_blocks;
                let count = blocks - first;
                let pooled = index_keys
                    .index((.., first * ratio..blocks * ratio, ..))
                    .reshape(&[count, 1, ratio, idx_hd])?
                    .as_dtype(Dtype::Float32)?
                    .mean_axis(2, false)?
                    .as_dtype(idx_k_raw.dtype())?;
                // A block sits at the position of its first token.
                let rot = self.exact.rope(
                    &w.index_k_norm.forward(&pooled, eps)?,
                    first * ratio,
                    ratio,
                    &self.inv_freq,
                )?;
                ensure_seq(
                    pooled_rot,
                    blocks,
                    first,
                    2,
                    |cap| vec![1, 1, cap, idx_hd],
                    rot.dtype(),
                )?;
                pooled_rot
                    .as_mut()
                    .unwrap()
                    .try_index_mut((.., .., first..blocks, ..), &rot)?;
                *cached_blocks = blocks;
            }
            let pooled = pooled_rot
                .as_ref()
                .unwrap()
                .index((0, .., ..blocks, ..))
                .as_dtype(Dtype::Float32)?;
            let sparse = SparseSelection {
                index_queries: &idx_q,
                pooled: &pooled,
                ratio,
                block_topk,
            };
            if prompt && t < exact::QSA_GATHERED_MIN_ROWS {
                sparse.masked_rows(&q, &k_all, &v_all, scale)?
            } else if prompt {
                // Rows that see at most the block budget select every visible block.
                let mut dense_rows = ((block_topk + 1) * ratio - 1 - past).clamp(0, t);
                // The reference never sends a single row to the sparse path.
                if t - dense_rows == 1 {
                    dense_rows -= 1;
                }
                let mut parts = Vec::with_capacity(2);
                if dense_rows > 0 {
                    let visible = past + dense_rows;
                    parts.push(self.dense_attention(
                        &q.index((.., .., ..dense_rows, ..)),
                        &k_all.index((.., .., ..visible, ..)),
                        &v_all.index((.., .., ..visible, ..)),
                        scale,
                        past,
                        true,
                    )?);
                }
                if dense_rows < t {
                    parts.push(sparse.prompt_rows(&self.exact, &q, &k_all, &v_all, dense_rows)?);
                }
                ops::concatenate(&parts, 2)?
            } else {
                let mut rows = Vec::with_capacity(t as usize);
                for row in 0..t {
                    rows.push(sparse.decode_row(&self.exact, &q, &k_all, &v_all, scale, row)?);
                }
                ops::concatenate(&rows, 2)?
            }
        };

        *offset = key_len;

        let width = n_heads * head_dim;
        let out_flat = attn_out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, t, width])?;
        let gate = ops::sigmoid(qg[1].reshape(&[1, t, width])?)?;
        let gated = out_flat.multiply(&gate)?;
        if prompt {
            w.o_proj.forward_prompt(&gated)
        } else {
            w.o_proj.forward(&gated)
        }
    }

    /// Causal attention of `q` `[1, H, T, D]` over every cached key.
    fn dense_attention(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        past: i32,
        prompt: bool,
    ) -> Result<Array> {
        let t = q.shape()[2];
        if t == 1 {
            return Ok(fast::scaled_dot_product_attention(q, k, v, scale, None, None)?);
        }
        if prompt || sdpa_rows_share_a_plan(past + 1, past + t) {
            return Ok(fast::scaled_dot_product_attention(
                q,
                k,
                v,
                scale,
                Some(fast::ScaledDotProductAttentionMask::Causal),
                None,
            )?);
        }
        let rows = (0..t)
            .map(|row| {
                let visible = past + row + 1;
                fast::scaled_dot_product_attention(
                    q.index((.., .., row..row + 1, ..)),
                    k.index((.., .., ..visible, ..)),
                    v.index((.., .., ..visible, ..)),
                    scale,
                    None,
                    None,
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(ops::concatenate(&rows, 2)?)
    }

    /// 40x 256-expert Top-8 MoE + Shared Expert (`Qwen4ExpSparseMoeBlock`).
    #[inline]
    ///
    /// `prompt` marks a multi-token prompt chunk, whose router and shared expert run as one
    /// matrix product; otherwise every row gets the bits of a one-token step.
    fn moe_block(&self, x: &Array, w: &MoeWeights, prompt: bool) -> Result<Array> {
        let h = self.config.text.hidden_size as i32;
        let topk = self.config.text.num_experts_per_tok as i32;
        let t = x.shape()[1];
        let prompt = prompt && t > 1;

        let router_logits = match &w.gate_rows {
            Some(weight) if !prompt => self.exact.router_gemv(x, weight)?,
            _ => w.gate.forward(x)?,
        };
        let (indices, scores) = if t <= MAX_ROUTER_ROWS {
            self.exact.router_topk(&router_logits, topk)?
        } else {
            let probs = ops::softmax_axis(router_logits, -1, true)?;
            let indices = ops::argpartition_axis(&probs, -topk, -1)?.index((.., .., -topk..));
            let scores = probs.take_along_axis(&indices, -1)?;
            let scores = scores.divide(scores.sum_axis(-1, true)?)?;
            (indices, scores)
        };

        // Sorted routes read each expert's weights once; the order never changes a value.
        let (expanded, routes, restore) = if indices.size() >= MOE_SORT_MIN_ROUTES {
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

        let shared_act = match &w.shared_gate_up {
            _ if prompt => {
                let [gate, up] = &w.shared_prompt;
                fused_swiglu(&gate.forward_prompt(x)?, &up.forward_prompt(x)?)?
            }
            SharedGateUp::Fused(gu) => fused_swiglu_split(&gu.forward(x)?)?,
            SharedGateUp::Separate(sg, su) => fused_swiglu(&sg.forward(x)?, &su.forward(x)?)?,
        };
        let shared = if prompt {
            w.shared_down.forward_prompt(&shared_act)?
        } else {
            w.shared_down.forward(&shared_act)?
        };
        let shared_gate = w.shared_expert_gate.forward(x)?;

        if let Some(order) = restore
            .as_ref()
            .filter(|_| prompt && t >= exact::SORTED_SUM_MIN_ROWS)
        {
            return self.exact.moe_combine_sorted(
                &projected,
                &order.as_dtype(Dtype::Uint32)?,
                &scores,
                &shared,
                &shared_gate,
            );
        }
        let projected = match restore {
            Some(order) => projected.reshape(&[-1, h])?.take_axis(order, 0)?,
            None => projected,
        };
        self.exact.moe_combine(
            &projected.reshape(&[t, topk, h])?,
            &scores,
            &shared,
            &shared_gate,
        )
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
                let (ple_out, _) = self.ple_layer(&hidden, token_ids, ple, cache, token_ids.len() > 1)?;
                hidden = hidden.add(ple_out)?;
            }

            let (mixed, inj_w) = match pending.take() {
                Some((br, iw)) => {
                    let (nh, m, niw) =
                        self.hyper_connection(&hidden, Some((&br, &iw)), &layer.attn_hc)?;
                    hidden = nh;
                    (m, niw)
                }
                None => {
                    let (_, m, niw) = self.hyper_connection(&hidden, None, &layer.attn_hc)?;
                    (m, niw)
                }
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
                    self.full_attention(&mixed, fw, state, true)?
                }
                _ => anyhow::bail!("layer {i} weight/cache mismatch"),
            };

            let (nh, mixed_mlp, inj_mlp) = self.hyper_connection(
                &hidden,
                Some((&attn_branch, inj_w.as_ref().unwrap())),
                &layer.mlp_hc,
            )?;
            hidden = nh;
            let mlp_branch = self.moe_block(&mixed_mlp, &layer.mlp, true)?;
            pending = Some((mlp_branch, inj_mlp.unwrap()));
        }

        if !compute_logits {
            return Ok(None);
        }

        let (final_hidden, _) = match pending.take() {
            Some((br, iw)) => {
                let (nh, fh, _) =
                    self.hyper_connection(&hidden, Some((&br, &iw)), &self.final_mixer)?;
                hidden = nh;
                (fh, None)
            }
            None => {
                let (_, fh, inj) = self.hyper_connection(&hidden, None, &self.final_mixer)?;
                (fh, inj)
            }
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
                let (ple_out, _) = self.ple_layer(&hidden, token_ids, ple, cache, token_ids.len() > 1)?;
                hidden = hidden.add(ple_out)?;
            }

            let (mixed, inj_w) = match pending.take() {
                Some((br, iw)) => {
                    let (nh, m, niw) =
                        self.hyper_connection(&hidden, Some((&br, &iw)), &layer.attn_hc)?;
                    hidden = nh;
                    (m, niw)
                }
                None => {
                    let (_, m, niw) = self.hyper_connection(&hidden, None, &layer.attn_hc)?;
                    (m, niw)
                }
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
                    self.full_attention(&mixed, fw, state, true)?
                }
                _ => anyhow::bail!("layer {i} weight/cache mismatch"),
            };

            let (nh, mixed_mlp, inj_mlp) = self.hyper_connection(
                &hidden,
                Some((&attn_branch, inj_w.as_ref().unwrap())),
                &layer.mlp_hc,
            )?;
            hidden = nh;
            let mlp_branch = self.moe_block(&mixed_mlp, &layer.mlp, true)?;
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
                let (nh, fh, _) =
                    self.hyper_connection(&hidden, Some((&br, &iw)), &self.final_mixer)?;
                hidden = nh;
                (fh, None)
            }
            None => {
                let (_, fh, inj) = self.hyper_connection(&hidden, None, &self.final_mixer)?;
                (fh, inj)
            }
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
                let (ple_out, conv_in) = self.ple_layer(&hidden, token_ids, ple, cache, false)?;
                ple_conv_in = Some(conv_in);
                hidden = hidden.add(ple_out)?;
            }

            let (mixed, inj_w) = match pending.take() {
                Some((br, iw)) => {
                    let (nh, m, niw) =
                        self.hyper_connection(&hidden, Some((&br, &iw)), &layer.attn_hc)?;
                    hidden = nh;
                    (m, niw)
                }
                None => {
                    let (_, m, niw) = self.hyper_connection(&hidden, None, &layer.attn_hc)?;
                    (m, niw)
                }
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
                    self.full_attention(&mixed, fw, state, false)?
                }
                _ => anyhow::bail!("layer {i} weight/cache mismatch"),
            };

            let (nh, mixed_mlp, inj_mlp) = self.hyper_connection(
                &hidden,
                Some((&attn_branch, inj_w.as_ref().unwrap())),
                &layer.mlp_hc,
            )?;
            hidden = nh;
            let mlp_branch = self.moe_block(&mixed_mlp, &layer.mlp, false)?;
            if (i + 1).is_multiple_of(VERIFY_DISPATCH_LAYERS) {
                async_eval([&mlp_branch])?;
            }
            pending = Some((mlp_branch, inj_mlp.unwrap()));
        }

        let (final_hidden, _) = match pending.take() {
            Some((br, iw)) => {
                let (nh, fh, _) =
                    self.hyper_connection(&hidden, Some((&br, &iw)), &self.final_mixer)?;
                hidden = nh;
                (fh, None)
            }
            None => {
                let (_, fh, inj) = self.hyper_connection(&hidden, None, &self.final_mixer)?;
                (fh, inj)
            }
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

        let (_, mixed, inj_w) = self.hyper_connection(&fused, None, &mtp.layer.attn_hc)?;
        let attn_branch = match &mtp.layer.attn {
            AttnWeights::Full(fw) => self.full_attention(&mixed, fw, mtp_state, false)?,
            _ => anyhow::bail!("MTP layer expects full attention"),
        };
        let (hidden, mixed_mlp, inj_mlp) =
            self.hyper_connection(&fused, Some((&attn_branch, inj_w.as_ref().unwrap())), &mtp.layer.mlp_hc)?;
        let mlp_branch = self.moe_block(&mixed_mlp, &mtp.layer.mlp, false)?;

        if !compute_logits {
            let out_hidden =
                Self::inject_residual(&hidden, &mlp_branch, inj_mlp.as_ref().unwrap(), hc, h)?;
            return Ok((None, out_hidden));
        }

        let (out_hidden, final_hidden, _) =
            self.hyper_connection(&hidden, Some((&mlp_branch, inj_mlp.as_ref().unwrap())), &mtp.final_mixer)?;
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
                let (_, mut br, iw) = self.hyper_connection(&cur, None, &self.layers[0].attn_hc)?;
                let mut prev_iw = iw.unwrap();
                for l in &self.layers {
                    let (nh, m1, i1) = self.hyper_connection(&cur, Some((&br, &prev_iw)), &l.mlp_hc)?;
                    cur = nh;
                    let (nh2, m2, i2) = self.hyper_connection(&cur, Some((&m1, i1.as_ref().unwrap())), &l.attn_hc)?;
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
                    cur = self.moe_block(&cur, &l.mlp, false)?;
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
                        cur = self.full_attention(&cur, fw, &mut st, false)?;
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

/// Probability the drafter gives its own greedy token.
fn draft_confidence(logits: &Array) -> Result<Array> {
    let flat = logits.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
    Ok(ops::softmax_axis(flat, -1, true)?.max(false)?)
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

/// Whether this engine runs the model in `path`. Every GGUF file comes here: no other engine
/// reads that format, and the loader names the family it refuses.
pub fn is_qwen4_moe(path: &Path) -> bool {
    gguf::is_gguf(path) || is_qwen4_moe_dir(path)
}

fn is_qwen4_moe_dir(model_dir: &Path) -> bool {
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
                let tokenizer = match Qwen4Tokenizer::from_path(&path) {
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
                            // MLX keeps freed buffers for reuse. They help within one answer, but
                            // their sizes follow the prompt length and rarely fit the next one:
                            // kept, they grew the engine by about 400 MB per request.
                            if let Err(e) = memory::clear_cache() {
                                tracing::error!("Could not release the freed GPU buffers: {e}");
                            }
                        }
                        Qwen4Command::Shutdown => break,
                    }
                }

                // MLX keeps freed buffers for reuse: hand them back to macOS.
                drop(prefix_pool);
                drop(model);
                if let Err(e) = memory::clear_cache() {
                    tracing::error!("Could not release the model memory: {e}");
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

/// End of the system prompt, where a checkpoint lets other conversations reuse it.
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
        let sys_end = tokenizer.render_context_tokens(&messages[..1]).len();
        if sys_end >= 16 && sys_end < full_len {
            bounds.push(sys_end);
        }
    }
    bounds
}

/// Expert routes are sorted from this many on.
const MOE_SORT_MIN_ROUTES: usize = 64;

/// Layers encoded before a verify pass is handed to the GPU, so it starts while the CPU
/// still builds the rest. Scheduling only: no output bit depends on it.
const VERIFY_DISPATCH_LAYERS: usize = 10;

/// A further draft joins the verify pass only when the whole chain is at least this likely:
/// below it, the extra row costs more than the tokens it saves.
const MIN_DRAFT_CHAIN_PROBABILITY: f32 = 0.5;

/// Prompt passes never cross a multiple of this many tokens.
const PREFILL_BLOCK: usize = 4096;

/// Ends of the prefill passes after `pos`, in order.
///
/// BF16 rounding makes the greedy text depend on how the prompt is split, so the split is
/// part of the contract: the cached prefixes, then the start of the generation prompt, then
/// the last token alone, which is the only one to produce logits.
fn prefill_stops(
    boundaries: &[usize],
    generation_start: Option<usize>,
    pos: usize,
    len: usize,
) -> Vec<usize> {
    let mut stops: Vec<usize> = boundaries
        .iter()
        .copied()
        .chain(generation_start)
        .chain([len.saturating_sub(1), len])
        .filter(|&stop| stop > pos && stop <= len)
        .collect();
    stops.sort_unstable();
    stops.dedup();
    stops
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
    // Verify passes of five rows or more round differently from one-token decoding.
    let draft_k: usize = std::env::var("VELOX_MTP_K")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 3);

    // 1) Restore longest matching cached prefix (system prompt or prior turn).
    let (mut pos, mut cache) = match prefix_pool.best_match(&prompt_ids) {
        Some((matched, cached)) => {
            tracing::debug!("Qwen4 prefix cache HIT: {matched}/{prompt_count} tokens skipped");
            (matched, cached)
        }
        None => (0, Qwen4Cache::new(&model.config, model.ple.as_ref())?),
    };

    if std::env::var("VELOX_DUMP_PROMPT").as_deref() == Ok("1") {
        let dump = prompt_ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let _ = std::fs::write("/tmp/velox-prompt-ids.txt", dump);
    }

    // 2) Chunked prefill with checkpoint saves at system/turn boundaries.
    let chunk: usize = std::env::var("VELOX_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(PREFILL_BLOCK)
        .max(1);
    let boundaries = compute_qwen4_boundaries(tokenizer, &request.messages, prompt_ids.len());
    // The next turn repeats this prompt up to the assistant header, so that is the checkpoint
    // it resumes from.
    let generation_start = tokenizer.generation_prompt_start(&prompt_ids);
    let stop_points = prefill_stops(
        &boundaries,
        generation_start,
        pos,
        prompt_ids.len(),
    );

    let mut logits_opt: Option<Array> = None;
    for target in stop_points {
        while pos < target {
            let end = (pos + chunk)
                .min(target)
                .min((pos / PREFILL_BLOCK + 1) * PREFILL_BLOCK);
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
        if boundaries.contains(&target) || generation_start == Some(target) {
            prefix_pool.store(prompt_ids[..target].to_vec(), cache.clone());
        }
    }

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
                        let mut confidences = vec![draft_confidence(&d1_logits)?];

                        for _ in 1..k {
                            let (dj_logits_opt, dj_h) = model.forward_mtp_arr(
                                mtp,
                                &d_tok_arr,
                                &d_h,
                                &mut cache.mtp_state,
                                true,
                            )?;
                            let dj_logits = dj_logits_opt
                                .ok_or_else(|| anyhow!("MTP draft produced no logits"))?;
                            confidences.push(draft_confidence(&dj_logits)?);
                            d_tok_arr =
                                ops::indexing::argmax(&dj_logits, false)?.reshape(&[1, 1])?;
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
                            let mut to_eval = Vec::with_capacity(6 + confidences.len());
                            to_eval.push(&all_drafts_u32);
                            to_eval.extend(confidences.iter());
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
                        let mut chain = 1.0f32;
                        for (&id, confidence) in
                            all_drafts_u32.as_slice::<u32>().iter().zip(&confidences)
                        {
                            chain *= confidence.item_cast::<f32>();
                            if !draft_ids.is_empty() && chain < MIN_DRAFT_CHAIN_PROBABILITY {
                                break;
                            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolutions_saved_in_pytorch_order_are_turned_around() {
        let torch = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 1, 4]);
        let mlx = torch.reshape(&[2, 4, 1]).unwrap();
        let weights = HashMap::from([("torch".to_string(), torch), ("mlx".to_string(), mlx.clone())]);
        let turned = take_conv_weight(&weights, "torch").unwrap();
        assert_eq!(turned.shape(), &[2, 4, 1]);
        assert_eq!(turned.as_slice::<f32>(), mlx.as_slice::<f32>());
        assert_eq!(take_conv_weight(&weights, "mlx").unwrap().shape(), &[2, 4, 1]);
    }

    #[test]
    fn prompt_stops_before_the_generation_header_and_the_last_token() {
        assert_eq!(prefill_stops(&[], Some(46), 0, 50), [46, 49, 50]);
        assert_eq!(prefill_stops(&[20], Some(46), 20, 50), [46, 49, 50]);
        assert_eq!(prefill_stops(&[49], None, 0, 50), [49, 50]);
    }

    #[test]
    fn attention_rows_split_where_mlx_changes_its_kernel() {
        assert!(sdpa_rows_share_a_plan(50, 52));
        assert!(sdpa_rows_share_a_plan(1021, 1023));
        assert!(!sdpa_rows_share_a_plan(1022, 1024));
        assert!(!sdpa_rows_share_a_plan(1024, 1026));
        assert!(sdpa_rows_share_a_plan(1025, 1027));
        assert!(!sdpa_rows_share_a_plan(50, 58));
    }

    /// Compares a GGUF file with a safetensors checkpoint of the same base model, tensor by
    /// tensor. `VELOX_TEST_GGUF=… VELOX_TEST_QWEN4_DIR=… cargo test --release --features mlx
    /// gguf_matches -- --ignored --nocapture`
    #[test]
    #[ignore = "needs two 35 GB checkpoints"]
    fn gguf_matches_the_original_layout() {
        let path = |name: &str| PathBuf::from(std::env::var(name).expect(name));
        let (file, dir) = (path("VELOX_TEST_GGUF"), path("VELOX_TEST_QWEN4_DIR"));
        let checkpoint = gguf::load(&file).unwrap();
        let reference_config = Qwen4Config::from_dir(&dir).unwrap();
        let mut reference = Qwen4Model::read_safetensors(&dir).unwrap();

        let mut text = checkpoint.config.text.clone();
        text.split_ngram_parts = reference_config.text.split_ngram_parts;
        assert_eq!(format!("{text:?}"), format!("{:?}", reference_config.text));

        let (ours, theirs) = (
            Qwen4Tokenizer::from_path(&file).unwrap(),
            Qwen4Tokenizer::from_path(&dir).unwrap(),
        );
        let sample = "L'été, 3 élèves codent :\n\tfn main() { println!(\"héhé 你好 🎉\"); }";
        assert_eq!(ours.encode_ordinary(sample), theirs.encode_ordinary(sample));
        for name in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>"] {
            assert_eq!(ours.special_id(name), theirs.special_id(name), "{name}");
        }

        let dense = |weights: &HashMap<String, Array>, config: &Qwen4Config, name: &str| {
            let weight = take_weight(weights, &format!("{name}.weight")).unwrap();
            let Some(scales) = weights.get(&format!("{name}.scales")) else {
                return weight.as_dtype(Dtype::Float32).unwrap();
            };
            let quant = config.quant_for(name);
            let biases = take_weight(weights, &format!("{name}.biases")).unwrap();
            let options = ops::DequantizeOptions {
                bits: Some(quant.bits),
                group_size: Some(quant.group_size),
                ..Default::default()
            };
            ops::dequantize(&weight, scales, &biases, options)
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap()
        };
        let mut names: Vec<String> = checkpoint
            .weights
            .keys()
            .filter_map(|key| key.strip_suffix(".weight"))
            .map(String::from)
            .collect();
        names.sort();
        let mut worst = Vec::new();
        for name in &names {
            let ours = dense(&checkpoint.weights, &checkpoint.config, name);
            let theirs = dense(&reference, &reference_config, name);
            assert_eq!(ours.shape(), theirs.shape(), "{name}");
            let energy = |x: &Array| x.multiply(x).unwrap().mean(None).unwrap().item::<f32>();
            let error = energy(&ours.subtract(&theirs).unwrap()) / energy(&theirs).max(1e-12);
            worst.push((error.sqrt(), name.clone()));
            for part in ["weight", "scales", "biases"] {
                reference.remove(&format!("{name}.{part}"));
            }
        }
        for name in ["A_log", "dt_bias"] {
            for layer in (0..40).filter(|layer| layer % 4 != 3) {
                let key = format!("language_model.model.layers.{layer}.linear_attn.{name}");
                let gap = take_weight(&checkpoint.weights, &key)
                    .unwrap()
                    .subtract(reference.remove(&key).unwrap())
                    .unwrap();
                worst.push((gap.abs().unwrap().max(None).unwrap().as_dtype(Dtype::Float32).unwrap().item(), key));
            }
        }
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (error, name) in worst.iter().take(40) {
            println!("{error:.4} {name}");
        }

        let table = checkpoint.ngrams.unwrap();
        let shards = Qwen4Model::build_ple_weights(&reference_config, &{
            let mut all = Qwen4Model::read_safetensors(&dir).unwrap();
            all.retain(|key, _| key.contains(".ple."));
            all
        }, None)
        .unwrap()
        .unwrap();
        assert_eq!(table.multipliers, shards.multipliers);
        assert_eq!(table.head_offsets, shards.head_offsets);
        assert_eq!(table.head_vocab_sizes, shards.head_vocab_sizes);
        let indices: Vec<i64> = (0..64).map(|at| at * 2_500_000 + 17).collect();
        let (ours, theirs) = (
            table.rows(&indices).unwrap(),
            shards.table.rows(&indices, 16, 128).unwrap(),
        );
        let gap = ours.subtract(&theirs).unwrap().abs().unwrap().mean(None).unwrap();
        let size = theirs.abs().unwrap().mean(None).unwrap();
        let ratio: f32 = gap.divide(size).unwrap().as_dtype(Dtype::Float32).unwrap().item();
        println!("n-gram rows: {ratio:.4}; not in the GGUF file:");
        reference.retain(|key, _| !key.contains("ngram_embedding.shards"));
        println!("{:?}", reference.keys().collect::<Vec<_>>());
        assert!(ratio < 0.2);
        // Two quantizations differ by about 0.1 and a retouched layer by up to 0.4; a tensor
        // in the wrong place or order is as far as an unrelated one, near 1.4.
        assert!(worst[0].0 < 0.7, "{:?}", worst[0]);
    }
}
