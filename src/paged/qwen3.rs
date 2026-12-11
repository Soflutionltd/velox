//! Qwen3 with paged KV attention, designed for continuous batching.
//!
//! This is a fork of [`candle_transformers::models::qwen3`] with the
//! attention layer rewritten so the K/V state lives inside an external
//! [`PagedKvCache`] instead of each layer's internal `ConcatKvCache`. The
//! rest of the model (embeddings, MLP, RMSNorm, RoPE) is unchanged.
//!
//! Forward pass shape: a single batch step sees N requests packed
//! end-to-end into one `[total_tokens]` 1-D input tensor. Per-request
//! offsets and block tables tell the attention where in the page pool
//! each request's history lives, and where to write the new K/V.
//!
//! For v1 we don't use a custom Metal kernel for paged attention. Instead
//! we materialise per-request K/V tensors via `index_select` from the page
//! pool and run standard SDPA. This is correct and gives us continuous
//! batching with paged storage; a custom kernel will come in a follow-up.

use super::pages::PagedKvCache;
use anyhow::{anyhow, Context, Result};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{
    linear_b, linear_no_bias, rms_norm, Activation, Embedding, Linear, RmsNorm, VarBuilder,
};
use std::sync::Arc;

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
use super::metal_kernels::{
    batched_rope_decode, batched_scatter, flash_decode_pick_n_split, fused_qk_rmsnorm_rope_decode,
    gather_last_hidden, paged_decode_attention, paged_decode_attention_flash,
    paged_decode_attention_flash_scatter, paged_decode_attention_scatter, paged_prefill_attention,
    ScatterSlot,
};

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct Qwen3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub attention_bias: bool,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub max_window_layers: usize,
    pub tie_word_embeddings: bool,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub use_sliding_window: bool,
    pub hidden_act: Activation,
    /// MLX-quant config, present iff the checkpoint is 4-bit quantized.
    /// MLX writes this both as `quantization` and (for HF compat)
    /// `quantization_config`. Both serialize to the same shape so we
    /// just read `quantization`; HF-only checkpoints would require a
    /// manual fallback (none in the wild for MLX-quant).
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    #[serde(default, rename = "quantization_config")]
    _quantization_config_ignored: Option<serde_json::Value>,
}

/// MLX 4-bit quantization parameters (parsed from the model's
/// `config.json` `quantization_config` field, or `quantization` for
/// older mlx-community dumps).
#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
pub struct QuantConfig {
    pub bits: usize,
    pub group_size: usize,
}

impl Qwen3Config {
    /// Build a config for a Llama / Mistral checkpoint. Llama-family
    /// models don't have q_norm/k_norm, attention bias, or sliding
    /// window — those Qwen3-specific fields are zeroed and the
    /// loader skips them via `Option::None` probing.
    #[allow(clippy::too_many_arguments)]
    pub fn for_llama(
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_hidden_layers: usize,
        num_attention_heads: usize,
        head_dim: usize,
        num_key_value_heads: usize,
        max_position_embeddings: usize,
        tie_word_embeddings: bool,
        rope_theta: f64,
        rms_norm_eps: f64,
        hidden_act: Activation,
        quantization: Option<QuantConfig>,
        sliding_window: Option<usize>,
    ) -> Self {
        let use_sliding_window = sliding_window.is_some();
        Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            attention_bias: false,
            num_key_value_heads,
            max_position_embeddings,
            sliding_window,
            max_window_layers: 0,
            tie_word_embeddings,
            rope_theta,
            rms_norm_eps,
            use_sliding_window,
            hidden_act,
            quantization,
            _quantization_config_ignored: None,
        }
    }
}

/// A linear layer that may be either a regular `Linear` or a 4-bit
/// MLX-quant `QLinear`. Same forward interface either way.
#[derive(Debug)]
pub enum MaybeQLinear {
    Plain(Linear),
    Q(QLinear),
}

impl MaybeQLinear {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            MaybeQLinear::Plain(l) => Ok(l.forward(x)?),
            MaybeQLinear::Q(q) => q.forward(x),
        }
    }

    /// Fused RMSNorm + projection.  Equivalent to:
    ///
    /// ```ignore
    /// let h = rmsnorm.forward(x)?;
    /// self.forward(&h)
    /// ```
    ///
    /// but skips materialising `h` in DRAM when the fused Metal kernel
    /// is eligible (M=1 single-token decode, 4-bit quantized weights with
    /// group_size=64, K%512==0, N%8==0, no bias).  Falls back to the
    /// chained ops in every other case (prefill, plain Linear, etc.).
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    pub fn forward_fused_rmsnorm(&self, x: &Tensor, rmsnorm: &RmsNorm) -> Result<Tensor> {
        if let MaybeQLinear::Q(q) = self {
            if q.bias.is_none()
                && q.group_size == super::metal_kernels::QMV_FAST_MLX_GROUP
                && q.in_features % super::metal_kernels::QMV_FAST_MLX_BLOCK_K == 0
                && q.out_features % super::metal_kernels::QMV_FAST_MLX_ROWS_PER_TG == 0
            {
                let original_shape = x.dims().to_vec();
                let leading: usize = original_shape[..original_shape.len() - 1].iter().product();
                if leading == 1 {
                    let x2d = x.reshape((1, q.in_features))?.contiguous()?;
                    let y = super::metal_kernels::fused_rmsnorm_qmv_fast_g64(
                        &x2d,
                        rmsnorm.weight(),
                        rmsnorm.eps() as f32,
                        &q.qweight,
                        &q.scales,
                        &q.biases,
                        q.group_size,
                    )?;
                    let mut new_shape = original_shape;
                    *new_shape.last_mut().unwrap() = q.out_features;
                    return Ok(y.reshape(new_shape)?);
                }
            }
        }
        let h = rmsnorm.forward(x)?;
        self.forward(&h)
    }

    #[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
    pub fn forward_fused_rmsnorm(&self, x: &Tensor, rmsnorm: &RmsNorm) -> Result<Tensor> {
        let h = rmsnorm.forward(x)?;
        self.forward(&h)
    }
}

/// 4-bit MLX-quantized linear layer.
///
/// Storage matches MLX exactly:
///   weight  : [N, K/8]            U32 packed (8 Int4 per u32, little-endian)
///   scales  : [N, K/group_size]   activation dtype
///   biases  : [N, K/group_size]   activation dtype  (= original w_min)
///   bias    : Option<[N]>         activation dtype  (Linear's add-bias)
#[derive(Debug)]
pub struct QLinear {
    pub qweight: Tensor,
    pub scales: Tensor,
    pub biases: Tensor,
    pub bias: Option<Tensor>,
    pub group_size: usize,
    pub in_features: usize,
    pub out_features: usize,
}

impl QLinear {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // qmm_4bit expects 2D X. Flatten leading dims, restore after.
        let original_shape = x.dims().to_vec();
        let k = self.in_features;
        let leading: usize = original_shape[..original_shape.len() - 1].iter().product();
        let x2d = x.reshape((leading, k))?.contiguous()?;
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        {
            let y = super::metal_kernels::qmm_4bit(
                &x2d,
                &self.qweight,
                &self.scales,
                &self.biases,
                self.bias.as_ref(),
                self.group_size,
            )?;
            let mut new_shape = original_shape.clone();
            *new_shape.last_mut().unwrap() = self.out_features;
            return Ok(y.reshape(new_shape)?);
        }
        #[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
        {
            let _ = x2d;
            anyhow::bail!("QLinear::forward requires macOS + candle-metal feature");
        }
    }
}

/// Build a `MaybeQLinear` from a VarBuilder. If `q_cfg` is `Some` we
/// load `weight` (U32 packed), `scales`, `biases`, and optional `bias`.
/// Otherwise we fall back to `linear_b` / `linear_no_bias`.
fn maybe_qlinear(
    in_features: usize,
    out_features: usize,
    bias: bool,
    vb: VarBuilder,
    q_cfg: Option<&QuantConfig>,
) -> Result<MaybeQLinear> {
    if let Some(q) = q_cfg {
        if q.bits != 4 {
            anyhow::bail!("velox only supports 4-bit MLX quant (got bits={})", q.bits);
        }
        let g = q.group_size;
        if in_features % g != 0 {
            anyhow::bail!("QLinear: in_features {in_features} not divisible by group_size {g}");
        }
        if in_features % 8 != 0 {
            anyhow::bail!("QLinear: in_features {in_features} not multiple of 8");
        }
        let qweight = vb.get_with_hints_dtype(
            (out_features, in_features / 8),
            "weight",
            Default::default(),
            DType::U32,
        )?;
        let scales = vb.get((out_features, in_features / g), "scales")?;
        let biases = vb.get((out_features, in_features / g), "biases")?;
        let b = if bias {
            Some(vb.get(out_features, "bias")?)
        } else {
            None
        };
        Ok(MaybeQLinear::Q(QLinear {
            qweight,
            scales,
            biases,
            bias: b,
            group_size: g,
            in_features,
            out_features,
        }))
    } else if bias {
        Ok(MaybeQLinear::Plain(linear_b(
            in_features,
            out_features,
            true,
            vb,
        )?))
    } else {
        Ok(MaybeQLinear::Plain(linear_no_bias(
            in_features,
            out_features,
            vb,
        )?))
    }
}

/// One step of the batched forward pass. All requests in the batch share
/// the same `Tensor` of input ids — packed end-to-end — but each one has
/// its own seq slice, RoPE offset, and KV block table.
pub struct BatchStep<'a> {
    /// Concatenated token IDs for this batch step. Shape: `[total_tokens]`.
    pub input_ids: &'a Tensor,
    /// Per-request slice metadata, in the same order as `input_ids` packs them.
    pub seqs: &'a [SeqSlice<'a>],
}

/// One request's contribution to the current batch step.
#[derive(Debug, Clone)]
pub struct SeqSlice<'a> {
    /// Number of new tokens this step (1 for decode, prompt_len for prefill).
    pub new_tokens: usize,
    /// Where in the KV cache the FIRST new token lives (logical position).
    /// Equivalently: number of tokens already in the cache for this request.
    pub kv_offset: usize,
    /// Physical pages of this request's KV cache. Length must satisfy
    /// `block_table.len() * page_size >= kv_offset + new_tokens`.
    pub block_table: &'a [u32],
}

impl SeqSlice<'_> {
    pub fn total_kv_len(&self) -> usize {
        self.kv_offset + self.new_tokens
    }
}

/// Per-step decode metadata, computed once per forward and reused by every
/// layer's fused decode kernel.
///
/// Without this, `forward_decode_fused` rebuilds 5 small `Tensor::from_vec`
/// per layer (offsets, page_ids, slots, block_table, kv_lens) — each one
/// forces an alloc + host→device memcpy + Metal dispatch.  For Qwen3-0.6B
/// (28 layers) that's ~140 redundant dispatches per token, at 1×N seq.
///
/// Built only on the **pure-decode** fast path (every seq has `n_new == 1`)
/// since the prefill path has variable-length per-token metadata.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
#[derive(Debug)]
pub struct DecodeMeta {
    /// Per-seq absolute KV offset (= position of the new token). Shape `[N]`, u32.
    pub offsets_t: Tensor,
    /// Per-seq page id where the new token's K/V will be written. Shape `[N]`, u32.
    pub page_ids_t: Tensor,
    /// Per-seq slot within the page. Shape `[N]`, u32.
    pub slots_t: Tensor,
    /// Per-seq KV length AFTER appending this token (= `kv_offset + 1`). Shape `[N]`, u32.
    pub kv_lens_t: Tensor,
    /// Block table for paged attention. Shape `[N, max_blocks]`, u32.
    pub block_table_t: Tensor,
    /// Max kv_len across the batch (host-side). Used to pick a Flash-Decoding
    /// `n_split` without touching the GPU tensor.
    pub max_kv_len: u32,
}

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
impl DecodeMeta {
    /// Returns `Some(meta)` when every seq has `n_new == 1`, else `None`
    /// (the per-layer paths handle the heterogeneous case themselves).
    pub fn try_build(
        seqs: &[SeqSlice<'_>],
        page_size: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        if seqs.is_empty() || seqs.iter().any(|s| s.new_tokens != 1) {
            return Ok(None);
        }
        let n = seqs.len();
        let mut offsets = Vec::with_capacity(n);
        let mut page_ids = Vec::with_capacity(n);
        let mut slots = Vec::with_capacity(n);
        let mut kv_lens = Vec::with_capacity(n);
        for seq in seqs {
            let pos = seq.kv_offset;
            let page_block = pos / page_size;
            let slot = (pos % page_size) as u32;
            let page_id = *seq.block_table.get(page_block).ok_or_else(|| {
                anyhow!(
                    "DecodeMeta::try_build: block_table too short: pos={} needs block {}, have {}",
                    pos,
                    page_block,
                    seq.block_table.len()
                )
            })?;
            offsets.push(pos as u32);
            page_ids.push(page_id);
            slots.push(slot);
            kv_lens.push((pos + 1) as u32);
        }
        let max_kv_len = *kv_lens.iter().max().unwrap_or(&0);
        let max_blocks = seqs.iter().map(|s| s.block_table.len()).max().unwrap_or(1);
        let mut bt = vec![0u32; n * max_blocks];
        for (i, seq) in seqs.iter().enumerate() {
            for (j, b) in seq.block_table.iter().enumerate() {
                bt[i * max_blocks + j] = *b;
            }
        }
        Ok(Some(DecodeMeta {
            offsets_t: Tensor::from_vec(offsets, n, device)?,
            page_ids_t: Tensor::from_vec(page_ids, n, device)?,
            slots_t: Tensor::from_vec(slots, n, device)?,
            kv_lens_t: Tensor::from_vec(kv_lens, n, device)?,
            block_table_t: Tensor::from_vec(bt, (n, max_blocks), device)?,
            max_kv_len,
        }))
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(dtype: DType, cfg: &Qwen3Config, dev: &Device) -> Result<Self> {
        let dim = cfg.head_dim;
        let max_seq_len = cfg.max_position_embeddings;
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?.to_dtype(DType::F32)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?.to_dtype(dtype)?,
            cos: freqs.cos()?.to_dtype(dtype)?,
        })
    }

    /// Apply RoPE to q,k of shape `[H, L, D]` for tokens at positions
    /// `[offset .. offset+L)`.
    fn apply_at_offset(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let (_, seq_len, _) = q.dims3()?;
        let cos = self.cos.narrow(0, offset, seq_len)?;
        let sin = self.sin.narrow(0, offset, seq_len)?;
        // candle_nn::rotary_emb::rope expects [B, H, L, D]; we have [H, L, D] so unsqueeze.
        let q = q.unsqueeze(0)?.contiguous()?;
        let k = k.unsqueeze(0)?.contiguous()?;
        let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?.squeeze(0)?;
        let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?.squeeze(0)?;
        Ok((q, k))
    }
}

#[derive(Debug)]
struct Qwen3MLP {
    gate_proj: MaybeQLinear,
    up_proj: MaybeQLinear,
    down_proj: MaybeQLinear,
    act_fn: Activation,
}

impl Qwen3MLP {
    fn new(cfg: &Qwen3Config, vb: VarBuilder) -> Result<Self> {
        let q = cfg.quantization.as_ref();
        Ok(Self {
            gate_proj: maybe_qlinear(
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                vb.pp("gate_proj"),
                q,
            )?,
            up_proj: maybe_qlinear(
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                vb.pp("up_proj"),
                q,
            )?,
            down_proj: maybe_qlinear(
                cfg.intermediate_size,
                cfg.hidden_size,
                false,
                vb.pp("down_proj"),
                q,
            )?,
            act_fn: cfg.hidden_act,
        })
    }
}

impl Module for Qwen3MLP {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let lhs = self
            .gate_proj
            .forward(x)
            .map_err(candle_core::Error::wrap)?
            .apply(&self.act_fn)?;
        let rhs = self.up_proj.forward(x).map_err(candle_core::Error::wrap)?;
        let h = (lhs * rhs)?;
        self.down_proj.forward(&h).map_err(candle_core::Error::wrap)
    }
}

impl Qwen3MLP {
    /// Equivalent to `self.forward(&ln.forward(x)?)`, but uses the fused
    /// `RMSNorm + qmv_fast` Metal kernel for `gate_proj` and `up_proj`
    /// when eligible (single-token decode + 4-bit weights), and the fused
    /// SwiGLU kernel (`silu(gate) * up` in one dispatch) when activation
    /// is `Silu`.
    fn forward_pre_norm(&self, x: &Tensor, ln: &RmsNorm) -> Result<Tensor> {
        // Native decode path: compute RMSNorm once, then run the two MLX qmv
        // kernels on the materialized normalized hidden state. This trades one
        // extra materialization for avoiding two RMS reductions and wins
        // slightly on Qwen3-0.6B, especially under continuous batching.
        if std::env::var("VELOX_MLP_PRE_RMS").ok().as_deref() != Some("0") {
            let x_norm = ln.forward(x)?;
            let gate = self.gate_proj.forward(&x_norm)?;
            let up = self.up_proj.forward(&x_norm)?;
            #[cfg(all(target_os = "macos", feature = "candle-metal"))]
            let h = if matches!(self.act_fn, Activation::Silu)
                && matches!(x.device(), candle_core::Device::Metal(_))
            {
                super::metal_kernels::fused_swiglu(&gate, &up)?
            } else {
                (gate.apply(&self.act_fn)? * up)?
            };
            #[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
            let h = (gate.apply(&self.act_fn)? * up)?;
            return self.down_proj.forward(&h);
        }

        // Default decode path: two independent 1-way RMSNorm+qmv kernels.
        // The 2-way fused gate/up kernel saves one dispatch but currently
        // loses more in matvec geometry than it saves in launch overhead
        // on Qwen3-0.6B.  Opt in with `VELOX_FUSED_GATE_UP=1` for ablations.
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        let (gate, up) = if std::env::var("VELOX_FUSED_GATE_UP").ok().as_deref() == Some("1") {
            if let Some((g, u)) = self.try_fused_gate_up_pre_norm(x, ln)? {
                (g, u)
            } else {
                let g = self.gate_proj.forward_fused_rmsnorm(x, ln)?;
                let u = self.up_proj.forward_fused_rmsnorm(x, ln)?;
                (g, u)
            }
        } else {
            let g = self.gate_proj.forward_fused_rmsnorm(x, ln)?;
            let u = self.up_proj.forward_fused_rmsnorm(x, ln)?;
            (g, u)
        };
        #[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
        let gate = self.gate_proj.forward_fused_rmsnorm(x, ln)?;
        #[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
        let up = self.up_proj.forward_fused_rmsnorm(x, ln)?;
        // SwiGLU = silu(gate) * up. On Metal with Silu activation, fold the
        // two elementwise dispatches (apply + mul) into one kernel.
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        let h = if matches!(self.act_fn, Activation::Silu)
            && matches!(x.device(), candle_core::Device::Metal(_))
        {
            super::metal_kernels::fused_swiglu(&gate, &up)?
        } else {
            (gate.apply(&self.act_fn)? * up)?
        };
        #[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
        let h = (gate.apply(&self.act_fn)? * up)?;
        self.down_proj.forward(&h)
    }

    /// Attempt the 2-way fused RMSNorm + gate/up projection kernel.
    ///
    /// Returns `Ok(Some((Ygate, Yup)))` when every eligibility check passes,
    /// `Ok(None)` when the caller should fall back to the chained path.
    /// Both projections must be 4-bit `QLinear` with matching K, no
    /// additive bias, group_size=64, and the leading batch dim must be 1.
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    fn try_fused_gate_up_pre_norm(
        &self,
        x_pre_norm: &Tensor,
        ln: &RmsNorm,
    ) -> Result<Option<(Tensor, Tensor)>> {
        use super::metal_kernels::{
            QMV_FAST_MLX_BLOCK_K, QMV_FAST_MLX_GROUP, QMV_FAST_MLX_ROWS_PER_TG,
        };
        let (g, u) = match (&self.gate_proj, &self.up_proj) {
            (MaybeQLinear::Q(g), MaybeQLinear::Q(u)) => (g, u),
            _ => return Ok(None),
        };
        if g.bias.is_some() || u.bias.is_some() {
            return Ok(None);
        }
        if g.group_size != QMV_FAST_MLX_GROUP || u.group_size != QMV_FAST_MLX_GROUP {
            return Ok(None);
        }
        if g.in_features != u.in_features {
            return Ok(None);
        }
        let kdim = g.in_features;
        if kdim % QMV_FAST_MLX_BLOCK_K != 0
            || g.out_features % QMV_FAST_MLX_ROWS_PER_TG != 0
            || u.out_features % QMV_FAST_MLX_ROWS_PER_TG != 0
        {
            return Ok(None);
        }
        let original_shape = x_pre_norm.dims().to_vec();
        let leading: usize = original_shape[..original_shape.len() - 1].iter().product();
        if leading != 1 {
            return Ok(None);
        }
        let x2d = x_pre_norm.reshape((1, kdim))?.contiguous()?;
        let (yg, yu) = super::metal_kernels::fused_rmsnorm_gate_up_fast_g64(
            &x2d,
            ln.weight(),
            ln.eps() as f32,
            &g.qweight,
            &g.scales,
            &g.biases,
            &u.qweight,
            &u.scales,
            &u.biases,
            g.group_size,
        )?;
        let mut sg = original_shape.clone();
        let mut su = original_shape;
        *sg.last_mut().unwrap() = g.out_features;
        *su.last_mut().unwrap() = u.out_features;
        Ok(Some((yg.reshape(sg)?, yu.reshape(su)?)))
    }
}

#[derive(Debug)]
struct PagedQwen3Attention {
    q_proj: MaybeQLinear,
    k_proj: MaybeQLinear,
    v_proj: MaybeQLinear,
    o_proj: MaybeQLinear,
    /// Per-head RMSNorm on Q/K. Present in Qwen3 (the family's
    /// signature trick), absent in Llama/Mistral/Gemma.
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    hidden_size: usize,
    rotary: Arc<RotaryEmbedding>,
    layer_idx: usize,
    /// Sliding window size in tokens, or 0 for global attention.
    /// Mistral 7B v0.1/v0.2 uses 4096; Qwen3 / Llama 3.x / Mistral
    /// v0.3+ use 0. Per-layer override (every other layer) is used
    /// by Gemma 2/3.
    sliding_window: u32,
}

impl PagedQwen3Attention {
    fn new(
        cfg: &Qwen3Config,
        rotary: Arc<RotaryEmbedding>,
        layer_idx: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        // Sliding window: 0 = global attention. Mistral v0.1/v0.2 sets
        // 4096. Qwen3's `use_sliding_window=false` => 0. Gemma 2/3 sets
        // it per-layer (alternating local/global) which we'll handle
        // via a future per-layer override.
        let sliding_window: u32 = if cfg.use_sliding_window {
            cfg.sliding_window.unwrap_or(0) as u32
        } else {
            0
        };
        let head_dim = cfg.head_dim;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let num_kv_groups = num_heads / num_kv_heads;
        let q_cfg = cfg.quantization.as_ref();
        let q_proj = maybe_qlinear(
            cfg.hidden_size,
            num_heads * head_dim,
            cfg.attention_bias,
            vb.pp("q_proj"),
            q_cfg,
        )?;
        let k_proj = maybe_qlinear(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            cfg.attention_bias,
            vb.pp("k_proj"),
            q_cfg,
        )?;
        let v_proj = maybe_qlinear(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            cfg.attention_bias,
            vb.pp("v_proj"),
            q_cfg,
        )?;
        let o_proj = maybe_qlinear(
            num_heads * head_dim,
            cfg.hidden_size,
            cfg.attention_bias,
            vb.pp("o_proj"),
            q_cfg,
        )?;
        // q_norm/k_norm are optional: present in Qwen3 only. We probe
        // the VarBuilder and default to None on absence.
        let q_norm = rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("q_norm")).ok();
        let k_norm = rms_norm(head_dim, cfg.rms_norm_eps, vb.pp("k_norm")).ok();
        let hidden_size = head_dim * cfg.num_attention_heads;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            hidden_size,
            rotary,
            layer_idx,
            sliding_window,
        })
    }

    /// Forward for one packed batch step.
    ///
    /// `x` shape: `[total_tokens, hidden_size]` (already projected from the
    /// embedding stage; we keep things 2-D to make per-seq slicing trivial).
    fn forward(&self, x: &Tensor, seqs: &[SeqSlice<'_>], pages: &PagedKvCache) -> Result<Tensor> {
        let q_all = self.q_proj.forward(x)?;
        let k_all = self.k_proj.forward(x)?;
        let v_all = self.v_proj.forward(x)?;
        self.forward_with_qkv(
            x,
            q_all,
            k_all,
            v_all,
            seqs,
            pages,
            #[cfg(all(target_os = "macos", feature = "candle-metal"))]
            None,
        )
    }

    /// Same semantics as `self.forward(&ln.forward(x_pre_norm)?, seqs, pages)`
    /// but uses the fused `RMSNorm + qmv_fast` Metal kernel for the Q/K/V
    /// projections when eligible (M=1 single-token decode).  For prefill
    /// (M>1) the fused projection kernel is not eligible; we fall back to
    /// the chained path so correctness is preserved.
    fn forward_pre_norm(
        &self,
        x_pre_norm: &Tensor,
        ln: &RmsNorm,
        seqs: &[SeqSlice<'_>],
        pages: &PagedKvCache,
        #[cfg(all(target_os = "macos", feature = "candle-metal"))] decode_meta: Option<&DecodeMeta>,
    ) -> Result<Tensor> {
        // Sprint 1 / Fusion A — mega-decode path:
        //   single-dispatch (RMSNorm + Q/K/V proj + per-head q/k norm + RoPE).
        //   Status: EXPERIMENTAL / opt-in only.  The current matvec geometry
        //   (1 thread per output channel) loses the simdgroup-cooperative
        //   `simd_sum` pattern of `fused_rmsnorm_qkv_fast_g64`, so even though
        //   the fused kernel saves 2 dispatches/layer the per-dispatch GPU cost
        //   is higher → -1% E2E on Qwen3-0.6B-4bit / M2 Max.  Keep the kernel
        //   and parity tests so a future matvec refactor (32 simdgroups × 4
        //   channels) can flip the default.  Opt in with `VELOX_FUSED_QKV_ROPE=1`.
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        if std::env::var("VELOX_FUSED_QKV_ROPE").ok().as_deref() == Some("1") {
            if let Some(meta) = decode_meta {
                if let Some((q_all, k_all, v_all)) =
                    self.try_fused_qkv_rope_decode(x_pre_norm, ln, meta)?
                {
                    let total = q_all.dim(0)?;
                    let q_3d = q_all.reshape((total, self.num_heads, self.head_dim))?;
                    let k_3d = k_all.reshape((total, self.num_kv_heads, self.head_dim))?;
                    let v_3d = v_all.reshape((total, self.num_kv_heads, self.head_dim))?;
                    return self.forward_decode_fused(
                        &q_3d,
                        &k_3d,
                        &v_3d,
                        seqs,
                        pages,
                        Some(meta),
                        true,
                    );
                }
            }
        }
        // Default decode path: single-dispatch 3-way fused RMSNorm + Q/K/V kernel
        // (`fused_rmsnorm_qkv_fast_g64`).  Measured on Qwen3-0.6B-4bit / M2 Max:
        // ~+2% single-stream tok/s vs three 1-way `fused_rmsnorm_qmv_fast_g64`
        // dispatches.  Set `VELOX_FUSED_QKV=0` to fall back to the 1-way path
        // (e.g. for A/B comparison or if a future model regresses).
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        if std::env::var("VELOX_FUSED_QKV").ok().as_deref() != Some("0") {
            if let Some((q_all, k_all, v_all)) = self.try_fused_qkv_pre_norm(x_pre_norm, ln)? {
                return self.forward_with_qkv(
                    x_pre_norm,
                    q_all,
                    k_all,
                    v_all,
                    seqs,
                    pages,
                    decode_meta,
                );
            }
        }
        let q_all = self.q_proj.forward_fused_rmsnorm(x_pre_norm, ln)?;
        let k_all = self.k_proj.forward_fused_rmsnorm(x_pre_norm, ln)?;
        let v_all = self.v_proj.forward_fused_rmsnorm(x_pre_norm, ln)?;
        self.forward_with_qkv(
            x_pre_norm,
            q_all,
            k_all,
            v_all,
            seqs,
            pages,
            #[cfg(all(target_os = "macos", feature = "candle-metal"))]
            decode_meta,
        )
    }

    /// Attempt the 3-way fused RMSNorm + Q/K/V projection kernel.
    ///
    /// Returns `Ok(Some((Yq, Yk, Yv)))` when every eligibility check passes,
    /// `Ok(None)` when the caller should fall back to the chained path.
    /// All three projections must be 4-bit `QLinear` with matching K, no
    /// additive bias, group_size=64, and the leading batch dim must be 1.
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    fn try_fused_qkv_pre_norm(
        &self,
        x_pre_norm: &Tensor,
        ln: &RmsNorm,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        use super::metal_kernels::{
            QMV_FAST_MLX_BLOCK_K, QMV_FAST_MLX_GROUP, QMV_FAST_MLX_ROWS_PER_TG,
        };
        let (q, k, v) = match (&self.q_proj, &self.k_proj, &self.v_proj) {
            (MaybeQLinear::Q(q), MaybeQLinear::Q(k), MaybeQLinear::Q(v)) => (q, k, v),
            _ => return Ok(None),
        };
        if q.bias.is_some() || k.bias.is_some() || v.bias.is_some() {
            return Ok(None);
        }
        if q.group_size != QMV_FAST_MLX_GROUP
            || k.group_size != QMV_FAST_MLX_GROUP
            || v.group_size != QMV_FAST_MLX_GROUP
        {
            return Ok(None);
        }
        if q.in_features != k.in_features || q.in_features != v.in_features {
            return Ok(None);
        }
        let kdim = q.in_features;
        if kdim % QMV_FAST_MLX_BLOCK_K != 0
            || q.out_features % QMV_FAST_MLX_ROWS_PER_TG != 0
            || k.out_features % QMV_FAST_MLX_ROWS_PER_TG != 0
            || v.out_features % QMV_FAST_MLX_ROWS_PER_TG != 0
        {
            return Ok(None);
        }
        let original_shape = x_pre_norm.dims().to_vec();
        let leading: usize = original_shape[..original_shape.len() - 1].iter().product();
        if leading != 1 {
            return Ok(None);
        }
        let x2d = x_pre_norm.reshape((1, kdim))?.contiguous()?;
        let (yq, yk, yv) = super::metal_kernels::fused_rmsnorm_qkv_fast_g64(
            &x2d,
            ln.weight(),
            ln.eps() as f32,
            &q.qweight,
            &q.scales,
            &q.biases,
            &k.qweight,
            &k.scales,
            &k.biases,
            &v.qweight,
            &v.scales,
            &v.biases,
            q.group_size,
        )?;
        let mut sq = original_shape.clone();
        let mut sk = original_shape.clone();
        let mut sv = original_shape;
        *sq.last_mut().unwrap() = q.out_features;
        *sk.last_mut().unwrap() = k.out_features;
        *sv.last_mut().unwrap() = v.out_features;
        Ok(Some((yq.reshape(sq)?, yk.reshape(sk)?, yv.reshape(sv)?)))
    }

    /// Attempt the **mega** fused (RMSNorm + Q/K/V + per-head q_norm/k_norm
    /// + RoPE) kernel for single-token decode.
    ///
    /// Returns `Ok(Some(...))` when every check passes (Metal device,
    /// 4-bit quantized projections with matching K and group_size=64,
    /// q_norm/k_norm both present, leading dim = 1).
    ///
    /// On success the returned `(Yq, Yk, Yv)` tensors already have:
    ///   * Yq, Yk : per-head RMSNorm applied + RoPE rotated
    ///   * Yv     : raw projection output (no norm/rope to apply)
    ///
    /// Caller must pass `qk_already_processed=true` to
    /// `forward_decode_fused` to skip the redundant RoPE block.
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    fn try_fused_qkv_rope_decode(
        &self,
        x_pre_norm: &Tensor,
        ln: &RmsNorm,
        meta: &DecodeMeta,
    ) -> Result<Option<(Tensor, Tensor, Tensor)>> {
        use super::metal_kernels::{QMV_FAST_MLX_BLOCK_K, QMV_FAST_MLX_GROUP};
        let (qn, kn) = match (&self.q_norm, &self.k_norm) {
            (Some(q), Some(k)) => (q, k),
            _ => return Ok(None),
        };
        let (q, k, v) = match (&self.q_proj, &self.k_proj, &self.v_proj) {
            (MaybeQLinear::Q(q), MaybeQLinear::Q(k), MaybeQLinear::Q(v)) => (q, k, v),
            _ => return Ok(None),
        };
        if q.bias.is_some() || k.bias.is_some() || v.bias.is_some() {
            return Ok(None);
        }
        if q.group_size != QMV_FAST_MLX_GROUP
            || k.group_size != QMV_FAST_MLX_GROUP
            || v.group_size != QMV_FAST_MLX_GROUP
        {
            return Ok(None);
        }
        if q.in_features != k.in_features || q.in_features != v.in_features {
            return Ok(None);
        }
        let kdim = q.in_features;
        if kdim % QMV_FAST_MLX_BLOCK_K != 0 {
            return Ok(None);
        }
        if self.head_dim % 32 != 0 {
            return Ok(None);
        }
        if q.out_features != self.num_heads * self.head_dim
            || k.out_features != self.num_kv_heads * self.head_dim
            || v.out_features != self.num_kv_heads * self.head_dim
        {
            return Ok(None);
        }
        let original_shape = x_pre_norm.dims().to_vec();
        let leading: usize = original_shape[..original_shape.len() - 1].iter().product();
        if leading != 1 {
            return Ok(None);
        }
        if meta.offsets_t.dims() != [1] {
            // mega kernel currently single-token; multi-seq decode reuses the
            // 3-way path until we extend the kernel to N>1.
            return Ok(None);
        }
        let x2d = x_pre_norm.reshape((1, kdim))?.contiguous()?;
        let (yq, yk, yv) = super::metal_kernels::fused_rmsnorm_qkv_rope_decode_g64(
            &x2d,
            ln.weight(),
            ln.eps() as f32,
            &q.qweight,
            &q.scales,
            &q.biases,
            &k.qweight,
            &k.scales,
            &k.biases,
            &v.qweight,
            &v.scales,
            &v.biases,
            qn.weight(),
            kn.weight(),
            qn.eps() as f32,
            &self.rotary.cos,
            &self.rotary.sin,
            &meta.offsets_t,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            q.group_size,
        )?;
        Ok(Some((yq, yk, yv)))
    }

    fn forward_with_qkv(
        &self,
        x: &Tensor,
        q_all: Tensor,
        k_all: Tensor,
        v_all: Tensor,
        seqs: &[SeqSlice<'_>],
        pages: &PagedKvCache,
        #[cfg(all(target_os = "macos", feature = "candle-metal"))] decode_meta: Option<&DecodeMeta>,
    ) -> Result<Tensor> {
        let total = x.dim(0)?;
        debug_assert_eq!(total, seqs.iter().map(|s| s.new_tokens).sum::<usize>());

        // ---- Fused fast paths -------------------------------------------
        //
        // We have two specialised Metal paths:
        //   * forward_decode_fused : every seq has exactly 1 new token
        //     (steady state under continuous batching).
        //   * forward_prefill_fused : at least one seq has >1 new tokens,
        //     i.e. we're admitting / chunked-prefilling. Both paths
        //     collapse the per-seq attention loop (gather K, gather V,
        //     Q·Kᵀ, softmax, ·V) into one Metal kernel dispatch per
        //     layer.  When `q_norm`/`k_norm` are present (Qwen3 family),
        //     the decode path also folds the per-head RMSNorm into the
        //     RoPE kernel via `fused_rmsnorm_rope_decode`, saving 2
        //     dispatches per layer.
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        {
            let metal_ok = matches!(x.device(), Device::Metal(_))
                && self.head_dim <= 256
                && self.head_dim % 32 == 0;
            if metal_ok && !seqs.is_empty() {
                let pure_decode = seqs.iter().all(|s| s.new_tokens == 1);
                if pure_decode {
                    let q_3d = q_all.reshape((total, self.num_heads, self.head_dim))?;
                    let k_3d = k_all.reshape((total, self.num_kv_heads, self.head_dim))?;
                    let v_3d = v_all.reshape((total, self.num_kv_heads, self.head_dim))?;
                    return self.forward_decode_fused(
                        &q_3d,
                        &k_3d,
                        &v_3d,
                        seqs,
                        pages,
                        decode_meta,
                        false,
                    );
                }
                // Prefill path still applies q_norm/k_norm via the standard
                // chained ops (we don't have a fused rmsnorm+rope kernel for
                // prefill yet — variable-length per-token offsets).
                let (q_all_n, k_all_n) = match (&self.q_norm, &self.k_norm) {
                    (Some(qn), Some(kn)) => {
                        let q = q_all
                            .reshape((total, self.num_heads, self.head_dim))?
                            .reshape((total * self.num_heads, self.head_dim))?;
                        let k = k_all
                            .reshape((total, self.num_kv_heads, self.head_dim))?
                            .reshape((total * self.num_kv_heads, self.head_dim))?;
                        let q = qn.forward(&q)?;
                        let k = kn.forward(&k)?;
                        let q = q.reshape((total, self.num_heads, self.head_dim))?;
                        let k = k.reshape((total, self.num_kv_heads, self.head_dim))?;
                        (q, k)
                    }
                    _ => {
                        let q = q_all.reshape((total, self.num_heads, self.head_dim))?;
                        let k = k_all.reshape((total, self.num_kv_heads, self.head_dim))?;
                        (q, k)
                    }
                };
                let v_all = v_all.reshape((total, self.num_kv_heads, self.head_dim))?;
                return self.forward_prefill_fused(&q_all_n, &k_all_n, &v_all, seqs, pages);
            }
        }
        // -----------------------------------------------------------------

        // CPU / non-Metal slow path: apply per-head q_norm/k_norm here.
        let (q_all, k_all) = match (&self.q_norm, &self.k_norm) {
            (Some(qn), Some(kn)) => {
                let q = q_all
                    .reshape((total, self.num_heads, self.head_dim))?
                    .reshape((total * self.num_heads, self.head_dim))?;
                let k = k_all
                    .reshape((total, self.num_kv_heads, self.head_dim))?
                    .reshape((total * self.num_kv_heads, self.head_dim))?;
                let q = qn.forward(&q)?;
                let k = kn.forward(&k)?;
                let q = q.reshape((total, self.num_heads, self.head_dim))?;
                let k = k.reshape((total, self.num_kv_heads, self.head_dim))?;
                (q, k)
            }
            _ => {
                let q = q_all.reshape((total, self.num_heads, self.head_dim))?;
                let k = k_all.reshape((total, self.num_kv_heads, self.head_dim))?;
                (q, k)
            }
        };
        let v_all = v_all.reshape((total, self.num_kv_heads, self.head_dim))?;

        // 3. Per-request: apply RoPE at the right offset, write new K/V into
        //    the page pool, gather full K/V history, then SDPA.
        //
        //    Output is built request by request and concatenated at the end.
        let mut outputs: Vec<Tensor> = Vec::with_capacity(seqs.len());
        let mut cursor = 0usize;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let dtype = x.dtype();
        let device = x.device();
        let page_size = pages.page_size();

        for seq in seqs {
            let n_new = seq.new_tokens;
            let kv_offset = seq.kv_offset;
            let total_kv = kv_offset + n_new;

            // 3a. Slice this request's Q,K,V from the packed batch.
            let q = q_all.narrow(0, cursor, n_new)?; // [n_new, H, D]
            let k_new = k_all.narrow(0, cursor, n_new)?; // [n_new, H_kv, D]
            let v_new = v_all.narrow(0, cursor, n_new)?; // [n_new, H_kv, D]
            cursor += n_new;

            // 3b. RoPE on Q and K for positions [kv_offset .. kv_offset+n_new).
            //     Need [H, L, D] order for rope helper.
            let q_for_rope = q.transpose(0, 1)?.contiguous()?; // [H, n_new, D]
            let k_for_rope = k_new.transpose(0, 1)?.contiguous()?; // [H_kv, n_new, D]
            let (q_rot, k_rot) =
                self.rotary
                    .apply_at_offset(&q_for_rope, &k_for_rope, kv_offset)?;

            // 3c. Write the new K/V into the page pool.
            //     We need to scatter them into pages [block_table[kv_offset/page_size] ..]
            //     at the appropriate within-page offset.
            //     To keep this CPU-friendly we reshape and use slice_assign.
            self.write_new_kv_to_pool(&k_rot, &v_new.transpose(0, 1)?.contiguous()?, seq, pages)?;

            // 3d. Gather the full K/V history for this request from the page pool.
            //     Result shape: [H_kv, total_kv, D]
            let (k_hist, v_hist) = self.gather_full_kv(seq, total_kv, dtype, device, pages)?;

            // 3e. GQA: repeat K/V to match Q heads.
            let k_hist = repeat_kv_dim0(k_hist, self.num_kv_groups)?; // [H, total_kv, D]
            let v_hist = repeat_kv_dim0(v_hist, self.num_kv_groups)?;

            // 3f. SDPA. q_rot is [H, n_new, D], k_hist is [H, total_kv, D].
            //     scores = q @ k^T * scale → [H, n_new, total_kv]
            let scores = (q_rot.matmul(&k_hist.transpose(1, 2)?.contiguous()?)? * scale)?;

            // Causal mask: position (kv_offset + i) attends to j ≤ kv_offset + i.
            // For decode (n_new=1) the mask is all-allowed, no need to apply.
            let scores = if n_new > 1 {
                let mask = build_causal_mask(n_new, total_kv, kv_offset, dtype, device)?;
                scores.broadcast_add(&mask)?
            } else {
                scores
            };

            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let ctx = probs.matmul(&v_hist)?; // [H, n_new, D]

            // 3g. Reshape back to [n_new, H*D] and project out.
            let ctx = ctx.transpose(0, 1)?.reshape((n_new, self.hidden_size))?;
            let out = self.o_proj.forward(&ctx)?;
            outputs.push(out);
        }

        // 4. Concat per-request outputs back into the packed batch.
        Tensor::cat(&outputs, 0)
            .context("concat attention outputs")
            .map_err(Into::into)
    }

    /// Fused-decode fast path (pure decode: every seq has n_new=1).
    ///
    /// Pipeline (all on Metal, ~3 dispatches per layer instead of N+5):
    ///   1) batched_rope_decode on Q (in-place) using per-seq offsets
    ///   2) batched_rope_decode on K (in-place) using per-seq offsets
    ///   3) batched_scatter on K_pool with per-seq (page_id, slot)
    ///   4) batched_scatter on V_pool with per-seq (page_id, slot)
    ///   5) paged_decode_attention → [N, H_q, D]
    ///   6) o_proj
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    fn forward_decode_fused(
        &self,
        q_all: &Tensor,
        k_all: &Tensor,
        v_all: &Tensor,
        seqs: &[SeqSlice<'_>],
        pages: &PagedKvCache,
        meta: Option<&DecodeMeta>,
        // Sprint 1 / Fusion A: when true, Q/K already have per-head RMSNorm
        // and RoPE applied (by `fused_rmsnorm_qkv_rope_decode_g64`), so we
        // skip the qknorm+rope block.
        qk_already_processed: bool,
    ) -> Result<Tensor> {
        let n = seqs.len();
        let h_q = self.num_heads;
        let d = self.head_dim;
        let device = q_all.device();
        let dtype = q_all.dtype();

        // 1+2) Per-seq RoPE on Q and K via the batched in-place kernel.
        //      We need contiguous [N, H, D] tensors. q_all/k_all are already
        //      that shape; just .contiguous() to drop any view stride.
        let q_packed = q_all.contiguous()?;
        let k_packed = k_all.contiguous()?;
        let v_packed = v_all.contiguous()?;

        // Use the shared per-step metadata when available (28× cheaper across
        // a Qwen3-0.6B forward pass), else recompute locally.
        let local_meta;
        let meta = match meta {
            Some(m) => m,
            None => {
                local_meta = DecodeMeta::try_build(seqs, pages.page_size(), device)?
                    .ok_or_else(|| anyhow!("forward_decode_fused requires pure-decode batch"))?;
                &local_meta
            }
        };

        if !qk_already_processed {
            // Fold per-head RMSNorm (Qwen3 q_norm/k_norm) into RoPE when present:
            // saves 2 dispatches per layer.  For models without q_norm/k_norm
            // (Llama / Mistral / Gemma) we keep the plain RoPE-only kernel.
            match (&self.q_norm, &self.k_norm) {
                (Some(qn), Some(kn)) => {
                    if std::env::var("VELOX_FUSED_QK_ROPE").ok().as_deref() != Some("0") {
                        fused_qk_rmsnorm_rope_decode(
                            &q_packed,
                            &k_packed,
                            qn.weight(),
                            kn.weight(),
                            &self.rotary.cos,
                            &self.rotary.sin,
                            &meta.offsets_t,
                            qn.eps() as f32,
                            kn.eps() as f32,
                        )?;
                    } else {
                        super::metal_kernels::fused_rmsnorm_rope_decode(
                            &q_packed,
                            qn.weight(),
                            &self.rotary.cos,
                            &self.rotary.sin,
                            &meta.offsets_t,
                            qn.eps() as f32,
                        )?;
                        super::metal_kernels::fused_rmsnorm_rope_decode(
                            &k_packed,
                            kn.weight(),
                            &self.rotary.cos,
                            &self.rotary.sin,
                            &meta.offsets_t,
                            kn.eps() as f32,
                        )?;
                    }
                }
                _ => {
                    batched_rope_decode(
                        &q_packed,
                        &self.rotary.cos,
                        &self.rotary.sin,
                        &meta.offsets_t,
                    )?;
                    batched_rope_decode(
                        &k_packed,
                        &self.rotary.cos,
                        &self.rotary.sin,
                        &meta.offsets_t,
                    )?;
                }
            }
        }

        let k_pool = pages.layer_k_pool(self.layer_idx);
        let v_pool = pages.layer_v_pool(self.layer_idx);

        let scale = 1.0 / (d as f32).sqrt();

        // Sprint 1 / Flash-Decoding: split-KV kernel parallelising the
        // KV-axis reduction across N_SPLIT threadgroups. Gives 5-37×
        // speedup on the attention kernel itself, +79% E2E at N=256 and
        // +196% (≈3×) E2E at N=1024 on Qwen3-0.6B-4bit. **DEFAULT ON.**
        // Disable with `VELOX_FLASH_DECODE=0` for ablations or to reproduce
        // the legacy sequential-attention baseline.
        //
        // Sprint 1 / Fusion B (legacy): when VELOX_FUSED_DECODE_SCATTER=1,
        // fold the two K/V batched_scatter dispatches into the legacy
        // decode_attention kernel (mutually exclusive with flash; flash
        // wins by orders of magnitude so this is kept only for ablations).
        let use_flash = std::env::var("VELOX_FLASH_DECODE").ok().as_deref() != Some("0");
        let use_fused_scatter =
            std::env::var("VELOX_FUSED_DECODE_SCATTER").ok().as_deref() == Some("1");

        let attn_out = if use_fused_scatter && !use_flash {
            // Fusion B (legacy non-flash). Mutually exclusive with flash for now.
            paged_decode_attention_scatter(
                &q_packed,
                k_pool,
                v_pool,
                &k_packed,
                &v_packed,
                &meta.page_ids_t,
                &meta.slots_t,
                &meta.block_table_t,
                &meta.kv_lens_t,
                scale,
                self.sliding_window,
            )?
        } else if use_flash {
            // Flash-Decoding split-KV. Scatter K/V first (the legacy way),
            // then run the parallel attention. Fusion B + Flash combo is a
            // future optimisation (would need to interleave scatter into
            // part1, non-trivial because of the per-split race window).
            let n_split = flash_decode_pick_n_split(meta.max_kv_len);
            if std::env::var("VELOX_FLASH_SCATTER").ok().as_deref() != Some("1") {
                batched_scatter(k_pool, &k_packed, &meta.page_ids_t, &meta.slots_t)?;
                batched_scatter(v_pool, &v_packed, &meta.page_ids_t, &meta.slots_t)?;
                paged_decode_attention_flash(
                    &q_packed,
                    k_pool,
                    v_pool,
                    &meta.block_table_t,
                    &meta.kv_lens_t,
                    scale,
                    self.sliding_window,
                    n_split,
                )?
            } else {
                paged_decode_attention_flash_scatter(
                    &q_packed,
                    k_pool,
                    v_pool,
                    &k_packed,
                    &v_packed,
                    &meta.page_ids_t,
                    &meta.slots_t,
                    &meta.block_table_t,
                    &meta.kv_lens_t,
                    scale,
                    self.sliding_window,
                    n_split,
                )?
            }
        } else {
            batched_scatter(k_pool, &k_packed, &meta.page_ids_t, &meta.slots_t)?;
            batched_scatter(v_pool, &v_packed, &meta.page_ids_t, &meta.slots_t)?;
            paged_decode_attention(
                &q_packed,
                k_pool,
                v_pool,
                &meta.block_table_t,
                &meta.kv_lens_t,
                scale,
                self.sliding_window,
            )?
        }; // [N, H_q, D]

        // 6) o_proj.
        let attn_out = attn_out.reshape((n, h_q * d))?.to_dtype(dtype)?;
        let out = self.o_proj.forward(&attn_out)?;
        Ok(out)
    }

    /// Fused-prefill fast path (any batch with n_new ≥ 1, including
    /// chunked-prefill admission steps).
    ///
    /// Pipeline:
    ///   1) Build per-position absolute offsets, RoPE Q and K in place
    ///      using the batched kernel.
    ///   2) Build per-position (page_id, slot) and batch-scatter K and V.
    ///   3) Build cu_seqlens, seq_id_per_q, kv_offsets tensors.
    ///   4) paged_prefill_attention → [total_q, H_q, D].
    ///   5) o_proj.
    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    fn forward_prefill_fused(
        &self,
        q_all: &Tensor,
        k_all: &Tensor,
        v_all: &Tensor,
        seqs: &[SeqSlice<'_>],
        pages: &PagedKvCache,
    ) -> Result<Tensor> {
        let total_q = q_all.dim(0)?;
        let h_q = self.num_heads;
        let d = self.head_dim;
        let device = q_all.device();
        let dtype = q_all.dtype();
        let page_size = pages.page_size();

        // 1) Build per-token absolute RoPE offsets (one entry per packed
        //    query position, accounting for kv_offset + position-in-seq).
        let mut tok_offsets = Vec::with_capacity(total_q);
        let mut tok_page_ids = Vec::with_capacity(total_q);
        let mut tok_slots = Vec::with_capacity(total_q);
        for seq in seqs {
            for t in 0..seq.new_tokens {
                let abs_pos = seq.kv_offset + t;
                let page_block = abs_pos / page_size;
                let slot = (abs_pos % page_size) as u32;
                let page_id = *seq.block_table.get(page_block).ok_or_else(|| {
                    anyhow!(
                        "fused prefill: block_table too short: abs_pos={} needs block {}, have {}",
                        abs_pos,
                        page_block,
                        seq.block_table.len()
                    )
                })?;
                tok_offsets.push(abs_pos as u32);
                tok_page_ids.push(page_id);
                tok_slots.push(slot);
            }
        }
        debug_assert_eq!(tok_offsets.len(), total_q);

        let q_packed = q_all.contiguous()?;
        let k_packed = k_all.contiguous()?;
        let v_packed = v_all.contiguous()?;

        let offsets_t = Tensor::from_vec(tok_offsets, total_q, device)?;
        batched_rope_decode(&q_packed, &self.rotary.cos, &self.rotary.sin, &offsets_t)?;
        batched_rope_decode(&k_packed, &self.rotary.cos, &self.rotary.sin, &offsets_t)?;

        // 2) Batch-scatter K/V at (page_id, slot) per token.
        let page_ids_t = Tensor::from_vec(tok_page_ids, total_q, device)?;
        let slots_t = Tensor::from_vec(tok_slots, total_q, device)?;

        let k_pool = pages.layer_k_pool(self.layer_idx);
        let v_pool = pages.layer_v_pool(self.layer_idx);
        batched_scatter(k_pool, &k_packed, &page_ids_t, &slots_t)?;
        batched_scatter(v_pool, &v_packed, &page_ids_t, &slots_t)?;

        // 3) Build cu_seqlens, seq_id_per_q, kv_offsets for the kernel.
        let n = seqs.len();
        let mut cu_seqlens = Vec::with_capacity(n + 1);
        let mut seq_id_per_q = Vec::with_capacity(total_q);
        let mut kv_offsets = Vec::with_capacity(n);
        let mut acc = 0u32;
        cu_seqlens.push(0u32);
        for (i, seq) in seqs.iter().enumerate() {
            for _ in 0..seq.new_tokens {
                seq_id_per_q.push(i as u32);
            }
            acc += seq.new_tokens as u32;
            cu_seqlens.push(acc);
            kv_offsets.push(seq.kv_offset as u32);
        }

        let max_blocks = seqs.iter().map(|s| s.block_table.len()).max().unwrap_or(1);
        let mut bt = vec![0u32; n * max_blocks];
        for (i, seq) in seqs.iter().enumerate() {
            for (j, b) in seq.block_table.iter().enumerate() {
                bt[i * max_blocks + j] = *b;
            }
        }
        let block_table = Tensor::from_vec(bt, (n, max_blocks), device)?;
        let cu_t = Tensor::from_vec(cu_seqlens, n + 1, device)?;
        let sid_t = Tensor::from_vec(seq_id_per_q, total_q, device)?;
        let kvo_t = Tensor::from_vec(kv_offsets, n, device)?;

        // 4) Fused varlen prefill attention with built-in causal mask.
        let scale = 1.0 / (d as f32).sqrt();
        let attn_out = paged_prefill_attention(
            &q_packed,
            k_pool,
            v_pool,
            &block_table,
            &cu_t,
            &sid_t,
            &kvo_t,
            scale,
            self.sliding_window,
        )?; // [total_q, H_q, D]

        // 5) o_proj.
        let attn_out = attn_out.reshape((total_q, h_q * d))?.to_dtype(dtype)?;
        let out = self.o_proj.forward(&attn_out)?;
        Ok(out)
    }

    /// Write K/V for the `new_tokens` newly-arrived positions into the
    /// per-page pool at this request's logical offset.
    ///
    /// `k`, `v` shape: `[H_kv, n_new, D]`.
    ///
    /// We hold the per-layer page Vec lock once, group writes by destination
    /// page, and for each touched page rebuild only that single
    /// `[H_kv, page_size, D]` tensor (much cheaper than rewriting the whole
    /// `[num_pages, ...]` pool).
    fn write_new_kv_to_pool(
        &self,
        k: &Tensor,
        v: &Tensor,
        seq: &SeqSlice<'_>,
        pages: &PagedKvCache,
    ) -> Result<()> {
        let n_new = seq.new_tokens;
        let page_size = pages.page_size();
        let kv_offset = seq.kv_offset;

        let k_pool = pages.layer_k_pool(self.layer_idx);
        let v_pool = pages.layer_v_pool(self.layer_idx);

        for t in 0..n_new {
            let logical_pos = kv_offset + t;
            let page_block = logical_pos / page_size;
            let slot = logical_pos % page_size;
            let page_id = *seq.block_table.get(page_block).ok_or_else(|| {
                anyhow!(
                    "block_table too short: pos={} needs block {}, have {}",
                    logical_pos,
                    page_block,
                    seq.block_table.len()
                )
            })? as u32;

            let k_t = k.narrow(1, t, 1)?.squeeze(1)?; // [H_kv, D]
            let v_t = v.narrow(1, t, 1)?.squeeze(1)?;

            scatter_into_pool(k_pool, &k_t, page_id, slot as u32)?;
            scatter_into_pool(v_pool, &v_t, page_id, slot as u32)?;
        }

        Ok(())
    }

    /// Gather this request's K and V history for the first `total_kv` positions
    /// into compact `[H_kv, total_kv, D]` tensors.
    ///
    /// Pages are stored as a `Vec<Tensor>` of `[H_kv, page_size, D]`. We
    /// gather the relevant pages by cloning the references (cheap — Candle
    /// tensors are Arc-backed), concatenate them along the seq dim, then
    /// truncate to `total_kv`.
    fn gather_full_kv(
        &self,
        seq: &SeqSlice<'_>,
        total_kv: usize,
        _dtype: DType,
        device: &Device,
        pages: &PagedKvCache,
    ) -> Result<(Tensor, Tensor)> {
        let page_size = pages.page_size();
        let num_kv_heads = pages.num_kv_heads();
        let head_dim = pages.head_dim();
        let n_pages_needed = total_kv.div_ceil(page_size);

        let block_ids: Vec<u32> = seq.block_table[..n_pages_needed].to_vec();
        let idx = Tensor::from_vec(block_ids, n_pages_needed, device)?;

        let k_pool = pages.layer_k_pool(self.layer_idx); // [P, H_kv, S, D]
        let v_pool = pages.layer_v_pool(self.layer_idx);

        // index_select on dim 0: [n_pages, H_kv, S, D]
        let k = k_pool
            .index_select(&idx, 0)?
            .transpose(0, 1)? // [H_kv, n_pages, S, D]
            .contiguous()?
            .reshape((num_kv_heads, n_pages_needed * page_size, head_dim))?
            .narrow(1, 0, total_kv)?
            .contiguous()?;
        let v = v_pool
            .index_select(&idx, 0)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((num_kv_heads, n_pages_needed * page_size, head_dim))?
            .narrow(1, 0, total_kv)?
            .contiguous()?;

        Ok((k, v))
    }
}

/// Repeat the head dim of an [H, L, D] tensor `n_rep` times along H.
fn repeat_kv_dim0(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (h, l, d) = x.dims3()?;
    let x = x
        .unsqueeze(1)? // [H, 1, L, D]
        .expand((h, n_rep, l, d))?
        .reshape((h * n_rep, l, d))?
        .contiguous()?;
    Ok(x)
}

fn build_causal_mask(
    new_tokens: usize,
    total_kv: usize,
    kv_offset: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let minf = f32::NEG_INFINITY;
    let mask: Vec<f32> = (0..new_tokens)
        .flat_map(|i| (0..total_kv).map(move |j| if j <= kv_offset + i { 0.0 } else { minf }))
        .collect();
    Tensor::from_slice(&mask, (1, new_tokens, total_kv), device)?
        .to_dtype(dtype)
        .map_err(Into::into)
}

/// Write a single `[H_kv, D]` slot into the layer KV pool
/// `[P, H_kv, S, D]` at `(page_id, slot)`, in place when on Metal
/// (custom MSL kernel) or via a slow CPU loop fallback.
fn scatter_into_pool(pool: &Tensor, value: &Tensor, page_id: u32, slot: u32) -> Result<()> {
    let (_p, h, s, d) = pool.dims4()?;
    debug_assert!((slot as usize) < s);
    debug_assert_eq!(value.dims2()?, (h, d));

    #[cfg(all(target_os = "macos", feature = "candle-metal"))]
    {
        if matches!(pool.device(), Device::Metal(_)) {
            let value = value.contiguous()?;
            pool.inplace_op2(&value, &ScatterSlot { page_id, slot })?;
            return Ok(());
        }
    }

    // CPU fallback: route through the same InplaceOp2, which handles
    // arbitrary value strides via the layout. This keeps tests honest.
    let value = value.contiguous()?;
    pool.inplace_op2(&value, &ScatterSlot { page_id, slot })?;
    Ok(())
}

#[derive(Debug)]
struct DecoderLayer {
    self_attn: PagedQwen3Attention,
    mlp: Qwen3MLP,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

impl DecoderLayer {
    fn new(
        cfg: &Qwen3Config,
        rotary: Arc<RotaryEmbedding>,
        layer_idx: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            self_attn: PagedQwen3Attention::new(cfg, rotary, layer_idx, vb.pp("self_attn"))?,
            mlp: Qwen3MLP::new(cfg, vb.pp("mlp"))?,
            ln1: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            ln2: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        seqs: &[SeqSlice<'_>],
        pages: &PagedKvCache,
        #[cfg(all(target_os = "macos", feature = "candle-metal"))] decode_meta: Option<&DecodeMeta>,
    ) -> Result<Tensor> {
        // Pass `x` (pre-norm) directly into the attention block; it will
        // call the fused `RMSNorm + qmv_fast` kernel for Q/K/V projections
        // on the M=1 hot path and fall back to the chained ops otherwise.
        let h = self.self_attn.forward_pre_norm(
            x,
            &self.ln1,
            seqs,
            pages,
            #[cfg(all(target_os = "macos", feature = "candle-metal"))]
            decode_meta,
        )?;
        let x = (x + h)?;
        // Same pattern for the MLP (gate/up projections).
        let h2 = self.mlp.forward_pre_norm(&x, &self.ln2)?;
        (x + h2).map_err(Into::into)
    }
}

#[derive(Debug)]
pub struct PagedQwen3 {
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: MaybeQLinear,
    cfg: Qwen3Config,
    pub device: Device,
    pub dtype: DType,
}

impl PagedQwen3 {
    pub fn load(cfg: &Qwen3Config, vb: VarBuilder) -> Result<Self> {
        // For MLX-quant checkpoints, embed_tokens is also stored as
        // qweight + scales + biases. We detect that and dequantize it
        // once at load time so the rest of the model stays unchanged.
        let embed_tokens = load_embedding(cfg, vb.pp("model.embed_tokens"))?;
        let rotary = Arc::new(RotaryEmbedding::new(vb.dtype(), cfg, vb.device())?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb.pp("model.layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::new(cfg, rotary.clone(), i, vb_l.pp(i))?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("model.norm"))?;
        let lm_head = if cfg.tie_word_embeddings && cfg.quantization.is_some() {
            // Tied-output checkpoints store `model.embed_tokens` in the same
            // MLX 4-bit format as other linear weights.  Keep the embedding
            // table dequantized for token lookup, but run the huge vocab
            // projection through the quantized qmv/qmm path instead of a
            // dense BF16 matmul.
            maybe_qlinear(
                cfg.hidden_size,
                cfg.vocab_size,
                false,
                vb.pp("model.embed_tokens"),
                cfg.quantization.as_ref(),
            )?
        } else if cfg.tie_word_embeddings {
            MaybeQLinear::Plain(Linear::new(embed_tokens.embeddings().clone(), None))
        } else {
            maybe_qlinear(
                cfg.hidden_size,
                cfg.vocab_size,
                false,
                vb.pp("lm_head"),
                cfg.quantization.as_ref(),
            )?
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            cfg: cfg.clone(),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    pub fn config(&self) -> &Qwen3Config {
        &self.cfg
    }

    /// Run one batched forward step. Returns logits for the LAST new token
    /// of EACH request, as a `[num_requests, vocab_size]` tensor.
    pub fn forward(&self, step: &BatchStep<'_>, pages: &PagedKvCache) -> Result<Tensor> {
        let total = step.input_ids.dim(0)?;
        debug_assert_eq!(total, step.seqs.iter().map(|s| s.new_tokens).sum::<usize>());

        // Phase 1 profiler: track wall time of the forward when VELOX_PROFILE=1.
        let _profile_start = if super::profiler::enabled() {
            Some(std::time::Instant::now())
        } else {
            None
        };

        let mut h = self.embed_tokens.forward(step.input_ids)?; // [total, hidden]

        // Build per-step decode metadata ONCE and reuse across all layers.
        // For Qwen3-0.6B (28 layers) this skips ~140 redundant tiny dispatches
        // (5 small `Tensor::from_vec` per layer) when in pure-decode regime.
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        let decode_meta = DecodeMeta::try_build(step.seqs, pages.page_size(), &self.device)?;

        for layer in &self.layers {
            h = layer.forward(
                &h,
                step.seqs,
                pages,
                #[cfg(all(target_os = "macos", feature = "candle-metal"))]
                decode_meta.as_ref(),
            )?;
        }

        // Pick the last new token's hidden state per request, then apply the
        // final RMSNorm + vocab projection. RMSNorm is row-wise, so selecting
        // before normalizing is equivalent and avoids normalizing prompt
        // positions whose logits are discarded. Do not use the fused
        // RMSNorm+qmv kernel for the vocab projection: for a huge tied
        // lm_head it recomputes the RMSNorm once per 8 output rows.
        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        let last = if step.seqs.len() > 1
            && std::env::var("VELOX_GATHER_LAST").ok().as_deref() != Some("0")
            && matches!(h.device(), Device::Metal(_))
        {
            let mut indices = Vec::with_capacity(step.seqs.len());
            let mut cursor = 0usize;
            for seq in step.seqs {
                indices.push((cursor + seq.new_tokens - 1) as u32);
                cursor += seq.new_tokens;
            }
            let indices = Tensor::from_vec(indices, step.seqs.len(), &self.device)?;
            gather_last_hidden(&h.contiguous()?, &indices)?
        } else {
            let mut last_hs: Vec<Tensor> = Vec::with_capacity(step.seqs.len());
            let mut cursor = 0usize;
            for seq in step.seqs {
                let last_idx = cursor + seq.new_tokens - 1;
                last_hs.push(h.i(last_idx)?.unsqueeze(0)?);
                cursor += seq.new_tokens;
            }
            Tensor::cat(&last_hs, 0)?
        }; // [num_reqs, hidden]
        #[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
        let last = {
            let mut last_hs: Vec<Tensor> = Vec::with_capacity(step.seqs.len());
            let mut cursor = 0usize;
            for seq in step.seqs {
                let last_idx = cursor + seq.new_tokens - 1;
                last_hs.push(h.i(last_idx)?.unsqueeze(0)?);
                cursor += seq.new_tokens;
            }
            Tensor::cat(&last_hs, 0)?
        }; // [num_reqs, hidden]
        let last = self.norm.forward(&last)?;
        let logits = self.lm_head.forward(&last)?;

        // Phase 1: per-token dispatch breakdown + wall-time.
        if let Some(t0) = _profile_start {
            let wall_us = t0.elapsed().as_micros() as u64;
            super::profiler::record_forward_wall(wall_us, step.seqs.len());
            super::profiler::maybe_dump();
        }

        Ok(logits)
    }

    /// Eagle3 multi-feature fusion: forward + capture hidden states from
    /// **3 decoder layers** (low/mid/high) at the same time. Used by the
    /// Eagle3 draft head, which fuses these three features to predict
    /// the next K tokens.
    ///
    /// `tap_layers` are 0-indexed layer positions whose **post-residual
    /// output** is captured. Must be sorted, in-bounds, and contain
    /// exactly 3 entries (Eagle3 always uses 3-way fusion).
    ///
    /// Returns `(logits_last, fused_h)` where:
    ///
    /// * `logits_last` — `[num_reqs, vocab]` (same as [`Self::forward`])
    /// * `fused_h` — `[total_tokens, 3*hidden]` = concat of the
    ///   captured hidden states across the 3 tap layers, in the order
    ///   specified by `tap_layers`. **Pre-final-norm**, since that's
    ///   what Eagle3 was trained on.
    ///
    /// The Eagle3 head expects fused features at *every* position the
    /// target saw, so this returns the full `[total_tokens, ...]` tensor
    /// rather than only the last position per request.
    pub fn forward_with_hidden_states(
        &self,
        step: &BatchStep<'_>,
        pages: &PagedKvCache,
        tap_layers: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        if tap_layers.len() != 3 {
            anyhow::bail!(
                "Eagle3 fusion requires exactly 3 tap_layers, got {}",
                tap_layers.len()
            );
        }
        for w in tap_layers.windows(2) {
            if w[0] >= w[1] {
                anyhow::bail!("tap_layers must be strictly sorted: {:?}", tap_layers);
            }
        }
        let n_layers = self.cfg.num_hidden_layers;
        for &l in tap_layers {
            if l >= n_layers {
                anyhow::bail!(
                    "tap_layer {} out of range (model has {} layers)",
                    l,
                    n_layers
                );
            }
        }

        let total = step.input_ids.dim(0)?;
        debug_assert_eq!(total, step.seqs.iter().map(|s| s.new_tokens).sum::<usize>());

        let mut h = self.embed_tokens.forward(step.input_ids)?;

        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        let decode_meta = DecodeMeta::try_build(step.seqs, pages.page_size(), &self.device)?;

        let mut taps: Vec<Option<Tensor>> = vec![None; tap_layers.len()];
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(
                &h,
                step.seqs,
                pages,
                #[cfg(all(target_os = "macos", feature = "candle-metal"))]
                decode_meta.as_ref(),
            )?;
            if let Some(slot) = tap_layers.iter().position(|&t| t == i) {
                taps[slot] = Some(h.clone());
            }
        }

        let taps_full: Vec<Tensor> = taps
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                t.ok_or_else(|| anyhow!("tap layer {} ({}) was never reached", i, tap_layers[i]))
            })
            .collect::<Result<_>>()?;
        let fused_h = Tensor::cat(
            &taps_full.iter().collect::<Vec<_>>(),
            candle_core::D::Minus1,
        )?;

        let h_norm = self.norm.forward(&h)?;
        let mut last_hs: Vec<Tensor> = Vec::with_capacity(step.seqs.len());
        let mut cursor = 0usize;
        for seq in step.seqs {
            let last_idx = cursor + seq.new_tokens - 1;
            last_hs.push(h_norm.i(last_idx)?.unsqueeze(0)?);
            cursor += seq.new_tokens;
        }
        let last = Tensor::cat(&last_hs, 0)?;
        let logits = self.lm_head.forward(&last)?;
        Ok((logits, fused_h))
    }

    /// Embedding lookup, exposed for the Eagle3 draft head which needs
    /// to feed the previously-committed token's embedding alongside
    /// the target's fused hidden states.
    pub fn embed_tokens(&self, ids: &Tensor) -> Result<Tensor> {
        Ok(self.embed_tokens.forward(ids)?)
    }

    /// Combined [`Self::forward_all`] + Eagle3 hidden-state capture.
    /// Returns `(logits_all [total, vocab], fused_h [total, 3*hidden])`.
    /// Used in the Eagle3 verify pass which needs both per-position
    /// logits (for accept logic) and per-position fused hidden states
    /// (to seed the head's KV cache for the next round).
    pub fn forward_all_with_hidden_states(
        &self,
        step: &BatchStep<'_>,
        pages: &PagedKvCache,
        tap_layers: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        if tap_layers.len() != 3 {
            anyhow::bail!(
                "Eagle3 fusion requires exactly 3 tap_layers, got {}",
                tap_layers.len()
            );
        }
        for w in tap_layers.windows(2) {
            if w[0] >= w[1] {
                anyhow::bail!("tap_layers must be strictly sorted: {:?}", tap_layers);
            }
        }
        let n_layers = self.cfg.num_hidden_layers;
        for &l in tap_layers {
            if l >= n_layers {
                anyhow::bail!(
                    "tap_layer {} out of range (model has {} layers)",
                    l,
                    n_layers
                );
            }
        }

        let total = step.input_ids.dim(0)?;
        debug_assert_eq!(total, step.seqs.iter().map(|s| s.new_tokens).sum::<usize>());

        let mut h = self.embed_tokens.forward(step.input_ids)?;

        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        let decode_meta = DecodeMeta::try_build(step.seqs, pages.page_size(), &self.device)?;

        let mut taps: Vec<Option<Tensor>> = vec![None; tap_layers.len()];
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(
                &h,
                step.seqs,
                pages,
                #[cfg(all(target_os = "macos", feature = "candle-metal"))]
                decode_meta.as_ref(),
            )?;
            if let Some(slot) = tap_layers.iter().position(|&t| t == i) {
                taps[slot] = Some(h.clone());
            }
        }

        let taps_full: Vec<Tensor> = taps
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                t.ok_or_else(|| anyhow!("tap layer {} ({}) was never reached", i, tap_layers[i]))
            })
            .collect::<Result<_>>()?;
        let fused_h = Tensor::cat(
            &taps_full.iter().collect::<Vec<_>>(),
            candle_core::D::Minus1,
        )?;

        let h_norm = self.norm.forward(&h)?;
        let logits = self.lm_head.forward(&h_norm)?;
        Ok((logits, fused_h))
    }

    /// Like [`Self::forward`] but returns logits for **every** input
    /// position, not just the last per-request. Shape: `[total_tokens, vocab]`.
    /// Used by speculative decoding's verification pass, which needs one
    /// logit row per drafted candidate.
    pub fn forward_all(&self, step: &BatchStep<'_>, pages: &PagedKvCache) -> Result<Tensor> {
        let total = step.input_ids.dim(0)?;
        debug_assert_eq!(total, step.seqs.iter().map(|s| s.new_tokens).sum::<usize>());

        let mut h = self.embed_tokens.forward(step.input_ids)?;

        #[cfg(all(target_os = "macos", feature = "candle-metal"))]
        let decode_meta = DecodeMeta::try_build(step.seqs, pages.page_size(), &self.device)?;

        for layer in &self.layers {
            h = layer.forward(
                &h,
                step.seqs,
                pages,
                #[cfg(all(target_os = "macos", feature = "candle-metal"))]
                decode_meta.as_ref(),
            )?;
        }

        let h = self.norm.forward(&h)?;
        let logits = self.lm_head.forward(&h)?;
        Ok(logits)
    }
}

/// Load the embedding table. For MLX-quant checkpoints, the table is
/// stored as `weight` (U32 packed) + `scales` + `biases` and we
/// dequantize it once at load time. For plain checkpoints we just defer
/// to `candle_nn::embedding`.
fn load_embedding(cfg: &Qwen3Config, vb: VarBuilder) -> Result<Embedding> {
    let qcfg = match &cfg.quantization {
        None => return Ok(candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb)?),
        Some(q) => q,
    };
    // Try the quant triplet first; if scales is missing, the embed table
    // was kept full-precision in this checkpoint.
    let n = cfg.vocab_size;
    let k = cfg.hidden_size;
    let g = qcfg.group_size;
    let dtype = vb.dtype();
    let dev = vb.device().clone();

    if k % g != 0 || k % 8 != 0 {
        return Ok(candle_nn::embedding(n, k, vb)?);
    }
    let scales_res = vb.get((n, k / g), "scales");
    if scales_res.is_err() {
        return Ok(candle_nn::embedding(n, k, vb)?);
    }

    let qweight = vb.get_with_hints_dtype((n, k / 8), "weight", Default::default(), DType::U32)?;
    let scales = scales_res?;
    let biases = vb.get((n, k / g), "biases")?;

    // Dequantize on CPU (this happens once, embed table is small).
    let qw_cpu: Vec<u32> = qweight
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let sc_cpu: Vec<f32> = scales
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bi_cpu: Vec<f32> = biases
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let k_packed = k / 8;
    let k_groups = k / g;
    let mut dq = vec![0f32; n * k];
    for ni in 0..n {
        for kg in 0..k_groups {
            let scale = sc_cpu[ni * k_groups + kg];
            let bias = bi_cpu[ni * k_groups + kg];
            for kp in 0..(g / 8) {
                let pkg = qw_cpu[ni * k_packed + kg * (g / 8) + kp];
                for b in 0..8 {
                    let q = ((pkg >> (b * 4)) & 0xF) as f32;
                    dq[ni * k + kg * g + kp * 8 + b] = q * scale + bias;
                }
            }
        }
    }
    let table = Tensor::from_vec(dq, (n, k), &dev)?.to_dtype(dtype)?;
    Ok(Embedding::new(table, k))
}
