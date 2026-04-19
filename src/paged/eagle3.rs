//! Eagle3 draft head (Li et al. 2025) for speculative decoding.
//!
//! Eagle3 is a single-decoder-layer draft head that operates on the
//! TARGET model's hidden states from 3 different decoder layers
//! (low / mid / high) plus the embedding of the previously-committed
//! token. It predicts the next token over a *reduced* vocabulary
//! (typically 32k tokens, the most-frequent subset of the target's
//! full 128k vocab), which is then mapped back to the target vocab via
//! a learned `d2t` lookup table.
//!
//! ## Per-step forward
//!
//! Inputs:
//!
//!   * `fused_h` — `[T, 3*hidden]` = concat(h_low, h_mid, h_high) from
//!     the target model's decoder stack at positions `[offset..offset+T)`.
//!   * `embed`   — `[T, hidden]`   = embedding of the previous-step
//!     token at each of those positions.
//!   * `pos_offset` — absolute starting RoPE position.
//!
//! Pipeline (algebraically equivalent to a 1-layer LLaMA decoder with
//! Eagle3-specific input shape):
//!
//!   1. h = fc(fused_h)                              — [T, hidden]
//!   2. h = input_layernorm(h)
//!   3. e = hidden_norm(embed)
//!   4. qkv_in = concat(h, e, dim=-1)                — [T, 2*hidden]
//!   5. q,k,v = q_proj/k_proj/v_proj(qkv_in)
//!   6. RoPE applied to q, k
//!   7. attn = causal SDPA(q, k, v)
//!   8. h = h + o_proj(attn)
//!   9. h = post_attention_layernorm(h)
//!  10. h = h + down(silu(gate(h)) * up(h))
//!  11. h = final_norm(h)
//!  12. draft_logits = lm_head(h)                    — [T, draft_vocab]
//!
//! ## Vocabulary mapping
//!
//! `d2t[draft_id]` is an `i32` OFFSET added to `draft_id` to recover
//! the target vocab id:
//!
//!     target_id = draft_id + d2t[draft_id]
//!
//! `t2d[target_id]` is `true` iff `target_id` appears in the draft
//! vocabulary. Used to filter target logits when comparing accept
//! decisions.
//!
//! ## Module status
//!
//! Sprint 3 phase 1 (this commit): loader + single-step forward
//! without KV cache. The `forward_step` method recomputes attention
//! from scratch on every call. This is the *building block* — it lets
//! us validate the loader, the math, and the d2t mapping in isolation.
//!
//! Phase 2 (next session) layers on top of this module:
//!
//!   * Per-request KV cache for the draft layer.
//!   * Tree-attention Metal kernel for batched verify of K^N candidate
//!     branches.
//!   * Tree-based accept logic + scheduler integration.
//!   * E2E benchmarks.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{linear_no_bias, ops::softmax, rms_norm, Linear, RmsNorm, VarBuilder};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::path::Path;

/// Maximum RoPE position the draft head will ever see. The Eagle3 head
/// only ever drafts a handful of tokens past the target's `kv_len`, so
/// 4k is more than enough. Tunable if you ever pre-fill the draft
/// itself with a long history (we currently do not).
pub const EAGLE3_MAX_POS: usize = 8192;

/// Parsed `config.json` of an Eagle3 head checkpoint
/// (e.g. `thoughtworks/Llama-3.2-3B-Instruct-Eagle3`).
#[derive(Debug, Clone, Deserialize)]
pub struct Eagle3Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub draft_vocab_size: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub torch_dtype: Option<String>,
    /// Always 1 for an Eagle3 head; left for forward-compatibility.
    #[serde(default = "default_one")]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

fn default_one() -> usize {
    1
}

impl Eagle3Config {
    pub fn from_path(p: impl AsRef<std::path::Path>) -> Result<Self> {
        let s = std::fs::read_to_string(p.as_ref()).context("read Eagle3 config.json")?;
        let cfg: Self = serde_json::from_str(&s).context("parse Eagle3 config.json")?;
        if cfg.num_hidden_layers != 1 {
            bail!(
                "Eagle3 head must have num_hidden_layers=1 (got {})",
                cfg.num_hidden_layers
            );
        }
        if cfg.num_attention_heads % cfg.num_key_value_heads != 0 {
            bail!(
                "num_attention_heads ({}) must be a multiple of num_key_value_heads ({})",
                cfg.num_attention_heads,
                cfg.num_key_value_heads
            );
        }
        if cfg.draft_vocab_size > cfg.vocab_size {
            bail!(
                "draft_vocab_size ({}) > vocab_size ({})",
                cfg.draft_vocab_size,
                cfg.vocab_size
            );
        }
        Ok(cfg)
    }
}

#[derive(Debug)]
struct Eagle3Rope {
    sin: Tensor,
    cos: Tensor,
}

impl Eagle3Rope {
    fn new(dim: usize, theta: f64, max_seq_len: usize, dtype: DType, dev: &Device) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let n = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, n), dev)?.to_dtype(DType::F32)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?.to_dtype(dtype)?,
            cos: freqs.cos()?.to_dtype(dtype)?,
        })
    }

    /// Apply RoPE to `q`,`k` of shape `[H, T, D]` for absolute positions
    /// `[offset .. offset+T)`.
    fn apply_at_offset(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        let (_, t, _) = q.dims3()?;
        let cos = self.cos.narrow(0, offset, t)?;
        let sin = self.sin.narrow(0, offset, t)?;
        let q = q.unsqueeze(0)?.contiguous()?;
        let k = k.unsqueeze(0)?.contiguous()?;
        let q = candle_nn::rotary_emb::rope(&q, &cos, &sin)?.squeeze(0)?;
        let k = candle_nn::rotary_emb::rope(&k, &cos, &sin)?.squeeze(0)?;
        Ok((q, k))
    }
}

/// Loaded Eagle3 head: 1 modified LLaMA decoder layer + multi-layer
/// fusion projection + draft-vocab lm_head + d2t/t2d mapping tables.
#[derive(Debug)]
pub struct Eagle3Head {
    pub cfg: Eagle3Config,
    /// Multi-feature fusion: maps `[3*hidden]` → `[hidden]`.
    fc: Linear,
    /// Pre-attention norm applied to the fused hidden state.
    input_ln: RmsNorm,
    /// Pre-attention norm applied to the previous-token embedding.
    hidden_ln: RmsNorm,
    /// Q/K/V projections — note their input dim is `2*hidden` (concat
    /// of normed fused hidden + normed embedding), not the usual
    /// `hidden`.
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    post_attn_ln: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    final_norm: RmsNorm,
    /// Projects to the *draft* vocab (size `draft_vocab_size`, typically
    /// 32k), NOT the full target vocab.
    lm_head: Linear,
    /// `d2t[draft_id]` = `i32` OFFSET added to `draft_id` to recover
    /// `target_id`. Lives on-device but is small (32k × i32 = 128 KB).
    pub d2t: Tensor,
    /// `t2d[target_id]` = `bool` (stored as `u8` in the safetensors)
    /// indicating whether `target_id` is in the draft vocab.
    pub t2d: Tensor,
    rope: Eagle3Rope,
    pub device: Device,
    pub dtype: DType,
}

impl Eagle3Head {
    /// Load an Eagle3 head from a single `model.safetensors` checkpoint.
    ///
    /// `dtype` controls the precision of the model weights (typically
    /// `BF16`). The integer mapping tables `d2t` (i32) and `t2d` (bool)
    /// are loaded with their native dtypes via the safetensors crate
    /// directly, since `VarBuilder` would otherwise try to cast them
    /// to `dtype` and fail (Metal does not implement I32→BF16).
    pub fn load_from_path(
        cfg: &Eagle3Config,
        weights_path: impl AsRef<Path>,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let path = weights_path.as_ref();
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[path.to_path_buf()], dtype, device)
                .context("VarBuilder::from_mmaped_safetensors")?
        };

        let h = cfg.hidden_size;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let intd = cfg.intermediate_size;
        let attn_in = 2 * h;

        let fc = linear_no_bias(3 * h, h, vb.pp("fc"))?;
        let input_ln = rms_norm(h, cfg.rms_norm_eps, vb.pp("midlayer.input_layernorm"))?;
        let hidden_ln = rms_norm(h, cfg.rms_norm_eps, vb.pp("midlayer.hidden_norm"))?;
        let q_proj = linear_no_bias(attn_in, qd, vb.pp("midlayer.self_attn.q_proj"))?;
        let k_proj = linear_no_bias(attn_in, kvd, vb.pp("midlayer.self_attn.k_proj"))?;
        let v_proj = linear_no_bias(attn_in, kvd, vb.pp("midlayer.self_attn.v_proj"))?;
        let o_proj = linear_no_bias(qd, h, vb.pp("midlayer.self_attn.o_proj"))?;
        let post_attn_ln =
            rms_norm(h, cfg.rms_norm_eps, vb.pp("midlayer.post_attention_layernorm"))?;
        let gate_proj = linear_no_bias(h, intd, vb.pp("midlayer.mlp.gate_proj"))?;
        let up_proj = linear_no_bias(h, intd, vb.pp("midlayer.mlp.up_proj"))?;
        let down_proj = linear_no_bias(intd, h, vb.pp("midlayer.mlp.down_proj"))?;
        let final_norm = rms_norm(h, cfg.rms_norm_eps, vb.pp("norm"))?;
        let lm_head = linear_no_bias(h, cfg.draft_vocab_size, vb.pp("lm_head"))?;

        let (d2t, t2d) = load_mapping_tables(path, cfg, device).context("load d2t/t2d")?;

        let rope = Eagle3Rope::new(cfg.head_dim, cfg.rope_theta, EAGLE3_MAX_POS, dtype, device)?;

        Ok(Self {
            cfg: cfg.clone(),
            fc,
            input_ln,
            hidden_ln,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            post_attn_ln,
            gate_proj,
            up_proj,
            down_proj,
            final_norm,
            lm_head,
            d2t,
            t2d,
            rope,
            device: device.clone(),
            dtype,
        })
    }

    /// Single-shot forward over `T` positions. **No KV cache reuse** —
    /// causal attention is recomputed from scratch on every call. This
    /// is correct for the phase-1 building block; phase 2 will add a
    /// per-request KV cache when wired into the spec-decode scheduler.
    ///
    /// Inputs:
    ///
    /// * `fused_h`     `[T, 3*hidden]` — concat of target hidden states
    ///                  from 3 layers (low/mid/high) at positions
    ///                  `[pos_offset .. pos_offset+T)`.
    /// * `embed`       `[T, hidden]`   — embedding of the previously
    ///                  committed token at each of those positions.
    /// * `pos_offset`  absolute starting RoPE position.
    ///
    /// Returns `[T, draft_vocab]` logits.
    pub fn forward_step(
        &self,
        fused_h: &Tensor,
        embed: &Tensor,
        pos_offset: usize,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (t, three_h) = fused_h.dims2()?;
        if three_h != 3 * cfg.hidden_size {
            bail!(
                "fused_h last-dim {} != 3*hidden_size {}",
                three_h,
                3 * cfg.hidden_size
            );
        }
        let (te, h_e) = embed.dims2()?;
        if te != t || h_e != cfg.hidden_size {
            bail!(
                "embed shape mismatch: got [{},{}], want [{},{}]",
                te,
                h_e,
                t,
                cfg.hidden_size
            );
        }
        if pos_offset + t > EAGLE3_MAX_POS {
            bail!(
                "pos_offset {} + T {} exceeds EAGLE3_MAX_POS {}",
                pos_offset,
                t,
                EAGLE3_MAX_POS
            );
        }

        let h = self.fc.forward(fused_h)?;
        let h_norm = self.input_ln.forward(&h)?;
        let e_norm = self.hidden_ln.forward(embed)?;
        let qkv_in = Tensor::cat(&[&h_norm, &e_norm], D::Minus1)?;

        let q = self.q_proj.forward(&qkv_in)?;
        let k = self.k_proj.forward(&qkv_in)?;
        let v = self.v_proj.forward(&qkv_in)?;

        let n_h = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let d = cfg.head_dim;

        // [T, n_h*d] -> [n_h, T, d]
        let q = q.reshape((t, n_h, d))?.permute((1, 0, 2))?.contiguous()?;
        let k = k.reshape((t, n_kv, d))?.permute((1, 0, 2))?.contiguous()?;
        let v = v.reshape((t, n_kv, d))?.permute((1, 0, 2))?.contiguous()?;

        let (q, k) = self.rope.apply_at_offset(&q, &k, pos_offset)?;

        // GQA: tile k/v from `n_kv` heads up to `n_h` heads so we can
        // do a single batched matmul instead of one matmul per kv-group.
        let groups = n_h / n_kv;
        let k = if groups > 1 { tile_kv(&k, groups)? } else { k };
        let v = if groups > 1 { tile_kv(&v, groups)? } else { v };

        // Causal SDPA over [n_h, T, d].
        let scale = (d as f64).sqrt().recip();
        let scores = (q.matmul(&k.transpose(D::Minus2, D::Minus1)?)? * scale)?;
        let scores = if t > 1 {
            apply_causal_mask(&scores, t)?
        } else {
            scores
        };
        let attn = softmax(&scores, D::Minus1)?;
        let attn_out = attn.matmul(&v)?; // [n_h, T, d]

        let attn_out = attn_out
            .permute((1, 0, 2))?
            .contiguous()?
            .reshape((t, n_h * d))?;
        let attn_out = self.o_proj.forward(&attn_out)?;
        let h = (h + attn_out)?;
        let h = self.post_attn_ln.forward(&h)?;

        let gate = self.gate_proj.forward(&h)?;
        let up = self.up_proj.forward(&h)?;
        let act = candle_nn::ops::silu(&gate)?;
        let mlp_out = self.down_proj.forward(&(act * up)?)?;
        let h = (h + mlp_out)?;

        let h = self.final_norm.forward(&h)?;
        let logits = self.lm_head.forward(&h)?;
        Ok(logits)
    }

    /// Convert a slice of draft vocab ids to target vocab ids using
    /// the on-device `d2t` table (stored as `I64`). Synchronises the
    /// table to host once on first call; cheap and safe to call from
    /// the spec-decode hot path.
    pub fn draft_to_target(&self, draft_ids: &[u32]) -> Result<Vec<u32>> {
        let d2t_vec: Vec<i64> = self.d2t.to_device(&Device::Cpu)?.to_vec1::<i64>()?;
        let mut out = Vec::with_capacity(draft_ids.len());
        for &did in draft_ids {
            let off = d2t_vec.get(did as usize).copied().ok_or_else(|| {
                anyhow!(
                    "draft id {} >= draft_vocab_size {}",
                    did,
                    self.cfg.draft_vocab_size
                )
            })?;
            let tid = (did as i64) + off;
            if tid < 0 || tid as usize >= self.cfg.vocab_size {
                bail!(
                    "d2t[{}]={} produces out-of-range target id {}",
                    did,
                    off,
                    tid
                );
            }
            out.push(tid as u32);
        }
        Ok(out)
    }
}

/// Load `d2t` (i32) and `t2d` (bool) directly from the safetensors
/// file with their native dtypes. We bypass `VarBuilder` here because
/// it would attempt to cast these integer tensors to the model's float
/// dtype (BF16) which is unsupported on Metal and would also be
/// semantically wrong.
fn load_mapping_tables(
    weights_path: &Path,
    cfg: &Eagle3Config,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let buf = std::fs::read(weights_path).context("read safetensors")?;
    let st = SafeTensors::deserialize(&buf).context("parse safetensors")?;

    let d2t_view = st.tensor("d2t").context("safetensors: missing d2t")?;
    if d2t_view.shape() != [cfg.draft_vocab_size] {
        bail!(
            "d2t shape {:?} != [draft_vocab_size {}]",
            d2t_view.shape(),
            cfg.draft_vocab_size
        );
    }
    let d2t_dtype = d2t_view.dtype();
    let d2t_bytes = d2t_view.data();
    let n = cfg.draft_vocab_size;
    let d2t_i64: Vec<i64> = match d2t_dtype {
        safetensors::Dtype::I32 => (0..n)
            .map(|i| {
                let off = i * 4;
                i32::from_le_bytes([
                    d2t_bytes[off],
                    d2t_bytes[off + 1],
                    d2t_bytes[off + 2],
                    d2t_bytes[off + 3],
                ]) as i64
            })
            .collect(),
        safetensors::Dtype::I64 => (0..n)
            .map(|i| {
                let off = i * 8;
                i64::from_le_bytes([
                    d2t_bytes[off],
                    d2t_bytes[off + 1],
                    d2t_bytes[off + 2],
                    d2t_bytes[off + 3],
                    d2t_bytes[off + 4],
                    d2t_bytes[off + 5],
                    d2t_bytes[off + 6],
                    d2t_bytes[off + 7],
                ])
            })
            .collect(),
        other => bail!("unexpected d2t dtype: {:?}", other),
    };
    let d2t = Tensor::from_vec(d2t_i64, (n,), device)?;

    let t2d_view = st.tensor("t2d").context("safetensors: missing t2d")?;
    if t2d_view.shape() != [cfg.vocab_size] {
        bail!(
            "t2d shape {:?} != [vocab_size {}]",
            t2d_view.shape(),
            cfg.vocab_size
        );
    }
    let t2d_bytes = t2d_view.data();
    let m = cfg.vocab_size;
    let t2d_u8: Vec<u8> = match t2d_view.dtype() {
        safetensors::Dtype::BOOL | safetensors::Dtype::U8 => t2d_bytes[..m].to_vec(),
        other => bail!("unexpected t2d dtype: {:?}", other),
    };
    let t2d = Tensor::from_vec(t2d_u8, (m,), device)?;

    Ok((d2t, t2d))
}

fn tile_kv(t: &Tensor, groups: usize) -> Result<Tensor> {
    // [n_kv, T, d] -> [n_kv * groups, T, d]
    let (nkv, l, d) = t.dims3()?;
    let t = t
        .unsqueeze(1)?
        .expand((nkv, groups, l, d))?
        .contiguous()?
        .reshape((nkv * groups, l, d))?;
    Ok(t)
}

fn apply_causal_mask(scores: &Tensor, t: usize) -> Result<Tensor> {
    let dev = scores.device();
    let dtype = scores.dtype();
    let mut mask = Vec::with_capacity(t * t);
    for i in 0..t {
        for j in 0..t {
            mask.push(if j > i { f32::NEG_INFINITY } else { 0.0 });
        }
    }
    let mask = Tensor::from_vec(mask, (t, t), dev)?.to_dtype(dtype)?;
    let scores = scores.broadcast_add(&mask)?;
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_parse_minimal() {
        let json = r#"{
            "hidden_size": 3072,
            "intermediate_size": 8192,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 128256,
            "draft_vocab_size": 32000,
            "rope_theta": 500000.0,
            "rms_norm_eps": 1e-5
        }"#;
        let cfg: Eagle3Config = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.hidden_size, 3072);
        assert_eq!(cfg.draft_vocab_size, 32000);
        assert_eq!(cfg.num_hidden_layers, 1);
    }
}
