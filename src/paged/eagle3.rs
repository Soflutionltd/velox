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

use super::pages::PagedKvCache;
use super::qwen3::{BatchStep, PagedQwen3, SeqSlice};
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, IndexOp, Module, Tensor, D};
use candle_nn::{linear_no_bias, ops::softmax, rms_norm, Linear, RmsNorm, VarBuilder};
use safetensors::SafeTensors;
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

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
    /// is correct for the phase-1 smoke-test building block; production
    /// use should call [`Self::forward_step_cached`].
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
        let (logits, _h, _k, _v) =
            self.forward_step_cached(fused_h, embed, None, pos_offset)?;
        Ok(logits)
    }

    /// Production single-step forward with optional KV-cache reuse.
    ///
    /// Mirrors the reference implementation in `SafeAILab/EAGLE`'s
    /// `cnets.py::Model.forward`: the input projection layer `fc`
    /// (3·hidden → hidden) is applied **only when** the input is the
    /// fused 3-layer feature; subsequent draft steps feed the head's
    /// own previous hidden output (already of width `hidden`) and
    /// skip `fc`. This is what makes Eagle3 a recurrent drafter.
    ///
    /// Inputs:
    ///
    /// * `hidden_in`   `[T, dim]` where `dim ∈ {3·hidden, hidden}`.
    /// * `embed`       `[T, hidden]` — embedding of the *previously
    ///                  committed* token at each of those positions
    ///                  (i.e. the token whose next-token logits we want
    ///                  to predict at position i).
    /// * `past_kv`     `Some((k_cache [n_kv, S, d], v_cache [n_kv, S, d]))`
    ///                  containing previously-cached K/V; `None` for
    ///                  the very first call. The new K/V tensors
    ///                  returned in the result are **only the new T
    ///                  rows**; the caller is responsible for
    ///                  concatenating them into its cache.
    /// * `pos_offset`  absolute RoPE starting position. Equal to the
    ///                  past KV length (= `S`).
    ///
    /// Returns `(logits [T, draft_vocab], h_out [T, hidden], k_new
    /// [n_kv, T, d], v_new [n_kv, T, d])`. The `h_out` tensor is the
    /// final post-residual hidden state — feed it back as `hidden_in`
    /// (no `fc`) for the next chained draft step.
    pub fn forward_step_cached(
        &self,
        hidden_in: &Tensor,
        embed: &Tensor,
        past_kv: Option<(&Tensor, &Tensor)>,
        pos_offset: usize,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let cfg = &self.cfg;
        let (t, in_dim) = hidden_in.dims2()?;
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

        let h = if in_dim == 3 * cfg.hidden_size {
            self.fc.forward(hidden_in)?
        } else if in_dim == cfg.hidden_size {
            hidden_in.clone()
        } else {
            bail!(
                "hidden_in last-dim {} ∉ {{hidden ({}), 3*hidden ({})}}",
                in_dim,
                cfg.hidden_size,
                3 * cfg.hidden_size
            );
        };

        // Match SafeAILab/EAGLE cnets.py: `input_layernorm` is applied
        // to the input embedding (`input_emb`), `hidden_norm` to the
        // hidden state (`hidden_states` after `fc`), then concat
        // `(input_emb, hidden_states)` along last dim. The Velox field
        // names mirror the checkpoint key names to keep the loader
        // straightforward, even though the role-vs-name mapping reads
        // backwards at first glance.
        let e_norm = self.input_ln.forward(embed)?;
        let h_norm = self.hidden_ln.forward(&h)?;
        let qkv_in = Tensor::cat(&[&e_norm, &h_norm], D::Minus1)?;

        let q = self.q_proj.forward(&qkv_in)?;
        let k_new = self.k_proj.forward(&qkv_in)?;
        let v_new = self.v_proj.forward(&qkv_in)?;

        let n_h = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let d = cfg.head_dim;

        // [T, n_h*d] -> [n_h, T, d]
        let q = q.reshape((t, n_h, d))?.permute((1, 0, 2))?.contiguous()?;
        let k_new = k_new
            .reshape((t, n_kv, d))?
            .permute((1, 0, 2))?
            .contiguous()?;
        let v_new = v_new
            .reshape((t, n_kv, d))?
            .permute((1, 0, 2))?
            .contiguous()?;

        let (q, k_new_rope) = self.rope.apply_at_offset(&q, &k_new, pos_offset)?;

        // Build the full K/V used by attention: concat past + new along
        // the time axis. We store the post-RoPE K in the cache, which
        // is the same convention used by every transformers / vllm
        // implementation we've checked.
        let (k_full, v_full, kv_len) = match past_kv {
            None => (k_new_rope.clone(), v_new.clone(), t),
            Some((k_past, v_past)) => {
                let s = k_past.dim(1)?;
                let k_full = Tensor::cat(&[k_past, &k_new_rope], 1)?.contiguous()?;
                let v_full = Tensor::cat(&[v_past, &v_new], 1)?.contiguous()?;
                (k_full, v_full, s + t)
            }
        };

        // GQA tile.
        let groups = n_h / n_kv;
        let k_full = if groups > 1 {
            tile_kv(&k_full, groups)?
        } else {
            k_full
        };
        let v_full = if groups > 1 {
            tile_kv(&v_full, groups)?
        } else {
            v_full
        };

        // Causal SDPA over [n_h, T, kv_len].
        let scale = (d as f64).sqrt().recip();
        let scores = (q.matmul(&k_full.transpose(D::Minus2, D::Minus1)?)? * scale)?;
        let scores = if t > 1 {
            apply_causal_mask_with_past(&scores, t, kv_len)?
        } else {
            scores
        };
        let attn = softmax(&scores, D::Minus1)?;
        let attn_out = attn.matmul(&v_full)?; // [n_h, T, d]

        let attn_out = attn_out
            .permute((1, 0, 2))?
            .contiguous()?
            .reshape((t, n_h * d))?;
        let attn_out = self.o_proj.forward(&attn_out)?;
        let h = (h + attn_out)?;
        let residual = h.clone();
        let h_post = self.post_attn_ln.forward(&h)?;

        let gate = self.gate_proj.forward(&h_post)?;
        let up = self.up_proj.forward(&h_post)?;
        let act = candle_nn::ops::silu(&gate)?;
        let mlp_out = self.down_proj.forward(&(act * up)?)?;
        let h_out = (residual + mlp_out)?;

        let h_normed = self.final_norm.forward(&h_out)?;
        let logits = self.lm_head.forward(&h_normed)?;
        Ok((logits, h_out, k_new_rope, v_new))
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

/// Single-sequence in-memory KV cache for an [`Eagle3Head`]. The
/// draft head is a single decoder layer so we only carry one (K,V)
/// pair per request, of shape `[n_kv_heads, kv_len, head_dim]`.
///
/// We don't share Velox's [`PagedKvCache`] for two reasons:
///
///   1. The draft KV grows by **at most a few tokens per round** (≤ D
///      rejected drafts). A paged KV brings dispatch overhead that
///      dwarfs the actual K/V appends.
///   2. We need easy `truncate_to(len)` semantics to discard rejected
///      draft tokens without freeing pages mid-generation.
///
/// Storage is "growing chunks": each `forward_step_cached` appends
/// the K/V it produced; `assemble()` materialises the full
/// `[n_kv, kv_len, d]` view by `Tensor::cat` when the next forward
/// needs it. We keep up to one large chunk so the typical hot path
/// (one token appended per call) doesn't have to re-cat the whole
/// history every step — instead we accumulate into a fragmented
/// list and only re-cat when querying. This is fine because the cache
/// is always read in-bulk, not row-by-row.
#[derive(Debug, Default)]
pub struct Eagle3Cache {
    k_chunks: Vec<Tensor>,
    v_chunks: Vec<Tensor>,
    kv_len: usize,
}

impl Eagle3Cache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.kv_len
    }

    pub fn is_empty(&self) -> bool {
        self.kv_len == 0
    }

    /// Append a `[n_kv, T, d]` K/V pair produced by a forward step.
    pub fn append(&mut self, k_new: Tensor, v_new: Tensor) -> Result<()> {
        let kt = k_new.dim(1)?;
        let vt = v_new.dim(1)?;
        if kt != vt {
            bail!("k_new T={} != v_new T={}", kt, vt);
        }
        self.k_chunks.push(k_new);
        self.v_chunks.push(v_new);
        self.kv_len += kt;
        Ok(())
    }

    /// Materialise the past K/V as `(k [n_kv, kv_len, d], v [n_kv,
    /// kv_len, d])`. Returns `None` if the cache is empty (no past).
    pub fn assemble(&self) -> Result<Option<(Tensor, Tensor)>> {
        if self.k_chunks.is_empty() {
            return Ok(None);
        }
        if self.k_chunks.len() == 1 {
            return Ok(Some((self.k_chunks[0].clone(), self.v_chunks[0].clone())));
        }
        let k_refs: Vec<&Tensor> = self.k_chunks.iter().collect();
        let v_refs: Vec<&Tensor> = self.v_chunks.iter().collect();
        let k = Tensor::cat(&k_refs, 1)?;
        let v = Tensor::cat(&v_refs, 1)?;
        Ok(Some((k, v)))
    }

    /// Drop trailing rows so the cache holds exactly `target_len`
    /// positions. Used after a verify round to roll back rejected
    /// draft K/V entries.
    pub fn truncate_to(&mut self, target_len: usize) -> Result<()> {
        if target_len > self.kv_len {
            bail!(
                "truncate_to({}) > current kv_len {}",
                target_len,
                self.kv_len
            );
        }
        while self.kv_len > target_len {
            let last_t = self
                .k_chunks
                .last()
                .map(|t| t.dim(1).unwrap_or(0))
                .unwrap_or(0);
            let extra = self.kv_len - target_len;
            if extra >= last_t {
                self.k_chunks.pop();
                self.v_chunks.pop();
                self.kv_len -= last_t;
            } else {
                let new_t = last_t - extra;
                let last_idx = self.k_chunks.len() - 1;
                let new_k = self.k_chunks[last_idx].narrow(1, 0, new_t)?.contiguous()?;
                let new_v = self.v_chunks[last_idx].narrow(1, 0, new_t)?.contiguous()?;
                self.k_chunks[last_idx] = new_k;
                self.v_chunks[last_idx] = new_v;
                self.kv_len = target_len;
            }
        }
        // Compact aggressively so we never spam Tensor::cat on a
        // long chunk list. After many verify cycles the chunk count
        // could otherwise grow to tens of fragments.
        if self.k_chunks.len() > 4 {
            if let Some((k, v)) = self.assemble()? {
                self.k_chunks = vec![k];
                self.v_chunks = vec![v];
            }
        }
        Ok(())
    }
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

/// Build a causal mask of shape `[T, kv_len]` where the last `T`
/// columns form a lower-triangular pattern and the first `kv_len - T`
/// columns are unmasked (i.e. attend to all past KV positions). Used
/// when the K/V cache holds `kv_len - T` past rows on which the
/// current `T` queries attend without any masking.
fn apply_causal_mask_with_past(scores: &Tensor, t: usize, kv_len: usize) -> Result<Tensor> {
    let dev = scores.device();
    let dtype = scores.dtype();
    let past = kv_len - t;
    let mut mask = Vec::with_capacity(t * kv_len);
    for i in 0..t {
        for j in 0..kv_len {
            let q_pos = past + i;
            mask.push(if j > q_pos { f32::NEG_INFINITY } else { 0.0 });
        }
    }
    let mask = Tensor::from_vec(mask, (t, kv_len), dev)?.to_dtype(dtype)?;
    Ok(scores.broadcast_add(&mask)?)
}

// ────────────────────────────────────────────────────────────────────
// Eagle3Engine — speculative decoding engine wiring a target
// PagedQwen3/Llama through its 3-layer hidden-state taps into the
// Eagle3 draft head.
//
// Per-round cost in steady state (chain mode, draft_k=D):
//
//   * D head forwards (1 token each) for the chain draft phase.
//   * 1 target forward (D+1 tokens) for verify, with hidden-state
//     capture.
//   * 1 head forward (1 token) to re-warm `last_h_head` from the new
//     bonus position. The re-warm is necessary because chained drafts
//     beyond the accept frontier carry stale recurrent state.
//
// Yields `accepted + 1` committed tokens per round, where
// `0 ≤ accepted ≤ D`.
//
// Speedup ≈ `(accepted + 1) / (1 + (D + 1) · head_cost_ratio)`
//   with head_cost_ratio ≈ head_forward_us / target_forward_us.
//   For Llama-3.2-3B target + ~200M Eagle3 head: ~0.05.
//   With accepted ≈ 2.5 and D=4: ~2.5x speedup expected.
// ────────────────────────────────────────────────────────────────────

/// Speculative decoding engine: a target [`PagedQwen3`] (Llama or
/// Qwen3) wired through 3-layer hidden-state taps into an Eagle3
/// draft head. Single-sequence; multi-request batching is queued for
/// a follow-up sprint.
pub struct Eagle3Engine {
    pub target: Arc<PagedQwen3>,
    pub target_pages: Arc<PagedKvCache>,
    pub head: Arc<Eagle3Head>,
    /// Layer indices (0-based) whose post-residual hidden state is
    /// captured to feed the head. Must contain exactly 3 entries
    /// (low/mid/high), strictly sorted, all in-range for the target.
    pub tap_layers: [usize; 3],
    pub vocab_size: usize,
    pub device: Device,
}

impl Eagle3Engine {
    pub fn new(
        target: Arc<PagedQwen3>,
        target_pages: Arc<PagedKvCache>,
        head: Arc<Eagle3Head>,
        tap_layers: [usize; 3],
    ) -> Result<Self> {
        let tcfg = target.config();
        if tcfg.vocab_size != head.cfg.vocab_size {
            bail!(
                "target vocab_size ({}) != head vocab_size ({})",
                tcfg.vocab_size,
                head.cfg.vocab_size
            );
        }
        if tcfg.hidden_size != head.cfg.hidden_size {
            bail!(
                "target hidden_size ({}) != head hidden_size ({})",
                tcfg.hidden_size,
                head.cfg.hidden_size
            );
        }
        let n_layers = tcfg.num_hidden_layers;
        for &l in &tap_layers {
            if l >= n_layers {
                bail!(
                    "tap_layer {} out of range (target has {} layers)",
                    l,
                    n_layers
                );
            }
        }
        for w in tap_layers.windows(2) {
            if w[0] >= w[1] {
                bail!("tap_layers must be strictly sorted: {:?}", tap_layers);
            }
        }
        let device = target_pages.device().clone();
        Ok(Self {
            vocab_size: tcfg.vocab_size,
            target,
            target_pages,
            head,
            tap_layers,
            device,
        })
    }
}

/// Per-request mutable state for one in-flight speculative decode.
pub struct Eagle3State {
    /// Target KV pages owned by this request.
    pub target_blocks: Vec<u32>,
    /// Head's K/V cache, length always equal to `kv_len` after a
    /// successful round (post re-warm).
    pub draft_kv: Eagle3Cache,
    /// Logical KV length consumed (positions [0..kv_len-1] are
    /// committed in target_blocks; head_kv has the same range).
    pub kv_len: usize,
    /// Last committed token, NOT yet in either KV. Either the
    /// prompt's final token (right after prefill) or the previous
    /// round's bonus token.
    pub last_token: u32,
    /// Head's hidden output at position `kv_len - 1`, used as the
    /// recurrent input for the first chained draft of the next round.
    /// Shape `[hidden]`. `fc` will be skipped when this is fed
    /// (input dim equals hidden_size).
    pub last_h_head: Tensor,
    /// Head's argmax prediction from the most recent forward at position
    /// `kv_len - 1`. This is `candidates[0]` for the next round and is
    /// what SGLang calls `topk_index` from `capture_for_decode`. We
    /// prepend it to the chain so that `acc_0` stays in the
    /// training distribution (h_head paired with embed of head's own
    /// next-token prediction, not embed(state.last_token)).
    pub head_prediction: u32,
    /// Same as `head_prediction` but kept on-device as a `[1]` U32
    /// tensor. Lets us pass it directly to `embed_tokens` at the start
    /// of the next round's chain step 0 without a host roundtrip,
    /// keeping the chain pipelined.
    pub head_prediction_t: Tensor,
    /// All committed token IDs (prompt + accepted + bonus).
    pub tokens: Vec<u32>,
}

/// Result of one Eagle3 round.
#[derive(Debug)]
pub struct Eagle3RoundOutcome {
    /// Tokens committed this round. Length = `accepted + 1`.
    pub committed_tokens: Vec<u32>,
    /// Number of head-drafted candidates that matched target. In
    /// `0..=draft_k`.
    pub accepted: usize,
    /// True if the bonus token equals one of the EOS ids and the
    /// caller should stop generation.
    pub stop: bool,
    /// Per-position draft candidates produced by the head this round
    /// (length = `draft_k`). Useful for diagnostics: lets callers
    /// compute per-position acceptance rates (acc_0, acc_1, ...).
    pub draft_candidates: Vec<u32>,
    /// Per-position target argmaxes from the verify pass (length =
    /// `draft_k + 1`; last entry is the bonus token's source).
    pub target_argmaxes: Vec<u32>,
}

impl Eagle3Engine {
    /// Prefill both target and head, mirroring SGLang's EAGLE3 convention
    /// so the head's recurrent state aligns with the distribution it was
    /// trained on (TTT). Concretely:
    ///
    /// 1. Target processes the **full** `prompt` (n tokens). We extract
    ///    its argmax-of-last-logit as the greedily-committed first new
    ///    token (this is what SGLang calls `verified_id`).
    /// 2. Head processes `input_ids = prompt[1..n] ++ [first_new_token]`
    ///    (shifted by one, so position `i` pairs `target_h[i]` with
    ///    `embed(prompt[i+1])`, and the very last position pairs
    ///    `target_h[n-1]` with `embed(first_new_token)`).
    /// 3. `state.last_token = first_new_token`,
    ///    `state.kv_len = n`,
    ///    `state.tokens = prompt ++ [first_new_token]`,
    ///    `state.last_h_head = h_head[n-1]` (the recurrent state that
    ///    predicts the **second** new token).
    ///
    /// This matches `EagleDraftInput.prepare_for_extend` in
    /// `python/sglang/srt/speculative/eagle_info.py`, where the head's
    /// `input_ids` are shifted to end with `verified_id`. Without this
    /// shift the head sees a state distribution it was never trained on
    /// and acceptance collapses past `acc_0`.
    pub fn prefill(&self, prompt: &[u32]) -> Result<Eagle3State> {
        if prompt.len() < 2 {
            bail!("Eagle3 prefill requires a prompt with at least 2 tokens");
        }
        let n = prompt.len();
        let ps = self.target_pages.page_size();
        // Reserve enough pages for the prompt plus one round of verify
        // (D + 1 tokens at most). The engine grows the table on demand
        // afterwards via `ensure_capacity`, so this is just a starting
        // budget.
        let pages_needed = (n + 1 + ps - 1) / ps;
        let target_blocks = self
            .target_pages
            .alloc(pages_needed)
            .context("alloc target prefill pages")?;

        // ---- Target prefill on the FULL prompt ----
        let target_input = Tensor::from_vec(prompt.to_vec(), (n,), &self.device)?;
        let target_seqs = vec![SeqSlice {
            new_tokens: n,
            kv_offset: 0,
            block_table: &target_blocks,
        }];
        let target_step = BatchStep {
            input_ids: &target_input,
            seqs: &target_seqs,
        };
        let (logits_last, fused_h) = self.target.forward_with_hidden_states(
            &target_step,
            &self.target_pages,
            &self.tap_layers,
        )?; // logits_last: [1, vocab], fused_h: [n, 3*hidden]

        // Greedy argmax of target's last logit = the first new token.
        // We commit it now (SGLang's `verified_id` semantics).
        let logits_row = logits_last.i(0)?;
        let first_new_token = argmax_u32_from_logits(&logits_row)
            .context("greedy argmax for first_new_token")?;

        // ---- Head prefill: input_ids = prompt[1..n] ++ [first_new_token] ----
        let mut shifted_ids: Vec<u32> = Vec::with_capacity(n);
        shifted_ids.extend_from_slice(&prompt[1..n]);
        shifted_ids.push(first_new_token);
        let head_input_ids = Tensor::from_vec(shifted_ids, (n,), &self.device)?;
        let head_embed = self
            .target
            .embed_tokens(&head_input_ids)?
            .to_dtype(self.head.dtype)?;

        let mut draft_kv = Eagle3Cache::new();
        let (head_logits, h_out, k_new, v_new) =
            self.head
                .forward_step_cached(&fused_h, &head_embed, None, 0)?;
        draft_kv.append(k_new, v_new)?;
        // h_head[n-1] = recurrent seed for the first chained draft, which
        // will predict the **second** new token (since first_new_token is
        // already committed as state.last_token).
        let last_h_head = h_out.i(n - 1)?.contiguous()?; // [hidden]
        // Head's argmax at the same position = its prediction for the
        // first token after first_new_token. SGLang calls this `topk_index`
        // and feeds it as the chain's first input. See
        // `capture_for_decode` in eagle_worker.py.
        let head_logits_last = head_logits.i(n - 1)?.contiguous()?;
        // GPU-side argmax + d2t lookup to keep the prediction tensor
        // ready for direct embedding lookup in the next round's chain
        // step 0, with no host roundtrip beyond this single sync we
        // need anyway to seed `head_prediction` (host u32).
        let head_draft_id_t = argmax_u32_gpu(&head_logits_last)
            .context("argmax_u32_gpu for head_prediction at prefill")?;
        let head_prediction_t = d2t_lookup_gpu(&head_draft_id_t, &self.head.d2t)
            .context("d2t_lookup_gpu for head_prediction at prefill")?;
        let head_prediction = head_prediction_t
            .to_vec1::<u32>()
            .context("sync head_prediction host-side")?[0];

        let mut tokens = prompt.to_vec();
        tokens.push(first_new_token);

        Ok(Eagle3State {
            target_blocks,
            draft_kv,
            kv_len: n,
            last_token: first_new_token,
            last_h_head,
            head_prediction,
            head_prediction_t,
            tokens,
        })
    }

    /// Run one Eagle3 round. See module docs for the per-round
    /// protocol and KV bookkeeping. Returns the committed tokens and
    /// acceptance count.
    pub fn step(
        &self,
        state: &mut Eagle3State,
        draft_k: usize,
        eos_ids: &[u32],
    ) -> Result<Eagle3RoundOutcome> {
        if draft_k < 2 {
            bail!("draft_k must be ≥ 2 (one prefill candidate + ≥1 chain step)");
        }
        let d = draft_k;
        let ps = self.target_pages.page_size();
        let needed_target = (state.kv_len + d + 1 + ps - 1) / ps;
        ensure_capacity(&self.target_pages, &mut state.target_blocks, needed_target)
            .context("grow target block table")?;

        // Per-phase timing instrumentation. Activated by `VELOX_EAGLE3_TIMING=1`
        // — synchronises the device after each phase so the wall-clock
        // numbers actually reflect that phase's GPU work (otherwise
        // command-buffer pipelining hides the cost).
        //
        // Used to identify the verify phase as the dominant cost
        // (~90% of round time) and motivated the M=1 sequential
        // verify refactor. Keep this knob — it pays for itself the
        // next time we wonder where round latency goes.
        let timing = std::env::var("VELOX_EAGLE3_TIMING").map(|v| v == "1").unwrap_or(false);
        let sync_dev = || -> Result<()> {
            if timing {
                // Force a host sync via a trivial single-element transfer.
                let probe = Tensor::from_vec(vec![0u32], (1,), &self.device)?;
                let _ = probe.to_vec1::<u32>()?;
            }
            Ok(())
        };
        let t_start = std::time::Instant::now();
        let mut t_phase = t_start;
        let phase_done = |label: &str, t_phase: &mut std::time::Instant| {
            if timing {
                let dt = t_phase.elapsed();
                eprintln!("  [eagle3 step] {label}: {:.2} ms", dt.as_secs_f64() * 1000.0);
                *t_phase = std::time::Instant::now();
            }
        };

        // ---- Phase 1: chain draft (D-1 head forwards, 1 token each) ----
        //
        // candidates[0] = state.head_prediction comes "for free" from the
        // previous prefill / re-warm forward. Then we chain D-1 more
        // forwards, each producing one new candidate. Total: D candidates.
        //
        // Crucially, chain step 0 feeds embed(state.head_prediction) (NOT
        // embed(state.last_token)). This matches the head's TTT training
        // distribution: at training time, the head's recurrent state
        // h_head_t is paired with embed(its own prediction at step t).
        //
        // **GPU-resident chain**: each step's argmax + d2t lookup runs
        // on device, and the resulting `[1] U32` token tensor is fed
        // directly to `embed_tokens` for the next step. NO host sync
        // happens between steps. This keeps the entire chain inside
        // one Metal command pipeline, eliminating the ~1-3ms-per-step
        // GPU flush that the previous host-argmax path forced.
        //
        // We thread `running_kv` through the loop instead of calling
        // draft_kv.assemble() each step: that would re-cat the entire
        // history per step (O(kv_len) extra work × D steps). Here we
        // just `cat` the new K/V row onto the running tensor each
        // iteration (O(1) appends per step in practice).
        let mut chain_candidates_t: Vec<Tensor> = Vec::with_capacity(d - 1);
        let mut h_outs: Vec<Tensor> = Vec::with_capacity(d - 1);
        let initial_past = state.draft_kv.assemble()?; // Option<(K,V)>
        let (mut running_k, mut running_v): (Option<Tensor>, Option<Tensor>) = match initial_past {
            None => (None, None),
            Some((k, v)) => (Some(k), Some(v)),
        };

        let mut h_in = state.last_h_head.clone(); // [hidden]
        let mut prev_target_id_t: Tensor = state.head_prediction_t.clone(); // GPU [1] U32
        for step_i in 0..(d - 1) {
            let input_h = h_in.unsqueeze(0)?; // [1, hidden]
            let input_e = self
                .target
                .embed_tokens(&prev_target_id_t)?
                .to_dtype(self.head.dtype)?; // [1, hidden]
            let pos_offset = state.kv_len + step_i;
            let past_kv = match (&running_k, &running_v) {
                (Some(k), Some(v)) => Some((k, v)),
                _ => None,
            };
            let (logits, h_out, k_new, v_new) =
                self.head
                    .forward_step_cached(&input_h, &input_e, past_kv, pos_offset)?;
            // GPU argmax + d2t mapping — no host sync.
            let draft_id_t = argmax_u32_gpu(&logits.i(0)?)?; // [1] U32
            let target_id_t = d2t_lookup_gpu(&draft_id_t, &self.head.d2t)?; // [1] U32

            // Update running cache (cat onto previous history).
            running_k = Some(match running_k {
                None => k_new.clone(),
                Some(prev) => Tensor::cat(&[&prev, &k_new], 1)?.contiguous()?,
            });
            running_v = Some(match running_v {
                None => v_new.clone(),
                Some(prev) => Tensor::cat(&[&prev, &v_new], 1)?.contiguous()?,
            });
            state.draft_kv.append(k_new, v_new)?;

            chain_candidates_t.push(target_id_t.clone());
            h_outs.push(h_out.squeeze(0)?.contiguous()?);
            h_in = h_outs.last().unwrap().clone();
            prev_target_id_t = target_id_t;
        }
        debug_assert_eq!(chain_candidates_t.len(), d - 1);
        debug_assert_eq!(state.draft_kv.len(), state.kv_len + (d - 1));
        sync_dev()?;
        phase_done("phase1_chain_draft", &mut t_phase);

        // ---- Phase 2: verify (1 target forward of D+1 tokens) ----
        //
        // Build verify_input GPU-side: cat([last_token, head_prediction,
        // chain_candidates...]) — all already on device. This avoids
        // a CPU->GPU transfer of D+1 u32s and, more importantly, avoids
        // having to host-sync the chain candidates BEFORE the target
        // forward (so target verify can encode immediately after the
        // last chain step in the same command pipeline).
        let last_token_t = Tensor::from_vec(vec![state.last_token], (1,), &self.device)?;
        let mut verify_pieces: Vec<&Tensor> = Vec::with_capacity(d + 1);
        verify_pieces.push(&last_token_t);
        verify_pieces.push(&state.head_prediction_t);
        for t in &chain_candidates_t {
            verify_pieces.push(t);
        }
        let verify_input = Tensor::cat(&verify_pieces, 0)?.contiguous()?;

        // **Sequential M=1 verify** — see commit message for rationale.
        //
        // Per-phase timing on Llama-3.2-3B-4bit / M-series showed the
        // batched verify (M=D+1=5 tokens in one forward call) was taking
        // 143 ms — vs ~18 ms for an M=1 target_only decode. That's ~8×
        // slower per token because every M>1 call falls **out** of the
        // fast path (`fused_rmsnorm_qmv_fast_g64`, `fused_rmsnorm_gate_up_fast_g64`)
        // — both kernels gate on `m == 1` and the fallback path issues
        // ~3× more dispatches per layer plus uses the unfused Candle
        // BF16 matmul instead of the simdgroup-cooperative `qmm_4bit`.
        //
        // Splitting the verify into D+1 sequential M=1 forwards keeps
        // each call inside the fused fast path. Cost: D+1 * ~18ms vs
        // 143ms = -37% on the verify phase, which is 90% of round time.
        // Eagle3 round time drops from ~158 ms → ~100 ms (1.6× round
        // throughput) BEFORE we even touch the head.
        //
        // Semantic equivalence: each verify token's per-layer Q/K/V
        // depends only on its OWN embedding and the K/V cache of
        // previous positions. As long as we process them in order and
        // each forward writes its K/V into the cache before the next
        // one starts, the result is bit-identical to a batched verify.
        let mut per_pos_argmax_t: Vec<Tensor> = Vec::with_capacity(d + 1);
        let mut per_pos_fused_h: Vec<Tensor> = Vec::with_capacity(d + 1);
        for i in 0..(d + 1) {
            let tok = verify_input.i(i)?.unsqueeze(0)?.contiguous()?; // [1] U32
            let seqs_i = vec![SeqSlice {
                new_tokens: 1,
                kv_offset: state.kv_len + i,
                block_table: &state.target_blocks,
            }];
            let step_i = BatchStep {
                input_ids: &tok,
                seqs: &seqs_i,
            };
            let (logits_last, fused_h_i) = self
                .target
                .forward_with_hidden_states(&step_i, &self.target_pages, &self.tap_layers)
                .with_context(|| format!("verify M=1 forward at step {i}"))?;
            // logits_last: [1, vocab], fused_h_i: [1, 3*hidden] (only this position)
            let amx = logits_last
                .i(0)?
                .argmax(D::Minus1)?
                .to_dtype(DType::U32)?
                .unsqueeze(0)?; // [1] U32, GPU-side
            per_pos_argmax_t.push(amx);
            per_pos_fused_h.push(fused_h_i);
        }
        let fused_h_verify = Tensor::cat(&per_pos_fused_h.iter().collect::<Vec<_>>(), 0)?
            .contiguous()?; // [D+1, 3*hidden]
        sync_dev()?;
        phase_done("phase2_verify_target", &mut t_phase);

        // ---- Single sync barrier: target argmaxes + chain candidates ----
        //
        // Up to this point, all chain steps + verify forward were
        // encoded into the GPU pipeline with NO host roundtrip. We
        // need the candidate tokens host-side to drive the accept
        // logic, so we sync exactly once: cat target_argmaxes
        // ([D+1] U32) with chain_candidates ([D-1] U32) into a single
        // [2D] U32 tensor and pull it back in one transfer.
        //
        // The previous implementation transferred the full target
        // logits ([D+1, target_vocab=128k] BF16 ≈ ~1.5 MB per round)
        // PLUS forced 4 separate syncs in the chain. The new path
        // transfers ~32 bytes for the same information.
        let target_argmaxes_t = Tensor::cat(&per_pos_argmax_t.iter().collect::<Vec<_>>(), 0)?
            .contiguous()?; // [D+1] U32
        let chain_cat = Tensor::cat(
            &chain_candidates_t.iter().collect::<Vec<_>>(),
            0,
        )?; // [D-1] U32
        let combined = Tensor::cat(&[&target_argmaxes_t, &chain_cat], 0)?
            .contiguous()?;
        let combined_host: Vec<u32> = combined
            .to_vec1::<u32>()
            .context("sync target_argmaxes + chain_candidates")?;
        phase_done("phase3_argmax_sync", &mut t_phase);
        let target_argmaxes: Vec<u32> = combined_host[..(d + 1)].to_vec();
        let chain_host: &[u32] = &combined_host[(d + 1)..];
        let mut candidates: Vec<u32> = Vec::with_capacity(d);
        candidates.push(state.head_prediction);
        candidates.extend_from_slice(chain_host);
        debug_assert_eq!(candidates.len(), d);

        // ---- Phase 3: accept ----
        let mut accepted = 0usize;
        for i in 0..d {
            if candidates[i] == target_argmaxes[i] {
                accepted += 1;
            } else {
                break;
            }
        }
        let bonus = target_argmaxes[accepted];

        // ---- Phase 4: commit + truncate + (maybe phantom step) + re-warm ----
        let mut committed: Vec<u32> = Vec::with_capacity(accepted + 1);
        committed.extend_from_slice(&candidates[..accepted]);
        committed.push(bonus);

        let kv_len_before = state.kv_len;

        // Chain wrote head_kv rows at positions
        //   kv_len_before + i  for i in 0..d-1
        // each corresponding to embed(candidates[i]) (chain step i used
        // prev_token = candidates[i], which scatters its K/V at that
        // position).
        //
        // For the next decode at position kv_len_before+accepted+1 to
        // attend correctly, head_kv must cover positions
        //   0..kv_len_before+accepted
        // i.e. we want exactly `accepted` chain rows kept from the d-1
        // we wrote. Truncate to kv_len_before + min(accepted, d-1).
        // The remaining row (when accepted == d) is added below as a
        // "phantom" forward.
        let chain_rows_to_keep = accepted.min(d - 1);
        state
            .draft_kv
            .truncate_to(kv_len_before + chain_rows_to_keep)
            .context("truncate draft KV after verify")?;

        // If accepted == d (all candidates accepted), the head still
        // needs a row at position `kv_len_before + d - 1` because
        // candidates[d-1] (= chain step d-2's output) is now committed
        // but the head never processed embed(candidates[d-1]) as input
        // (chain only ran d-1 steps; chain step d-1 would have done it).
        // Run that "phantom" forward now so head_kv stays aligned with
        // the committed prefix.
        if accepted == d {
            let phantom_h_in = h_outs
                .last()
                .ok_or_else(|| anyhow!("phantom step needs h_outs[-1] but chain produced none"))?
                .unsqueeze(0)?; // [1, hidden]
            let phantom_tok = candidates[d - 1];
            let phantom_t = Tensor::from_vec(vec![phantom_tok], (1,), &self.device)?;
            let phantom_e = self
                .target
                .embed_tokens(&phantom_t)?
                .to_dtype(self.head.dtype)?; // [1, hidden]
            let past = state.draft_kv.assemble()?;
            let past_ref = past.as_ref().map(|(k, v)| (k, v));
            let pos_offset_phantom = state.draft_kv.len(); // = kv_len_before + d - 1
            let (_lg, _h_out_p, k_new_p, v_new_p) = self.head.forward_step_cached(
                &phantom_h_in,
                &phantom_e,
                past_ref,
                pos_offset_phantom,
            )?;
            state.draft_kv.append(k_new_p, v_new_p)?;
        }

        state.kv_len = kv_len_before + accepted + 1;
        state.tokens.extend(&committed);
        state.last_token = bonus;

        // Re-warm head: feed (target_fused at verify position `accepted`,
        // embed(bonus)) at the next free head position, so the head's
        // recurrent state aligns with the committed-from-target
        // sequence rather than the rejected chain. This costs 1 head
        // forward per round but ensures next round's chain uses a
        // fresh, target-conditioned hidden state. Mirrors SGLang's
        // forward_draft_extend_after_decode.
        let fused_for_bonus = fused_h_verify
            .i(accepted)?
            .unsqueeze(0)?
            .contiguous()?; // [1, 3*hidden]
        let bonus_t = Tensor::from_vec(vec![bonus], (1,), &self.device)?;
        let bonus_e = self
            .target
            .embed_tokens(&bonus_t)?
            .to_dtype(self.head.dtype)?; // [1, hidden]
        let past_after_truncate = state.draft_kv.assemble()?;
        let past_kv_ref = past_after_truncate.as_ref().map(|(k, v)| (k, v));
        let pos_offset_rewarm = state.draft_kv.len();
        let (rewarm_logits, h_out_bonus, k_new_b, v_new_b) = self.head.forward_step_cached(
            &fused_for_bonus,
            &bonus_e,
            past_kv_ref,
            pos_offset_rewarm,
        )?;
        state.draft_kv.append(k_new_b, v_new_b)?;
        // After re-warm, draft_kv.len() == state.kv_len. Sanity-check
        // in debug builds; relax in release to avoid the `Tensor`
        // dim() round-trip.
        debug_assert_eq!(state.draft_kv.len(), state.kv_len);
        state.last_h_head = h_out_bonus.squeeze(0)?.contiguous()?;
        // Capture head's argmax at the re-warm position = candidates[0]
        // for the next round. SGLang's `topk_index` analogue.
        // GPU-side argmax + d2t: `head_prediction_t` stays on device
        // ready for direct embed lookup at the start of next round's
        // chain. The host sync for `head_prediction` (u32) happens
        // here because we need it for next round's verify_input
        // construction (host-side last_token + GPU head_prediction
        // works, but committed_tokens still needs a host u32).
        let rewarm_logits_row = rewarm_logits.i(0)?;
        let rewarm_draft_id_t = argmax_u32_gpu(&rewarm_logits_row)
            .context("argmax_u32_gpu for head_prediction at re-warm")?;
        let rewarm_target_id_t = d2t_lookup_gpu(&rewarm_draft_id_t, &self.head.d2t)
            .context("d2t_lookup_gpu for head_prediction at re-warm")?;
        state.head_prediction = rewarm_target_id_t
            .to_vec1::<u32>()
            .context("sync head_prediction host-side at re-warm")?[0];
        state.head_prediction_t = rewarm_target_id_t;
        phase_done("phase4_rewarm", &mut t_phase);
        if timing {
            let total = t_start.elapsed();
            eprintln!(
                "  [eagle3 step] TOTAL: {:.2} ms (accepted={}/{})",
                total.as_secs_f64() * 1000.0,
                accepted,
                d
            );
        }

        let stop = !eos_ids.is_empty()
            && committed.iter().any(|t| eos_ids.contains(t));
        Ok(Eagle3RoundOutcome {
            committed_tokens: committed,
            accepted,
            stop,
            draft_candidates: candidates,
            target_argmaxes,
        })
    }

    /// Free target pages. Head KV is implicitly dropped with the
    /// `Eagle3State` value.
    pub fn free(&self, state: Eagle3State) {
        self.target_pages.free_pages(state.target_blocks);
    }
}

fn ensure_capacity(
    pages: &Arc<PagedKvCache>,
    block_table: &mut Vec<u32>,
    pages_needed: usize,
) -> Result<()> {
    if block_table.len() >= pages_needed {
        return Ok(());
    }
    let extra = pages_needed - block_table.len();
    let new = pages.alloc(extra).context("alloc extra pages")?;
    block_table.extend(new);
    Ok(())
}

fn argmax_u32_from_logits(t: &Tensor) -> Result<u32> {
    // t: [draft_vocab] in head dtype. Materialise once on host.
    let v: Vec<f32> = t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.to_vec1()?;
    Ok(argmax_slice_f32(&v))
}

/// GPU-side argmax over a 1D logits tensor. Returns a `[1]` U32 tensor
/// on the same device — no host sync. Used in the Eagle3 chain to keep
/// successive draft steps fully pipelined.
fn argmax_u32_gpu(logits_1d: &Tensor) -> Result<Tensor> {
    let arg = logits_1d.argmax(D::Minus1)?; // scalar U32
    Ok(arg.unsqueeze(0)?) // [1] U32
}

/// GPU-side d2t lookup: `target_id = draft_id + d2t[draft_id]`. Inputs
/// live on device; output is a `[1]` U32 tensor (still on device).
/// Avoids the host sync that the per-step `draft_to_target` host
/// hashmap path would force.
fn d2t_lookup_gpu(draft_id_u32: &Tensor, d2t_i32: &Tensor) -> Result<Tensor> {
    let offset_i32 = d2t_i32.gather(draft_id_u32, 0)?; // [1] I32
    let offset_i64 = offset_i32.to_dtype(DType::I64)?;
    let draft_i64 = draft_id_u32.to_dtype(DType::I64)?;
    let target_i64 = (draft_i64 + offset_i64)?;
    Ok(target_i64.to_dtype(DType::U32)?)
}

fn argmax_slice_f32(v: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > best_v {
            best_v = *x;
            best_i = i as u32;
        }
    }
    best_i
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
