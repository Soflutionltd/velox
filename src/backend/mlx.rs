//! Native Apple Silicon MLX backend powered by `oxiglade/mlx-rs` (`mlx-lm`).
//!
//! Architecture:
//!   - `mlx_lm::Model`, `Cache`, and `CacheCheckpoint` are `!Send` / `!Sync`
//!     because MLX binds tensors and Metal command buffers to the owning OS thread.
//!   - Each loaded model owns a dedicated OS worker thread running inside
//!     `mlx_rs::with_device(Device::gpu(), ...)`.
//!   - Prefix KV Cache pooling with `prefill_boundaries` + `generation.checkpoint()`
//!     + `cache.rewind(&cp)`:
//!       * Checkpoints are captured automatically at the system-prompt boundary,
//!         the last user-message boundary, and end-of-turn.
//!       * Even when Qwen3's chat template strips `<think>...</think>` blocks from
//!         previous assistant turns, Turn N+1 rewinds in-place in < 1 ms to the
//!         exact shared prefix instead of re-prefilling thousands of tokens.
//!   - Supports bundled speculative draft / MTP decoding (`options.draft = true`)
//!     when `generation_mode = "mtp"` is requested.

use super::traits::*;
use async_trait::async_trait;
use dashmap::DashMap;
use futures::stream::BoxStream;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use tokio::sync::mpsc as tokio_mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use mlx_lm::{
    Cache, CacheCheckpoint, CacheOptions, ChatContinuation, ChatTemplateOptions, FinishReason,
    GenerationEvent, GenerationOptions, Message, Model, Prompt, Role, SamplerOptions, StopPolicy,
    TokenId,
};
use mlx_rs::{with_device, Device};

const MAX_CONVERSATIONS: usize = 4;
const MAX_CHECKPOINTS_PER_CONV: usize = 6;

enum WorkerCommand {
    Generate {
        request: GenerateRequest,
        tx: tokio_mpsc::UnboundedSender<StreamChunk>,
    },
    Shutdown,
}

struct CheckpointEntry {
    state: CacheCheckpoint,
    /// True for boundaries that other turns/chats are likely to share
    /// (end of system prompt or end of user message).
    turn_boundary: bool,
}

impl CheckpointEntry {
    fn len(&self) -> usize {
        self.state.tokens().len()
    }
}

struct ConversationCache {
    cache: Cache,
    checkpoints: Vec<CheckpointEntry>,
}

impl ConversationCache {
    /// Return the longest reusable prefix `(token_count, Option<checkpoint_index>)`
    /// that `prompt_tokens` continues. `None` checkpoint index means the cache
    /// itself is already an exact prefix and needs zero rewind.
    fn longest_match(&self, prompt_tokens: &[TokenId]) -> Option<(usize, Option<usize>)> {
        // Generation requires at least 1 uncached token to run prefill/logits.
        let reusable = &prompt_tokens[..prompt_tokens.len().saturating_sub(1)];
        if reusable.is_empty() {
            return None;
        }
        let cached = self.cache.tokens().ok()?;
        let common = cached
            .iter()
            .zip(reusable)
            .take_while(|(a, b)| a == b)
            .count();
        if common == 0 {
            return None;
        }
        if common == cached.len() {
            return Some((common, None));
        }
        let idx = self
            .checkpoints
            .iter()
            .rposition(|cp| cp.len() > 0 && cp.len() <= common)?;
        Some((self.checkpoints[idx].len(), Some(idx)))
    }

    fn record_checkpoint(&mut self, state: CacheCheckpoint, turn_boundary: bool) {
        let len = state.tokens().len();
        if len == 0 {
            return;
        }
        if self.checkpoints.last().is_some_and(|cp| cp.len() >= len) {
            return;
        }
        self.checkpoints.push(CheckpointEntry {
            state,
            turn_boundary,
        });
        // Keep the first turn boundary (shared system prompt) and the newest ones.
        while self.checkpoints.len() > MAX_CHECKPOINTS_PER_CONV {
            let remove_idx = self
                .checkpoints
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, cp)| !cp.turn_boundary)
                .map(|(i, _)| i)
                .unwrap_or(1);
            self.checkpoints.remove(remove_idx);
        }
    }
}

struct ModelWorker {
    cmd_tx: SyncSender<WorkerCommand>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for ModelWorker {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(WorkerCommand::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

enum LoadedWorker {
    MlxLm(ModelWorker),
    Qwen4Moe(super::qwen4_moe::model::Qwen4Worker),
}

pub struct MlxBackend {
    loaded: Arc<DashMap<String, Arc<LoadedWorker>>>,
}

impl MlxBackend {
    pub fn new() -> Self {
        Self {
            loaded: Arc::new(DashMap::new()),
        }
    }

    pub fn available() -> bool {
        cfg!(target_os = "macos") && cfg!(target_arch = "aarch64")
    }
}

fn to_mlx_role(role: &str) -> Role {
    match role.to_ascii_lowercase().as_str() {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => Role::Other(other.to_string()),
    }
}

fn build_generation_options(
    req: &GenerateRequest,
    prompt_len: usize,
    prefill_boundaries: Vec<usize>,
) -> GenerationOptions {
    let mut opts = GenerationOptions::default();
    opts.max_tokens = NonZeroUsize::new(req.max_tokens.max(1) as usize)
        .unwrap_or_else(|| NonZeroUsize::new(1).unwrap());

    // Bound prefill attention matrix memory on very long prompts (> 64k tokens).
    let base_chunk = opts.prefill_chunk_size.get();
    let scaled_chunk = base_chunk * 65_536 / prompt_len.max(65_536);
    opts.prefill_chunk_size = NonZeroUsize::new(scaled_chunk).unwrap_or(NonZeroUsize::MIN);
    opts.prefill_boundaries = prefill_boundaries;

    let mut sampling = SamplerOptions::default();
    sampling.temperature = req.temperature.max(0.0);
    if sampling.temperature > 0.0 {
        if req.top_p > 0.0 && req.top_p <= 1.0 {
            sampling.top_p = Some(req.top_p);
        }
        if req.top_k > 0 {
            sampling.top_k = NonZeroUsize::new(req.top_k as usize);
        }
    }
    opts.sampling = sampling;

    let mut stop = StopPolicy::default();
    stop.stop_strings = req
        .stop_sequences
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect();
    opts.stop = stop;

    // Enable bundled draft / MTP speculative decoding when requested via generation_mode=mtp.
    opts.draft = req.generation_mode.is_mtp();
    opts
}

/// Compute token boundaries worth checkpointing during prefill:
///   1. End of leading `system` messages (reusable across all chats sharing the system prompt)
///   2. End of the last `user` message (reusable on Turn N+1 even if the chat template
///      strips `<think>...</think>` blocks from earlier assistant turns!)
///   3. Full prompt minus 1 token (reusable on identical retries / continuations)
fn compute_prefill_boundaries(
    model: &Model,
    messages: &[Message],
    prompt_tokens: &[TokenId],
) -> Vec<(usize, bool)> {
    if prompt_tokens.len() < 4 {
        return Vec::new();
    }
    let tokenizer = model.tokenizer();
    let shared_len = |slice: &[Message]| -> Option<usize> {
        let mut opts = ChatTemplateOptions::default();
        opts.continuation = ChatContinuation::Closed;
        let rendered = tokenizer.render_chat(slice, opts).ok()?;
        let ids = tokenizer.encode(&rendered).ok()?;
        let common = ids
            .iter()
            .zip(prompt_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        (common > 0 && common < prompt_tokens.len()).then_some(common)
    };

    let mut out: Vec<(usize, bool)> = Vec::new();

    let system_end = messages
        .iter()
        .take_while(|m| matches!(m.role, Role::System))
        .count();
    if system_end > 0 {
        // Qwen chat templates expect at least one user message; append an empty user
        // message to measure the exact common prefix ending the system prompt.
        let mut probe = messages[..system_end].to_vec();
        probe.push(Message {
            role: Role::User,
            content: String::new(),
        });
        if let Some(len) = shared_len(&probe) {
            out.push((len, true));
        }
    }

    if let Some(last_user) = messages.iter().rposition(|m| matches!(m.role, Role::User)) {
        if let Some(len) = shared_len(&messages[..=last_user]) {
            out.push((len, true));
        }
    }

    // Always checkpoint right before the final prompt token so retries/branches hit cache.
    let near_end = prompt_tokens.len().saturating_sub(1);
    if near_end > 0 {
        out.push((near_end, false));
    }

    out.sort_by_key(|(pos, _)| *pos);
    out.dedup_by_key(|(pos, _)| *pos);
    out
}

fn run_worker_request(
    model: &mut Model,
    conversations: &mut Vec<ConversationCache>,
    request: GenerateRequest,
    tx: tokio_mpsc::UnboundedSender<StreamChunk>,
) {
    // 1) Tokenize chat messages or use caller-provided token IDs.
    let (mlx_messages, prompt_tokens): (Vec<Message>, Vec<TokenId>) = if !request.messages.is_empty()
    {
        let msgs: Vec<Message> = request
            .messages
            .iter()
            .map(|m| Message {
                role: to_mlx_role(&m.role),
                content: m.content.clone(),
            })
            .collect();
        let mut tpl_opts = ChatTemplateOptions::default();
        tpl_opts.continuation = ChatContinuation::StartAssistant;
        let rendered = match model.tokenizer().render_chat(&msgs, tpl_opts) {
            Ok(rendered) => rendered,
            Err(_) => {
                let fallback = request
                    .messages
                    .iter()
                    .map(|m| format!("{}: {}", m.role, m.content))
                    .collect::<Vec<_>>()
                    .join("\n");
                format!("{fallback}\nassistant: ")
            }
        };
        match model.tokenizer().encode(&rendered) {
            Ok(ids) => (msgs, ids),
            Err(e) => {
                let _ = tx.send(StreamChunk::Error(format!("tokenize failed: {e}")));
                return;
            }
        }
    } else {
        let ids: Vec<TokenId> = request
            .prompt_tokens
            .iter()
            .copied()
            .map(TokenId::from)
            .collect();
        (Vec::new(), ids)
    };

    if prompt_tokens.is_empty() {
        let _ = tx.send(StreamChunk::Error(
            "Empty prompt: provide either messages or prompt_tokens".into(),
        ));
        return;
    }

    let prompt_tokens_count = prompt_tokens.len() as u32;
    let boundaries = compute_prefill_boundaries(model, &mlx_messages, &prompt_tokens);
    let boundary_positions: Vec<usize> = boundaries.iter().map(|(pos, _)| *pos).collect();
    let options = build_generation_options(&request, prompt_tokens.len(), boundary_positions);

    // 2) Pick the conversation cache with the longest matching prefix and rewind in-place if needed.
    let best = conversations
        .iter()
        .enumerate()
        .filter_map(|(idx, conv)| Some((conv.longest_match(&prompt_tokens)?, idx)))
        .max_by_key(|((count, cp), idx)| (*count, cp.is_none(), *idx));

    let (cached_tokens, conv) = match best {
        Some(((count, cp_idx), conv_idx)) => {
            let mut conv = conversations.remove(conv_idx);
            if let Some(cp_idx) = cp_idx {
                let cp = &conv.checkpoints[cp_idx].state;
                if let Err(e) = conv.cache.rewind(cp) {
                    tracing::warn!("MLX cache rewind failed ({e}); creating fresh cache");
                    match model.new_cache(CacheOptions::default()) {
                        Ok(cache) => (
                            0usize,
                            ConversationCache {
                                cache,
                                checkpoints: Vec::new(),
                            },
                        ),
                        Err(err) => {
                            let _ = tx.send(StreamChunk::Error(format!("cache init failed: {err}")));
                            return;
                        }
                    }
                } else {
                    conv.checkpoints.truncate(cp_idx + 1);
                    tracing::debug!(
                        "MLX prefix cache HIT (rewind): reused {count}/{} prompt tokens",
                        prompt_tokens.len()
                    );
                    (count, conv)
                }
            } else {
                tracing::debug!(
                    "MLX prefix cache HIT (exact): reused {count}/{} prompt tokens",
                    prompt_tokens.len()
                );
                (count, conv)
            }
        }
        None => {
            if conversations.len() >= MAX_CONVERSATIONS {
                conversations.remove(0);
            }
            match model.new_cache(CacheOptions::default()) {
                Ok(cache) => (
                    0usize,
                    ConversationCache {
                        cache,
                        checkpoints: Vec::new(),
                    },
                ),
                Err(e) => {
                    let _ = tx.send(StreamChunk::Error(format!("cache init failed: {e}")));
                    return;
                }
            }
        }
    };

    conversations.push(conv);
    let conv_slot = conversations.last_mut().unwrap();

    // 3) Run generation with cache, capturing checkpoints at prefill boundaries.
    let mut generation = match model.generate_with_cache(
        Prompt::Tokens(&prompt_tokens),
        options,
        &mut conv_slot.cache,
    ) {
        Ok(gen) => gen,
        Err(e) => {
            let _ = tx.send(StreamChunk::Error(format!("generation start failed: {e}")));
            return;
        }
    };

    let mut completion_tokens: u32 = 0;
    let mut finish_reason = String::from("stop");
    let mut new_checkpoints: Vec<(CacheCheckpoint, bool)> = Vec::new();

    while let Some(event) = generation.next() {
        match event {
            Ok(GenerationEvent::Prefill { processed, .. }) => {
                let abs_pos = cached_tokens + processed;
                if let Some(&(_, is_turn)) = boundaries.iter().find(|(pos, _)| *pos == abs_pos) {
                    if let Ok(cp) = generation.checkpoint() {
                        new_checkpoints.push((cp, is_turn));
                    }
                }
            }
            Ok(GenerationEvent::Token {
                token_id,
                text,
                finish_reason: reason,
                ..
            }) => {
                completion_tokens += 1;
                if let Some(fr) = reason {
                    finish_reason = match fr {
                        FinishReason::Stop => "stop".into(),
                        FinishReason::Length => "length".into(),
                        _ => "stop".into(),
                    };
                }
                if tx
                    .send(StreamChunk::Token {
                        token_id: u32::from(token_id),
                        text_delta: text,
                    })
                    .is_err()
                {
                    // Downstream client disconnected; drop `generation` on-thread.
                    drop(generation);
                    for (cp, is_turn) in new_checkpoints {
                        conv_slot.record_checkpoint(cp, is_turn);
                    }
                    return;
                }
            }
            Err(e) => {
                let _ = tx.send(StreamChunk::Error(format!("MLX decode error: {e}")));
                return;
            }
            _ => {}
        }
    }

    drop(generation);
    for (cp, is_turn) in new_checkpoints {
        conv_slot.record_checkpoint(cp, is_turn);
    }
    if let Ok(end_cp) = conv_slot.cache.checkpoint() {
        conv_slot.record_checkpoint(end_cp, false);
    }

    let _ = tx.send(StreamChunk::Done {
        finish_reason,
        prompt_tokens: prompt_tokens_count,
        completion_tokens,
    });
}

fn spawn_model_worker(path: PathBuf) -> anyhow::Result<ModelWorker> {
    let (cmd_tx, cmd_rx) = mpsc::sync_channel::<WorkerCommand>(16);
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

    let handle = thread::Builder::new()
        .name(format!(
            "velox-mlx-{}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("worker")
        ))
        .spawn(move || {
            with_device(Device::gpu(), || {
                tracing::info!("Loading native MLX model from {:?}", path);
                let mut model = match Model::from_dir(&path) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = ready_tx.send(Err(format!("Model::from_dir failed: {e}")));
                        return;
                    }
                };
                tracing::info!(
                    "Loaded MLX model {:?} (model_type={:?})",
                    path,
                    model.config().model_type
                );
                if ready_tx.send(Ok(())).is_err() {
                    return;
                }

                let mut conversations: Vec<ConversationCache> = Vec::new();
                for cmd in cmd_rx {
                    match cmd {
                        WorkerCommand::Generate { request, tx } => {
                            run_worker_request(&mut model, &mut conversations, request, tx);
                        }
                        WorkerCommand::Shutdown => break,
                    }
                }
            });
        })?;

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(ModelWorker {
            cmd_tx,
            handle: Some(handle),
        }),
        Ok(Err(msg)) => {
            let _ = handle.join();
            anyhow::bail!("{msg}");
        }
        Err(_) => {
            let _ = handle.join();
            anyhow::bail!("MLX worker exited before finishing model load");
        }
    }
}

#[async_trait]
impl InferenceBackend for MlxBackend {
    async fn load_model(&self, path: &Path) -> anyhow::Result<ModelHandle> {
        let path_owned = path.to_path_buf();
        let worker = tokio::task::spawn_blocking(move || -> anyhow::Result<LoadedWorker> {
            if super::qwen4_moe::model::is_qwen4_moe_dir(&path_owned) {
                tracing::info!("Detected qwen4_moe checkpoint at {:?}; using native Rust Qwen4 MLX engine", path_owned);
                Ok(LoadedWorker::Qwen4Moe(
                    super::qwen4_moe::model::spawn_qwen4_worker(path_owned)?,
                ))
            } else {
                Ok(LoadedWorker::MlxLm(spawn_model_worker(path_owned)?))
            }
        })
        .await??;

        let id = uuid::Uuid::new_v4().to_string();
        let handle = ModelHandle {
            id: id.clone(),
            path: path.to_string_lossy().to_string(),
            model_type: ModelType::Llm,
            params_total: 0,
            params_active: 0,
        };
        self.loaded.insert(id, Arc::new(worker));
        Ok(handle)
    }

    async fn unload_model(&self, handle: &ModelHandle) -> anyhow::Result<()> {
        self.loaded.remove(&handle.id);
        Ok(())
    }

    async fn generate(
        &self,
        handle: &ModelHandle,
        request: &GenerateRequest,
    ) -> anyhow::Result<GenerateResult> {
        use futures::StreamExt;

        let mut stream = self.generate_stream(handle, request).await?;
        let mut tokens = Vec::new();
        let mut text = String::new();
        let mut finish_reason = String::from("stop");
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;

        while let Some(chunk) = stream.next().await {
            match chunk {
                StreamChunk::Token {
                    token_id,
                    text_delta,
                } => {
                    tokens.push(token_id);
                    text.push_str(&text_delta);
                }
                StreamChunk::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                }
                StreamChunk::Error(msg) => anyhow::bail!("{msg}"),
            }
        }

        Ok(GenerateResult {
            tokens,
            text,
            finish_reason,
            prompt_tokens,
            completion_tokens,
        })
    }

    async fn generate_stream(
        &self,
        handle: &ModelHandle,
        request: &GenerateRequest,
    ) -> anyhow::Result<BoxStream<'static, StreamChunk>> {
        let worker = self
            .loaded
            .get(&handle.id)
            .map(|r| r.clone())
            .ok_or_else(|| anyhow::anyhow!("Model {} not loaded in MLX backend", handle.id))?;

        let (tx, rx) = tokio_mpsc::unbounded_channel();
        let req_clone = GenerateRequest {
            prompt_tokens: request.prompt_tokens.clone(),
            messages: request.messages.clone(),
            max_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            generation_mode: request.generation_mode,
            speculative_tokens: request.speculative_tokens,
            stop_sequences: request.stop_sequences.clone(),
        };

        match &*worker {
            LoadedWorker::MlxLm(w) => w
                .cmd_tx
                .send(WorkerCommand::Generate {
                    request: req_clone,
                    tx,
                })
                .map_err(|_| anyhow::anyhow!("MLX worker thread is no longer running"))?,
            LoadedWorker::Qwen4Moe(w) => w
                .cmd_tx
                .send(super::qwen4_moe::model::Qwen4Command::Generate {
                    request: req_clone,
                    tx,
                })
                .map_err(|_| anyhow::anyhow!("Qwen4 MLX worker thread is no longer running"))?,
        }

        Ok(Box::pin(UnboundedReceiverStream::new(rx)))
    }

    async fn prefill(&self, _handle: &ModelHandle, _tokens: &[u32]) -> anyhow::Result<PrefillResult> {
        Ok(PrefillResult {
            tokens_processed: 0,
            cache_blocks: vec![],
            time_ms: 0.0,
        })
    }

    async fn embed(&self, _handle: &ModelHandle, _text: &str) -> anyhow::Result<Vec<f32>> {
        anyhow::bail!("Embeddings are not yet implemented in the MLX backend")
    }

    fn answers_start_in_reasoning(&self, handle: &ModelHandle) -> bool {
        self.loaded
            .get(&handle.id)
            .is_some_and(|worker| matches!(**worker, LoadedWorker::Qwen4Moe(_)))
    }

    fn backend_name(&self) -> &str {
        "mlx"
    }

    fn available() -> bool {
        cfg!(target_os = "macos") && cfg!(target_arch = "aarch64")
    }
}
