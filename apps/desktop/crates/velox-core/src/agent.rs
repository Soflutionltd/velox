use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

fn shared_http_client() -> Result<&'static reqwest::Client> {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    if let Some(c) = CLIENT.get() {
        return Ok(c);
    }
    let built = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(10))
        .read_timeout(std::time::Duration::from_secs(180))
        .build()?;
    Ok(CLIENT.get_or_init(|| built))
}

#[derive(Debug)]
pub struct CompletionContextExceeded;

impl std::fmt::Display for CompletionContextExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("This request is too large for the model’s context window. Try shortening it or increasing the context size in Models.")
    }
}

impl std::error::Error for CompletionContextExceeded {}

/// Sends a single non-streaming chat completion request to the active local (or
/// explicitly configured) OpenAI-compatible server and returns the plain text
/// reply with any `<think>...</think>` reasoning block stripped.
pub async fn complete_plain_text(
    base_url: &str,
    model: &str,
    system: &str,
    user: &str,
    max_tokens: usize,
    api_key: Option<&str>,
    direct_reply: bool,
) -> Result<String> {
    let client = shared_http_client()?;
    let endpoint = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let mut payload = json!({
        "model": model,
        "messages": [
            { "role": "system", "content": system },
            { "role": "user", "content": user }
        ],
        "max_tokens": max_tokens.clamp(64, 4096),
        "temperature": 0.6,
        "stream": false
    });
    if direct_reply {
        payload["chat_template_kwargs"] = json!({"enable_thinking": false});
        payload["reasoning_effort"] = json!("none");
    }
    let mut req = client.post(&endpoint).json(&payload);
    if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
        req = req.bearer_auth(key.trim());
    }
    let resp = req.send().await.map_err(|err| {
        if err.is_connect() {
            anyhow::Error::new(EndpointUnreachable {
                is_loopback: crate::runtime::is_loopback_url(base_url),
            })
        } else {
            anyhow::anyhow!(
                "Could not reach your AI model right now. Check that a model is running in Models."
            )
        }
    })?;
    if !resp.status().is_success() {
        let status = resp.status();
        if status == reqwest::StatusCode::BAD_REQUEST {
            let error: Value = resp.json().await.unwrap_or(Value::Null);
            if error.pointer("/error/type").and_then(Value::as_str)
                == Some("exceed_context_size_error")
                || error.pointer("/error/code").and_then(Value::as_str)
                    == Some("context_length_exceeded")
            {
                return Err(CompletionContextExceeded.into());
            }
        }
        bail!("Your AI model returned an error (HTTP {status}). Try again or pick another model.");
    }
    let body: Value = resp
        .json()
        .await
        .context("Your AI model returned an unreadable reply.")?;
    let content = body
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let reasoning = body
        .pointer("/choices/0/message/reasoning_content")
        .or_else(|| body.pointer("/choices/0/message/reasoning"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let raw = if content.trim().is_empty() {
        reasoning
    } else {
        content
    };
    let stripped = visible_model_reply(raw);
    if stripped.is_empty() {
        bail!("Your AI model returned an empty reply. Try again.");
    }
    Ok(stripped)
}

/// Keeps the answer a small local model actually wrote.
///
/// Some models close a thinking tag after the answer and leave nothing after
/// it. The numbered lines or the three check lines are still the reply.
pub fn visible_model_reply(raw: &str) -> String {
    let raw = raw.trim();
    let text = if let Some((before, after)) = raw.rsplit_once("</think>") {
        let after = after.trim();
        if after.is_empty() {
            before.trim()
        } else {
            after
        }
    } else {
        raw
    };
    text.trim().trim_start_matches("<think>").trim().to_string()
}
use std::path::PathBuf;
use std::time::Instant;

use crate::preset::AppPreset;
use crate::shell_policy::{shell_verdict, LiveMode, ShellMode, ShellVerdict};
use crate::compaction::{compact_messages, ChatTurnMessage};
use crate::guard::{
    is_destructive_command, parse_tool_calls_from_text, split_thinking, CircuitBreaker,
    RepeatToolGuard,
};
use crate::mcp::{invoke_mcp_tool, mcp_tools_to_openai_schemas, McpConfigFile, McpToolInfo};
use crate::tools::{
    apply_staged_edit, build_staged_edit, execute_sql_tool, list_workspace_files_for_agent,
    openai_tool_schemas, read_workspace_file, run_shell_in, search_workspace_files_in,
    validate_workspace_root, StagedEdit, StagedEditKind,
};
use crate::web_search::{
    current_utc_date_ymd, read_url, validate_public_url, web_search_with_config, WebSearchConfig,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndpointUnreachable {
    pub is_loopback: bool,
}

impl std::fmt::Display for EndpointUnreachable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_loopback {
            f.write_str("Your local AI engine stopped responding. Try sending your message again, or pick another model.")
        } else {
            f.write_str("Couldn't reach the connected AI server. Check that it is running, or pick another engine in Settings.")
        }
    }
}

impl std::error::Error for EndpointUnreachable {}

/// A shared stop switch for a running answer. Setting it lets the turn end
/// gracefully and keep what it has already written, thought and run, instead
/// of being killed and losing everything.
#[derive(Debug, Clone, Default)]
pub struct CancelFlag(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl CancelFlag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn reset(&self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    AllowOnce,
    Deny,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    ThinkingDelta {
        text: String,
    },
    ContentDelta {
        text: String,
    },
    ToolCallStart {
        name: String,
        arguments: Value,
    },
    ToolCallResult {
        name: String,
        result: String,
        is_error: bool,
        #[serde(default)]
        edit_id: Option<String>,
    },
    StagedEditAdded {
        edit: StagedEdit,
    },
    ApprovalRequired {
        id: String,
        tool: String,
        summary: String,
        arguments: Value,
    },
    Compacted {
        note: String,
    },
    TurnFinished {
        content: String,
        thinking: Option<String>,
        prompt_tokens: u64,
        completion_tokens: u64,
        #[serde(default)]
        context_tokens: u64,
        tokens_per_sec: f64,
        #[serde(default)]
        elapsed_secs: f64,
    },
}

pub struct TurnParams {
    pub base_url: String,
    pub model_name: String,
    pub context_size: usize,
    pub app_preset: AppPreset,
    pub custom_instructions: String,
    pub workspace_root: Option<PathBuf>,
    pub auto_apply_edits: bool,
    pub enable_thinking: bool,
    pub history: Vec<ChatTurnMessage>,
    pub mcp_config: McpConfigFile,
    pub mcp_tools: Vec<McpToolInfo>,
    pub max_steps: usize,
    /// Optional Bearer token for an explicitly connected remote text provider.
    pub api_key: Option<String>,
    /// When true (user enabled Web Search toggle), exposes and pre-allows `web_search` and `read_url`.
    pub web_search_enabled: bool,
    /// Search provider settings (DuckDuckGo default, Brave, Tavily, or SearXNG).
    pub web_search: WebSearchConfig,
    /// How much the agent may do without asking (terminal, web, MCP tools that write).
    pub shell_mode: LiveMode,
    /// The stop switch for this answer.
    pub cancel: CancelFlag,
}

pub struct TurnOutcome {
    pub content: String,
    pub thinking: Option<String>,
    pub staged_edits: Vec<StagedEdit>,
    pub tool_logs: Vec<crate::sessions::UiToolLog>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub tokens_per_sec: f64,
    /// True when the person stopped the answer before it finished on its own.
    pub stopped: bool,
}

/// Runs a multi-step local tool-calling agent turn over an OpenAI-compatible SSE endpoint.
pub async fn run_agent_turn<E, A, AFut>(
    params: TurnParams,
    always_allowed_tools: &mut HashSet<String>,
    mut emit: E,
    mut ask_approval: A,
) -> Result<TurnOutcome>
where
    E: FnMut(AgentEvent),
    A: FnMut(String, String, String, Value) -> AFut,
    AFut: std::future::Future<Output = ApprovalDecision>,
{
    let validated_ws = match &params.workspace_root {
        Some(p) => Some(validate_workspace_root(p)?),
        None => None,
    };
    // The terminal works in every chat: from the project folder when one is
    // open, otherwise from the home folder. The approval mode guards it.
    let shell_dir = validated_ws.clone().or_else(dirs::home_dir);

    let mut messages = Vec::new();
    let system_prompt = build_system_prompt(
        params.app_preset,
        &params.custom_instructions,
        validated_ws.as_deref(),
        params.auto_apply_edits,
        params.enable_thinking,
        params.web_search_enabled,
    );
    messages.push(ChatTurnMessage::text("system", system_prompt));
    let latest_request = params
        .history
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();
    messages.extend(params.history);

    let mcp_schemas = mcp_tools_to_openai_schemas(&params.mcp_tools);
    let has_workspace = validated_ws.is_some();
    let base_allowed: Vec<&str> = if params.app_preset == AppPreset::Chat {
        params.app_preset.allowed_tools().to_vec()
    } else if has_workspace {
        params
            .app_preset
            .tools_for_request(&latest_request)
            .to_vec()
    } else {
        // Without a folder, only tools that do not need workspace paths remain.
        params
            .app_preset
            .allowed_tools()
            .iter()
            .copied()
            .filter(|name| matches!(*name, "run_shell" | "run_sql" | "web_search" | "read_url"))
            .collect()
    };
    let filtered: Vec<&str> = base_allowed
        .into_iter()
        .filter(|name| match *name {
            "run_shell" => shell_dir.is_some(),
            "list_files" | "read_file" | "search_files" | "propose_edit" | "create_file"
            | "delete_file" | "rename_file" => has_workspace,
            "run_sql" => true,
            "web_search" | "read_url" => params.web_search_enabled,
            _ => has_workspace,
        })
        .collect();
    // Clicking the Web Search toggle in the composer is explicit user consent for
    // web lookups on this turn, so do not interrupt with per-query approval modals.
    if params.web_search_enabled {
        always_allowed_tools.insert("web_search".to_string());
        always_allowed_tools.insert("read_url".to_string());
    }
    let tool_schemas = if filtered.is_empty() && mcp_schemas.is_empty() {
        Vec::new()
    } else {
        openai_tool_schemas(&filtered, &mcp_schemas)
    };

    let exposed_tools: HashSet<String> = tool_schemas
        .iter()
        .filter_map(|s| s.get("function")?.get("name")?.as_str().map(String::from))
        .collect();

    let mcp_lookup: HashMap<String, McpToolInfo> = params
        .mcp_tools
        .iter()
        .map(|t| (t.full_name.clone(), t.clone()))
        .collect();

    let client = shared_http_client()?;
    let endpoint = format!("{}/chat/completions", params.base_url.trim_end_matches('/'));

    let mut repeat_guard = RepeatToolGuard::default();
    let mut breaker = CircuitBreaker::default();
    let mut staged_edits = Vec::new();
    let mut tool_logs = Vec::new();
    let mut total_prompt_tokens = 0u64;
    let mut total_completion_tokens = 0u64;
    let mut last_step_context_tokens = 0u64;
    let mut total_thinking = String::new();
    let mut final_content = String::new();
    // Everything the model says out loud across the whole turn, in order, so a
    // stop or a tool-failure halt never throws away words it already wrote.
    let mut total_content = String::new();
    let turn_start = Instant::now();

    let tool_schema_tokens = if tool_schemas.is_empty() {
        0
    } else {
        serde_json::to_string(&tool_schemas)
            .map(|s| s.len() / 4 + 32)
            .unwrap_or(0)
    };
    let budget = ((params.context_size * 4) / 5)
        .saturating_sub(tool_schema_tokens)
        .max(1024);
    let steps = params.max_steps.max(1);
    let mut stopped = false;

    for _step in 0..steps {
        if params.cancel.is_cancelled() {
            stopped = true;
            break;
        }
        let (compacted, did_compact) = compact_messages(messages, budget, 6);
        messages = compacted;
        if did_compact {
            emit(AgentEvent::Compacted {
                note: "Compacted earlier messages to stay inside context budget.".to_string(),
            });
        }

        let est_prompt = crate::compaction::estimate_tokens(&messages);
        if est_prompt > budget {
            bail!("This request is larger than the selected model’s context. Shorten the message or project instructions, or attach a document so Keel can select excerpts.");
        }

        let max_tokens = params
            .context_size
            .saturating_sub(est_prompt + tool_schema_tokens)
            .clamp(512, 8192);

        let resp = stream_completion(
            client,
            &endpoint,
            &params.model_name,
            &messages,
            &tool_schemas,
            true,
            params.enable_thinking,
            max_tokens,
            params.api_key.as_deref(),
            &params.cancel,
            &mut emit,
        )
        .await?;

        total_prompt_tokens += resp.prompt_tokens;
        total_completion_tokens += resp.completion_tokens;
        if resp.prompt_tokens > 0 || resp.completion_tokens > 0 {
            last_step_context_tokens = resp.prompt_tokens + resp.completion_tokens;
        }

        let (inline_think, clean_content) = split_thinking(&resp.content);
        let step_thinking = combine_thinking(&resp.reasoning_content, &inline_think);
        if !step_thinking.is_empty() {
            if !total_thinking.is_empty() {
                total_thinking.push('\n');
            }
            total_thinking.push_str(&step_thinking);
        }

        let (tool_calls, visible_text) = if !resp.tool_calls.is_empty() {
            (resp.tool_calls, clean_content)
        } else {
            parse_tool_calls_from_text(&clean_content)
        };

        if !visible_text.trim().is_empty() {
            if !total_content.is_empty() {
                total_content.push_str("\n\n");
            }
            total_content.push_str(visible_text.trim());
        }

        if params.cancel.is_cancelled() {
            stopped = true;
            break;
        }

        if tool_calls.is_empty() {
            final_content = visible_text;
            break;
        }

        let openai_tool_calls: Vec<Value> = tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments.to_string()
                    }
                })
            })
            .collect();

        messages.push(ChatTurnMessage {
            role: "assistant".to_string(),
            content: visible_text,
            reasoning_content: (!step_thinking.is_empty()).then_some(step_thinking),
            tool_call_id: None,
            tool_calls: Some(Value::Array(openai_tool_calls)),
            image_urls: Vec::new(),
        });

        for tc in tool_calls {
            emit(AgentEvent::ToolCallStart {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            });

            let repeated_nudge = repeat_guard.record(&tc.name, &tc.arguments);

            let exec = if let Some(ref parse_err) = tc.parse_error {
                Err(anyhow::anyhow!(
                    "Invalid JSON arguments for tool `{}` ({parse_err}). Retry with a valid JSON object.",
                    tc.name
                ))
            } else if !exposed_tools.contains(&tc.name) {
                Err(anyhow::anyhow!(
                    "Tool `{}` is not available in this mode",
                    tc.name
                ))
            } else {
                execute_tool_call(
                    &tc.name,
                    &tc.arguments,
                    validated_ws.as_deref(),
                    shell_dir.as_deref(),
                    params.shell_mode.get(),
                    params.auto_apply_edits,
                    &params.web_search,
                    &params.mcp_config,
                    &mcp_lookup,
                    always_allowed_tools,
                    &mut emit,
                    &mut ask_approval,
                )
                .await
            };

            let (result_text, is_error, staged) = match exec {
                Ok((txt, maybe_edit)) => {
                    breaker.record_success();
                    (txt, false, maybe_edit)
                }
                Err(e) => {
                    let tripped = breaker.record_failure();
                    let msg = if tripped {
                        format!("Error: {e}\nCircuit breaker tripped after repeated errors; stopping tool loop.")
                    } else {
                        format!("Error: {e}")
                    };
                    (msg, true, None)
                }
            };

            let staged_id = staged.as_ref().map(|e| e.id.clone());
            if let Some(edit) = staged {
                emit(AgentEvent::StagedEditAdded { edit: edit.clone() });
                staged_edits.push(edit);
            }

            emit(AgentEvent::ToolCallResult {
                name: tc.name.clone(),
                result: result_text.clone(),
                is_error,
                edit_id: staged_id.clone(),
            });

            tool_logs.push(crate::sessions::UiToolLog {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
                result: Some(result_text.clone()),
                is_error,
                edit_id: staged_id,
            });

            let content = match repeated_nudge {
                Some(nudge) => format!("{result_text}\n\nKeel tool-loop note: {nudge}"),
                None => result_text,
            };
            messages.push(ChatTurnMessage {
                role: "tool".to_string(),
                content,
                reasoning_content: None,
                tool_call_id: Some(tc.id),
                tool_calls: None,
                image_urls: Vec::new(),
            });

            if breaker.is_tripped() {
                let note = "Stopped after repeated tool failures. Check the tool output above.";
                final_content = if total_content.trim().is_empty() {
                    note.to_string()
                } else {
                    format!("{}\n\n{note}", total_content.trim())
                };
                let secs = turn_start.elapsed().as_secs_f64().max(0.01);
                let tps = total_completion_tokens as f64 / secs;
                let thinking = (!total_thinking.is_empty()).then_some(total_thinking);
                emit(AgentEvent::TurnFinished {
                    content: final_content.clone(),
                    thinking: thinking.clone(),
                    prompt_tokens: total_prompt_tokens,
                    completion_tokens: total_completion_tokens,
                    context_tokens: last_step_context_tokens,
                    tokens_per_sec: tps,
                    elapsed_secs: secs,
                });
                return Ok(TurnOutcome {
                    content: final_content,
                    thinking,
                    staged_edits,
                    tool_logs,
                    prompt_tokens: total_prompt_tokens,
                    completion_tokens: total_completion_tokens,
                    tokens_per_sec: tps,
                    stopped: false,
                });
            }
        }
    }

    // If the model exhausted its tool steps without writing a final answer, run one
    // final no-tools synthesis pass so all gathered context produces an actual reply.
    if !stopped && final_content.trim().is_empty() && !tool_logs.is_empty() {
        messages.push(ChatTurnMessage::text(
            "user",
            "You have reached the tool step limit for this turn. Using the information you already gathered above, write your complete, well-structured answer now without calling any more tools.",
        ));
        let (compacted, did_compact) = compact_messages(messages, budget, 6);
        messages = compacted;
        if did_compact {
            emit(AgentEvent::Compacted {
                note: "Compacted earlier messages to prepare the final summary.".to_string(),
            });
        }
        let est_prompt = crate::compaction::estimate_tokens(&messages);
        if est_prompt <= budget {
            let synth_max_tokens = params
                .context_size
                .saturating_sub(est_prompt)
                .clamp(512, 4096);
            if let Ok(resp) = stream_completion(
                client,
                &endpoint,
                &params.model_name,
                &messages,
                &tool_schemas,
                false,
                params.enable_thinking,
                synth_max_tokens,
                params.api_key.as_deref(),
                &params.cancel,
                &mut emit,
            )
            .await
            {
                total_prompt_tokens += resp.prompt_tokens;
                total_completion_tokens += resp.completion_tokens;
                if resp.prompt_tokens > 0 || resp.completion_tokens > 0 {
                    last_step_context_tokens = resp.prompt_tokens + resp.completion_tokens;
                }
                let (inline_think, clean_content) = split_thinking(&resp.content);
                let step_thinking = combine_thinking(&resp.reasoning_content, &inline_think);
                if !step_thinking.is_empty() {
                    if !total_thinking.is_empty() {
                        total_thinking.push('\n');
                    }
                    total_thinking.push_str(&step_thinking);
                }
                if !clean_content.trim().is_empty() {
                    final_content = clean_content.clone();
                    if !total_content.is_empty() {
                        total_content.push_str("\n\n");
                    }
                    total_content.push_str(clean_content.trim());
                }
            }
        }
    }

    if final_content.trim().is_empty() && !stopped {
        final_content = "I reached the step limit for this turn. The tool results and any proposed edits are available above; tell me which step to continue.".into();
    }
    // Keep the whole spoken turn when the model narrated across tool calls;
    // otherwise the single final answer.
    let final_content = if total_content.trim().is_empty() {
        final_content
    } else if total_content.contains(final_content.trim()) || final_content.trim().is_empty() {
        total_content.trim().to_string()
    } else {
        format!("{}\n\n{}", total_content.trim(), final_content.trim())
    };
    let secs = turn_start.elapsed().as_secs_f64().max(0.01);
    let tps = total_completion_tokens as f64 / secs;
    let thinking = (!total_thinking.is_empty()).then_some(total_thinking);

    emit(AgentEvent::TurnFinished {
        content: final_content.clone(),
        thinking: thinking.clone(),
        prompt_tokens: total_prompt_tokens,
        completion_tokens: total_completion_tokens,
        context_tokens: last_step_context_tokens,
        tokens_per_sec: tps,
        elapsed_secs: secs,
    });

    Ok(TurnOutcome {
        content: final_content,
        thinking,
        staged_edits,
        tool_logs,
        prompt_tokens: total_prompt_tokens,
        completion_tokens: total_completion_tokens,
        tokens_per_sec: tps,
        stopped,
    })
}

#[allow(clippy::too_many_arguments)]
async fn execute_tool_call<E, A, AFut>(
    name: &str,
    args: &Value,
    workspace: Option<&std::path::Path>,
    shell_dir: Option<&std::path::Path>,
    mode: ShellMode,
    auto_apply: bool,
    web_search_cfg: &WebSearchConfig,
    mcp_config: &McpConfigFile,
    mcp_lookup: &HashMap<String, McpToolInfo>,
    always_allowed: &mut HashSet<String>,
    emit: &mut E,
    ask_approval: &mut A,
) -> Result<(String, Option<StagedEdit>)>
where
    E: FnMut(AgentEvent),
    A: FnMut(String, String, String, Value) -> AFut,
    AFut: std::future::Future<Output = ApprovalDecision>,
{
    match name {
        "list_files" => {
            let root = workspace.context("No workspace folder is selected")?;
            let sub = args.get("path").and_then(|v| v.as_str());
            let max_depth = args
                .get("max_depth")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            Ok((list_workspace_files_for_agent(root, sub, max_depth)?, None))
        }
        "read_file" => {
            let root = workspace.context("No workspace folder is selected")?;
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .context("Missing `path` argument")?;
            let start = args
                .get("start_line")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            let end = args
                .get("end_line")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            Ok((read_workspace_file(root, path, start, end)?, None))
        }
        "search_files" => {
            let root = workspace.context("No workspace folder is selected")?;
            let pattern = args
                .get("pattern")
                .and_then(|v| v.as_str())
                .context("Missing `pattern` argument")?;
            let sub = args.get("path").and_then(|v| v.as_str());
            Ok((search_workspace_files_in(root, pattern, sub)?, None))
        }
        "propose_edit" => {
            let root = workspace.context("No workspace folder is selected")?;
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .context("Missing `path`")?;
            let target = args.get("target").and_then(|v| v.as_str());
            let replacement = args.get("replacement").and_then(|v| v.as_str());
            let mut edit =
                build_staged_edit(root, StagedEditKind::Edit, path, target, replacement, None)?;
            if auto_apply {
                apply_staged_edit(root, &mut edit)?;
                Ok((format!("Applied edit to {path}."), Some(edit)))
            } else {
                Ok((
                    format!("Staged edit for {path} (awaiting user review)."),
                    Some(edit),
                ))
            }
        }
        "create_file" => {
            let root = workspace.context("No workspace folder is selected")?;
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .context("Missing `path`")?;
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let mut edit = build_staged_edit(
                root,
                StagedEditKind::Create,
                path,
                None,
                Some(content),
                None,
            )?;
            if auto_apply {
                apply_staged_edit(root, &mut edit)?;
                Ok((format!("Created/updated {path}."), Some(edit)))
            } else {
                Ok((
                    format!("Staged new file {path} (awaiting user review)."),
                    Some(edit),
                ))
            }
        }
        "delete_file" => {
            let root = workspace.context("No workspace folder is selected")?;
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .context("Missing `path`")?;
            let mut edit = build_staged_edit(root, StagedEditKind::Delete, path, None, None, None)?;
            if auto_apply {
                apply_staged_edit(root, &mut edit)?;
                Ok((format!("Deleted {path}."), Some(edit)))
            } else {
                Ok((
                    format!("Staged deletion of {path} (awaiting user review)."),
                    Some(edit),
                ))
            }
        }
        "rename_file" => {
            let root = workspace.context("No workspace folder is selected")?;
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .context("Missing `path`")?;
            let new_path = args
                .get("new_path")
                .and_then(|v| v.as_str())
                .context("Missing `new_path`")?;
            let mut edit = build_staged_edit(
                root,
                StagedEditKind::Rename,
                path,
                None,
                None,
                Some(new_path),
            )?;
            if auto_apply {
                apply_staged_edit(root, &mut edit)?;
                Ok((format!("Renamed {path} -> {new_path}."), Some(edit)))
            } else {
                Ok((
                    format!("Staged rename {path} -> {new_path} (awaiting user review)."),
                    Some(edit),
                ))
            }
        }
        "run_sql" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .context("Missing `query`")?;
            Ok((execute_sql_tool(workspace, query)?, None))
        }
        "run_shell" => {
            let dir = shell_dir.context("No folder to run commands from")?;
            let command = args
                .get("command")
                .and_then(|v| v.as_str())
                .context("Missing `command`")?;

            if let Some(reason) = is_destructive_command(command) {
                bail!("Blocked destructive shell command `{command}`: {reason}");
            }

            if shell_verdict(mode, command) == ShellVerdict::Ask {
                let req_id = uuid::Uuid::new_v4().to_string();
                let summary = format!("Run shell command: `{command}`");
                emit(AgentEvent::ApprovalRequired {
                    id: req_id.clone(),
                    tool: "run_shell".to_string(),
                    summary: summary.clone(),
                    arguments: args.clone(),
                });
                match ask_approval(req_id, "run_shell".to_string(), summary, args.clone()).await {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::Deny => {
                        bail!("User denied shell command `{command}`");
                    }
                }
            }
            Ok((run_shell_in(dir, command).await?, None))
        }
        "web_search" => {
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .context("Missing `query`")?;
            if mode != ShellMode::AcceptAll && !always_allowed.contains("web_search") {
                let req_id = uuid::Uuid::new_v4().to_string();
                let summary = format!("Search the web for: `{query}`");
                emit(AgentEvent::ApprovalRequired {
                    id: req_id.clone(),
                    tool: "web_search".to_string(),
                    summary: summary.clone(),
                    arguments: args.clone(),
                });
                match ask_approval(req_id, "web_search".to_string(), summary, args.clone()).await {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::Deny => {
                        bail!("User denied web search for `{query}`");
                    }
                }
            }
            Ok((web_search_with_config(web_search_cfg, query).await?, None))
        }
        "read_url" => {
            let raw_url = args
                .get("url")
                .and_then(|v| v.as_str())
                .context("Missing `url`")?;
            let validated = validate_public_url(raw_url)?;
            let url_str = validated.to_string();
            if mode != ShellMode::AcceptAll && !always_allowed.contains("read_url") {
                let req_id = uuid::Uuid::new_v4().to_string();
                let summary = format!("Read web page: `{url_str}`");
                emit(AgentEvent::ApprovalRequired {
                    id: req_id.clone(),
                    tool: "read_url".to_string(),
                    summary: summary.clone(),
                    arguments: args.clone(),
                });
                match ask_approval(req_id, "read_url".to_string(), summary, args.clone()).await {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::Deny => {
                        bail!("User denied reading `{url_str}`");
                    }
                }
            }
            Ok((read_url(&url_str).await?, None))
        }
        other => {
            let info = mcp_lookup
                .get(other)
                .with_context(|| format!("Unknown tool `{other}`"))?;
            if mode != ShellMode::AcceptAll && !info.read_only && !always_allowed.contains(other) {
                let req_id = uuid::Uuid::new_v4().to_string();
                let summary = format!("Run MCP tool `{}` on `{}`", info.name, info.server);
                emit(AgentEvent::ApprovalRequired {
                    id: req_id.clone(),
                    tool: other.to_string(),
                    summary: summary.clone(),
                    arguments: args.clone(),
                });
                match ask_approval(req_id, other.to_string(), summary, args.clone()).await {
                    ApprovalDecision::AllowOnce => {}
                    ApprovalDecision::Deny => {
                        bail!("User denied MCP tool `{other}`");
                    }
                }
            }
            let out = invoke_mcp_tool(
                mcp_config,
                workspace,
                &info.server,
                &info.name,
                args.clone(),
            )
            .await?;
            Ok((out, None))
        }
    }
}

struct StreamedCompletion {
    content: String,
    reasoning_content: String,
    tool_calls: Vec<crate::guard::ParsedToolCall>,
    prompt_tokens: u64,
    completion_tokens: u64,
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn api_messages(messages: &[ChatTurnMessage], include_images: bool) -> Vec<Value> {
    messages
        .iter()
        .map(|message| {
            if include_images {
                message.to_api_value()
            } else {
                let mut stripped = message.clone();
                stripped.strip_images();
                stripped.to_api_value()
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
async fn stream_completion<E>(
    client: &reqwest::Client,
    endpoint: &str,
    model: &str,
    messages: &[ChatTurnMessage],
    tools: &[Value],
    allow_tool_use: bool,
    enable_thinking: bool,
    max_tokens: usize,
    api_key: Option<&str>,
    cancel: &CancelFlag,
    emit: &mut E,
) -> Result<StreamedCompletion>
where
    E: FnMut(AgentEvent),
{
    let had_images = messages.iter().any(ChatTurnMessage::has_images);
    let mut body = json!({
        "model": model,
        "messages": api_messages(messages, true),
        "stream": true,
        "stream_options": { "include_usage": true },
        "chat_template_kwargs": { "enable_thinking": enable_thinking },
        "temperature": 0.5,
        "max_tokens": max_tokens
    });
    if !enable_thinking {
        body["reasoning_effort"] = json!("none");
    }
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
        body["tool_choice"] = json!(if allow_tool_use { "auto" } else { "none" });
    }

    let auth = crate::remote::bearer_authorization(api_key);
    let authenticated = |request: reqwest::RequestBuilder| -> reqwest::RequestBuilder {
        match &auth {
            Some(header) => request.header(reqwest::header::AUTHORIZATION, header),
            None => request,
        }
    };

    let mut resp = authenticated(client.post(endpoint).json(&body))
        .send()
        .await
        .map_err(|_| {
            anyhow::Error::new(EndpointUnreachable {
                is_loopback: crate::runtime::is_loopback_url(endpoint),
            })
        })?;

    if matches!(resp.status().as_u16(), 400 | 422) {
        // Retry once without vendor-specific kwargs for strict OpenAI-compatible servers.
        let mut compat_body = body.clone();
        if let Some(obj) = compat_body.as_object_mut() {
            obj.remove("chat_template_kwargs");
            obj.remove("stream_options");
            obj.remove("reasoning_effort");
        }
        if let Ok(retry_resp) = authenticated(client.post(endpoint).json(&compat_body))
            .send()
            .await
        {
            if retry_resp.status().is_success() {
                resp = retry_resp;
            }
        }
    }

    // Text-only local models may reject multimodal content; fall back to OCR text alone.
    if had_images && matches!(resp.status().as_u16(), 400 | 422) {
        let mut text_only = body.clone();
        if let Some(obj) = text_only.as_object_mut() {
            obj.insert(
                "messages".into(),
                Value::Array(api_messages(messages, false)),
            );
            obj.remove("chat_template_kwargs");
            obj.remove("stream_options");
            obj.remove("reasoning_effort");
        }
        if let Ok(retry_resp) = authenticated(client.post(endpoint).json(&text_only))
            .send()
            .await
        {
            if retry_resp.status().is_success() {
                resp = retry_resp;
            }
        }
    }

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        let lower = err_body.to_ascii_lowercase();
        if lower.contains("exceed") && (lower.contains("context") || lower.contains("token"))
            || lower.contains("n_ctx")
        {
            bail!("This conversation exceeded the model’s context limit. Start a new thread or increase the context window in Settings.");
        }
        if let Ok(parsed) = serde_json::from_str::<Value>(&err_body) {
            if let Some(msg) = parsed
                .get("error")
                .and_then(|e| e.get("message").or(Some(e)))
                .and_then(|m| m.as_str())
                .filter(|m| !m.trim().is_empty())
            {
                let snippet: String = msg.trim().chars().take(240).collect();
                bail!("Your AI returned an error ({status}): {snippet}");
            }
        }
        bail!(
            "Your AI ran into an error ({status}) while replying. Try again, or switch to a different model."
        );
    }

    let mut content = String::new();
    let mut reasoning_content = String::new();
    let mut partial_calls: HashMap<usize, PartialToolCall> = HashMap::new();
    let mut prompt_tokens = 0u64;
    let mut completion_tokens = 0u64;

    let mut decoder = crate::streaming::SseLines::default();
    let mut router = crate::streaming::TextRouter::default();
    let mut stream = resp.bytes_stream();
    let mut received = false;
    let mut finished = false;

    loop {
        if cancel.is_cancelled() {
            break;
        }
        // Wake up regularly even when no token arrives, so a stop is noticed
        // within a quarter second instead of waiting on a stalled engine.
        let next = match tokio::time::timeout(
            std::time::Duration::from_millis(250),
            stream.next(),
        )
        .await
        {
            Ok(item) => item,
            Err(_) => continue,
        };
        let data_lines = match next {
            Some(chunk) => decoder.push(&chunk?)?,
            None => {
                finished = true;
                decoder.finish()?
            }
        };
        for data in data_lines {
            if data == "[DONE]" {
                finished = true;
                continue;
            }
            let val: Value = serde_json::from_str(&data)
                .context("Received an unexpected reply from your AI. Try again.")?;
            if let Some(error) = val.get("error") {
                let message = error
                    .get("message")
                    .and_then(|m| m.as_str())
                    .unwrap_or("Something went wrong while replying.");
                bail!("Your AI reported an error: {message}");
            }
            received = true;

            if let Some(usage) = val.get("usage") {
                if let Some(p) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    prompt_tokens = p;
                }
                if let Some(c) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                    completion_tokens = c;
                }
            }

            let Some(choice) = val
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
            else {
                continue;
            };
            let Some(delta) = choice.get("delta") else {
                continue;
            };

            if let Some(r) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|v| v.as_str()) {
                reasoning_content.push_str(r);
                emit(AgentEvent::ThinkingDelta {
                    text: r.to_string(),
                });
            }

            if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                content.push_str(c);
                for (thinking, text) in router.push(c) {
                    if thinking {
                        emit(AgentEvent::ThinkingDelta { text });
                    } else {
                        emit(AgentEvent::ContentDelta { text });
                    }
                }
            }

            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let entry = partial_calls.entry(idx).or_default();
                    if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                        entry.id = id.to_string();
                    }
                    if let Some(func) = tc.get("function") {
                        if let Some(n) = func.get("name").and_then(|v| v.as_str()) {
                            entry.name.push_str(n);
                        }
                        if let Some(a) = func.get("arguments").and_then(|v| v.as_str()) {
                            entry.arguments.push_str(a);
                        }
                    }
                }
            }
        }
        if finished {
            break;
        }
    }
    for (thinking, text) in router.finish() {
        if thinking {
            emit(AgentEvent::ThinkingDelta { text });
        } else {
            emit(AgentEvent::ContentDelta { text });
        }
    }
    if !received {
        bail!("Your AI didn't return a reply. Try sending your message again.");
    }

    let mut ordered_indices: Vec<usize> = partial_calls.keys().copied().collect();
    ordered_indices.sort_unstable();
    let tool_calls = ordered_indices
        .into_iter()
        .filter_map(|idx| {
            let pc = partial_calls.remove(&idx)?;
            if pc.name.trim().is_empty() {
                return None;
            }
            let trimmed_args = pc.arguments.trim();
            let (args, parse_error) = if trimmed_args.is_empty() {
                (json!({}), None)
            } else {
                match serde_json::from_str::<Value>(trimmed_args) {
                    Ok(v) => (v, None),
                    Err(e) => (json!({}), Some(e.to_string())),
                }
            };
            Some(crate::guard::ParsedToolCall {
                id: if pc.id.is_empty() {
                    format!("call-{idx}")
                } else {
                    pc.id
                },
                name: pc.name,
                arguments: args,
                parse_error,
            })
        })
        .collect();

    if completion_tokens == 0 {
        completion_tokens = ((content.len() + reasoning_content.len()) / 4).max(1) as u64;
    }

    Ok(StreamedCompletion {
        content,
        reasoning_content,
        tool_calls,
        prompt_tokens,
        completion_tokens,
    })
}

fn combine_thinking(reasoning_field: &str, inline_think: &str) -> String {
    match (reasoning_field.trim(), inline_think.trim()) {
        ("", "") => String::new(),
        (a, "") => a.to_string(),
        ("", b) => b.to_string(),
        (a, b) => format!("{a}\n{b}"),
    }
}

fn build_system_prompt(
    preset: AppPreset,
    custom_instructions: &str,
    workspace: Option<&std::path::Path>,
    auto_apply: bool,
    enable_thinking: bool,
    web_search_enabled: bool,
) -> String {
    let mut parts = vec![preset.instructions().to_string()];

    if web_search_enabled {
        let today = current_utc_date_ymd();
        parts.push(format!(
            "Internet search is ENABLED for this turn (today's date is {today}). \
             Use `web_search` to look up current events, recent software releases, prices, weather, \
             documentation, or any fact you are not certain of. Use `read_url` when you need full \
             details from a search result or a link provided by the user. \
             Always cite your web sources inline or at the end using clickable Markdown links `[Title](https://...)`."
        ));
    }

    if let Some(ws) = workspace {
        let mode_note = if auto_apply {
            "File edits you make apply immediately to the workspace."
        } else {
            "File edits (`propose_edit`, `create_file`, `delete_file`, `rename_file`) are staged for user diff review."
        };
        parts.push(format!("Workspace root: `{}`. All tool paths must be relative to this folder; never pass absolute paths. {mode_note}", ws.display()));
    } else {
        parts.push(
            "No workspace folder is currently selected. You can still answer directly, run SQL queries via `run_sql`, and run terminal commands via `run_shell` from the user's home folder."
                .to_string(),
        );
    }

    if !enable_thinking {
        parts.push(
            "Keep reasoning concise and answer directly without long chain-of-thought.".to_string(),
        );
    }

    if !custom_instructions.trim().is_empty() {
        parts.push(format!(
            "User standing instructions:\n{}",
            custom_instructions.trim()
        ));
    }

    parts.join("\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_reply_keeps_an_answer_closed_by_a_think_tag() {
        let buried = "<think>\n1. Harbor morning | Boats wait for the tide.\n</think>";
        assert_eq!(
            visible_model_reply(buried),
            "1. Harbor morning | Boats wait for the tide."
        );
        let after = "draft</think>\nANSWER: Yes\nCONFIDENCE: 100%\nEVIDENCE: Amount due: $42.00";
        assert!(visible_model_reply(after).starts_with("ANSWER: Yes"));
        assert!(visible_model_reply("   ").is_empty());
    }

    #[tokio::test]
    async fn unreachable_loopback_error_never_leaks_http_endpoint_details() {
        // Bind and immediately drop a loopback port so nothing is listening there.
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let params = TurnParams {
            base_url: format!("http://127.0.0.1:{port}/v1"),
            model_name: "bonsai-4b".into(),
            context_size: 4096,
            app_preset: AppPreset::Chat,
            custom_instructions: String::new(),
            workspace_root: None,
            auto_apply_edits: false,
            enable_thinking: false,
            history: vec![ChatTurnMessage::text("user", "Hello")],
            mcp_config: McpConfigFile::default(),
            mcp_tools: vec![],
            max_steps: 1,
            api_key: None,
            web_search_enabled: false,
            web_search: WebSearchConfig::default(),
            shell_mode: LiveMode::new(ShellMode::Ask),
            cancel: CancelFlag::new(),
        };
        let mut allowed = HashSet::new();
        let err = run_agent_turn(
            params,
            &mut allowed,
            |_| {},
            |_, _, _, _| async { ApprovalDecision::Deny },
        )
        .await
        .err()
        .expect("unreachable port should fail");

        let typed = err
            .downcast_ref::<EndpointUnreachable>()
            .expect("error should be typed as EndpointUnreachable");
        assert!(typed.is_loopback);

        let message = err.to_string();
        for forbidden in ["http://", "127.0.0.1", "/v1/chat/completions", "endpoint"] {
            assert!(
                !message.to_lowercase().contains(forbidden),
                "unexpected technical detail `{forbidden}` in: {message}"
            );
        }
    }
}
