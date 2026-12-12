use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::preset::AppPreset;
use crate::tools::StagedEdit;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopConfig {
    pub selected_model_id: String,
    #[serde(default)]
    pub image_endpoint: Option<String>,
    /// Optional local `stable-diffusion.cpp` (`sd-cli`) binary path for direct image generation.
    #[serde(default)]
    pub sd_cli_path: Option<String>,
    /// Optional local diffusion model file (`.gguf` or `.safetensors`) used by `sd-cli`.
    #[serde(default)]
    pub sd_model_path: Option<String>,
    #[serde(default)]
    pub personal_context: String,
    pub external_base_url: Option<String>,
    pub external_model_name: Option<String>,
    pub llama_server_path: Option<String>,
    pub custom_instructions: String,
    pub auto_apply_edits: bool,
    /// Ask, auto or accept all: what the agent may do without asking.
    #[serde(default)]
    pub approval_mode: crate::shell_policy::ShellMode,
    pub harness_mode: String,
    /// Set when the person chooses an engine, or after the first switch to an installed Keel CLI.
    #[serde(default)]
    pub harness_pinned: bool,
    pub custom_model_paths: HashMap<String, String>,
    pub recent_workspaces: Vec<String>,
    #[serde(default)]
    pub trusted_mcp_workspaces: Vec<String>,
    /// Preferred context window in tokens (`0` = automatic RAM-aware default).
    #[serde(default)]
    pub context_window: u32,
    /// Where the model runs: `auto`, `graphics`, or `processor`.
    #[serde(default = "default_auto_choice")]
    pub run_where: String,
    /// How much of the model sits on the graphics chip: `auto`, `full`, or `partial`.
    #[serde(default = "default_auto_choice")]
    pub graphics_share: String,
    /// Optional local HTTPS host for pairing Keel Mobile via QR code.
    #[serde(default)]
    pub mobile_host_enabled: bool,
    /// Keep the process (and its schedules) alive in the tray when the window closes,
    /// and start Keel at login. Off by default.
    #[serde(default)]
    pub run_in_background: bool,
    /// Port for the Keel Mobile local HTTPS host (default 11488).
    #[serde(default = "default_mobile_host_port")]
    pub mobile_host_port: u16,
    #[serde(default)]
    pub lan_host_enabled: bool,
    #[serde(default = "default_true")]
    pub lan_require_pin: bool,
    #[serde(default)]
    pub lan_pairing_pin: Option<String>,
    /// Keel CLI tool set for Code mode (`keel --profile`): `minimal`,
    /// `standard` or `full` (the CLI's own default).
    #[serde(default = "default_code_profile")]
    pub code_profile: String,
    /// `auto`, `omlx`, `velox`, `llama` or `external`.
    #[serde(default = "default_engine_mode")]
    pub engine_mode: String,
    #[serde(default)]
    pub velox_bin: Option<String>,
    #[serde(default)]
    pub velox_model_dir: Option<String>,
    #[serde(default = "default_velox_port")]
    pub velox_port: u16,
    #[serde(default)]
    pub llama_model_path: Option<String>,
    #[serde(default = "default_llama_port")]
    pub llama_port: u16,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default)]
    pub allow_loopback_without_key: bool,
    /// Preferred LightFrame port. `0` means 8000 when it is free, otherwise the next free port.
    #[serde(default)]
    pub announced_port: u16,
    #[serde(default)]
    pub named_tunnel_url: Option<String>,
    #[serde(default)]
    pub named_tunnel_name: Option<String>,
    #[serde(default)]
    pub claude_connected: bool,
    /// Default state of the Web Search toggle in the chat composer.
    #[serde(default)]
    pub web_search_default: bool,
    /// `"duckduckgo"` (free, no key), `"brave"`, `"tavily"`, or `"searxng"`.
    #[serde(default = "default_web_search_provider")]
    pub web_search_provider: String,
    /// Optional base URL for self-hosted SearXNG.
    #[serde(default)]
    pub web_search_searxng_url: Option<String>,
}

fn default_web_search_provider() -> String {
    "duckduckgo".to_string()
}

fn default_code_profile() -> String {
    "full".to_string()
}

fn default_true() -> bool {
    true
}

fn default_auto_choice() -> String {
    "auto".to_string()
}

fn default_mobile_host_port() -> u16 {
    11488
}

fn default_engine_mode() -> String {
    "auto".to_string()
}

fn default_velox_port() -> u16 {
    8002
}

fn default_llama_port() -> u16 {
    8088
}

fn default_theme() -> String {
    "light".to_string()
}

fn default_language() -> String {
    "fr".to_string()
}

impl Default for DesktopConfig {
    fn default() -> Self {
        Self {
            image_endpoint: None,
            sd_cli_path: None,
            sd_model_path: None,
            personal_context: String::new(),
            selected_model_id: "bonsai-4b".to_string(),
            external_base_url: None,
            external_model_name: None,
            llama_server_path: None,
            custom_instructions: String::new(),
            auto_apply_edits: false,
            approval_mode: crate::shell_policy::ShellMode::default(),
            harness_mode: "keel".to_string(),
            harness_pinned: false,
            custom_model_paths: HashMap::new(),
            recent_workspaces: Vec::new(),
            trusted_mcp_workspaces: Vec::new(),
            context_window: 0,
            run_where: default_auto_choice(),
            graphics_share: default_auto_choice(),
            mobile_host_enabled: false,
            run_in_background: false,
            mobile_host_port: default_mobile_host_port(),
            lan_host_enabled: false,
            lan_require_pin: true,
            lan_pairing_pin: None,
            code_profile: default_code_profile(),
            engine_mode: default_engine_mode(),
            velox_bin: None,
            velox_model_dir: None,
            velox_port: default_velox_port(),
            llama_model_path: None,
            llama_port: default_llama_port(),
            theme: default_theme(),
            language: default_language(),
            allow_loopback_without_key: false,
            announced_port: 0,
            named_tunnel_url: None,
            named_tunnel_name: None,
            claude_connected: false,
            web_search_default: false,
            web_search_provider: default_web_search_provider(),
            web_search_searxng_url: None,
        }
    }
}

impl DesktopConfig {
    pub fn normalize_workspace_key(workspace: &Path) -> String {
        std::fs::canonicalize(workspace)
            .unwrap_or_else(|_| workspace.to_path_buf())
            .to_string_lossy()
            .into_owned()
    }

    pub fn is_mcp_workspace_trusted(&self, workspace: &Path) -> bool {
        let key = Self::normalize_workspace_key(workspace);
        let raw = workspace.to_string_lossy();
        self.trusted_mcp_workspaces
            .iter()
            .any(|item| item == &key || item == raw.as_ref())
    }

    /// Code's canonical engine is the Keel CLI. An unpinned built-in choice moves
    /// there once, when `keel` is installed. A later Settings choice stays put.
    pub fn adopt_keel_cli_if_unpinned(&mut self, cli_available: bool) -> bool {
        if self.harness_pinned || !cli_available || self.harness_mode != "keel" {
            return false;
        }
        self.harness_mode = "keel-cli".to_string();
        self.harness_pinned = true;
        true
    }

    pub fn set_mcp_workspace_trusted(&mut self, workspace: &Path, trusted: bool) {
        let key = Self::normalize_workspace_key(workspace);
        let raw = workspace.to_string_lossy().into_owned();
        self.trusted_mcp_workspaces
            .retain(|item| item != &key && item != &raw);
        if trusted {
            self.trusted_mcp_workspaces.push(key);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiToolLog {
    pub name: String,
    pub arguments: serde_json::Value,
    pub result: Option<String>,
    pub is_error: bool,
    #[serde(default)]
    pub edit_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiMessage {
    pub id: String,
    pub role: String,
    pub content: String,
    pub thinking: Option<String>,
    pub tool_calls: Vec<UiToolLog>,
    #[serde(default)]
    pub attachments: Vec<crate::documents::Document>,
    #[serde(default = "default_status")]
    pub status: String,
}

fn default_status() -> String {
    "complete".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub project_id: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    pub app_preset: AppPreset,
    pub workspace_path: Option<String>,
    #[serde(default)]
    pub keel_session_log: Option<PathBuf>,
    #[serde(default)]
    pub code_checkout: Option<crate::worktrees::CodeCheckout>,
    #[serde(default)]
    pub applied_code_patch: Option<crate::worktrees::CodePatch>,
    #[serde(default)]
    pub last_code_test: Option<crate::worktrees::CodeTestResult>,
    pub messages: Vec<UiMessage>,
    pub staged_edits: Vec<StagedEdit>,
    pub updated_at: u64,
    /// Tools the person allowed "for this chat", kept with the thread so an
    /// app restart doesn't ask again. Valid only for `allowed_tools_workspace`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools_workspace: Option<String>,
}

impl ChatSession {
    /// Tools allowed for this chat, if they were granted for its current folder.
    pub fn remembered_allowances(&self) -> std::collections::HashSet<String> {
        if self.allowed_tools_workspace == self.workspace_path {
            self.allowed_tools.iter().cloned().collect()
        } else {
            Default::default()
        }
    }

    /// Keep the chat's allowances (for its current folder) with the thread.
    pub fn remember_allowances(&mut self, tools: &std::collections::HashSet<String>) {
        let mut tools: Vec<String> = tools.iter().cloned().collect();
        tools.sort();
        self.allowed_tools_workspace = (!tools.is_empty())
            .then(|| self.workspace_path.clone())
            .flatten();
        self.allowed_tools = tools;
    }
}

impl ChatSession {
    /// Active working directory for tools: the detached Code worktree when present.
    pub fn active_workspace(&self) -> Option<PathBuf> {
        if self.app_preset == AppPreset::Code {
            if let Some(ref checkout) = self.code_checkout {
                return Some(checkout.isolated.clone());
            }
        }
        self.workspace_path.as_deref().map(PathBuf::from)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub project_id: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    pub app_preset: AppPreset,
    pub workspace_path: Option<String>,
    pub message_count: usize,
    pub updated_at: u64,
    #[serde(default)]
    pub latest_reply_status: Option<String>,
    #[serde(default)]
    pub pending_edits: usize,
}

impl From<ChatSession> for SessionSummary {
    fn from(session: ChatSession) -> Self {
        let latest_reply_status = session
            .messages
            .iter()
            .rev()
            .find(|message| message.role == "assistant")
            .map(|message| message.status.clone());
        let pending_edits = session
            .staged_edits
            .iter()
            .filter(|edit| edit.status == crate::tools::StagedEditStatus::Pending)
            .count();
        Self {
            id: session.id,
            title: session.title,
            project_id: session.project_id,
            pinned: session.pinned,
            app_preset: session.app_preset,
            workspace_path: session.workspace_path,
            message_count: session.messages.len(),
            updated_at: session.updated_at,
            latest_reply_status,
            pending_edits,
        }
    }
}

pub fn default_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("velox")
}

pub fn default_config_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("velox")
}

/// Model ids that left the catalog, with the entry an existing config should
/// follow instead. The files are the same kind of model; the id only named a
/// duplicate listing.
const RETIRED_MODEL_IDS: &[(&str, &str)] = &[("bonsai-27b", "bonsai-2.5-27b")];

/// Point a config that still selects a retired model id at its replacement.
fn migrate_selected_model(cfg: &mut DesktopConfig) {
    if let Some((_, replacement)) = RETIRED_MODEL_IDS
        .iter()
        .find(|(old, _)| *old == cfg.selected_model_id)
    {
        cfg.selected_model_id = (*replacement).to_string();
    }
}

pub fn load_config(config_dir: &Path) -> DesktopConfig {
    let path = config_dir.join("config.json");
    let mut cfg = std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    migrate_selected_model(&mut cfg);
    cfg
}

pub fn save_config(config_dir: &Path, cfg: &DesktopConfig) -> Result<()> {
    std::fs::create_dir_all(config_dir)?;
    let path = config_dir.join("config.json");
    crate::projects::write_json(&path, cfg)?;
    Ok(())
}

pub fn sessions_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("sessions")
}

pub fn save_session(data_dir: &Path, session: &ChatSession) -> Result<()> {
    let dir = sessions_dir(data_dir);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{}.json", session.id));
    crate::projects::valid_id(&session.id)?;
    crate::projects::write_json(&path, session)?;
    Ok(())
}

pub fn load_session(data_dir: &Path, id: &str) -> Result<ChatSession> {
    crate::projects::valid_id(id)?;
    let path = sessions_dir(data_dir).join(format!("{id}.json"));
    let raw = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(&raw)?)
}

pub fn delete_session(data_dir: &Path, id: &str) -> Result<()> {
    crate::projects::valid_id(id)?;
    let path = sessions_dir(data_dir).join(format!("{id}.json"));
    if path.is_file() {
        let trash = data_dir.join("trash");
        std::fs::create_dir_all(&trash)?;
        std::fs::rename(path, trash.join(format!("{id}.json")))?;
    }
    Ok(())
}

/// Cache format for the session list. Bump when entry fields change.
const SESSION_INDEX_VERSION: u32 = 1;

/// One cached session summary plus the text used for search.
///
/// The index exists because listing re-read and re-parsed every session file,
/// including attachment payloads; a cached summary only has to be rebuilt when
/// a file's size or mtime changes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SessionIndexEntry {
    id: String,
    title: String,
    project_id: Option<String>,
    pinned: bool,
    app_preset: AppPreset,
    workspace_path: Option<String>,
    message_count: usize,
    updated_at: u64,
    #[serde(default)]
    latest_reply_status: Option<String>,
    #[serde(default)]
    pending_edits: usize,
    mtime_nanos: u64,
    size: u64,
    /// Lowercased message text and attachment names (never image pixels).
    search_text: String,
}

impl SessionIndexEntry {
    fn summary(&self) -> SessionSummary {
        SessionSummary {
            id: self.id.clone(),
            title: self.title.clone(),
            project_id: self.project_id.clone(),
            pinned: self.pinned,
            app_preset: self.app_preset,
            workspace_path: self.workspace_path.clone(),
            message_count: self.message_count,
            updated_at: self.updated_at,
            latest_reply_status: self.latest_reply_status.clone(),
            pending_edits: self.pending_edits,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SessionIndexFile {
    version: u32,
    entries: Vec<SessionIndexEntry>,
}

fn session_index_path(data_dir: &Path) -> PathBuf {
    data_dir.join("session-index.json")
}

fn load_session_index(data_dir: &Path) -> HashMap<String, SessionIndexEntry> {
    let Ok(raw) = std::fs::read_to_string(session_index_path(data_dir)) else {
        return HashMap::new();
    };
    let Ok(file) = serde_json::from_str::<SessionIndexFile>(&raw) else {
        return HashMap::new();
    };
    if file.version != SESSION_INDEX_VERSION {
        return HashMap::new();
    }
    file.entries
        .into_iter()
        .map(|entry| (entry.id.clone(), entry))
        .collect()
}

fn save_session_index(data_dir: &Path, entries: &[SessionIndexEntry]) {
    let file = SessionIndexFile {
        version: SESSION_INDEX_VERSION,
        entries: entries.to_vec(),
    };
    // Best-effort: a read-only data dir must not break listing.
    let _ = crate::projects::write_json(&session_index_path(data_dir), &file);
}

fn file_stamp(path: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let nanos = modified
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos() as u64;
    Some((nanos, meta.len()))
}

/// Build the searchable text once per changed session file.
fn session_search_text(session: &ChatSession) -> String {
    const MAX_SEARCH_CHARS: usize = 512 * 1024;
    let mut out = String::new();
    for message in &session.messages {
        if !message.content.is_empty() {
            out.push_str(&message.content);
            out.push('\n');
        }
        for attachment in &message.attachments {
            out.push_str(&attachment.name);
            out.push('\n');
        }
        if out.len() >= MAX_SEARCH_CHARS {
            break;
        }
    }
    if out.len() > MAX_SEARCH_CHARS {
        let mut end = MAX_SEARCH_CHARS;
        while end > 0 && !out.is_char_boundary(end) {
            end -= 1;
        }
        out.truncate(end);
    }
    out.to_lowercase()
}

fn index_entry(session: ChatSession, mtime_nanos: u64, size: u64) -> SessionIndexEntry {
    let search_text = session_search_text(&session);
    let summary = SessionSummary::from(session);
    SessionIndexEntry {
        id: summary.id,
        title: summary.title,
        project_id: summary.project_id,
        pinned: summary.pinned,
        app_preset: summary.app_preset,
        workspace_path: summary.workspace_path,
        message_count: summary.message_count,
        updated_at: summary.updated_at,
        latest_reply_status: summary.latest_reply_status,
        pending_edits: summary.pending_edits,
        mtime_nanos,
        size,
        search_text,
    }
}

/// Read every session summary through the on-disk index, re-parsing only files
/// whose size or mtime changed and pruning deleted ones.
fn scan_sessions(data_dir: &Path) -> Vec<SessionIndexEntry> {
    let dir = sessions_dir(data_dir);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut cached = load_session_index(data_dir);
    let mut fresh: Vec<SessionIndexEntry> = Vec::new();
    let mut changed = false;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some((mtime_nanos, size)) = file_stamp(&path) else {
            continue;
        };
        let Some(id) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(hit) = cached.remove(id) {
            if hit.mtime_nanos == mtime_nanos && hit.size == size {
                fresh.push(hit);
                continue;
            }
            changed = true;
        } else {
            changed = true;
        }
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(session) = serde_json::from_str::<ChatSession>(&raw) {
                fresh.push(index_entry(session, mtime_nanos, size));
            }
        }
    }
    // Anything left in the cache no longer has a file.
    if !cached.is_empty() {
        changed = true;
    }
    fresh.sort_by_key(|b| (std::cmp::Reverse(b.pinned), std::cmp::Reverse(b.updated_at)));
    if changed {
        save_session_index(data_dir, &fresh);
    }
    fresh
}

pub fn list_sessions(data_dir: &Path) -> Vec<SessionSummary> {
    scan_sessions(data_dir)
        .iter()
        .map(SessionIndexEntry::summary)
        .collect()
}

/// Title and message-text search over the cached index.
///
/// Same matching rules the sidebar used before, without re-reading every
/// session file (or its attachment payloads) per keystroke.
pub fn search_sessions(
    data_dir: &Path,
    query: &str,
    project_id: Option<&str>,
) -> Vec<SessionSummary> {
    let query = query.trim().to_lowercase();
    scan_sessions(data_dir)
        .into_iter()
        .filter(|entry| {
            if let Some(project) = project_id {
                if entry.project_id.as_deref() != Some(project) {
                    return false;
                }
            }
            query.is_empty()
                || entry.title.to_lowercase().contains(&query)
                || entry.search_text.contains(&query)
        })
        .take(100)
        .map(|entry| entry.summary())
        .collect()
}

pub fn tidy_chat_title(raw: &str, limit: usize) -> String {
    const OPENERS: &[&[&str]] = &[
        &["i", "want", "you", "to"],
        &["i'd", "like", "you", "to"],
        &["can", "you"],
        &["could", "you"],
        &["would", "you"],
        &["will", "you"],
        &["help", "me"],
        &["please"],
        &["hey"],
        &["hi"],
        &["hello"],
    ];
    const TRAILING_FILLERS: &[&str] = &[
        "a", "an", "and", "the", "of", "to", "for", "in", "on", "with", "my", "or",
    ];

    fn bare(word: &str) -> String {
        word.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
            .to_lowercase()
    }

    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if first_line.is_empty() || limit == 0 {
        return String::new();
    }

    let mut words: Vec<&str> = Vec::new();
    for word in first_line.split_whitespace() {
        if let Some(prev) = words.last() {
            if prev.eq_ignore_ascii_case(word) {
                continue;
            }
        }
        words.push(word);
    }

    loop {
        let mut stripped = false;
        for opener in OPENERS {
            if opener.len() < words.len()
                && words.iter().zip(opener.iter()).all(|(w, o)| bare(w) == *o)
            {
                words.drain(..opener.len());
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }

    let full = words.join(" ");
    let mut kept: Vec<&str> = Vec::new();
    let mut len = 0usize;
    for word in &words {
        let wlen = word.chars().count();
        let next_len = if kept.is_empty() {
            wlen
        } else {
            len + 1 + wlen
        };
        if next_len > limit {
            break;
        }
        kept.push(word);
        len = next_len;
    }

    let mut title = if kept.is_empty() {
        words
            .first()
            .map(|w| w.chars().take(limit).collect::<String>())
            .unwrap_or_default()
    } else {
        if kept.len() < words.len() {
            while kept.len() > 1
                && kept
                    .last()
                    .is_some_and(|w| TRAILING_FILLERS.contains(&bare(w).as_str()))
            {
                kept.pop();
            }
        }
        kept.join(" ")
    };

    if title.is_empty() {
        title = full.chars().take(limit).collect();
    }

    let trimmed =
        title.trim_matches(|c: char| matches!(c, '?' | '!' | '.' | ',' | ';' | ':' | ' '));
    let mut chars = trimmed.chars();
    match chars.next() {
        Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
        None => String::new(),
    }
}

pub fn recover_interrupted(data: &Path) -> anyhow::Result<()> {
    for summary in list_sessions(data) {
        let mut session = load_session(data, &summary.id)?;
        let mut changed = false;
        for message in &mut session.messages {
            if message.status == "streaming" {
                message.status = "failed".into();
                message.content.push_str("\n\nKeel closed before this reply finished. The partial answer and proposed edits have been kept.");
                changed = true;
            }
        }
        if changed {
            save_session(data, &session)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allow_for_this_chat_survives_a_reload_but_not_a_new_folder() {
        let dir = std::env::temp_dir().join(format!("keel_allow_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut sess: ChatSession = serde_json::from_value(serde_json::json!({
            "id": "s-allow", "title": "t", "app_preset": "code",
            "workspace_path": "/w/a", "messages": [], "staged_edits": [], "updated_at": 1
        }))
        .expect("a thread saved before this field existed still loads");
        assert!(sess.remembered_allowances().is_empty());

        sess.remember_allowances(&["shell".to_string(), "edit_file".to_string()].into());
        save_session(&dir, &sess).unwrap();
        let mut back = load_session(&dir, "s-allow").unwrap();
        let tools = back.remembered_allowances();
        assert!(
            tools.contains("shell") && tools.contains("edit_file"),
            "{tools:?}"
        );

        // Moving the chat to another folder doesn't carry the allowances along.
        back.workspace_path = Some("/w/b".into());
        assert!(back.remembered_allowances().is_empty());
        back.remember_allowances(&Default::default());
        assert!(back.allowed_tools.is_empty() && back.allowed_tools_workspace.is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn round_trips_config_and_sessions() {
        let dir = std::env::temp_dir().join(format!("keel_sess_test_{}", uuid::Uuid::new_v4()));
        let cfg = DesktopConfig {
            custom_instructions: "Be concise.".to_string(),
            ..Default::default()
        };
        save_config(&dir, &cfg).unwrap();
        let loaded = load_config(&dir);
        assert_eq!(loaded.custom_instructions, "Be concise.");

        let sess = ChatSession {
            id: "s1".to_string(),
            title: "Test".to_string(),
            project_id: None,
            pinned: false,
            app_preset: AppPreset::Docs,
            workspace_path: None,
            keel_session_log: None,
            code_checkout: None,
            applied_code_patch: None,
            last_code_test: None,
            messages: vec![],
            staged_edits: vec![],
            updated_at: 42,
            allowed_tools: Vec::new(),
            allowed_tools_workspace: None,
        };
        save_session(&dir, &sess).unwrap();
        let list = list_sessions(&dir);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].title, "Test");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_index_rebuilds_on_change_and_prunes_deleted() {
        let dir = std::env::temp_dir().join(format!("keel_idx_{}", uuid::Uuid::new_v4()));
        let mut session = ChatSession {
            id: "idx1".to_string(),
            title: "First title".to_string(),
            project_id: None,
            pinned: false,
            app_preset: AppPreset::Chat,
            workspace_path: None,
            keel_session_log: None,
            code_checkout: None,
            applied_code_patch: None,
            last_code_test: None,
            messages: vec![UiMessage {
                id: "m1".to_string(),
                role: "user".to_string(),
                content: "The buried word is LANTERN".to_string(),
                thinking: None,
                tool_calls: vec![],
                attachments: vec![],
                status: "complete".to_string(),
            }],
            staged_edits: vec![],
            updated_at: 1,
            allowed_tools: Vec::new(),
            allowed_tools_workspace: None,
        };
        save_session(&dir, &session).unwrap();
        let first = list_sessions(&dir);
        assert_eq!(first.len(), 1);
        assert!(dir.join("session-index.json").is_file(), "index written");

        // Same file, same stamp: the cache is used and still correct.
        assert_eq!(list_sessions(&dir)[0].title, "First title");

        // A real edit invalidates the cached entry.
        session.title = "Second title".to_string();
        session.updated_at = 2;
        save_session(&dir, &session).unwrap();
        let second = list_sessions(&dir);
        assert_eq!(second[0].title, "Second title");
        assert_eq!(second[0].message_count, 1);

        // Removing the file prunes it from the index.
        std::fs::remove_file(sessions_dir(&dir).join("idx1.json")).unwrap();
        assert!(list_sessions(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_uses_message_text_attachment_names_and_project_scope() {
        let dir = std::env::temp_dir().join(format!("keel_idx_search_{}", uuid::Uuid::new_v4()));
        let make =
            |id: &str, title: &str, project: Option<&str>, content: &str, attachment: &str| {
                ChatSession {
                    id: id.to_string(),
                    title: title.to_string(),
                    project_id: project.map(str::to_string),
                    pinned: false,
                    app_preset: AppPreset::Chat,
                    workspace_path: None,
                    keel_session_log: None,
                    code_checkout: None,
                    applied_code_patch: None,
                    last_code_test: None,
                    messages: vec![UiMessage {
                        id: "m".to_string(),
                        role: "user".to_string(),
                        content: content.to_string(),
                        thinking: None,
                        tool_calls: vec![],
                        attachments: vec![crate::documents::Document {
                            id: "d".to_string(),
                            name: attachment.to_string(),
                            kind: "text".to_string(),
                            text: String::new(),
                            truncated: false,
                            image_data_url: Some("data:image/png;base64,ZZZ".to_string()),
                            image_only: false,
                        }],
                        status: "complete".to_string(),
                    }],
                    staged_edits: vec![],
                    updated_at: 1,
                    allowed_tools: Vec::new(),
                    allowed_tools_workspace: None,
                }
            };
        save_session(
            &dir,
            &make("a", "Budget", None, "quarterly figures", "invoice.csv"),
        )
        .unwrap();
        save_session(
            &dir,
            &make("b", "Notes", Some("p1"), "the lantern story", "photo.png"),
        )
        .unwrap();

        let by_text = search_sessions(&dir, "LANTERN", None);
        assert_eq!(by_text.len(), 1);
        assert_eq!(by_text[0].id, "b");
        let by_attachment = search_sessions(&dir, "invoice.csv", None);
        assert_eq!(by_attachment.len(), 1);
        assert_eq!(by_attachment[0].id, "a");
        let by_title = search_sessions(&dir, "budget", None);
        assert_eq!(by_title[0].id, "a");
        assert!(search_sessions(&dir, "", Some("p1"))[0].id == "b");
        assert!(search_sessions(&dir, "", Some("nope")).is_empty());
        // Search text never contains the image payload.
        let index = std::fs::read_to_string(dir.join("session-index.json")).unwrap();
        assert!(!index.contains("ZZZ"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn older_config_keeps_the_selected_model_and_defaults_speed_choices() {
        let dir = std::env::temp_dir().join(format!("keel_cfg_old_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"selected_model_id":"lfm3-1.7b","external_base_url":null,"external_model_name":null,"llama_server_path":"/kept/llama-server","custom_instructions":"","auto_apply_edits":false,"harness_mode":"keel","custom_model_paths":{},"recent_workspaces":[]}"#,
        )
        .unwrap();
        let mut loaded = load_config(&dir);
        assert!(!loaded.harness_pinned);
        assert!(!loaded.run_in_background);
        assert!(loaded.adopt_keel_cli_if_unpinned(true));
        assert_eq!(loaded.harness_mode, "keel-cli");
        assert!(!loaded.adopt_keel_cli_if_unpinned(true));
        loaded.harness_mode = "keel".into();
        assert!(!loaded.adopt_keel_cli_if_unpinned(true));
        assert_eq!(loaded.selected_model_id, "lfm3-1.7b");
        assert_eq!(loaded.run_where, "auto");
        assert_eq!(loaded.graphics_share, "auto");
        assert_eq!(
            loaded.llama_server_path.as_deref(),
            Some("/kept/llama-server")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_config_pointing_at_the_retired_27b_follows_the_remaining_one() {
        let dir = std::env::temp_dir().join(format!("keel_cfg_retired_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = DesktopConfig {
            selected_model_id: "bonsai-27b".into(),
            ..DesktopConfig::default()
        };
        save_config(&dir, &cfg).unwrap();
        assert_eq!(load_config(&dir).selected_model_id, "bonsai-2.5-27b");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tidies_automatic_chat_titles() {
        assert_eq!(
            tidy_chat_title("Can you please make a a yellow yacht photo?", 60),
            "Make a yellow yacht photo"
        );
        assert_eq!(
            tidy_chat_title("Hey, could you summarize the quarterly financial report for the board of directors", 32),
            "Summarize the quarterly"
        );
        assert_eq!(
            tidy_chat_title("\n\n  fix login timeout\nmore details on line 2", 48),
            "Fix login timeout"
        );
        assert_eq!(tidy_chat_title("   ", 48), "");
    }
}
