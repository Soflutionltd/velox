use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, State};
use tauri_plugin_dialog::DialogExt;
use tokio::sync::{oneshot, Mutex};
use tokio::task::AbortHandle;
use velox_core::agent::{run_agent_turn, AgentEvent, ApprovalDecision, TurnParams};
use velox_core::compaction::ChatTurnMessage;
use velox_core::documents::{self, Document};
use velox_core::integrations::{
    self, claude_backup_present, claude_session_command, claude_settings_path, connect_claude_at,
    disconnect_claude_at, find_cloudflared, lightframe_will_find, load_macos_omlx, random_bearer,
    start_proxy, start_quick_tunnel, tcp_port_accepts, ProxyConfig, RunningProxy, TunnelHandle,
    CLOUDFLARED_DOWNLOAD,
};
use velox_core::mcp::{
    inspect_mcp_servers_with_trust, load_mcp_configs_with_trust, load_global_mcp_config,
    load_workspace_mcp_config, save_global_mcp_config, save_workspace_mcp_config, McpScope,
    external_mcp_sources, parse_mcp_block, scan_external_mcp,
    McpServerConfig, McpServerStatus,
};
use velox_core::models::{gguf_model_name, scan_local_ggufs_in_dir};
use velox_core::preset::AppPreset;
use velox_core::projects::{self, Project, ProjectInfo};
use velox_core::remote::{load_external_api_key, save_external_api_key, validate_external_connect, validate_external_key_transport};
use velox_core::runtime::{
    default_velox_model_dir, find_llama_server, find_velox_bin, has_model_folder, is_loopback_url, warm_up_model, probe_openai_models_with_auth, EngineManager, EngineMode,
    ModelLaunch,
};
use velox_core::sessions::{
    delete_session as delete_session_file, list_sessions, load_session, save_config, save_session,
    search_sessions,
    tidy_chat_title, ChatSession, DesktopConfig, SessionSummary, UiMessage,
};
use velox_core::tools::{apply_staged_edit, validate_workspace_root, StagedEditStatus};
use velox_core::web_search::{web_search_with_config, WebSearchConfig};

/// Tool calls the agent may chain for one request before it has to answer.
const MAX_AGENT_STEPS: usize = 60;
/// Conversation kept for a remote model when Settings leave the context on automatic.
const REMOTE_CONTEXT_SIZE: u32 = 131_072;
/// The agent instructions and tools alone take several thousand tokens.
const LLAMA_CONTEXT_SIZE: u32 = 32_768;
const GATEWAY_SECRET: &str = "http://velox-gateway.local/v1";
const WEB_SEARCH_SECRET: &str = "http://velox-web-search.local/v1";

pub struct AppState {
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
    pub config: Arc<Mutex<DesktopConfig>>,
    pub engine: Arc<Mutex<EngineManager>>,
    pub gateway: Arc<Mutex<Option<RunningProxy>>>,
    pub tunnel: Arc<Mutex<Option<TunnelHandle>>>,
    pub approvals: Arc<StdMutex<HashMap<String, oneshot::Sender<ApprovalDecision>>>>,
    pub approval_wait: Arc<StdMutex<HashMap<String, oneshot::Receiver<ApprovalDecision>>>>,
    pub early_decisions: Arc<StdMutex<HashMap<String, ApprovalDecision>>>,
    /// The approval mode, read again at every tool call of a running answer.
    pub approval_mode: velox_core::shell_policy::LiveMode,
    /// The stop switch for the answer being generated.
    pub cancel: velox_core::agent::CancelFlag,
    pub busy: Arc<AtomicBool>,
    pub active_abort: Arc<Mutex<Option<AbortHandle>>>,
    /// Set once the app tried to start the engine by itself, so "Stop" is respected.
    pub engine_autostarted: AtomicBool,
    pub open_engine_settings: Arc<StdMutex<bool>>,
}

struct BusyGuard(Arc<AtomicBool>);
impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn e<T: ToString>(error: T) -> String {
    error.to_string()
}

pub fn nothing_detected(cfg: &DesktopConfig) -> bool {
    if load_macos_omlx().is_some() {
        return false;
    }
    if find_velox_bin(cfg.velox_bin.as_deref()).is_some() {
        return false;
    }
    if find_llama_server(cfg.llama_server_path.as_deref()).is_some() {
        return false;
    }
    !cfg
        .external_base_url
        .as_ref()
        .is_some_and(|url| !url.trim().is_empty())
}

fn chosen_mode(cfg: &DesktopConfig) -> Option<EngineMode> {
    if cfg.engine_mode != "auto" {
        return EngineMode::parse(&cfg.engine_mode);
    }
    if find_velox_bin(cfg.velox_bin.as_deref()).is_some() {
        return Some(EngineMode::VeloxNative);
    }
    if load_macos_omlx().is_some() {
        return Some(EngineMode::Omlx);
    }
    if find_llama_server(cfg.llama_server_path.as_deref()).is_some() {
        return Some(EngineMode::LlamaServer);
    }
    if cfg
        .external_base_url
        .as_ref()
        .is_some_and(|url| !url.trim().is_empty())
    {
        return Some(EngineMode::External);
    }
    None
}

fn gateway_token(data_dir: &Path) -> String {
    if let Some(existing) = load_external_api_key(data_dir, GATEWAY_SECRET) {
        return existing;
    }
    let token = random_bearer();
    let _ = save_external_api_key(data_dir, GATEWAY_SECRET, Some(&token));
    token
}

fn origin_of(base_url: &str) -> String {
    base_url
        .trim_end_matches('/')
        .trim_end_matches("/v1")
        .to_string()
}

fn port_of(origin: &str) -> u16 {
    let rest = origin.split("://").nth(1).unwrap_or(origin);
    let host = rest.split('/').next().unwrap_or(rest);
    host.rsplit_once(':')
        .and_then(|(_, port)| port.parse().ok())
        .unwrap_or(80)
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineView {
    pub mode: String,
    pub label: String,
    pub model: String,
    pub reachable: bool,
    pub base_url: String,
    pub omlx_available: bool,
    pub omlx_host: String,
    pub omlx_port: u16,
    pub omlx_has_key: bool,
    pub velox_bin: String,
    pub velox_found: bool,
    pub llama_bin: String,
    pub llama_found: bool,
    pub models: Vec<String>,
    pub log_tail: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GatewayView {
    pub running: bool,
    pub port: u16,
    pub url: String,
    pub lightframe_ready: bool,
    pub note: String,
    pub allow_loopback_without_key: bool,
    pub announced_port: u16,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClaudeView {
    pub connected: bool,
    pub settings_path: String,
    pub backup_present: bool,
    pub session_command: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CursorView {
    pub cloudflared_installed: bool,
    pub download_url: String,
    pub running: bool,
    pub tunnel_url: String,
    pub openai_base: String,
    pub token: String,
    pub model: String,
    pub named_url: String,
    pub named_name: String,
    pub local_proxy: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Bootstrap {
    pub version: String,
    pub config: DesktopConfig,
    pub sessions: Vec<SessionSummary>,
    pub projects: Vec<ProjectInfo>,
    pub engine: EngineView,
    pub mcp: Vec<McpServerStatus>,
    pub gateway: GatewayView,
    pub claude: ClaudeView,
    pub cursor: CursorView,
    pub open_engine_settings: bool,
    pub web_search_has_key: bool,
}

async fn attach_engine(state: &AppState) {
    let cfg = state.config.lock().await.clone();
    let mode = chosen_mode(&cfg);
    let mut engine = state.engine.lock().await;
    engine.mode = mode;
    if engine.runtime.is_managed() {
        return;
    }
    match mode {
        Some(EngineMode::Omlx) => {
            if let Some(omlx) = load_macos_omlx() {
                if tcp_port_accepts(&omlx.host, omlx.port) {
                    let model = (!cfg.selected_model_id.is_empty()).then(|| cfg.selected_model_id.clone());
                    engine.runtime.set_external_url(
                        &format!("http://{}:{}/v1", omlx.host, omlx.port),
                        model.or(Some("omlx".into())),
                    );
                }
            }
        }
        Some(EngineMode::External) => {
            if let Some(url) = cfg.external_base_url.clone() {
                engine
                    .runtime
                    .set_external_url(&url, cfg.external_model_name.clone().or(Some("external".into())));
            }
        }
        _ => {}
    }
}

async fn ensure_gateway(state: &AppState) {
    let cfg = state.config.lock().await.clone();
    let (origin, managed_or_external) = {
        let mut engine = state.engine.lock().await;
        let status = engine.runtime.status();
        let up = matches!(status.state.as_str(), "running" | "external");
        (origin_of(&status.base_url), up)
    };
    let mut slot = state.gateway.lock().await;
    if !managed_or_external {
        *slot = None;
        return;
    }
    let mode = state.engine.lock().await.mode;
    let upstream_key = match mode {
        Some(EngineMode::Omlx) => load_macos_omlx().and_then(|s| s.api_key),
        Some(EngineMode::External) => cfg
            .external_base_url
            .as_deref()
            .and_then(|url| load_external_api_key(&state.data_dir, url)),
        _ => None,
    };
    let upstream_port = port_of(&origin);
    let preferred = if cfg.announced_port == 0 {
        integrations::suggested_announced_port()
    } else {
        cfg.announced_port
    };
    let listen_port = if preferred == 0 || preferred == upstream_port {
        0
    } else {
        preferred
    };
    *slot = None;
    if let Ok(proxy) = start_proxy(ProxyConfig {
        upstream: origin,
        upstream_api_key: upstream_key,
        require_bearer: None,
        allow_loopback_without_key: cfg.allow_loopback_without_key,
        local_api_key: Some(gateway_token(&state.data_dir)),
        listen_port,
    })
    .await
    {
        *slot = Some(proxy);
    }
}

/// Keeps a model only when the connected server actually lists it.
/// The inherited Keel default (`bonsai-4b`) is not a model oMLX serves.
/// The model the person picked for this engine. A model chosen at a remote provider is
/// remembered apart, so coming back to the local engine finds its own model again.
fn wanted_model(mode: Option<EngineMode>, cfg: &DesktopConfig, active: Option<&str>) -> String {
    if mode == Some(EngineMode::LlamaServer) {
        let file = || {
            let path = resolve_gguf(Path::new(cfg.llama_model_path.as_deref()?)).ok()?;
            Some(gguf_model_name(&path))
        };
        return active.map(str::to_string).or_else(file).unwrap_or_default();
    }
    let picked = match mode {
        Some(EngineMode::External) => cfg.external_model_name.as_deref(),
        _ => Some(cfg.selected_model_id.as_str()),
    };
    picked
        .filter(|model| !model.is_empty())
        .or(active)
        .unwrap_or_default()
        .to_string()
}

fn velox_model_dir(cfg: &DesktopConfig) -> PathBuf {
    cfg.velox_model_dir
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(default_velox_model_dir)
}

/// Models of the Velox engine: MLX folders and GGUF files, named as the engine names them.
fn local_models(cfg: &DesktopConfig) -> Vec<String> {
    let dir = velox_model_dir(cfg);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|entry| entry.path().join("config.json").is_file())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .chain(scan_local_ggufs_in_dir(&dir, 3).iter().map(|path| gguf_model_name(path)))
        .collect();
    names.sort();
    names.dedup();
    names
}

fn runs_local_engine(mode: Option<EngineMode>) -> bool {
    matches!(mode, Some(EngineMode::VeloxNative | EngineMode::LlamaServer))
}

/// Keeps the chosen model of the active engine.
fn pick_model(cfg: &mut DesktopConfig, model: &str) {
    let Some(model) = nonempty(model) else { return };
    match chosen_mode(cfg) {
        // Its model is the GGUF file chosen in Settings.
        Some(EngineMode::LlamaServer) => {}
        Some(EngineMode::External) => cfg.external_model_name = Some(model),
        _ => cfg.selected_model_id = model,
    }
}

/// What forces the local engine to start again when it changes.
fn engine_choice(cfg: &DesktopConfig) -> (Option<EngineMode>, Option<String>) {
    let mode = chosen_mode(cfg);
    let file = (mode == Some(EngineMode::LlamaServer)).then(|| cfg.llama_model_path.clone());
    (mode, file.flatten())
}

fn model_on_server(preferred: &str, available: &[String]) -> String {
    if !preferred.is_empty() && available.iter().any(|model| model == preferred) {
        return preferred.to_string();
    }
    available
        .first()
        .cloned()
        .unwrap_or_else(|| preferred.to_string())
}

fn lightframe_note(port: u16, running: bool) -> String {
    if !running {
        return "La passerelle n'écoute pas encore. Démarre un moteur pour obtenir une URL.".into();
    }
    if lightframe_will_find(port) {
        "Prêt pour le scan LightFrame.".into()
    } else {
        format!("LightFrame ne trouvera pas cette adresse tout seul. Le scan connaît 8000, 11434, 1234, 9931, 8080 et 1337. L'URL réelle est http://127.0.0.1:{port}/v1.")
    }
}

async fn engine_view(state: &AppState) -> EngineView {
    let cfg = state.config.lock().await.clone();
    let omlx = load_macos_omlx();
    let mut engine = state.engine.lock().await;
    let status = engine.runtime.status();
    let mode = engine.mode.or_else(|| chosen_mode(&cfg));
    let reachable = matches!(status.state.as_str(), "running" | "external") && status.error.is_none();
    let base = if reachable {
        status.base_url.clone()
    } else if let Some(omlx) = &omlx {
        format!("http://{}:{}/v1", omlx.host, omlx.port)
    } else {
        status.base_url.clone()
    };
    let key = match mode {
        Some(EngineMode::Omlx) => omlx.as_ref().and_then(|s| s.api_key.clone()),
        Some(EngineMode::External) => cfg
            .external_base_url
            .as_deref()
            .and_then(|url| load_external_api_key(&state.data_dir, url)),
        _ => None,
    };
    let mut models = if reachable {
        probe_openai_models_with_auth(&base, key.as_deref())
            .await
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let preferred = wanted_model(mode, &cfg, status.active_model_id.as_deref());
    let model = if models.is_empty() || (mode == Some(EngineMode::External) && !preferred.is_empty()) {
        preferred
    } else {
        model_on_server(&preferred, &models)
    };
    // Asleep, the engine still knows the models of its folder.
    if mode == Some(EngineMode::VeloxNative) && models.is_empty() {
        models = local_models(&cfg);
    }
    EngineView {
        mode: mode.map(|m| m.as_config().to_string()).unwrap_or_else(|| "none".into()),
        label: mode.map(|m| m.label().to_string()).unwrap_or_else(|| "Aucun".into()),
        model,
        reachable,
        base_url: base,
        omlx_available: omlx.is_some(),
        omlx_host: omlx.as_ref().map(|s| s.host.clone()).unwrap_or_default(),
        omlx_port: omlx.as_ref().map(|s| s.port).unwrap_or(8000),
        omlx_has_key: omlx.as_ref().and_then(|s| s.api_key.as_ref()).is_some(),
        velox_bin: find_velox_bin(cfg.velox_bin.as_deref())
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        velox_found: find_velox_bin(cfg.velox_bin.as_deref()).is_some(),
        llama_bin: find_llama_server(cfg.llama_server_path.as_deref())
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
        llama_found: find_llama_server(cfg.llama_server_path.as_deref()).is_some(),
        models,
        log_tail: engine.runtime.log_tail(40),
        error: status.error,
    }
}

async fn gateway_view(state: &AppState) -> GatewayView {
    let cfg = state.config.lock().await.clone();
    let guard = state.gateway.lock().await;
    let (running, port) = match guard.as_ref() {
        Some(proxy) => (true, proxy.port),
        None => (false, 0),
    };
    GatewayView {
        running,
        port,
        url: if running {
            format!("http://127.0.0.1:{port}/v1")
        } else {
            String::new()
        },
        lightframe_ready: running && lightframe_will_find(port),
        note: lightframe_note(port, running),
        allow_loopback_without_key: cfg.allow_loopback_without_key,
        announced_port: if cfg.announced_port == 0 {
            integrations::suggested_announced_port()
        } else {
            cfg.announced_port
        },
    }
}

fn claude_view(state: &AppState, cfg: &DesktopConfig, model: &str, gateway: &GatewayView) -> ClaudeView {
    let token = if cfg.allow_loopback_without_key {
        "velox".to_string()
    } else {
        gateway_token(&state.data_dir)
    };
    let base = if gateway.running {
        format!("http://127.0.0.1:{}", gateway.port)
    } else {
        String::new()
    };
    ClaudeView {
        connected: cfg.claude_connected && claude_backup_present(&state.config_dir),
        settings_path: claude_settings_path().display().to_string(),
        backup_present: claude_backup_present(&state.config_dir),
        session_command: if base.is_empty() {
            String::new()
        } else {
            claude_session_command(&base, &token, model)
        },
    }
}

async fn cursor_view(state: &AppState, model: &str) -> CursorView {
    let cfg = state.config.lock().await.clone();
    let tunnel = state.tunnel.lock().await;
    let (running, url, token, local_proxy) = match tunnel.as_ref() {
        Some(handle) => (
            true,
            handle.url.clone(),
            handle.token.clone(),
            format!("http://127.0.0.1:{}", handle.proxy_port),
        ),
        None => (false, String::new(), String::new(), String::new()),
    };
    CursorView {
        cloudflared_installed: find_cloudflared().is_some(),
        download_url: CLOUDFLARED_DOWNLOAD.into(),
        running,
        tunnel_url: url.clone(),
        openai_base: if url.is_empty() {
            String::new()
        } else {
            format!("{url}/v1")
        },
        token,
        model: model.to_string(),
        named_url: cfg.named_tunnel_url.unwrap_or_default(),
        named_name: cfg.named_tunnel_name.unwrap_or_default(),
        local_proxy,
    }
}

async fn mcp_status(state: &AppState, workspace: Option<&Path>) -> Vec<McpServerStatus> {
    let cfg = state.config.lock().await.clone();
    let trusted = workspace
        .map(|path| cfg.is_mcp_workspace_trusted(path))
        .unwrap_or(false);
    let loaded = load_mcp_configs_with_trust(&state.config_dir, workspace, trusted);
    inspect_mcp_servers_with_trust(&loaded, workspace).await
}

async fn snapshot(state: &AppState, workspace: Option<String>) -> Bootstrap {
    attach_engine(state).await;
    ensure_gateway(state).await;
    let cfg = state.config.lock().await.clone();
    let engine = engine_view(state).await;
    let gateway = gateway_view(state).await;
    let ws = workspace
        .as_deref()
        .or_else(|| cfg.recent_workspaces.first().map(String::as_str))
        .map(PathBuf::from);
    let mcp = mcp_status(state, ws.as_deref()).await;
    let open = *state.open_engine_settings.lock().unwrap_or_else(|e| e.into_inner());
    if engine.mode != "none" {
        if let Ok(mut flag) = state.open_engine_settings.lock() {
            *flag = false;
        }
    }
    let open_engine_settings = open && engine.mode == "none";
    let web_search_has_key = load_external_api_key(&state.data_dir, WEB_SEARCH_SECRET)
        .is_some_and(|k| !k.trim().is_empty());
    Bootstrap {
        version: velox_core::version().into(),
        claude: claude_view(state, &cfg, &engine.model, &gateway),
        cursor: cursor_view(state, &engine.model).await,
        sessions: list_sessions(&state.data_dir),
        projects: projects::project_info(&state.data_dir),
        config: cfg,
        engine,
        mcp,
        gateway,
        open_engine_settings,
        web_search_has_key,
    }
}

#[tauri::command]
pub async fn bootstrap(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    if !state.engine_autostarted.swap(true, Ordering::SeqCst) {
        // llama-server reads the whole model when it starts: it waits for the first question.
        let mode = chosen_mode(&*state.config.lock().await);
        if mode == Some(EngineMode::VeloxNative) {
            if let Err(error) = ensure_engine_running(&state).await {
                eprintln!("The Velox engine did not start: {error}");
            }
        }
    }
    Ok(snapshot(&state, None).await)
}

fn fresh_session(title: &str, project_id: Option<String>, workspace: Option<String>) -> ChatSession {
    ChatSession {
        id: uuid::Uuid::new_v4().to_string(),
        title: title.into(),
        project_id,
        pinned: false,
        app_preset: AppPreset::Chat,
        workspace_path: workspace,
        keel_session_log: None,
        code_checkout: None,
        applied_code_patch: None,
        last_code_test: None,
        messages: Vec::new(),
        staged_edits: Vec::new(),
        updated_at: now_epoch(),
        allowed_tools: Vec::new(),
        allowed_tools_workspace: None,
    }
}

#[tauri::command]
pub async fn create_session(
    state: State<'_, AppState>,
    project_id: Option<String>,
) -> Result<ChatSession, String> {
    let mut workspace = None;
    let mut title = "Nouveau chat".to_string();
    if let Some(id) = project_id.as_deref() {
        let project = projects::load_project(&state.data_dir, id).map_err(e)?;
        workspace = project.workspace_path;
        title = project.name;
    }
    let session = fresh_session(&title, project_id, workspace);
    save_session(&state.data_dir, &session).map_err(e)?;
    Ok(session)
}

#[tauri::command]
pub async fn rename_session(state: State<'_, AppState>, id: String, title: String) -> Result<(), String> {
    let mut session = load_session(&state.data_dir, &id).map_err(e)?;
    let title = title.trim();
    if title.is_empty() {
        return Err("Le titre est vide.".into());
    }
    session.title = title.to_string();
    session.updated_at = now_epoch();
    save_session(&state.data_dir, &session).map_err(e)
}

#[tauri::command]
pub async fn delete_session(state: State<'_, AppState>, id: String) -> Result<(), String> {
    delete_session_file(&state.data_dir, &id).map_err(e)
}

#[tauri::command]
pub async fn load_session_cmd(state: State<'_, AppState>, id: String) -> Result<ChatSession, String> {
    load_session(&state.data_dir, &id).map_err(e)
}

#[tauri::command]
pub async fn search_sessions_cmd(
    state: State<'_, AppState>,
    query: String,
) -> Result<Vec<SessionSummary>, String> {
    Ok(search_sessions(&state.data_dir, &query, None))
}

#[tauri::command]
pub async fn list_projects_cmd(state: State<'_, AppState>) -> Result<Vec<Project>, String> {
    Ok(projects::list_projects(&state.data_dir))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NewProject {
    pub name: String,
    pub instructions: String,
    pub workspace_path: String,
}

#[tauri::command]
pub async fn create_project_cmd(state: State<'_, AppState>, project: NewProject) -> Result<Project, String> {
    let root = validate_workspace_root(Path::new(&project.workspace_path)).map_err(e)?;
    let saved = Project {
        id: uuid::Uuid::new_v4().to_string(),
        name: project.name.trim().to_string(),
        instructions: project.instructions,
        workspace_path: Some(root.to_string_lossy().into_owned()),
        documents: Vec::new(),
    };
    projects::save_project(&state.data_dir, &saved).map_err(e)?;
    Ok(saved)
}

#[tauri::command]
pub async fn delete_project_cmd(state: State<'_, AppState>, id: String) -> Result<(), String> {
    projects::valid_id(&id).map_err(e)?;
    let path = state.data_dir.join("projects").join(format!("{id}.json"));
    if path.is_file() {
        std::fs::remove_file(path).map_err(e)?;
    }
    Ok(())
}

#[tauri::command]
pub async fn pick_folder(app: AppHandle) -> Result<Option<String>, String> {
    tokio::task::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_title("Choisir un dossier")
            .blocking_pick_folder()
            .map(|selection| {
                selection
                    .into_path()
                    .map(|path| path.to_string_lossy().into_owned())
                    .map_err(e)
            })
            .transpose()
    })
    .await
    .map_err(e)?
}

#[tauri::command]
pub async fn set_workspace(
    state: State<'_, AppState>,
    session_id: String,
    path: String,
) -> Result<ChatSession, String> {
    let root = validate_workspace_root(Path::new(&path)).map_err(e)?;
    let mut session = load_session(&state.data_dir, &session_id).map_err(e)?;
    session.workspace_path = Some(root.to_string_lossy().into_owned());
    session.updated_at = now_epoch();
    save_session(&state.data_dir, &session).map_err(e)?;
    let mut cfg = state.config.lock().await;
    let folder = session.workspace_path.clone().unwrap_or_default();
    cfg.recent_workspaces.retain(|item| item != &folder);
    cfg.recent_workspaces.insert(0, folder);
    cfg.recent_workspaces.truncate(12);
    save_config(&state.config_dir, &cfg).map_err(e)?;
    Ok(session)
}

/// One file dropped on the window: its document, or why it could not be read.
#[derive(Serialize)]
pub struct DroppedFile {
    name: String,
    document: Option<Document>,
    error: Option<String>,
}

#[tauri::command]
pub async fn import_dropped(paths: Vec<PathBuf>) -> Result<Vec<DroppedFile>, String> {
    tokio::task::spawn_blocking(move || {
        paths
            .iter()
            .filter(|path| path.is_file())
            .map(|path| {
                let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                match documents::import_document(path) {
                    Ok(document) => DroppedFile { name, document: Some(document), error: None },
                    Err(error) => DroppedFile { name, document: None, error: Some(format!("{error:#}")) },
                }
            })
            .collect()
    })
    .await
    .map_err(e)
}

#[tauri::command]
pub async fn import_attachment(app: AppHandle) -> Result<Option<Document>, String> {
    let picked = tokio::task::spawn_blocking(move || {
        app.dialog()
            .file()
            .set_title("Joindre un fichier")
            .blocking_pick_file()
            .map(|selection| selection.into_path().map_err(e))
            .transpose()
    })
    .await
    .map_err(e)??;
    let Some(path) = picked else {
        return Ok(None);
    };
    documents::import_document(&path).map(Some).map_err(e)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SendInput {
    pub session_id: String,
    pub prompt: String,
    pub attachments: Vec<Document>,
    #[serde(default)]
    pub web_search_enabled: bool,
}

#[tauri::command]
pub async fn send_message(
    app: AppHandle,
    state: State<'_, AppState>,
    input: SendInput,
) -> Result<ChatSession, String> {
    if state.busy.swap(true, Ordering::SeqCst) {
        return Err("Une réponse est déjà en cours.".into());
    }
    let _busy = BusyGuard(state.busy.clone());
    ensure_engine_running(&state).await?;
    attach_engine(&state).await;
    let mut session = load_session(&state.data_dir, &input.session_id).map_err(e)?;
    if input.prompt.trim().is_empty() {
        return Err("Écris un message.".into());
    }
    if session.messages.is_empty() {
        let title = tidy_chat_title(&input.prompt, 56);
        if !title.is_empty() && (session.title == "Nouveau chat" || session.title.is_empty()) {
            session.title = if title.is_empty() { session.title } else { title };
        }
    }
    session.messages.push(UiMessage {
        id: uuid::Uuid::new_v4().to_string(),
        role: "user".into(),
        content: input.prompt.clone(),
        thinking: None,
        tool_calls: Vec::new(),
        attachments: input.attachments,
        status: "complete".into(),
    });
    session.updated_at = now_epoch();
    save_session(&state.data_dir, &session).map_err(e)?;

    let cfg = state.config.lock().await.clone();
    let (base_url, model_name, context_size, api_key, reachable) = {
        let mut engine = state.engine.lock().await;
        let status = engine.runtime.status();
        let reachable = matches!(status.state.as_str(), "running" | "external");
        let key = match engine.mode {
            Some(EngineMode::Omlx) => load_macos_omlx().and_then(|s| s.api_key),
            Some(EngineMode::External) => cfg
                .external_base_url
                .as_deref()
                .and_then(|url| load_external_api_key(&state.data_dir, url)),
            _ => None,
        };
        let preferred = wanted_model(engine.mode, &cfg, status.active_model_id.as_deref());
        let listed = probe_openai_models_with_auth(&status.base_url, key.as_deref())
            .await
            .unwrap_or_default();
        let model = if listed.is_empty() || (engine.mode == Some(EngineMode::External) && !preferred.is_empty()) {
            preferred
        } else {
            model_on_server(&preferred, &listed)
        };
        // llama-server fixes its context when it starts; the Velox engine does not.
        let configured = (cfg.context_window > 0).then_some(cfg.context_window);
        let active = status.active_context_size.filter(|size| *size > 0);
        let ctx = if engine.mode == Some(EngineMode::VeloxNative) {
            configured.or(active)
        } else {
            active.or(configured)
        };
        let ctx = ctx
            .unwrap_or(if is_loopback_url(&status.base_url) {
                8192
            } else {
                REMOTE_CONTEXT_SIZE
            });
        (status.base_url.clone(), model, ctx as usize, key, reachable)
    };
    if !reachable || model_name.is_empty() {
        return Err("Aucun moteur ne répond. Ouvre Paramètres, choisis un moteur et démarre-le.".into());
    }

    let mut instructions = cfg.custom_instructions.clone();
    if !cfg.personal_context.trim().is_empty() {
        instructions.push_str("\n\nPersistent memory:\n");
        instructions.push_str(cfg.personal_context.trim());
    }
    if let Some(project_id) = session.project_id.clone() {
        if let Ok(project) = projects::load_project(&state.data_dir, &project_id) {
            if !project.instructions.trim().is_empty() {
                instructions.push_str("\n\nProject instructions:\n");
                instructions.push_str(project.instructions.trim());
            }
        }
    }
    let workspace = session.workspace_path.clone().map(PathBuf::from);
    let trusted = workspace
        .as_deref()
        .map(|path| cfg.is_mcp_workspace_trusted(path))
        .unwrap_or(false);
    let loaded = load_mcp_configs_with_trust(&state.config_dir, workspace.as_deref(), trusted);
    let mcp_tools = inspect_mcp_servers_with_trust(&loaded, workspace.as_deref()).await;
    let tools = mcp_tools
        .iter()
        .filter(|server| server.error.is_none() && server.enabled && server.trusted)
        .flat_map(|server| server.tools.clone())
        .collect::<Vec<_>>();
    let history = session
        .messages
        .iter()
        .filter(|message| message.role == "user" || message.role == "assistant")
        .map(|message| {
            let mut content = message.content.clone();
            for doc in &message.attachments {
                content.push_str(&format!("\n\n[Attachment {}]\n{}", doc.name, doc.text));
            }
            ChatTurnMessage::text(message.role.clone(), content)
        })
        .collect();
    let web_search_cfg = WebSearchConfig {
        provider: cfg.web_search_provider.clone(),
        api_key: load_external_api_key(&state.data_dir, WEB_SEARCH_SECRET),
        searxng_url: cfg.web_search_searxng_url.clone(),
    };
    let params = TurnParams {
        base_url,
        model_name,
        context_size,
        app_preset: AppPreset::Chat,
        custom_instructions: instructions,
        workspace_root: workspace,
        auto_apply_edits: cfg.auto_apply_edits,
        enable_thinking: true,
        history,
        mcp_config: loaded.active,
        mcp_tools: tools,
        max_steps: MAX_AGENT_STEPS,
        api_key,
        web_search_enabled: input.web_search_enabled,
        web_search: web_search_cfg,
        shell_mode: state.approval_mode.clone(),
        cancel: state.cancel.clone(),
    };
    state.cancel.reset();
    let mut allowed: HashSet<String> = session.remembered_allowances();
    let approvals = state.approvals.clone();
    let waiters = state.approval_wait.clone();
    let early = state.early_decisions.clone();
    let emit_app = app.clone();
    let handle = tokio::spawn(async move {
        run_agent_turn(
            params,
            &mut allowed,
            {
                let approvals = approvals.clone();
                let waiters = waiters.clone();
                let early = early.clone();
                let emit_app = emit_app.clone();
                move |event| {
                    if let AgentEvent::ApprovalRequired { id, .. } = &event {
                        let (tx, rx) = oneshot::channel();
                        if let Some(decision) = early.lock().ok().and_then(|mut map| map.remove(id)) {
                            let _ = tx.send(decision);
                        } else if let Ok(mut map) = approvals.lock() {
                            map.insert(id.clone(), tx);
                        }
                        if let Ok(mut map) = waiters.lock() {
                            map.insert(id.clone(), rx);
                        }
                    }
                    let _ = emit_app.emit("velox://agent", &event);
                }
            },
            {
                let waiters = waiters.clone();
                move |id, _tool, _summary, _args| {
                    let waiters = waiters.clone();
                    async move {
                        let rx = waiters.lock().ok().and_then(|mut map| map.remove(&id));
                        match rx {
                            Some(rx) => match tokio::time::timeout(Duration::from_secs(600), rx).await {
                                Ok(Ok(decision)) => decision,
                                _ => ApprovalDecision::Deny,
                            },
                            None => ApprovalDecision::Deny,
                        }
                    }
                }
            },
        )
        .await
        .map(|outcome| (outcome, allowed))
    });
    {
        let mut abort = state.active_abort.lock().await;
        *abort = Some(handle.abort_handle());
    }
    let joined = handle.await;
    {
        let mut abort = state.active_abort.lock().await;
        *abort = None;
    }
    let (outcome, allowed) = match joined {
        Ok(Ok(pair)) => pair,
        Ok(Err(error)) => return Err(error.to_string()),
        Err(_) => return Err("Génération arrêtée.".into()),
    };
    session.staged_edits.extend(outcome.staged_edits);
    // Keep what the answer produced, even when stopped early, so the thread
    // never loses the model's words, thoughts or tool calls. Skip only a stop
    // that produced nothing at all.
    let produced_something =
        !outcome.content.trim().is_empty() || outcome.thinking.is_some() || !outcome.tool_logs.is_empty();
    if produced_something {
        session.messages.push(UiMessage {
            id: uuid::Uuid::new_v4().to_string(),
            role: "assistant".into(),
            content: outcome.content,
            thinking: outcome.thinking,
            tool_calls: outcome.tool_logs,
            attachments: Vec::new(),
            status: if outcome.stopped { "stopped".into() } else { "complete".into() },
        });
    }
    session.remember_allowances(&allowed);
    session.updated_at = now_epoch();
    save_session(&state.data_dir, &session).map_err(e)?;
    Ok(session)
}

#[tauri::command]
pub async fn stop_generation(state: State<'_, AppState>) -> Result<(), String> {
    // Ask the turn to stop and let it finish gracefully: it saves what it has
    // already written. Any approval modal waiting for the person is released as
    // a refusal so the turn is not stuck.
    state.cancel.cancel();
    if let Ok(mut approvals) = state.approvals.lock() {
        for (_id, tx) in approvals.drain() {
            let _ = tx.send(ApprovalDecision::Deny);
        }
    }
    Ok(())
}

#[tauri::command]
pub async fn respond_approval(state: State<'_, AppState>, id: String, decision: String) -> Result<(), String> {
    let decision = match decision.as_str() {
        "allow_once" => ApprovalDecision::AllowOnce,
        _ => ApprovalDecision::Deny,
    };
    if let Some(tx) = state.approvals.lock().map_err(e)?.remove(&id) {
        let _ = tx.send(decision);
    } else if let Ok(mut early) = state.early_decisions.lock() {
        early.insert(id, decision);
    }
    Ok(())
}

fn mutate_edit<F>(state: &AppState, session_id: &str, edit_id: &str, op: F) -> Result<ChatSession, String>
where
    F: FnOnce(&Path, &mut velox_core::tools::StagedEdit) -> Result<(), String>,
{
    let mut session = load_session(&state.data_dir, session_id).map_err(e)?;
    let root = session
        .workspace_path
        .clone()
        .ok_or_else(|| "Choisis un dossier avant d'appliquer un diff.".to_string())?;
    let root = PathBuf::from(root);
    let edit = session
        .staged_edits
        .iter_mut()
        .find(|edit| edit.id == edit_id)
        .ok_or_else(|| "Modification introuvable.".to_string())?;
    op(&root, edit)?;
    session.updated_at = now_epoch();
    save_session(&state.data_dir, &session).map_err(e)?;
    Ok(session)
}

#[tauri::command]
pub async fn apply_edit(state: State<'_, AppState>, session_id: String, edit_id: String) -> Result<ChatSession, String> {
    mutate_edit(&state, &session_id, &edit_id, |root, edit| {
        apply_staged_edit(root, edit).map_err(e)
    })
}

#[tauri::command]
pub async fn discard_edit(state: State<'_, AppState>, session_id: String, edit_id: String) -> Result<ChatSession, String> {
    mutate_edit(&state, &session_id, &edit_id, |_root, edit| {
        edit.status = StagedEditStatus::Discarded;
        Ok(())
    })
}

#[tauri::command]
pub async fn apply_all_edits(state: State<'_, AppState>, session_id: String) -> Result<ChatSession, String> {
    let mut session = load_session(&state.data_dir, &session_id).map_err(e)?;
    let root = session
        .workspace_path
        .clone()
        .ok_or_else(|| "Choisis un dossier avant d'appliquer un diff.".to_string())?;
    let root = PathBuf::from(root);
    for edit in &mut session.staged_edits {
        if edit.status == StagedEditStatus::Pending {
            apply_staged_edit(&root, edit).map_err(e)?;
        }
    }
    session.updated_at = now_epoch();
    save_session(&state.data_dir, &session).map_err(e)?;
    Ok(session)
}

#[tauri::command]
pub async fn discard_all_edits(state: State<'_, AppState>, session_id: String) -> Result<ChatSession, String> {
    let mut session = load_session(&state.data_dir, &session_id).map_err(e)?;
    for edit in &mut session.staged_edits {
        if edit.status == StagedEditStatus::Pending {
            edit.status = StagedEditStatus::Discarded;
        }
    }
    session.updated_at = now_epoch();
    save_session(&state.data_dir, &session).map_err(e)?;
    Ok(session)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineForm {
    pub mode: String,
    pub velox_bin: String,
    pub velox_model_dir: String,
    pub velox_port: u16,
    pub llama_bin: String,
    pub llama_model: String,
    pub llama_port: u16,
    pub external_url: String,
    pub external_key: String,
    pub clear_key: bool,
    pub context_window: u32,
    pub selected_model_id: String,
}

#[tauri::command]
pub async fn save_engine(state: State<'_, AppState>, form: EngineForm) -> Result<Bootstrap, String> {
    if !form.external_url.trim().is_empty() {
        let url = provider_address(&form.external_url, &form.external_key)?;
        if form.clear_key {
            save_external_api_key(&state.data_dir, &url, None).map_err(e)?;
        } else if !form.external_key.trim().is_empty() {
            save_external_api_key(&state.data_dir, &url, Some(form.external_key.trim())).map_err(e)?;
        }
    }
    let mode_changed;
    {
        let mut cfg = state.config.lock().await;
        let previous = engine_choice(&cfg);
        cfg.engine_mode = form.mode;
        cfg.velox_bin = nonempty(&form.velox_bin);
        cfg.velox_model_dir = nonempty(&form.velox_model_dir);
        if form.velox_port > 0 {
            cfg.velox_port = form.velox_port;
        }
        cfg.llama_server_path = nonempty(&form.llama_bin);
        cfg.llama_model_path = nonempty(&form.llama_model);
        if form.llama_port > 0 {
            cfg.llama_port = form.llama_port;
        }
        cfg.external_base_url = nonempty(&form.external_url).map(|url| url.trim_end_matches('/').to_string());
        cfg.context_window = form.context_window;
        // The field still names the model of the engine that was active before the change.
        if engine_choice(&cfg) == previous {
            pick_model(&mut cfg, &form.selected_model_id);
        }
        mode_changed = engine_choice(&cfg) != previous;
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    {
        let mut engine = state.engine.lock().await;
        if mode_changed || !engine.runtime.is_managed() {
            engine.runtime.stop_sync();
        }
        engine.mode = None;
    }
    if chosen_mode(&*state.config.lock().await) == Some(EngineMode::VeloxNative) {
        ensure_engine_running(&state).await?;
    }
    Ok(snapshot(&state, None).await)
}

fn nonempty(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_string())
}

#[tauri::command]
pub async fn start_engine(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    launch_engine(&state).await?;
    Ok(snapshot(&state, None).await)
}

/// Starts the engine this app manages, when it is not running yet. The Velox engine reads its
/// model at the first question, llama-server as it starts.
async fn ensure_engine_running(state: &AppState) -> Result<(), String> {
    let cfg = state.config.lock().await.clone();
    if !runs_local_engine(chosen_mode(&cfg)) || state.engine.lock().await.runtime.is_managed() {
        return Ok(());
    }
    launch_engine(state).await
}

/// Makes the Velox engine read the model from disk while the person is still typing.
#[tauri::command]
pub async fn warm_model(state: State<'_, AppState>, model: String) -> Result<(), String> {
    let cfg = state.config.lock().await.clone();
    let mode = chosen_mode(&cfg);
    if mode == Some(EngineMode::LlamaServer) {
        return ensure_engine_running(&state).await;
    }
    if mode != Some(EngineMode::VeloxNative) || model.is_empty() {
        return Ok(());
    }
    ensure_engine_running(&state).await?;
    let base_url = state.engine.lock().await.runtime.status().base_url;
    warm_up_model(&base_url, &model).await.map_err(e)
}

fn provider_address(url: &str, key: &str) -> Result<String, String> {
    let url = url.trim().trim_end_matches('/').to_string();
    validate_external_connect(&url, true).map_err(e)?;
    if !key.trim().is_empty() {
        validate_external_key_transport(&url).map_err(e)?;
    }
    Ok(url)
}

/// Models offered by an online provider, with the key just typed or the one already saved.
#[tauri::command]
pub async fn provider_models(
    state: State<'_, AppState>,
    url: String,
    key: String,
) -> Result<Vec<String>, String> {
    let url = provider_address(&url, &key)?;
    let key = nonempty(&key).or_else(|| load_external_api_key(&state.data_dir, &url));
    let mut models = probe_openai_models_with_auth(&url, key.as_deref())
        .await
        .map_err(|error| {
            let text = error.to_string();
            if text.contains("401") || text.contains("403") {
                "Ce service refuse la clé API. Vérifiez-la, puis réessayez.".to_string()
            } else {
                format!("Ce service ne répond pas : {text}")
            }
        })?;
    models.sort();
    Ok(models)
}

/// Makes an online provider the active engine. The local model leaves memory.
#[tauri::command]
pub async fn use_provider(
    state: State<'_, AppState>,
    url: String,
    key: String,
    model: String,
) -> Result<Bootstrap, String> {
    let url = provider_address(&url, &key)?;
    let model = nonempty(&model).ok_or("Choisis un modèle.")?;
    if let Some(key) = nonempty(&key) {
        save_external_api_key(&state.data_dir, &url, Some(&key)).map_err(e)?;
    }
    {
        let mut cfg = state.config.lock().await;
        cfg.engine_mode = EngineMode::External.as_config().into();
        cfg.external_base_url = Some(url);
        cfg.external_model_name = Some(model);
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    state.engine.lock().await.runtime.stop_sync();
    attach_engine(&state).await;
    Ok(snapshot(&state, None).await)
}

/// Sets what the agent may do without asking: `ask`, `auto` or `accept_all`.
#[tauri::command]
pub async fn set_approval_mode(
    state: State<'_, AppState>,
    mode: velox_core::shell_policy::ShellMode,
) -> Result<velox_core::shell_policy::ShellMode, String> {
    let mut cfg = state.config.lock().await;
    cfg.approval_mode = mode;
    state.approval_mode.set(mode);
    save_config(&state.config_dir, &cfg).map_err(e)?;
    Ok(mode)
}

/// Whether a request still needs the person in the current mode: the
/// picker uses it to settle a request already on screen when the mode changes.
#[tauri::command]
pub async fn approval_still_needed(state: State<'_, AppState>, tool: String, command: Option<String>) -> Result<bool, String> {
    use velox_core::shell_policy::{shell_verdict, ShellMode, ShellVerdict};
    let mode = state.approval_mode.get();
    Ok(match (tool.as_str(), command) {
        ("run_shell", Some(command)) => shell_verdict(mode, &command) == ShellVerdict::Ask,
        ("run_shell", None) => true,
        _ => mode != ShellMode::AcceptAll,
    })
}

/// Lets the agent write in the chosen folder without a review, or asks for one again.
#[tauri::command]
pub async fn set_direct_edits(state: State<'_, AppState>, enabled: bool) -> Result<bool, String> {
    let mut cfg = state.config.lock().await;
    cfg.auto_apply_edits = enabled;
    save_config(&state.config_dir, &cfg).map_err(e)?;
    Ok(enabled)
}

async fn launch_engine(state: &AppState) -> Result<(), String> {
    let cfg = state.config.lock().await.clone();
    let mode = chosen_mode(&cfg).ok_or_else(|| "Choisis un moteur dans Paramètres.".to_string())?;
    {
        let mut engine = state.engine.lock().await;
        engine.mode = Some(mode);
        match mode {
            EngineMode::Omlx => {
                let omlx = load_macos_omlx().ok_or_else(|| "oMLX n'est pas installé (pas de ~/.omlx/settings.json).".to_string())?;
                if !tcp_port_accepts(&omlx.host, omlx.port) {
                    return Err(format!("oMLX n'écoute pas sur {}:{}", omlx.host, omlx.port));
                }
                let model = (!cfg.selected_model_id.is_empty()).then(|| cfg.selected_model_id.clone());
                engine.runtime.set_external_url(
                    &format!("http://{}:{}/v1", omlx.host, omlx.port),
                    model.or(Some("omlx".into())),
                );
            }
            EngineMode::VeloxNative => {
                let bin = find_velox_bin(cfg.velox_bin.as_deref())
                    .ok_or_else(|| "Binaire Velox introuvable. Renseigne VELOX_BIN ou le chemin.".to_string())?;
                let dir = velox_model_dir(&cfg);
                // Without any model the engine would download one before it answers.
                if !has_model_folder(&dir) {
                    return Err(format!("Aucun modèle dans {}. Choisis un autre dossier de modèles.", dir.display()));
                }
                let model = if cfg.selected_model_id.is_empty() {
                    "velox"
                } else {
                    cfg.selected_model_id.as_str()
                };
                engine
                    .runtime
                    .start_velox(&bin, &dir, cfg.velox_port, model, cfg.context_window)
                    .await
                    .map_err(e)?;
            }
            EngineMode::LlamaServer => {
                let model_path = cfg
                    .llama_model_path
                    .clone()
                    .ok_or_else(|| "Indique un fichier ou un dossier GGUF pour llama-server.".to_string())?;
                let model_file = resolve_gguf(Path::new(&model_path))?;
                let ctx = if cfg.context_window > 0 { cfg.context_window } else { LLAMA_CONTEXT_SIZE };
                let id = gguf_model_name(&model_file);
                let offload = Vec::new();
                let launch = ModelLaunch {
                    model_id: &id,
                    model_path: &model_file,
                    context_size: ctx,
                    custom_bin: cfg.llama_server_path.as_deref(),
                    offload_args: &offload,
                    run_where: "auto",
                    graphics_share: "auto",
                    settings_bin: cfg.llama_server_path.as_deref(),
                };
                engine.runtime.start_model(launch).await.map_err(e)?;
            }
            EngineMode::External => {
                let url = cfg
                    .external_base_url
                    .clone()
                    .ok_or_else(|| "Indique l'URL du serveur externe.".to_string())?;
                engine.runtime.set_external_url(
                    &url,
                    cfg.external_model_name.clone().or(cfg.selected_model_id.clone().into()),
                );
            }
        }
    }
    Ok(())
}

fn resolve_gguf(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    scan_local_ggufs_in_dir(path, 3)
        .into_iter()
        .next()
        .ok_or_else(|| "Aucun fichier GGUF dans ce dossier.".into())
}

#[tauri::command]
pub async fn stop_engine(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    state.engine.lock().await.runtime.stop().await;
    *state.gateway.lock().await = None;
    Ok(snapshot(&state, None).await)
}

#[tauri::command]
pub async fn restart_engine(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    state.engine.lock().await.runtime.stop().await;
    start_engine(state).await
}

#[derive(Serialize)]
pub struct EngineTest {
    pub ok: bool,
    pub message: String,
    pub models: Vec<String>,
}

#[tauri::command]
pub async fn test_engine(state: State<'_, AppState>) -> Result<EngineTest, String> {
    attach_engine(&state).await;
    let view = engine_view(&state).await;
    if view.reachable {
        Ok(EngineTest {
            ok: true,
            message: format!("{} répond sur {}", view.label, view.base_url),
            models: view.models,
        })
    } else {
        Ok(EngineTest {
            ok: false,
            message: view.error.unwrap_or_else(|| format!("{} ne répond pas.", view.label)),
            models: Vec::new(),
        })
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpInput {
    pub scope: String,
    pub name: String,
    pub transport: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub url: String,
    pub headers: HashMap<String, String>,
    pub enabled: bool,
    pub workspace_path: Option<String>,
}

fn mcp_from_input(input: &McpInput) -> McpServerConfig {
    McpServerConfig {
        command: input.command.trim().to_string(),
        args: input.args.clone(),
        env: input.env.clone(),
        enabled: input.enabled,
        transport: if input.transport == "http" { "http".into() } else { "stdio".into() },
        url: nonempty(&input.url),
        headers: input.headers.clone(),
    }
}

#[tauri::command]
pub async fn save_mcp(state: State<'_, AppState>, input: McpInput) -> Result<Bootstrap, String> {
    let name = input.name.trim().to_string();
    if name.is_empty() {
        return Err("Donne un nom au connecteur.".into());
    }
    let server = mcp_from_input(&input);
    if input.scope == "workspace" {
        let path = input
            .workspace_path
            .clone()
            .ok_or_else(|| "Choisis un dossier pour un connecteur local.".to_string())?;
        let root = validate_workspace_root(Path::new(&path)).map_err(e)?;
        let mut file = load_workspace_mcp_config(&root);
        file.mcp_servers.insert(name, server);
        save_workspace_mcp_config(&root, &file).map_err(e)?;
        return Ok(snapshot(&state, Some(root.to_string_lossy().into_owned())).await);
    }
    let mut file = load_global_mcp_config(&state.config_dir);
    file.mcp_servers.insert(name, server);
    save_global_mcp_config(&state.config_dir, &file).map_err(e)?;
    Ok(snapshot(&state, input.workspace_path).await)
}

fn save_mcp_servers(
    state: &AppState,
    scope: &str,
    workspace_path: Option<&str>,
    servers: Vec<(String, McpServerConfig)>,
) -> Result<Option<String>, String> {
    if scope == "workspace" {
        let path = workspace_path.ok_or_else(|| "Choisis un dossier pour un connecteur local.".to_string())?;
        let root = validate_workspace_root(Path::new(path)).map_err(e)?;
        let mut file = load_workspace_mcp_config(&root);
        file.mcp_servers.extend(servers);
        save_workspace_mcp_config(&root, &file).map_err(e)?;
        return Ok(Some(root.to_string_lossy().into_owned()));
    }
    let mut file = load_global_mcp_config(&state.config_dir);
    file.mcp_servers.extend(servers);
    save_global_mcp_config(&state.config_dir, &file).map_err(e)?;
    Ok(workspace_path.map(str::to_string))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpBlockInput {
    pub text: String,
    pub scope: String,
    pub workspace_path: Option<String>,
}

/// Adds every server of a pasted configuration block.
#[tauri::command]
pub async fn import_mcp_block(state: State<'_, AppState>, input: McpBlockInput) -> Result<Bootstrap, String> {
    let servers = parse_mcp_block(&input.text).map_err(|err| format!("{err:#}"))?;
    let workspace = save_mcp_servers(&state, &input.scope, input.workspace_path.as_deref(), servers)?;
    Ok(snapshot(&state, workspace).await)
}

#[derive(Serialize)]
pub struct ExternalMcpView {
    pub source: String,
    pub name: String,
    /// What it runs or where it connects, without any key or token.
    pub target: String,
    pub already: bool,
}

#[derive(Serialize)]
pub struct ExternalMcpScanView {
    pub servers: Vec<ExternalMcpView>,
    pub problems: Vec<String>,
}

fn home_for_scan() -> Result<PathBuf, String> {
    dirs::home_dir().ok_or_else(|| "Dossier personnel introuvable.".to_string())
}

/// Lists the MCP servers already set up in Claude, Claude Code and Cursor.
#[tauri::command]
pub async fn scan_other_apps_mcp(state: State<'_, AppState>) -> Result<ExternalMcpScanView, String> {
    let scan = scan_external_mcp(&external_mcp_sources(&home_for_scan()?));
    let existing = load_global_mcp_config(&state.config_dir);
    let servers = scan
        .servers
        .into_iter()
        .map(|server| ExternalMcpView {
            source: server.source.to_string(),
            already: existing.mcp_servers.contains_key(&server.name),
            target: server.config.url.clone().unwrap_or_else(|| {
                std::iter::once(server.config.command.as_str())
                    .chain(server.config.args.iter().map(String::as_str))
                    .collect::<Vec<_>>()
                    .join(" ")
            }),
            name: server.name,
        })
        .collect();
    Ok(ExternalMcpScanView { servers, problems: scan.problems })
}

#[derive(Deserialize)]
pub struct ExternalMcpPick {
    pub source: String,
    pub name: String,
}

/// Copies the chosen servers from the other apps into Velox's global connectors.
#[tauri::command]
pub async fn import_other_apps_mcp(
    state: State<'_, AppState>,
    picks: Vec<ExternalMcpPick>,
    workspace_path: Option<String>,
) -> Result<Bootstrap, String> {
    if picks.is_empty() {
        return Err("Coche au moins un connecteur.".into());
    }
    let scan = scan_external_mcp(&external_mcp_sources(&home_for_scan()?));
    let mut chosen = Vec::new();
    for pick in &picks {
        let server = scan
            .servers
            .iter()
            .find(|server| server.source == pick.source && server.name == pick.name)
            .ok_or_else(|| format!("{} n'est plus dans {}.", pick.name, pick.source))?;
        chosen.push((server.name.clone(), server.config.clone()));
    }
    let workspace = save_mcp_servers(&state, "global", workspace_path.as_deref(), chosen)?;
    Ok(snapshot(&state, workspace).await)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpRef {
    pub scope: String,
    pub name: String,
    pub workspace_path: Option<String>,
    pub enabled: Option<bool>,
}

#[tauri::command]
pub async fn remove_mcp(state: State<'_, AppState>, target: McpRef) -> Result<Bootstrap, String> {
    if target.scope == "workspace" {
        let path = target.workspace_path.clone().ok_or_else(|| "Dossier manquant.".to_string())?;
        let root = validate_workspace_root(Path::new(&path)).map_err(e)?;
        let mut file = load_workspace_mcp_config(&root);
        file.mcp_servers.remove(&target.name);
        save_workspace_mcp_config(&root, &file).map_err(e)?;
        return Ok(snapshot(&state, Some(root.to_string_lossy().into_owned())).await);
    }
    let mut file = load_global_mcp_config(&state.config_dir);
    file.mcp_servers.remove(&target.name);
    save_global_mcp_config(&state.config_dir, &file).map_err(e)?;
    Ok(snapshot(&state, target.workspace_path).await)
}

#[tauri::command]
pub async fn toggle_mcp(state: State<'_, AppState>, target: McpRef) -> Result<Bootstrap, String> {
    let enabled = target.enabled.unwrap_or(true);
    let update = |file: &mut velox_core::mcp::McpConfigFile| {
        if let Some(server) = file.mcp_servers.get_mut(&target.name) {
            server.enabled = enabled;
        }
    };
    if target.scope == "workspace" {
        let path = target.workspace_path.clone().ok_or_else(|| "Dossier manquant.".to_string())?;
        let root = validate_workspace_root(Path::new(&path)).map_err(e)?;
        let mut file = load_workspace_mcp_config(&root);
        update(&mut file);
        save_workspace_mcp_config(&root, &file).map_err(e)?;
        return Ok(snapshot(&state, Some(root.to_string_lossy().into_owned())).await);
    }
    let mut file = load_global_mcp_config(&state.config_dir);
    update(&mut file);
    save_global_mcp_config(&state.config_dir, &file).map_err(e)?;
    Ok(snapshot(&state, target.workspace_path).await)
}

#[tauri::command]
pub async fn set_workspace_trust(
    state: State<'_, AppState>,
    workspace_path: String,
    trusted: bool,
) -> Result<Bootstrap, String> {
    let root = validate_workspace_root(Path::new(&workspace_path)).map_err(e)?;
    {
        let mut cfg = state.config.lock().await;
        cfg.set_mcp_workspace_trusted(&root, trusted);
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    Ok(snapshot(&state, Some(root.to_string_lossy().into_owned())).await)
}

#[tauri::command]
pub async fn test_mcp(state: State<'_, AppState>, target: McpRef) -> Result<McpServerStatus, String> {
    let snap = if target.scope == "workspace" {
        snapshot(&state, target.workspace_path.clone()).await
    } else {
        snapshot(&state, target.workspace_path.clone()).await
    };
    let scope = if target.scope == "workspace" {
        McpScope::Workspace
    } else {
        McpScope::Global
    };
    snap.mcp
        .into_iter()
        .find(|server| server.name == target.name && server.scope == scope)
        .ok_or_else(|| "Connecteur introuvable.".into())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GatewayForm {
    pub allow_loopback_without_key: bool,
    pub announced_port: u16,
}

#[tauri::command]
pub async fn set_gateway(state: State<'_, AppState>, form: GatewayForm) -> Result<Bootstrap, String> {
    {
        let mut cfg = state.config.lock().await;
        cfg.allow_loopback_without_key = form.allow_loopback_without_key;
        cfg.announced_port = form.announced_port;
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    Ok(snapshot(&state, None).await)
}

#[tauri::command]
pub async fn connect_claude(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    let snap_now = snapshot(&state, None).await;
    if !snap_now.gateway.running {
        return Err("Démarre un moteur pour que la passerelle ait un port avant de connecter Claude Code.".into());
    }
    let token = if snap_now.config.allow_loopback_without_key {
        "velox".to_string()
    } else {
        gateway_token(&state.data_dir)
    };
    let base = format!("http://127.0.0.1:{}", snap_now.gateway.port);
    let model = if snap_now.engine.model.is_empty() {
        "velox".to_string()
    } else {
        snap_now.engine.model.clone()
    };
    connect_claude_at(
        &claude_settings_path(),
        &state.config_dir,
        &base,
        &token,
        &model,
    )
    .map_err(e)?;
    {
        let mut cfg = state.config.lock().await;
        cfg.claude_connected = true;
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    Ok(snapshot(&state, None).await)
}

#[tauri::command]
pub async fn disconnect_claude(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    disconnect_claude_at(&claude_settings_path(), &state.config_dir).map_err(e)?;
    {
        let mut cfg = state.config.lock().await;
        cfg.claude_connected = false;
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    Ok(snapshot(&state, None).await)
}

#[tauri::command]
pub async fn start_cursor_tunnel(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    let bin = find_cloudflared().ok_or_else(|| {
        format!("cloudflared n'est pas installé. Télécharge-le ici : {CLOUDFLARED_DOWNLOAD}")
    })?;
    let snap_now = snapshot(&state, None).await;
    if !snap_now.engine.reachable {
        return Err("Démarre un moteur avant d'ouvrir le tunnel.".into());
    }
    let origin = origin_of(&snap_now.engine.base_url);
    let cfg = state.config.lock().await.clone();
    let upstream_key = match EngineMode::parse(&snap_now.engine.mode) {
        Some(EngineMode::Omlx) => load_macos_omlx().and_then(|s| s.api_key),
        Some(EngineMode::External) => cfg
            .external_base_url
            .as_deref()
            .and_then(|url| load_external_api_key(&state.data_dir, url)),
        _ => None,
    };
    let token = random_bearer();
    if let Some(name) = cfg.named_tunnel_name.clone().filter(|n| !n.trim().is_empty()) {
        let mut child = tokio::process::Command::new(&bin);
        child
            .arg("tunnel")
            .arg("run")
            .arg(name.trim())
            .kill_on_drop(true)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped());
        let child = child.spawn().map_err(e)?;
        let proxy = start_proxy(ProxyConfig {
            upstream: origin,
            upstream_api_key: upstream_key,
            require_bearer: Some(token.clone()),
            allow_loopback_without_key: false,
            local_api_key: None,
            listen_port: 0,
        })
        .await
        .map_err(e)?;
        let url = cfg
            .named_tunnel_url
            .clone()
            .filter(|u| u.starts_with("https://"))
            .unwrap_or_else(|| "https://".into());
        *state.tunnel.lock().await = Some(TunnelHandle {
            url,
            token,
            proxy_port: proxy.port,
            proxy,
            child,
        });
    } else {
        let handle = start_quick_tunnel(&bin, &origin, upstream_key, token)
            .await
            .map_err(e)?;
        *state.tunnel.lock().await = Some(handle);
    }
    Ok(snapshot(&state, None).await)
}

#[tauri::command]
pub async fn stop_cursor_tunnel(state: State<'_, AppState>) -> Result<Bootstrap, String> {
    *state.tunnel.lock().await = None;
    Ok(snapshot(&state, None).await)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CursorForm {
    pub named_url: String,
    pub named_name: String,
}

#[tauri::command]
pub async fn save_cursor(state: State<'_, AppState>, form: CursorForm) -> Result<Bootstrap, String> {
    {
        let mut cfg = state.config.lock().await;
        cfg.named_tunnel_url = nonempty(&form.named_url);
        cfg.named_tunnel_name = nonempty(&form.named_name);
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    Ok(snapshot(&state, None).await)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeneralForm {
    pub theme: String,
    pub language: String,
    pub memory: String,
    pub autostart: bool,
    pub context_window: u32,
    pub selected_model_id: String,
    #[serde(default)]
    pub web_search_default: Option<bool>,
    #[serde(default)]
    pub web_search_provider: Option<String>,
    #[serde(default)]
    pub web_search_api_key: Option<String>,
    #[serde(default)]
    pub web_search_searxng_url: Option<String>,
}

#[tauri::command]
pub async fn save_general(
    app: AppHandle,
    state: State<'_, AppState>,
    form: GeneralForm,
) -> Result<Bootstrap, String> {
    let engine_changed;
    {
        let mut cfg = state.config.lock().await;
        let mut wanted = cfg.clone();
        pick_model(&mut wanted, &form.selected_model_id);
        engine_changed = engine_choice(&wanted) != engine_choice(&cfg);
        if engine_changed && state.busy.load(Ordering::SeqCst) {
            return Err("Attends la fin de la réponse avant de changer de modèle.".into());
        }
        *cfg = wanted;
        cfg.theme = if form.theme == "light" { "light".into() } else { "dark".into() };
        cfg.language = if form.language == "en" { "en".into() } else { "fr".into() };
        cfg.personal_context = form.memory;
        cfg.run_in_background = form.autostart;
        cfg.context_window = form.context_window;
        if let Some(default_on) = form.web_search_default {
            cfg.web_search_default = default_on;
        }
        if let Some(provider) = form.web_search_provider.as_deref() {
            let p = provider.trim().to_ascii_lowercase();
            cfg.web_search_provider = match p.as_str() {
                "brave" | "tavily" | "searxng" => p,
                _ => "duckduckgo".to_string(),
            };
        }
        if let Some(url) = form.web_search_searxng_url.as_deref() {
            cfg.web_search_searxng_url = nonempty(url);
        }
        if let Some(key) = form.web_search_api_key.as_deref() {
            if !key.trim().is_empty() {
                save_external_api_key(&state.data_dir, WEB_SEARCH_SECRET, Some(key.trim()))
                    .map_err(e)?;
            }
        }
        save_config(&state.config_dir, &cfg).map_err(e)?;
    }
    use tauri_plugin_autostart::ManagerExt;
    let auto = app.autolaunch();
    let result = if form.autostart { auto.enable() } else { auto.disable() };
    if let Err(error) = result {
        eprintln!("autostart: {error}");
    }
    if engine_changed {
        {
            let mut engine = state.engine.lock().await;
            engine.runtime.stop().await;
            engine.mode = None;
        }
        if chosen_mode(&*state.config.lock().await) == Some(EngineMode::VeloxNative) {
            ensure_engine_running(&state).await?;
        }
    }
    Ok(snapshot(&state, None).await)
}

#[derive(Serialize)]
pub struct WebSearchTest {
    pub ok: bool,
    pub message: String,
}

#[tauri::command]
pub async fn test_web_search(state: State<'_, AppState>) -> Result<WebSearchTest, String> {
    let cfg = state.config.lock().await.clone();
    let ws_cfg = WebSearchConfig {
        provider: cfg.web_search_provider.clone(),
        api_key: load_external_api_key(&state.data_dir, WEB_SEARCH_SECRET),
        searxng_url: cfg.web_search_searxng_url.clone(),
    };
    match web_search_with_config(&ws_cfg, "Velox Apple Silicon").await {
        Ok(out) => {
            let first = out.lines().take(3).collect::<Vec<_>>().join(" · ");
            Ok(WebSearchTest {
                ok: true,
                message: format!("OK ({}) : {}", ws_cfg.provider, first),
            })
        }
        Err(err) => Ok(WebSearchTest {
            ok: false,
            message: err.to_string(),
        }),
    }
}
