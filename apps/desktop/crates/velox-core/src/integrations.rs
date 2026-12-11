//! Local gateway (CORS + loopback auth), oMLX settings, Claude Code, Cursor tunnel.
use anyhow::{bail, Context, Result};
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::{oneshot, Mutex};

use crate::runtime::EngineMode;

pub const CLOUDFLARED_DOWNLOAD: &str =
    "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/";

/// Ports LightFrame probes today (oMLX, Ollama, LM Studio, llama-server, Jan).
pub const LIGHTFRAME_SCAN_PORTS: &[u16] = &[8000, 11434, 1234, 9931, 8080, 1337];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmlxSettings {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
}

pub fn default_omlx_settings_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".omlx")
        .join("settings.json")
}

/// Reads host, port and API key. Missing or blank keys stay absent: nothing is invented.
pub fn read_omlx_settings(path: &Path) -> Result<OmlxSettings> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("oMLX settings not found at {}", path.display()))?;
    let value: Value = serde_json::from_str(&raw).context("oMLX settings are not valid JSON")?;
    let host = value
        .pointer("/server/host")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("127.0.0.1")
        .to_string();
    let port = value
        .pointer("/server/port")
        .and_then(|v| v.as_u64())
        .unwrap_or(8000) as u16;
    let api_key = value
        .pointer("/auth/api_key")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok(OmlxSettings {
        host,
        port,
        api_key,
    })
}

pub fn load_macos_omlx() -> Option<OmlxSettings> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    read_omlx_settings(&default_omlx_settings_path()).ok()
}

pub fn tcp_port_accepts(host: &str, port: u16) -> bool {
    let Ok(addr) = format!("{host}:{port}").parse::<SocketAddr>() else {
        return false;
    };
    std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(250)).is_ok()
}

pub fn port_is_free(port: u16) -> bool {
    std::net::TcpListener::bind(("127.0.0.1", port)).is_ok()
}

pub fn lightframe_will_find(port: u16) -> bool {
    LIGHTFRAME_SCAN_PORTS.contains(&port)
}

/// 8000 when it is free, otherwise the caller should bind an ephemeral port.
pub fn suggested_announced_port() -> u16 {
    if port_is_free(8000) {
        8000
    } else {
        0
    }
}

pub fn random_bearer() -> String {
    let mut bytes = [0u8; 32];
    bytes[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    bytes[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    hex::encode(bytes)
}

#[derive(Clone)]
pub struct ProxyConfig {
    pub upstream: String,
    pub upstream_api_key: Option<String>,
    /// When set, every request must present this Bearer, including loopback clients.
    pub require_bearer: Option<String>,
    pub allow_loopback_without_key: bool,
    pub local_api_key: Option<String>,
    /// `0` binds an ephemeral port. Any other port is used when it is free.
    pub listen_port: u16,
}

struct ProxyState {
    config: ProxyConfig,
    client: reqwest::Client,
}

pub struct RunningProxy {
    pub port: u16,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for RunningProxy {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

pub async fn start_proxy(config: ProxyConfig) -> Result<RunningProxy> {
    let preferred = if config.listen_port != 0 && port_is_free(config.listen_port) {
        config.listen_port
    } else {
        0
    };
    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], preferred))).await?;
    let port = listener.local_addr()?.port();
    let (tx, rx) = oneshot::channel();
    let state = Arc::new(ProxyState {
        config,
        client: reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()?,
    });
    let app = Router::new().fallback(proxy_request).with_state(state);
    tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(async move {
            let _ = rx.await;
        })
        .await;
    });
    Ok(RunningProxy {
        port,
        shutdown: Some(tx),
    })
}

fn cors_headers(response: &mut Response) {
    let headers = response.headers_mut();
    insert_if_missing(headers, "access-control-allow-origin", "*");
    insert_if_missing(headers, "access-control-allow-methods", "GET, POST, OPTIONS");
    insert_if_missing(
        headers,
        "access-control-allow-headers",
        "Authorization, Content-Type, X-API-Key, anthropic-version",
    );
    insert_if_missing(headers, "access-control-allow-private-network", "true");
}

fn insert_if_missing(headers: &mut axum::http::HeaderMap, name: &'static str, value: &'static str) {
    if !headers.contains_key(name) {
        headers.insert(name, HeaderValue::from_static(value));
    }
}

fn bearer_token(request: &Request) -> Option<String> {
    let header = request
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())?;
    let token = header
        .strip_prefix("Bearer ")
        .or_else(|| header.strip_prefix("bearer "))?;
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_string())
}

fn api_key_header(request: &Request) -> Option<String> {
    request
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn is_loopback(addr: SocketAddr) -> bool {
    match addr.ip() {
        IpAddr::V4(ip) => ip.is_loopback(),
        IpAddr::V6(ip) => ip.is_loopback(),
    }
}

fn authorized(peer: SocketAddr, request: &Request, config: &ProxyConfig) -> bool {
    let presented = bearer_token(request).or_else(|| api_key_header(request));
    if let Some(required) = &config.require_bearer {
        return presented.as_deref() == Some(required.as_str());
    }
    if config.allow_loopback_without_key && is_loopback(peer) {
        return true;
    }
    match &config.local_api_key {
        Some(key) => presented.as_deref() == Some(key.as_str()),
        None => false,
    }
}

async fn proxy_request(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    State(state): State<Arc<ProxyState>>,
    request: Request,
) -> Response {
    if request.method() == axum::http::Method::OPTIONS {
        let mut response = StatusCode::NO_CONTENT.into_response();
        cors_headers(&mut response);
        return response;
    }
    if !authorized(peer, &request, &state.config) {
        let mut response = (StatusCode::UNAUTHORIZED, "Bearer token required").into_response();
        cors_headers(&mut response);
        return response;
    }

    let path = request
        .uri()
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or("/");
    let upstream = state.config.upstream.trim_end_matches('/');
    let url = format!("{upstream}{path}");
    let method = request.method().clone();
    let content_type = request
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .cloned();
    let anthropic_version = request.headers().get("anthropic-version").cloned();
    let accept = request.headers().get(axum::http::header::ACCEPT).cloned();
    let body = axum::body::to_bytes(request.into_body(), 32 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let Ok(method) = reqwest::Method::from_bytes(method.as_str().as_bytes()) else {
        let mut response = StatusCode::BAD_REQUEST.into_response();
        cors_headers(&mut response);
        return response;
    };
    let mut builder = state.client.request(method, &url).body(body.to_vec());
    if let Some(content_type) = content_type {
        builder = builder.header(reqwest::header::CONTENT_TYPE, content_type);
    }
    if let Some(anthropic_version) = anthropic_version {
        builder = builder.header("anthropic-version", anthropic_version);
    }
    if let Some(accept) = accept {
        builder = builder.header(reqwest::header::ACCEPT, accept);
    }
    if let Some(key) = &state.config.upstream_api_key {
        builder = builder.header(
            reqwest::header::AUTHORIZATION,
            format!("Bearer {key}"),
        );
    }
    let sent = builder.send().await;
    let response = match sent {
        Ok(upstream_response) => {
            let status = StatusCode::from_u16(upstream_response.status().as_u16())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            let content_type = upstream_response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .cloned();
            let is_sse = content_type
                .as_ref()
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("text/event-stream"));
            let stream = upstream_response.bytes_stream();
            let mut response = Response::new(Body::from_stream(stream));
            *response.status_mut() = status;
            if let Some(content_type) = content_type {
                if let Ok(value) = HeaderValue::from_bytes(content_type.as_bytes()) {
                    response
                        .headers_mut()
                        .insert(axum::http::header::CONTENT_TYPE, value);
                }
            }
            if is_sse {
                response.headers_mut().insert(
                    axum::http::header::CACHE_CONTROL,
                    HeaderValue::from_static("no-cache"),
                );
                response.headers_mut().insert(
                    HeaderName::from_static("x-accel-buffering"),
                    HeaderValue::from_static("no"),
                );
            }
            response
        }
        Err(error) => (StatusCode::BAD_GATEWAY, error.to_string()).into_response(),
    };
    let mut response = response;
    cors_headers(&mut response);
    response
}

pub fn claude_settings_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".claude")
        .join("settings.json")
}

#[derive(Debug, Serialize, Deserialize)]
struct ClaudeBackupMeta {
    existed: bool,
}

fn backup_bytes_path(dir: &Path) -> PathBuf {
    dir.join("claude-settings.backup.json")
}

fn backup_meta_path(dir: &Path) -> PathBuf {
    dir.join("claude-settings.backup.meta.json")
}

/// Copies the current Claude settings, then writes the Velox env block.
/// A second call updates the env without replacing the original backup.
pub fn connect_claude_at(
    settings: &Path,
    backup_dir: &Path,
    base_url: &str,
    token: &str,
    model: &str,
) -> Result<()> {
    std::fs::create_dir_all(backup_dir)?;
    let meta_path = backup_meta_path(backup_dir);
    if !meta_path.is_file() {
        let existed = settings.is_file();
        let bytes = if existed {
            std::fs::read(settings)?
        } else {
            Vec::new()
        };
        std::fs::write(backup_bytes_path(backup_dir), &bytes)?;
        std::fs::write(&meta_path, serde_json::to_vec(&ClaudeBackupMeta { existed })?)?;
    }
    let mut value = if settings.is_file() {
        let raw = std::fs::read_to_string(settings)?;
        if raw.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(&raw).context("Claude settings.json is not valid JSON")?
        }
    } else {
        json!({})
    };
    if !value.is_object() {
        bail!("Claude settings.json must be a JSON object");
    }
    let env = value
        .as_object_mut()
        .unwrap()
        .entry("env")
        .or_insert_with(|| json!({}));
    if !env.is_object() {
        *env = json!({});
    }
    env["ANTHROPIC_BASE_URL"] = json!(base_url);
    env["ANTHROPIC_AUTH_TOKEN"] = json!(token);
    env["ANTHROPIC_MODEL"] = json!(model);
    if let Some(parent) = settings.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(settings, serde_json::to_vec_pretty(&value)?)?;
    Ok(())
}

pub fn disconnect_claude_at(settings: &Path, backup_dir: &Path) -> Result<()> {
    let meta_path = backup_meta_path(backup_dir);
    let meta: ClaudeBackupMeta = serde_json::from_slice(&std::fs::read(&meta_path)?)
        .context("Claude settings backup is missing")?;
    let bytes = std::fs::read(backup_bytes_path(backup_dir))?;
    if meta.existed {
        if let Some(parent) = settings.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(settings, bytes)?;
    } else if settings.is_file() {
        std::fs::remove_file(settings)?;
    }
    let _ = std::fs::remove_file(backup_bytes_path(backup_dir));
    let _ = std::fs::remove_file(meta_path);
    Ok(())
}

pub fn claude_backup_present(backup_dir: &Path) -> bool {
    backup_meta_path(backup_dir).is_file()
}

pub fn claude_session_command(base_url: &str, token: &str, model: &str) -> String {
    format!("ANTHROPIC_BASE_URL={base_url} ANTHROPIC_AUTH_TOKEN={token} ANTHROPIC_MODEL={model} claude")
}

pub fn find_cloudflared() -> Option<PathBuf> {
    let name = if cfg!(target_os = "windows") {
        "cloudflared.exe"
    } else {
        "cloudflared"
    };
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

pub fn extract_quick_tunnel_url(log: &str) -> Option<String> {
    let marker = "https://";
    let mut rest = log;
    while let Some(start) = rest.find(marker) {
        let tail = &rest[start..];
        let end = tail
            .find(|c: char| c.is_whitespace() || c == '"' || c == '\'')
            .unwrap_or(tail.len());
        let url = tail[..end].trim_end_matches(|c: char| matches!(c, '.' | ',' | ')'));
        if url.contains(".trycloudflare.com") {
            return Some(url.to_string());
        }
        rest = &rest[start + marker.len()..];
    }
    None
}

pub struct TunnelHandle {
    pub url: String,
    pub token: String,
    pub proxy_port: u16,
    pub proxy: RunningProxy,
    pub child: Child,
}

impl Drop for TunnelHandle {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

pub async fn start_quick_tunnel(
    cloudflared: &Path,
    upstream: &str,
    upstream_api_key: Option<String>,
    token: String,
) -> Result<TunnelHandle> {
    let proxy = start_proxy(ProxyConfig {
        upstream: upstream.to_string(),
        upstream_api_key,
        require_bearer: Some(token.clone()),
        allow_loopback_without_key: false,
        local_api_key: None,
        listen_port: 0,
    })
    .await?;
    let mut child = Command::new(cloudflared);
    child
        .arg("tunnel")
        .arg("--url")
        .arg(format!("http://127.0.0.1:{}", proxy.port))
        .kill_on_drop(true)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = child.spawn().context("Could not start cloudflared")?;
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let found = Arc::new(Mutex::new(None::<String>));
    spawn_log_reader(stdout, found.clone());
    spawn_log_reader(stderr, found.clone());
    let url = wait_for_url(found, &mut child).await?;
    Ok(TunnelHandle {
        url,
        token,
        proxy_port: proxy.port,
        proxy,
        child,
    })
}

fn spawn_log_reader<R>(stream: Option<R>, found: Arc<Mutex<Option<String>>>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let Some(stream) = stream else {
        return;
    };
    tokio::spawn(async move {
        let mut lines = BufReader::new(stream).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if let Some(url) = extract_quick_tunnel_url(&line) {
                *found.lock().await = Some(url);
                break;
            }
        }
    });
}

async fn wait_for_url(found: Arc<Mutex<Option<String>>>, child: &mut Child) -> Result<String> {
    for _ in 0..50 {
        if let Some(url) = found.lock().await.clone() {
            return Ok(url);
        }
        if let Some(status) = child.try_wait()? {
            bail!("cloudflared exited ({status}) before printing a tunnel URL");
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    bail!("cloudflared did not print a https://*.trycloudflare.com URL");
}

pub fn engine_label(mode: EngineMode) -> &'static str {
    mode.label()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "velox_{name}_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_omlx_settings_without_inventing_a_key() {
        let dir = temp_dir("omlx");
        let path = dir.join("settings.json");
        std::fs::write(
            &path,
            r#"{"server":{"host":"127.0.0.1","port":8000},"auth":{"api_key":"omlx-test"}}"#,
        )
        .unwrap();
        let settings = read_omlx_settings(&path).unwrap();
        assert_eq!(settings.host, "127.0.0.1");
        assert_eq!(settings.port, 8000);
        assert_eq!(settings.api_key.as_deref(), Some("omlx-test"));

        std::fs::write(&path, r#"{"server":{"host":"localhost","port":8000}}"#).unwrap();
        let blank = read_omlx_settings(&path).unwrap();
        assert!(blank.api_key.is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn claude_settings_are_copied_then_restored() {
        let dir = temp_dir("claude");
        let settings = dir.join("settings.json");
        let backup = dir.join("backup");
        let original = r#"{"env":{"FOO":"bar"},"other":1}"#;
        std::fs::write(&settings, original).unwrap();
        connect_claude_at(
            &settings,
            &backup,
            "http://127.0.0.1:8001",
            "tok",
            "model-a",
        )
        .unwrap();
        let written: Value =
            serde_json::from_str(&std::fs::read_to_string(&settings).unwrap()).unwrap();
        assert_eq!(written["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8001");
        assert_eq!(written["env"]["ANTHROPIC_AUTH_TOKEN"], "tok");
        assert_eq!(written["env"]["ANTHROPIC_MODEL"], "model-a");
        assert_eq!(written["env"]["FOO"], "bar");
        assert_eq!(written["other"], 1);
        let saved = std::fs::read_to_string(backup_bytes_path(&backup)).unwrap();
        assert_eq!(saved, original);

        connect_claude_at(
            &settings,
            &backup,
            "http://127.0.0.1:8002",
            "tok-2",
            "model-b",
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(backup_bytes_path(&backup)).unwrap(),
            original
        );

        disconnect_claude_at(&settings, &backup).unwrap();
        assert_eq!(std::fs::read_to_string(&settings).unwrap(), original);
        assert!(!claude_backup_present(&backup));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn quick_tunnel_url_is_parsed_from_logs() {
        let log = "INF Requesting new quick Tunnel on trycloudflare.com\nINF https://velox-test.trycloudflare.com\n";
        assert_eq!(
            extract_quick_tunnel_url(log).as_deref(),
            Some("https://velox-test.trycloudflare.com")
        );
    }

    #[test]
    fn engine_manager_exposes_four_modes() {
        let modes = [
            EngineMode::Omlx,
            EngineMode::VeloxNative,
            EngineMode::LlamaServer,
            EngineMode::External,
        ];
        assert_eq!(modes.len(), 4);
        assert_eq!(EngineMode::LlamaServer.label(), "llama-server");
        assert_eq!(EngineMode::External.label(), "Externe");
    }

    async fn mock_upstream(expected_key: &'static str) -> u16 {
        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().fallback(move |request: Request| async move {
            let ok = request
                .headers()
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                == Some(expected_key);
            if ok {
                (StatusCode::OK, "ok").into_response()
            } else {
                StatusCode::FORBIDDEN.into_response()
            }
        });
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        port
    }

    #[tokio::test]
    async fn preflight_sends_private_network_cors_header() {
        let upstream = mock_upstream("Bearer unused").await;
        let proxy = start_proxy(ProxyConfig {
            upstream: format!("http://127.0.0.1:{upstream}"),
            upstream_api_key: None,
            require_bearer: None,
            allow_loopback_without_key: true,
            local_api_key: None,
            listen_port: 0,
        })
        .await
        .unwrap();
        let client = reqwest::Client::new();
        let mut response = None;
        for _ in 0..20 {
            if let Ok(got) = client
                .request(reqwest::Method::OPTIONS, format!("http://127.0.0.1:{}/v1/models", proxy.port))
                .send()
                .await
            {
                response = Some(got);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        }
        let response = response.expect("preflight response");
        assert_eq!(response.status(), 204);
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-private-network")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );
        assert!(response
            .headers()
            .get("access-control-allow-methods")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("POST"));
    }

    #[tokio::test]
    async fn tunnel_proxy_rejects_missing_bearer_and_relays_with_it() {
        let upstream = mock_upstream("Bearer omlx-key").await;
        let token = "abc123";
        let proxy = start_proxy(ProxyConfig {
            upstream: format!("http://127.0.0.1:{upstream}"),
            upstream_api_key: Some("omlx-key".into()),
            require_bearer: Some(token.into()),
            allow_loopback_without_key: true,
            local_api_key: None,
            listen_port: 0,
        })
        .await
        .unwrap();
        let client = reqwest::Client::new();
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", proxy.port);
        let mut denied = None;
        for _ in 0..20 {
            if let Ok(got) = client.get(&url).send().await {
                denied = Some(got);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        }
        let denied = denied.expect("401 response");
        assert_eq!(denied.status(), 401);

        let allowed = client
            .get(&url)
            .header("Authorization", format!("Bearer {token}"))
            .send()
            .await
            .unwrap();
        assert_eq!(allowed.status(), 200);
        assert_eq!(allowed.text().await.unwrap(), "ok");
        assert_eq!(
            client
                .get(&url)
                .header("Authorization", "Bearer wrong")
                .send()
                .await
                .unwrap()
                .status(),
            401
        );
    }

    #[tokio::test]
    async fn proxy_streams_sse_incrementally_before_upstream_closes() {
        use futures_util::StreamExt;
        use tokio::sync::mpsc;

        let (tx, rx) = mpsc::channel::<Result<axum::body::Bytes, std::io::Error>>(4);
        let rx_slot = Arc::new(Mutex::new(Some(rx)));
        let app = Router::new().fallback(move || {
            let rx_slot = rx_slot.clone();
            async move {
                let rx = rx_slot.lock().await.take().expect("single stream");
                let stream = futures_util::stream::unfold(rx, |mut rx| async move {
                    rx.recv().await.map(|item| (item, rx))
                });
                let mut resp = Response::new(Body::from_stream(stream));
                resp.headers_mut().insert(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("text/event-stream"),
                );
                resp
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let proxy = start_proxy(ProxyConfig {
            upstream: format!("http://127.0.0.1:{upstream_port}"),
            upstream_api_key: None,
            require_bearer: None,
            allow_loopback_without_key: true,
            local_api_key: None,
            listen_port: 0,
        })
        .await
        .unwrap();

        tx.send(Ok(axum::body::Bytes::from_static(b"data: first\n\n")))
            .await
            .unwrap();

        let client = reqwest::Client::new();
        let resp = client
            .get(format!("http://127.0.0.1:{}/v1/chat/completions", proxy.port))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(
            resp.headers()
                .get("cache-control")
                .and_then(|v| v.to_str().ok()),
            Some("no-cache")
        );
        assert_eq!(
            resp.headers()
                .get("access-control-allow-private-network")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );

        let mut stream = resp.bytes_stream();
        // Must receive the first chunk BEFORE upstream closes (proves no full-body buffering).
        let first = tokio::time::timeout(std::time::Duration::from_secs(2), stream.next())
            .await
            .expect("first chunk must arrive before upstream closes")
            .unwrap()
            .unwrap();
        assert!(String::from_utf8_lossy(&first).contains("data: first"));

        tx.send(Ok(axum::body::Bytes::from_static(b"data: [DONE]\n\n")))
            .await
            .unwrap();
        drop(tx);

        let second = tokio::time::timeout(std::time::Duration::from_secs(2), stream.next())
            .await
            .expect("second chunk")
            .unwrap()
            .unwrap();
        assert!(String::from_utf8_lossy(&second).contains("data: [DONE]"));
    }
}
