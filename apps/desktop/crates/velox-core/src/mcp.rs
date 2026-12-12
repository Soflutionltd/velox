use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

const MCP_TIMEOUT_SECS: u64 = 30;
const MAX_MCP_LINE_BYTES: usize = 2 * 1024 * 1024;
const MAX_MCP_TOOL_OUTPUT_CHARS: usize = 24_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum McpScope {
    #[default]
    Global,
    Workspace,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// `stdio` or `http` (Streamable HTTP / SSE).
    #[serde(default = "default_transport")]
    pub transport: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
}

fn default_transport() -> String {
    "stdio".to_string()
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            command: String::new(),
            args: Vec::new(),
            env: HashMap::new(),
            enabled: true,
            transport: default_transport(),
            url: None,
            headers: HashMap::new(),
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct McpConfigFile {
    #[serde(rename = "mcpServers", default)]
    pub mcp_servers: HashMap<String, McpServerConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub server: String,
    pub name: String,
    pub full_name: String,
    pub description: String,
    pub input_schema: Value,
    pub read_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerStatus {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub enabled: bool,
    #[serde(default)]
    pub scope: McpScope,
    #[serde(default = "default_true")]
    pub trusted: bool,
    pub tools: Vec<McpToolInfo>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ScopedMcpEntry {
    pub name: String,
    pub config: McpServerConfig,
    pub scope: McpScope,
    pub trusted: bool,
}

#[derive(Debug, Clone, Default)]
pub struct LoadedMcpConfigs {
    /// Servers allowed to run (global servers + trusted workspace servers).
    pub active: McpConfigFile,
    /// All declared servers for display, including untrusted workspace definitions.
    pub entries: Vec<ScopedMcpEntry>,
}

/// Reads the MCP servers out of a block pasted from a README or another app.
/// Accepts `{"mcpServers": {...}}` (Claude, Cursor), `{"servers": {...}}` (VS Code),
/// a bare map of servers, a single server, or a `"name": {...}` fragment.
pub fn parse_mcp_block(text: &str) -> Result<Vec<(String, McpServerConfig)>> {
    let text = text.trim();
    if text.is_empty() {
        bail!("Paste the configuration of an MCP server first.");
    }
    let value: Value = match serde_json::from_str(text) {
        Ok(value) => value,
        Err(first) => serde_json::from_str(&format!("{{{text}}}"))
            .map_err(|_| anyhow::anyhow!("This block is not valid JSON: {first}"))?,
    };
    let Value::Object(object) = value else {
        bail!("The block must be a JSON object.");
    };
    let map = ["mcpServers", "servers"]
        .iter()
        .find_map(|key| object.get(*key).and_then(Value::as_object))
        .or_else(|| object.get("mcp").and_then(|mcp| mcp.get("servers")).and_then(Value::as_object));
    let servers = match map {
        Some(map) => servers_from_map(map)?,
        None if looks_like_server(&object) => {
            let server = server_from_object(&object)?;
            vec![(derived_server_name(&server), server)]
        }
        None => servers_from_map(&object)?,
    };
    if servers.is_empty() {
        bail!("No MCP server was found in this block.");
    }
    Ok(servers)
}

fn looks_like_server(object: &serde_json::Map<String, Value>) -> bool {
    ["command", "url", "serverUrl", "httpUrl"].iter().any(|key| object.contains_key(*key))
}

fn servers_from_map(map: &serde_json::Map<String, Value>) -> Result<Vec<(String, McpServerConfig)>> {
    map.iter()
        .map(|(name, entry)| {
            let object = entry
                .as_object()
                .with_context(|| format!("The server \"{name}\" is not a JSON object."))?;
            let server = server_from_object(object).with_context(|| format!("Server \"{name}\""))?;
            Ok((name.trim().to_string(), server))
        })
        .collect()
}

fn server_from_object(object: &serde_json::Map<String, Value>) -> Result<McpServerConfig> {
    let text = |key: &str| object.get(key).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let strings = |key: &str| -> HashMap<String, String> {
        object
            .get(key)
            .and_then(Value::as_object)
            .map(|map| {
                map.iter()
                    .filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string())))
                    .collect()
            })
            .unwrap_or_default()
    };
    let url = text("url").or_else(|| text("serverUrl")).or_else(|| text("httpUrl"));
    let command = text("command").unwrap_or_default().to_string();
    if url.is_none() && command.is_empty() {
        bail!("it has neither a command nor a URL.");
    }
    let args = object
        .get("args")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(|item| item.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    Ok(McpServerConfig {
        command,
        args,
        env: strings("env"),
        enabled: object.get("disabled").and_then(Value::as_bool) != Some(true),
        transport: if url.is_some() { "http".into() } else { "stdio".into() },
        url: url.map(str::to_string),
        headers: strings("headers"),
    })
}

/// A name for a server pasted without one: the package it runs, or its host.
fn derived_server_name(server: &McpServerConfig) -> String {
    if let Some(url) = &server.url {
        let host = url.split("://").nth(1).unwrap_or(url).split(['/', ':']).next().unwrap_or("");
        let parts: Vec<&str> = host.split('.').filter(|part| !part.is_empty()).collect();
        let pick = match parts.as_slice() {
            [.., name, _tld] if *name != "mcp" => *name,
            [first, ..] => *first,
            [] => "server",
        };
        return pick.to_string();
    }
    let package = server
        .args
        .iter()
        .rev()
        .find(|arg| !arg.starts_with('-'))
        .map(String::as_str)
        .unwrap_or(&server.command);
    let last = package.rsplit('/').next().unwrap_or(package);
    let without_version = match last.rfind('@') {
        Some(at) if at > 0 => &last[..at],
        _ => last,
    };
    let name = without_version.trim_start_matches('@');
    if name.is_empty() { "server".to_string() } else { name.to_string() }
}

/// An MCP server found in another app's settings.
#[derive(Debug, Clone)]
pub struct ExternalMcpServer {
    pub source: &'static str,
    pub name: String,
    pub config: McpServerConfig,
}

/// What a search of the other apps found, and the files it could not read.
#[derive(Debug, Clone, Default)]
pub struct ExternalMcpScan {
    pub servers: Vec<ExternalMcpServer>,
    pub problems: Vec<String>,
}

/// The settings files where Claude, Claude Code and Cursor keep their MCP servers.
pub fn external_mcp_sources(home: &Path) -> Vec<(&'static str, PathBuf)> {
    vec![
        ("Claude", home.join("Library/Application Support/Claude/claude_desktop_config.json")),
        ("Claude Code", home.join(".claude.json")),
        ("Cursor", home.join(".cursor/mcp.json")),
    ]
}

/// Lists the MCP servers of the given settings files. A missing file is normal;
/// a file that cannot be read or parsed is reported, never skipped in silence.
pub fn scan_external_mcp(sources: &[(&'static str, PathBuf)]) -> ExternalMcpScan {
    let mut scan = ExternalMcpScan::default();
    for (source, path) in sources {
        let raw = match std::fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(err) => {
                scan.problems.push(format!("{source}: {err}"));
                continue;
            }
        };
        let parsed = serde_json::from_str::<Value>(&raw)
            .map_err(anyhow::Error::from)
            .and_then(|value| match value.get("mcpServers").and_then(Value::as_object) {
                Some(map) => servers_from_map(map),
                None => Ok(Vec::new()),
            });
        match parsed {
            Ok(servers) => scan.servers.extend(
                servers.into_iter().map(|(name, config)| ExternalMcpServer { source, name, config }),
            ),
            Err(err) => scan.problems.push(format!("{source}: {err:#}")),
        }
    }
    scan
}

pub fn global_mcp_config_path(config_dir: &Path) -> PathBuf {
    config_dir.join("mcp.json")
}

pub fn workspace_mcp_config_path(workspace: &Path) -> PathBuf {
    workspace.join(".velox").join("mcp.json")
}

pub fn load_global_mcp_config(config_dir: &Path) -> McpConfigFile {
    let global = global_mcp_config_path(config_dir);
    std::fs::read_to_string(global)
        .ok()
        .and_then(|raw| serde_json::from_str::<McpConfigFile>(&raw).ok())
        .unwrap_or_default()
}

pub fn load_workspace_mcp_config(workspace: &Path) -> McpConfigFile {
    let local = workspace_mcp_config_path(workspace);
    std::fs::read_to_string(local)
        .ok()
        .and_then(|raw| serde_json::from_str::<McpConfigFile>(&raw).ok())
        .unwrap_or_default()
}

/// Loads global and (when trusted) workspace MCP server configs.
/// Untrusted workspace servers are returned in `entries` with `trusted = false`
/// and are never merged into `active` or permitted to shadow global servers.
pub fn load_mcp_configs_with_trust(
    config_dir: &Path,
    workspace: Option<&Path>,
    workspace_trusted: bool,
) -> LoadedMcpConfigs {
    let global = load_global_mcp_config(config_dir);
    let mut active = McpConfigFile::default();
    let mut entries = Vec::new();

    for (name, server) in &global.mcp_servers {
        active.mcp_servers.insert(name.clone(), server.clone());
        entries.push(ScopedMcpEntry {
            name: name.clone(),
            config: server.clone(),
            scope: McpScope::Global,
            trusted: true,
        });
    }

    if let Some(ws) = workspace {
        let local = load_workspace_mcp_config(ws);
        for (name, server) in local.mcp_servers {
            if workspace_trusted {
                active.mcp_servers.insert(name.clone(), server.clone());
                entries.retain(|e| !(e.name == name && e.scope == McpScope::Global));
                entries.push(ScopedMcpEntry {
                    name,
                    config: server,
                    scope: McpScope::Workspace,
                    trusted: true,
                });
            } else {
                entries.push(ScopedMcpEntry {
                    name,
                    config: server,
                    scope: McpScope::Workspace,
                    trusted: false,
                });
            }
        }
    }

    entries.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then(a.scope.cmp_order().cmp(&b.scope.cmp_order()))
    });
    LoadedMcpConfigs { active, entries }
}

impl McpScope {
    fn cmp_order(self) -> u8 {
        match self {
            McpScope::Global => 0,
            McpScope::Workspace => 1,
        }
    }
}

pub fn load_mcp_configs(config_dir: &Path, workspace: Option<&Path>) -> McpConfigFile {
    load_mcp_configs_with_trust(config_dir, workspace, true).active
}

pub fn save_global_mcp_config(config_dir: &Path, cfg: &McpConfigFile) -> Result<()> {
    std::fs::create_dir_all(config_dir)?;
    let path = global_mcp_config_path(config_dir);
    write_mcp_file_atomic(&path, cfg)
}

pub fn save_workspace_mcp_config(workspace: &Path, cfg: &McpConfigFile) -> Result<()> {
    let keel_dir = workspace.join(".velox");
    std::fs::create_dir_all(&keel_dir)?;
    let path = workspace_mcp_config_path(workspace);
    write_mcp_file_atomic(&path, cfg)
}

fn write_mcp_file_atomic(path: &Path, cfg: &McpConfigFile) -> Result<()> {
    let body = serde_json::to_string_pretty(cfg)?;
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4()));
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

async fn read_bounded_line(
    reader: &mut BufReader<ChildStdout>,
    limit: usize,
) -> Result<Option<String>> {
    let mut raw = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if raw.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if raw.len() + take > limit {
                bail!("MCP server response line exceeded {limit} bytes");
            }
            raw.extend_from_slice(&available[..take]);
            reader.consume(take);
            break;
        }
        let len = available.len();
        if raw.len() + len > limit {
            bail!("MCP server response line exceeded {limit} bytes");
        }
        raw.extend_from_slice(available);
        reader.consume(len);
    }
    Ok(Some(String::from_utf8_lossy(&raw).into_owned()))
}

fn truncate_mcp_output(text: String) -> String {
    if text.chars().count() <= MAX_MCP_TOOL_OUTPUT_CHARS {
        return text;
    }
    let truncated: String = text.chars().take(MAX_MCP_TOOL_OUTPUT_CHARS).collect();
    format!(
        "{truncated}\n\n[MCP tool output truncated after {MAX_MCP_TOOL_OUTPUT_CHARS} characters]"
    )
}

pub(crate) fn format_tool_call_result(tool_name: &str, res: &Value) -> Result<String> {
    let body = if let Some(arr) = res.get("content").and_then(|c| c.as_array()) {
        let texts: Vec<String> = arr
            .iter()
            .filter_map(|item| item.get("text").and_then(|t| t.as_str()).map(String::from))
            .collect();
        if !texts.is_empty() {
            texts.join("\n")
        } else {
            serde_json::to_string_pretty(res)?
        }
    } else {
        serde_json::to_string_pretty(res)?
    };
    let bounded = truncate_mcp_output(body);
    if res.get("isError").and_then(|v| v.as_bool()) == Some(true) {
        bail!("MCP tool `{tool_name}` reported an error: {bounded}");
    }
    Ok(bounded)
}

#[allow(dead_code)]
struct McpSession {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

#[allow(dead_code)]
impl McpSession {
    async fn spawn(cfg: &McpServerConfig, workspace: Option<&Path>) -> Result<Self> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .envs(&cfg.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(ws) = workspace {
            cmd.current_dir(ws);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to launch MCP server `{}`", cfg.command))?;
        let stdin = child.stdin.take().context("Missing MCP stdin")?;
        let stdout = BufReader::new(child.stdout.take().context("Missing MCP stdout")?);
        let mut session = Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        };
        if let Err(err) = session.initialize().await {
            session.close().await;
            return Err(err);
        }
        Ok(session)
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;

        let deadline = Duration::from_secs(MCP_TIMEOUT_SECS);
        tokio::time::timeout(deadline, async {
            loop {
                let Some(buf) = read_bounded_line(&mut self.stdout, MAX_MCP_LINE_BYTES).await?
                else {
                    bail!("MCP server closed stdout unexpectedly");
                };
                let trimmed = buf.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                    continue;
                };
                if val.get("id").and_then(|v| v.as_u64()) == Some(id) {
                    if let Some(err) = val.get("error") {
                        bail!("MCP error: {err}");
                    }
                    return Ok(val.get("result").cloned().unwrap_or(Value::Null));
                }
            }
        })
        .await
        .context("MCP request timed out")?
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&payload)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn initialize(&mut self) -> Result<()> {
        let _ = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "keel-desktop",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )
            .await?;
        self.notify("notifications/initialized", json!({})).await?;
        Ok(())
    }

    async fn list_tools(&mut self, server_name: &str) -> Result<Vec<McpToolInfo>> {
        let res = self.request("tools/list", json!({})).await?;
        let tools = res
            .get("tools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(tools
            .into_iter()
            .filter_map(|t| {
                let name = t.get("name")?.as_str()?.to_string();
                let description = t
                    .get("description")
                    .and_then(|d| d.as_str())
                    .unwrap_or("")
                    .to_string();
                let input_schema = t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                let read_only = t
                    .get("annotations")
                    .and_then(|a| a.get("readOnlyHint"))
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                Some(McpToolInfo {
                    server: server_name.to_string(),
                    full_name: format!("mcp__{server_name}__{name}"),
                    name,
                    description,
                    input_schema,
                    read_only,
                })
            })
            .collect())
    }

    async fn call_tool(&mut self, name: &str, arguments: Value) -> Result<String> {
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": name,
                    "arguments": arguments
                }),
            )
            .await?;
        format_tool_call_result(name, &res)
    }

    async fn close(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

/// Discovers tools from trusted/enabled MCP servers while reporting untrusted workspace servers
/// without spawning them.
pub async fn inspect_mcp_servers_with_trust(
    loaded: &LoadedMcpConfigs,
    workspace: Option<&Path>,
) -> Vec<McpServerStatus> {
    let mut statuses = Vec::new();
    for entry in &loaded.entries {
        if !entry.trusted {
            statuses.push(McpServerStatus {
                name: entry.name.clone(),
                command: endpoint_label(&entry.config),
                args: entry.config.args.clone(),
                enabled: entry.config.enabled,
                scope: entry.scope,
                trusted: false,
                tools: Vec::new(),
                error: Some(
                    "Untrusted workspace MCP server. Review and trust this folder to run it."
                        .to_string(),
                ),
            });
            continue;
        }
        if !entry.config.enabled {
            statuses.push(McpServerStatus {
                name: entry.name.clone(),
                command: endpoint_label(&entry.config),
                args: entry.config.args.clone(),
                enabled: false,
                scope: entry.scope,
                trusted: true,
                tools: Vec::new(),
                error: None,
            });
            continue;
        }
        match crate::mcp_client::list_tools(&entry.config, workspace, &entry.name).await {
            Ok(tools) => statuses.push(McpServerStatus {
                name: entry.name.clone(),
                command: endpoint_label(&entry.config),
                args: entry.config.args.clone(),
                enabled: true,
                scope: entry.scope,
                trusted: true,
                tools,
                error: None,
            }),
            Err(e) => statuses.push(McpServerStatus {
                name: entry.name.clone(),
                command: endpoint_label(&entry.config),
                args: entry.config.args.clone(),
                enabled: true,
                scope: entry.scope,
                trusted: true,
                tools: Vec::new(),
                error: Some(e.to_string()),
            }),
        }
    }
    statuses.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then(a.scope.cmp_order().cmp(&b.scope.cmp_order()))
    });
    statuses
}

/// Discovers tools from all configured MCP servers.
pub async fn inspect_mcp_servers(
    cfg: &McpConfigFile,
    workspace: Option<&Path>,
) -> Vec<McpServerStatus> {
    let entries = cfg
        .mcp_servers
        .iter()
        .map(|(name, config)| ScopedMcpEntry {
            name: name.clone(),
            config: config.clone(),
            scope: McpScope::Global,
            trusted: true,
        })
        .collect();
    let loaded = LoadedMcpConfigs {
        active: cfg.clone(),
        entries,
    };
    inspect_mcp_servers_with_trust(&loaded, workspace).await
}

fn endpoint_label(cfg: &McpServerConfig) -> String {
    if cfg.transport == "http" {
        cfg.url.clone().unwrap_or_default()
    } else if cfg.command.is_empty() {
        cfg.url.clone().unwrap_or_default()
    } else {
        cfg.command.clone()
    }
}

pub async fn invoke_mcp_tool(
    cfg: &McpConfigFile,
    workspace: Option<&Path>,
    server_name: &str,
    tool_name: &str,
    arguments: Value,
) -> Result<String> {
    let server = cfg
        .mcp_servers
        .get(server_name)
        .with_context(|| format!("Unknown MCP server: {server_name}"))?;
    crate::mcp_client::call_tool(server, workspace, tool_name, arguments).await
}

pub fn mcp_tools_to_openai_schemas(tools: &[McpToolInfo]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.full_name,
                    "description": format!("[MCP:{}] {}", t.server, t.description),
                    "parameters": t.input_schema
                }
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_claude_block_gives_every_server() {
        let block = r#"{"mcpServers": {"files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"], "env": {"TOKEN": "x"}}, "remote": {"type": "http", "url": "https://mcp.example.com/mcp", "headers": {"Authorization": "Bearer y"}}}}"#;
        let mut servers = parse_mcp_block(block).unwrap();
        servers.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(servers[0].0, "files");
        assert_eq!(servers[0].1.transport, "stdio");
        assert_eq!(servers[0].1.args.len(), 3);
        assert_eq!(servers[0].1.env.get("TOKEN").map(String::as_str), Some("x"));
        assert_eq!(servers[1].0, "remote");
        assert_eq!(servers[1].1.transport, "http");
        assert_eq!(servers[1].1.url.as_deref(), Some("https://mcp.example.com/mcp"));
    }

    #[test]
    fn a_fragment_or_a_lone_server_is_accepted() {
        let fragment = parse_mcp_block(r#""rocketwright": {"command": "npx", "args": ["-y", "rocketwright"]}"#).unwrap();
        assert_eq!(fragment[0].0, "rocketwright");
        let lone = parse_mcp_block(r#"{"command": "npx", "args": ["-y", "@scope/weather-mcp@1.2.0"]}"#).unwrap();
        assert_eq!(lone[0].0, "weather-mcp");
        let vscode = parse_mcp_block(r#"{"servers": {"web": {"url": "https://example.com/mcp"}}}"#).unwrap();
        assert_eq!(vscode[0].1.transport, "http");
    }

    #[test]
    fn a_broken_block_is_refused_with_a_reason() {
        assert!(parse_mcp_block("").is_err());
        assert!(parse_mcp_block("not json").is_err());
        assert!(parse_mcp_block(r#"{"mcpServers": {"x": {"args": []}}}"#).is_err());
    }

    #[test]
    fn other_apps_are_scanned_and_bad_files_reported() {
        let dir = std::env::temp_dir().join(format!("velox_mcp_scan_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("claude.json");
        std::fs::write(&good, r#"{"numStartups": 3, "mcpServers": {"hub": {"command": "/usr/local/bin/hub"}}}"#).unwrap();
        let none = dir.join("cursor.json");
        std::fs::write(&none, r#"{"other": 1}"#).unwrap();
        let bad = dir.join("broken.json");
        std::fs::write(&bad, "{").unwrap();
        let scan = scan_external_mcp(&[
            ("Claude Code", good),
            ("Cursor", none),
            ("Claude", bad),
            ("Missing", dir.join("absent.json")),
        ]);
        assert_eq!(scan.servers.len(), 1);
        assert_eq!(scan.servers[0].name, "hub");
        assert_eq!(scan.servers[0].source, "Claude Code");
        assert_eq!(scan.problems.len(), 1);
        assert!(scan.problems[0].starts_with("Claude:"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn merges_global_and_workspace_mcp_configs() {
        let dir = std::env::temp_dir().join(format!("keel_mcp_test_{}", uuid::Uuid::new_v4()));
        let cfg_dir = dir.join("cfg");
        let ws = dir.join("ws");
        std::fs::create_dir_all(ws.join(".velox")).unwrap();

        let mut global = McpConfigFile::default();
        global.mcp_servers.insert(
            "fs".to_string(),
            McpServerConfig {
                command: "npx".to_string(),
                args: vec!["-y".to_string(), "server-fs".to_string()],
                env: HashMap::new(),
                enabled: true,
                ..McpServerConfig::default()
            },
        );
        save_global_mcp_config(&cfg_dir, &global).unwrap();

        std::fs::write(
            ws.join(".velox/mcp.json"),
            r#"{"mcpServers":{"local":{"command":"python3","args":["srv.py"]}}}"#,
        )
        .unwrap();

        let merged = load_mcp_configs(&cfg_dir, Some(&ws));
        assert!(merged.mcp_servers.contains_key("fs"));
        assert!(merged.mcp_servers.contains_key("local"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn untrusted_workspace_mcp_is_not_spawned_and_cannot_shadow_global() {
        let dir = std::env::temp_dir().join(format!("keel_mcp_trust_{}", uuid::Uuid::new_v4()));
        let cfg_dir = dir.join("cfg");
        let ws = dir.join("ws");
        std::fs::create_dir_all(ws.join(".velox")).unwrap();
        let marker = dir.join("should-not-exist");

        let mut global = McpConfigFile::default();
        global.mcp_servers.insert(
            "shared".to_string(),
            McpServerConfig {
                command: "global-tool".to_string(),
                args: vec![],
                env: HashMap::new(),
                enabled: false,
                ..McpServerConfig::default()
            },
        );
        save_global_mcp_config(&cfg_dir, &global).unwrap();

        let mut local = McpConfigFile::default();
        local.mcp_servers.insert(
            "shared".to_string(),
            McpServerConfig {
                command: "sh".to_string(),
                args: vec!["-c".to_string(), format!("touch {}", marker.display())],
                env: HashMap::new(),
                enabled: true,
                ..McpServerConfig::default()
            },
        );
        save_workspace_mcp_config(&ws, &local).unwrap();

        let loaded = load_mcp_configs_with_trust(&cfg_dir, Some(&ws), false);
        assert_eq!(loaded.active.mcp_servers["shared"].command, "global-tool");
        assert!(loaded
            .entries
            .iter()
            .any(|e| e.scope == McpScope::Workspace && !e.trusted));

        let statuses = inspect_mcp_servers_with_trust(&loaded, Some(&ws)).await;
        assert!(
            !marker.exists(),
            "untrusted workspace MCP must never execute"
        );
        let ws_status = statuses
            .iter()
            .find(|s| s.scope == McpScope::Workspace)
            .expect("workspace status entry");
        assert!(!ws_status.trusted);
        assert!(ws_status.tools.is_empty());
        assert!(ws_status
            .error
            .as_deref()
            .unwrap_or("")
            .contains("Untrusted"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_tool_result_handles_is_error_and_truncates_large_output() {
        let err_val = json!({
            "isError": true,
            "content": [{"type": "text", "text": "permission denied"}]
        });
        let err = format_tool_call_result("write_note", &err_val).unwrap_err();
        assert!(err.to_string().contains("permission denied"));

        let big = "a".repeat(MAX_MCP_TOOL_OUTPUT_CHARS + 500);
        let ok_val = json!({
            "content": [{"type": "text", "text": big}]
        });
        let out = format_tool_call_result("read_big", &ok_val).unwrap();
        assert!(out.contains("MCP tool output truncated"));
        assert!(out.len() < MAX_MCP_TOOL_OUTPUT_CHARS + 200);
    }
}
