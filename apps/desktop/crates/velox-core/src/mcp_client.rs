//! MCP client built on the official `rmcp` crate (stdio and Streamable HTTP).
use anyhow::{anyhow, Context, Result};
use rmcp::model::CallToolRequestParams;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{ConfigureCommandExt, StreamableHttpClientTransport, TokioChildProcess};
use rmcp::service::RunningService;
use rmcp::{RoleClient, ServiceExt};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

use crate::mcp::{format_tool_call_result, McpServerConfig, McpToolInfo};

pub async fn list_tools(
    config: &McpServerConfig,
    workspace: Option<&Path>,
    server_name: &str,
) -> Result<Vec<McpToolInfo>> {
    let running = connect(config, workspace).await?;
    let listed = running
        .peer()
        .list_all_tools()
        .await
        .map_err(|error| anyhow!("{error}"))?;
    let _ = running.cancel().await;
    let mut tools = Vec::new();
    for tool in listed {
        let read_only = tool
            .annotations
            .as_ref()
            .and_then(|notes| notes.read_only_hint)
            .unwrap_or(false);
        let input_schema = Value::Object(tool.input_schema.as_ref().clone());
        tools.push(McpToolInfo {
            server: server_name.to_string(),
            name: tool.name.to_string(),
            full_name: format!("mcp_{server_name}_{}", tool.name),
            description: tool.description.unwrap_or_default().to_string(),
            input_schema,
            read_only,
        });
    }
    Ok(tools)
}

pub async fn call_tool(
    config: &McpServerConfig,
    workspace: Option<&Path>,
    tool_name: &str,
    arguments: Value,
) -> Result<String> {
    let running = connect(config, workspace).await?;
    let arguments = match arguments {
        Value::Object(map) => Some(map),
        Value::Null => None,
        other => Some(json!({ "value": other }).as_object().cloned().unwrap_or_default()),
    };
    let params = CallToolRequestParams::new(tool_name.to_string());
    let params = if let Some(arguments) = arguments {
        params.with_arguments(arguments)
    } else {
        params
    };
    let result = running
        .peer()
        .call_tool(params)
        .await
        .map_err(|error| anyhow!("{error}"))?;
    let _ = running.cancel().await;
    let value = serde_json::to_value(&result).unwrap_or_else(|_| json!({}));
    format_tool_call_result(tool_name, &value)
}

async fn connect(
    config: &McpServerConfig,
    workspace: Option<&Path>,
) -> Result<RunningService<RoleClient, ()>> {
    if is_http(config) {
        let url = config
            .url
            .as_deref()
            .filter(|url| !url.trim().is_empty())
            .context("HTTP MCP server is missing a URL")?;
        let mut headers = HashMap::new();
        for (name, value) in &config.headers {
            if let (Ok(name), Ok(value)) = (
                http::HeaderName::try_from(name.as_str()),
                http::HeaderValue::try_from(value.as_str()),
            ) {
                headers.insert(name, value);
            }
        }
        let transport = StreamableHttpClientTransport::from_config(
            StreamableHttpClientTransportConfig::with_uri(url).custom_headers(headers),
        );
        return Ok(().serve(transport).await.map_err(|error| anyhow!("{error}"))?);
    }

    if config.command.trim().is_empty() {
        anyhow::bail!("stdio MCP server is missing a command");
    }
    let command = config.command.clone();
    let args = config.args.clone();
    let env = config.env.clone();
    let directory = workspace.map(|path| path.to_path_buf());
    let transport = TokioChildProcess::new(tokio::process::Command::new(command).configure(
        move |cmd| {
            cmd.args(&args);
            cmd.envs(&env);
            if let Some(dir) = &directory {
                cmd.current_dir(dir);
            }
        },
    ))
    .context("Could not start the MCP command")?;
    Ok(().serve(transport).await.map_err(|error| anyhow!("{error}"))?)
}

fn is_http(config: &McpServerConfig) -> bool {
    config.transport.eq_ignore_ascii_case("http")
        || config.transport.eq_ignore_ascii_case("sse")
        || (config.command.trim().is_empty() && config.url.is_some())
}
