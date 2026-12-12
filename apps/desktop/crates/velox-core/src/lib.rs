pub mod agent;
pub mod appimage;
pub mod compaction;
pub mod context;
pub mod documents;
pub mod guard;
pub mod hardware;
pub mod integrations;
pub mod mcp;
mod mcp_client;
pub mod model_check;
pub mod models;
pub mod preset;
pub mod projects;
pub mod remote;
pub mod runtime;
pub mod sessions;
pub mod setup;
pub mod shell_path;
pub mod shell_policy;
pub mod sql_sandbox;
pub mod streaming;
pub mod tools;
pub mod web_search;
pub mod worktrees;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
