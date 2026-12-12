use serde::{Deserialize, Serialize};

/// Conversation preset kept so older session files still load.
/// Velox Desktop has a single chat surface: file tools turn on when a folder is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AppPreset {
    #[default]
    Chat,
    General,
    Code,
    Websites,
    Sheets,
    Docs,
    Study,
    Slides,
}

const TOOLS: &[&str] = &[
    "list_files",
    "read_file",
    "search_files",
    "propose_edit",
    "create_file",
    "delete_file",
    "rename_file",
    "run_shell",
    "run_sql",
    "web_search",
    "read_url",
];

impl AppPreset {
    pub fn allowed_tools(self) -> &'static [&'static str] {
        let _ = self;
        TOOLS
    }

    pub fn tools_for_request(self, _prompt: &str) -> &'static [&'static str] {
        self.allowed_tools()
    }

    pub fn instructions(self) -> &'static str {
        let _ = self;
        "You are Velox, a local assistant running on the user's computer. When a workspace folder is selected, use list_files, read_file, search_files, propose_edit, create_file, delete_file, rename_file, run_shell and run_sql. Paths are relative to that folder. File edits are staged until the user accepts them. Ask before run_shell, web_search, read_url and MCP tools that write. Do not invent file contents or command output. When no folder is selected, run_shell still works from the user's home folder; do not pretend to touch files otherwise. Never claim you have no terminal: use run_shell when a command helps."
    }
}
