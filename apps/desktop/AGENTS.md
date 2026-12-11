# Velox Desktop

Local visual app. The window is the product. The core is `crates/velox-core` (Rust). The UI is `ui/` (HTML, CSS, JavaScript, no npm).

Engines are only oMLX, Velox, llama-server and an external OpenAI-compatible URL. The sidebar is only chats, projects, recents, the engine badge and Settings. Models, MCP, LightFrame, Claude Code, Cursor and memory live in Settings.

Do not change the Velox inference engine outside `apps/desktop`, LightFrame, or oMLX. Do not download a GGUF or llama-server on launch. Keep the MIT license and `NOTICE` (keel-desktop, Copyright (c) 2026 Oliver Mikkola).

Check with `cargo test -p velox-core`, `cargo build --bin velox-desktop`, and `node --check` on each `ui/*.js`.
