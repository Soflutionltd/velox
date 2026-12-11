# Velox Desktop

Local, visual desktop app for Velox. The window is the whole interface: chat, folder, diffs, engines, MCP and the LightFrame / Claude Code / Cursor bridges. The core is Rust. The UI is HTML, CSS and JavaScript, with no npm install and no Electron.

Engines: oMLX on macOS when `~/.omlx/settings.json` exists, the Velox binary (MLX folders, and GGUF files of the Qwen4 family), an already installed llama-server, or an external OpenAI-compatible URL. Nothing is downloaded on first launch.

```bash
cd apps/desktop
cargo build --bin velox-desktop
./src-tauri/target/debug/velox-desktop
```

The MIT license of keel-desktop is kept in `LICENSE`. See `NOTICE`.
