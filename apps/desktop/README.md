# Velox Desktop

Cross-platform desktop controller for the Velox inference server.

## What it does

- Starts, stops and restarts a local `velox serve` process.
- Shows server state, PID, uptime and process logs.
- Opens the local OpenAI-compatible API endpoint.
- Provides a system tray/menu bar entry on supported platforms.

## Development

```bash
cd apps/desktop
npm install
npm run tauri:dev
```

By default, the app resolves the server binary in this order:

1. `VELOX_BIN`
2. `../../../target/release/velox`
3. `../../../target/debug/velox`
4. `velox` from `PATH`

For local development:

```bash
cargo build --release
cd apps/desktop
VELOX_BIN=../../target/release/velox npm run tauri:dev
```

## Production Build

```bash
cd apps/desktop
npm run tauri:build
```

On macOS this produces:

- `src-tauri/target/release/bundle/macos/Velox.app`
- `src-tauri/target/release/bundle/dmg/Velox_0.1.0_aarch64.dmg`
