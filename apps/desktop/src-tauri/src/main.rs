use serde::{Deserialize, Serialize};
use std::{
    env,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::Instant,
};
use tauri::{
    image::Image,
    menu::{Menu, MenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    Manager, RunEvent,
};
use tauri_plugin_opener::OpenerExt;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ServerConfig {
    model_dir: String,
    port: u16,
    max_concurrent: usize,
    stop_on_quit: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ServerStatus {
    state: String,
    pid: Option<u32>,
    port: u16,
    model_dir: String,
    uptime_seconds: Option<u64>,
    last_error: Option<String>,
}

struct ManagedServer {
    child: Child,
    started_at: Instant,
    config: ServerConfig,
    last_error: Option<String>,
}

struct DesktopState {
    server: Mutex<Option<ManagedServer>>,
    logs: Arc<Mutex<Vec<String>>>,
}

impl DesktopState {
    fn new() -> Self {
        Self {
            server: Mutex::new(None),
            logs: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[tauri::command]
fn start_server(
    config: ServerConfig,
    state: tauri::State<'_, DesktopState>,
) -> Result<ServerStatus, String> {
    let mut server = state
        .server
        .lock()
        .map_err(|_| "server lock poisoned".to_string())?;

    if let Some(existing) = server.as_mut() {
        if existing
            .child
            .try_wait()
            .map_err(|error| error.to_string())?
            .is_none()
        {
            return Ok(status_from_running(existing));
        }
    }

    trim_logs(&state.logs, true);
    push_log(&state.logs, "Starting Velox server...");

    let bin = resolve_velox_binary();
    let mut command = Command::new(&bin);
    command
        .arg("serve")
        .arg("--model-dir")
        .arg(expand_tilde(&config.model_dir))
        .arg("--port")
        .arg(config.port.to_string())
        .arg("--max-concurrent")
        .arg(config.max_concurrent.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = command
        .spawn()
        .map_err(|error| format!("failed to start `{}`: {error}", bin.display()))?;

    attach_reader("stdout", child.stdout.take(), state.logs.clone());
    attach_reader("stderr", child.stderr.take(), state.logs.clone());

    let managed = ManagedServer {
        child,
        started_at: Instant::now(),
        config,
        last_error: None,
    };
    let status = status_from_running(&managed);
    *server = Some(managed);
    Ok(status)
}

#[tauri::command]
fn stop_server(state: tauri::State<'_, DesktopState>) -> Result<ServerStatus, String> {
    stop_server_inner(&state)?;
    Ok(stopped_status())
}

#[tauri::command]
fn restart_server(
    config: ServerConfig,
    state: tauri::State<'_, DesktopState>,
) -> Result<ServerStatus, String> {
    stop_server_inner(&state)?;
    start_server(config, state)
}

#[tauri::command]
fn get_server_status(state: tauri::State<'_, DesktopState>) -> Result<ServerStatus, String> {
    let mut server = state
        .server
        .lock()
        .map_err(|_| "server lock poisoned".to_string())?;
    if let Some(managed) = server.as_mut() {
        match managed
            .child
            .try_wait()
            .map_err(|error| error.to_string())?
        {
            None => Ok(status_from_running(managed)),
            Some(exit) => {
                let config = managed.config.clone();
                let last_error = Some(format!("Velox exited with status {exit}"));
                push_log(&state.logs, last_error.as_deref().unwrap_or("Velox exited"));
                *server = None;
                Ok(ServerStatus {
                    state: "error".to_string(),
                    pid: None,
                    port: config.port,
                    model_dir: config.model_dir,
                    uptime_seconds: None,
                    last_error,
                })
            }
        }
    } else {
        Ok(stopped_status())
    }
}

#[tauri::command]
fn get_server_logs(state: tauri::State<'_, DesktopState>) -> Result<Vec<String>, String> {
    let logs = state
        .logs
        .lock()
        .map_err(|_| "logs lock poisoned".to_string())?;
    Ok(logs.clone())
}

#[tauri::command]
fn open_server(port: u16, app: tauri::AppHandle) -> Result<(), String> {
    app.opener()
        .open_url(format!("http://localhost:{port}/v1/models"), None::<&str>)
        .map_err(|error| error.to_string())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .manage(DesktopState::new())
        .setup(|app| {
            build_tray(app)?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_server_logs,
            get_server_status,
            open_server,
            restart_server,
            start_server,
            stop_server
        ])
        .build(tauri::generate_context!())
        .expect("failed to build Velox Desktop")
        .run(|app_handle, event| {
            if let RunEvent::ExitRequested { .. } = event {
                let state = app_handle.state::<DesktopState>();
                let should_stop = state
                    .server
                    .lock()
                    .ok()
                    .and_then(|server| server.as_ref().map(|managed| managed.config.stop_on_quit))
                    .unwrap_or(false);
                if should_stop {
                    let _ = stop_server_inner(&state);
                }
            }
        });
}

fn build_tray(app: &tauri::App) -> tauri::Result<()> {
    let open_item = MenuItem::with_id(app, "open", "Open Velox", true, None::<&str>)?;
    let start_item = MenuItem::with_id(app, "start", "Start Server", true, None::<&str>)?;
    let stop_item = MenuItem::with_id(app, "stop", "Stop Server", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Velox", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&open_item, &start_item, &stop_item, &quit_item])?;

    TrayIconBuilder::new()
        .icon(Image::new_owned(velox_icon_rgba(), 32, 32))
        .tooltip("Velox")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
            "start" => {
                let state = app.state::<DesktopState>();
                let config = ServerConfig {
                    model_dir: "~/.velox/models/Qwen3-0.6B-4bit".to_string(),
                    port: 8000,
                    max_concurrent: 8,
                    stop_on_quit: true,
                };
                let _ = start_server(config, state);
            }
            "stop" => {
                let state = app.state::<DesktopState>();
                let _ = stop_server_inner(&state);
            }
            "quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                if let Some(window) = tray.app_handle().get_webview_window("main") {
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
        })
        .build(app)?;

    Ok(())
}

fn stop_server_inner(state: &tauri::State<'_, DesktopState>) -> Result<(), String> {
    let mut server = state
        .server
        .lock()
        .map_err(|_| "server lock poisoned".to_string())?;
    if let Some(mut managed) = server.take() {
        push_log(&state.logs, "Stopping Velox server...");
        if managed
            .child
            .try_wait()
            .map_err(|error| error.to_string())?
            .is_none()
        {
            managed.child.kill().map_err(|error| error.to_string())?;
            let _ = managed.child.wait();
        }
        push_log(&state.logs, "Velox server stopped.");
    }
    Ok(())
}

fn status_from_running(managed: &ManagedServer) -> ServerStatus {
    ServerStatus {
        state: "running".to_string(),
        pid: Some(managed.child.id()),
        port: managed.config.port,
        model_dir: managed.config.model_dir.clone(),
        uptime_seconds: Some(managed.started_at.elapsed().as_secs()),
        last_error: managed.last_error.clone(),
    }
}

fn stopped_status() -> ServerStatus {
    ServerStatus {
        state: "stopped".to_string(),
        pid: None,
        port: 8000,
        model_dir: "~/.velox/models".to_string(),
        uptime_seconds: None,
        last_error: None,
    }
}

fn resolve_velox_binary() -> PathBuf {
    if let Ok(path) = env::var("VELOX_BIN") {
        return PathBuf::from(path);
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for candidate in [
        manifest_dir.join("../../../target/release/velox"),
        manifest_dir.join("../../../target/debug/velox"),
    ] {
        if candidate.exists() {
            return candidate;
        }
    }

    PathBuf::from("velox")
}

fn expand_tilde(path: &str) -> String {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home)
                .join(rest)
                .to_string_lossy()
                .into_owned();
        }
    }
    path.to_string()
}

fn attach_reader(
    label: &'static str,
    stream: Option<impl std::io::Read + Send + 'static>,
    logs: Arc<Mutex<Vec<String>>>,
) {
    let Some(stream) = stream else {
        return;
    };
    thread::spawn(move || {
        let reader = BufReader::new(stream);
        for line in reader.lines().map_while(Result::ok) {
            push_log(&logs, &format!("[{label}] {line}"));
        }
    });
}

fn push_log(logs: &Arc<Mutex<Vec<String>>>, line: &str) {
    if let Ok(mut logs) = logs.lock() {
        logs.push(line.to_string());
        if logs.len() > 400 {
            let overflow = logs.len() - 400;
            logs.drain(0..overflow);
        }
    }
}

fn trim_logs(logs: &Arc<Mutex<Vec<String>>>, clear: bool) {
    if let Ok(mut logs) = logs.lock() {
        if clear {
            logs.clear();
        } else if logs.len() > 400 {
            let overflow = logs.len() - 400;
            logs.drain(0..overflow);
        }
    }
}

fn velox_icon_rgba() -> Vec<u8> {
    let mut rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32 {
        for x in 0..32 {
            let dx = x as f32 - 15.5;
            let dy = y as f32 - 15.5;
            let radius = (dx * dx + dy * dy).sqrt();
            let inside = radius <= 14.0;
            let core = radius <= 7.0;
            let slash = (x as i32 - y as i32).abs() <= 2 && x > 7 && x < 25;
            let (r, g, b, a) = if !inside {
                (0, 0, 0, 0)
            } else if slash {
                (188, 255, 66, 255)
            } else if core {
                (255, 106, 26, 255)
            } else {
                (244, 241, 234, 235)
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    rgba
}
