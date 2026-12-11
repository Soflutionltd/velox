#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod commands;

use commands::AppState;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex as StdMutex};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::TrayIconBuilder;
use tauri::{Manager, RunEvent};
use tokio::sync::Mutex;
use velox_core::appimage;
use velox_core::runtime::EngineManager;
use velox_core::sessions::{default_config_dir, default_data_dir, load_config, recover_interrupted};

fn main() {
    appimage::sanitize_process_env();
    let config_dir = default_config_dir();
    let data_dir = default_data_dir();
    let _ = std::fs::create_dir_all(&config_dir);
    let _ = std::fs::create_dir_all(&data_dir);
    if let Err(error) = recover_interrupted(&data_dir) {
        eprintln!("Could not recover interrupted conversations: {error}");
    }
    let config = load_config(&config_dir);
    let open_settings = velox_core::runtime::EngineMode::parse(&config.engine_mode).is_none()
        && config.engine_mode == "auto"
        && commands::nothing_detected(&config);

    let state = AppState {
        config_dir,
        data_dir,
        config: Arc::new(Mutex::new(config)),
        engine: Arc::new(Mutex::new(EngineManager::new())),
        gateway: Arc::new(Mutex::new(None)),
        tunnel: Arc::new(Mutex::new(None)),
        approvals: Arc::new(StdMutex::new(HashMap::new())),
        approval_wait: Arc::new(StdMutex::new(HashMap::new())),
        early_decisions: Arc::new(StdMutex::new(HashMap::new())),
        busy: Arc::new(AtomicBool::new(false)),
        active_abort: Arc::new(Mutex::new(None)),
        open_engine_settings: Arc::new(StdMutex::new(open_settings)),
    };

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            Some(vec![]),
        ))
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            commands::bootstrap,
            commands::create_session,
            commands::rename_session,
            commands::delete_session,
            commands::load_session_cmd,
            commands::search_sessions_cmd,
            commands::list_projects_cmd,
            commands::create_project_cmd,
            commands::delete_project_cmd,
            commands::pick_folder,
            commands::set_workspace,
            commands::import_attachment,
            commands::send_message,
            commands::stop_generation,
            commands::respond_approval,
            commands::apply_edit,
            commands::discard_edit,
            commands::apply_all_edits,
            commands::discard_all_edits,
            commands::save_engine,
            commands::start_engine,
            commands::stop_engine,
            commands::restart_engine,
            commands::test_engine,
            commands::save_mcp,
            commands::remove_mcp,
            commands::toggle_mcp,
            commands::set_workspace_trust,
            commands::test_mcp,
            commands::set_gateway,
            commands::connect_claude,
            commands::disconnect_claude,
            commands::start_cursor_tunnel,
            commands::stop_cursor_tunnel,
            commands::save_cursor,
            commands::save_general,
            commands::test_web_search,
        ])
        .setup(|app| {
            let open = MenuItem::with_id(app, "open", "Ouvrir Velox", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quitter", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&open, &quit])?;
            let mut tray = TrayIconBuilder::with_id("velox-tray")
                .tooltip("Velox")
                .menu(&menu)
                .show_menu_on_left_click(true)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => {
                        if let Some(window) = app.get_webview_window("main") {
                            let _ = window.show();
                            let _ = window.unminimize();
                            let _ = window.set_focus();
                        }
                    }
                    "quit" => app.exit(0),
                    _ => {}
                });
            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }
            let _ = tray.build(app);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to start Velox")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(state) = app.try_state::<AppState>() {
                    if let Ok(mut engine) = state.engine.try_lock() {
                        engine.runtime.stop_sync();
                    }
                }
            }
        });
}
