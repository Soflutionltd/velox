//! In-app updates: looks for a signed release, tells the window, installs on request.

use serde::Serialize;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, Url};
use tauri_plugin_updater::{Updater, UpdaterExt};

use crate::commands::AppState;

const FIRST_CHECK_DELAY: Duration = Duration::from_secs(5);
/// Checked from Rust: the timers of a hidden window are suspended by macOS.
const CHECK_INTERVAL: Duration = Duration::from_secs(10 * 60);

#[derive(Serialize, Clone)]
pub struct UpdateInfo {
    pub version: String,
    pub current_version: String,
    pub notes: Option<String>,
}

#[derive(Serialize, Clone)]
struct UpdateProgress {
    downloaded: u64,
    total: Option<u64>,
}

/// GitHub caches `releases/latest/download/latest.json` for several minutes. A unique query
/// per call avoids offering the release before the last one.
fn fresh_updater(app: &AppHandle) -> Result<Updater, String> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_millis();
    let endpoints = app
        .config()
        .plugins
        .0
        .get("updater")
        .and_then(|updater| updater.get("endpoints"))
        .and_then(|endpoints| endpoints.as_array())
        .ok_or("Adresse des mises à jour absente de la configuration")?
        .iter()
        .filter_map(|endpoint| endpoint.as_str())
        .map(|endpoint| Url::parse(&format!("{endpoint}?ts={now}")).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    app.updater_builder()
        .endpoints(endpoints)
        .and_then(|builder| builder.header("Cache-Control", "no-cache"))
        .and_then(|builder| builder.build())
        .map_err(|error| error.to_string())
}

#[tauri::command]
pub async fn check_for_update(app: AppHandle) -> Result<Option<UpdateInfo>, String> {
    let update = fresh_updater(&app)?
        .check()
        .await
        .map_err(|error| error.to_string())?;
    Ok(update.map(|update| UpdateInfo {
        version: update.version.clone(),
        current_version: update.current_version.clone(),
        notes: update.body.clone(),
    }))
}

/// Being offline must never bother the user: a failed check only goes to the log.
pub fn start_background_checks(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(FIRST_CHECK_DELAY).await;
        loop {
            match check_for_update(app.clone()).await {
                Ok(Some(info)) => {
                    if let Err(error) = app.emit("velox://update-available", &info) {
                        eprintln!("Could not announce the update: {error}");
                    }
                }
                Ok(None) => {}
                Err(error) => eprintln!("Update check failed: {error}"),
            }
            tokio::time::sleep(CHECK_INTERVAL).await;
        }
    });
}

/// Downloads the release, checks its signature, replaces the app and starts it again.
#[tauri::command]
pub async fn install_update(app: AppHandle) -> Result<(), String> {
    let update = fresh_updater(&app)?
        .check()
        .await
        .map_err(|error| error.to_string())?
        .ok_or("Aucune mise à jour disponible.")?;

    let progress_app = app.clone();
    let mut downloaded = 0u64;
    update
        .download_and_install(
            move |chunk, total| {
                downloaded += chunk as u64;
                if let Err(error) =
                    progress_app.emit("velox://update-progress", UpdateProgress { downloaded, total })
                {
                    eprintln!("Could not report the download progress: {error}");
                }
            },
            || {},
        )
        .await
        .map_err(|error| error.to_string())?;

    app.state::<AppState>().engine.lock().await.runtime.stop().await;
    app.restart();
}
