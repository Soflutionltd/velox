//! Puts back the environment an AppImage launcher rewrote.
//!
//! AppImage's `AppRun` exports its own library search paths (`LD_LIBRARY_PATH`,
//! `LD_PRELOAD`), module directories (`GIO_MODULE_DIR`, `GTK_PATH`, …) and
//! `PYTHONHOME`/`PYTHONPATH` so the *bundled* app resolves its *bundled*
//! libraries. Those variables are then inherited by every child process Keel
//! spawns — ffmpeg, ffprobe, git, gh, piper, llama-server, MCP servers — and a
//! host binary that loads one of the AppImage's private copies of a system
//! library fails hard. The failure users actually hit:
//!
//! ```text
//! /usr/bin/ffmpeg: /tmp/.mount_Keel-XYZ/usr/lib/libgnutls.so.30:
//! version `GNUTLS_3_7_7' not found (required by /lib64/libsamba-hostconfig.so.0)
//! ```
//!
//! The dynamic linker has already loaded the app by the time `main` runs, so
//! rewriting the process environment only affects children: exactly the ones
//! that must see the host's paths. The GTK/GIO module variables are left alone
//! because the running webview still needs the bundled ones.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

/// `true` when this process was started from an AppImage.
pub fn is_appimage() -> bool {
    std::env::var_os("APPIMAGE").is_some() || std::env::var_os("APPDIR").is_some()
}

/// Restores the user's environment for child processes. No-op when Keel was not
/// launched from an AppImage, so it is always safe to call at startup.
pub fn sanitize_process_env() {
    if !is_appimage() {
        return;
    }
    let Some(appdir) = std::env::var_os("APPDIR").map(PathBuf::from) else {
        // Nothing to tell the AppImage's entries apart by: drop the variables
        // that make host programs load bundled code.
        for key in ["LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"] {
            std::env::remove_var(key);
        }
        return;
    };
    // AppRun prepends its own entries; whatever the user had (a ROCm/CUDA
    // LD_LIBRARY_PATH, their PYTHONPATH) stays for the programs Keel runs.
    for key in [
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PATH",
        "XDG_DATA_DIRS",
        "XDG_CONFIG_DIRS",
    ] {
        let Some(existing) = std::env::var_os(key) else {
            continue;
        };
        match strip_appdir_entries(&existing, &appdir) {
            Some(cleaned) => std::env::set_var(key, cleaned),
            None => std::env::remove_var(key),
        }
    }
    if let Some(preload) = std::env::var_os("LD_PRELOAD") {
        match strip_preload_entries(&preload, &appdir) {
            Some(kept) => std::env::set_var("LD_PRELOAD", kept),
            None => std::env::remove_var("LD_PRELOAD"),
        }
    }
    if std::env::var_os("PYTHONHOME")
        .is_some_and(|home| is_appimage_path(Path::new(&home), &appdir))
    {
        std::env::remove_var("PYTHONHOME");
    }
}

fn is_appimage_path(entry: &Path, appdir: &Path) -> bool {
    entry.starts_with(appdir) || entry.components().any(is_mount_component)
}

/// `LD_PRELOAD` separates entries with spaces or colons.
fn strip_preload_entries(value: &OsStr, appdir: &Path) -> Option<OsString> {
    let text = value.to_string_lossy();
    let kept: Vec<&str> = text
        .split([' ', ':'])
        .filter(|entry| !entry.is_empty() && !is_appimage_path(Path::new(entry), appdir))
        .collect();
    (!kept.is_empty()).then(|| OsString::from(kept.join(" ")))
}

/// Drops the entries a mounted AppImage contributed to a `:`-separated path
/// list, and only those: everything the user had keeps its order.
fn strip_appdir_entries(value: &OsStr, appdir: &Path) -> Option<OsString> {
    let kept: Vec<PathBuf> = std::env::split_paths(value)
        .filter(|entry| !entry.as_os_str().is_empty())
        .filter(|entry| !is_appimage_path(entry, appdir))
        .collect();
    if kept.is_empty() {
        None
    } else {
        std::env::join_paths(kept).ok()
    }
}

/// AppImage mounts look like `/tmp/.mount_<AppName><id>`; an older run of the
/// same app leaves those behind in inherited environment variables.
fn is_mount_component(component: std::path::Component<'_>) -> bool {
    component
        .as_os_str()
        .to_str()
        .is_some_and(|part| part.starts_with(".mount_"))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn strips_the_appimage_mount_and_keeps_the_users_paths() {
        let appdir = Path::new("/tmp/.mount_Keel-DJnijIk");
        let path = OsStr::new(
            "/tmp/.mount_Keel-DJnijIk/usr/bin:/home/oliver/.local/bin:/usr/bin:/usr/local/bin",
        );
        let cleaned = strip_appdir_entries(path, appdir).unwrap();
        assert_eq!(
            cleaned,
            OsString::from("/home/oliver/.local/bin:/usr/bin:/usr/local/bin")
        );
    }

    #[test]
    fn strips_mounts_left_by_an_earlier_appimage_run() {
        let appdir = Path::new("/tmp/.mount_Keel-DJnijIk");
        let path = OsStr::new("/tmp/.mount_Keel-DBjBiED/usr/bin:/usr/bin");
        assert_eq!(
            strip_appdir_entries(path, appdir),
            Some(OsString::from("/usr/bin"))
        );
    }

    #[test]
    fn the_users_own_library_and_preload_entries_survive() {
        // AppRun prepends its dirs to whatever LD_LIBRARY_PATH the user had.
        let appdir = Path::new("/tmp/.mount_Keel-DJnijIk");
        let ld = OsStr::new(
            "/tmp/.mount_Keel-DJnijIk/usr/lib/:/tmp/.mount_Keel-DJnijIk/usr/lib/x86_64-linux-gnu/:/opt/rocm/lib",
        );
        assert_eq!(
            strip_appdir_entries(ld, appdir),
            Some(OsString::from("/opt/rocm/lib"))
        );
        let preload = OsStr::new("/tmp/.mount_Keel-DJnijIk/usr/lib/libhook.so /usr/lib/libmine.so");
        assert_eq!(
            strip_preload_entries(preload, appdir),
            Some(OsString::from("/usr/lib/libmine.so"))
        );
        assert_eq!(
            strip_preload_entries(
                OsStr::new("/tmp/.mount_Keel-DJnijIk/usr/lib/libhook.so"),
                appdir
            ),
            None
        );
    }

    #[test]
    fn returns_none_when_only_mount_entries_remain() {
        let appdir = Path::new("/tmp/.mount_Keel-DJnijIk");
        let path = OsStr::new("/tmp/.mount_Keel-DJnijIk/usr/bin/:/tmp/.mount_Keel-DJnijIk/bin");
        assert_eq!(strip_appdir_entries(path, appdir), None);
    }

    /// Real-run proof against a live AppImage mount. Run it from inside the
    /// AppImage's environment:
    ///
    /// ```text
    /// APPDIR=<mount> LD_LIBRARY_PATH=<mount>/usr/lib cargo test -p keel-core \
    ///     appimage -- --ignored --test-threads=1
    /// ```
    #[test]
    #[ignore = "needs a live AppImage mount in APPDIR/LD_LIBRARY_PATH"]
    fn scrubbing_lets_a_host_binary_run_again() {
        let ffmpeg = std::path::PathBuf::from("/bin/echo");
        if !ffmpeg.is_file() {
            return;
        };
        if !is_appimage() {
            return;
        }
        let before = std::process::Command::new(&ffmpeg)
            .arg("-version")
            .output()
            .unwrap();
        if before.status.success() {
            eprintln!("ffmpeg already runs; this mount does not reproduce the leak");
            return;
        }
        eprintln!(
            "before scrubbing: {}",
            String::from_utf8_lossy(&before.stderr).trim()
        );

        sanitize_process_env();

        let after = std::process::Command::new(&ffmpeg)
            .arg("-version")
            .output()
            .unwrap();
        assert!(
            after.status.success(),
            "ffmpeg still fails after scrubbing: {}",
            String::from_utf8_lossy(&after.stderr)
        );
    }
}
