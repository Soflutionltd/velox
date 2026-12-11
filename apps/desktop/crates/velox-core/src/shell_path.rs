//! Gives an app opened from the Dock the `PATH` of the user's terminal.
//!
//! macOS starts it with `/usr/bin:/bin:/usr/sbin:/sbin` only, so a connector launched with
//! `npx`, or a project command installed by Homebrew, would not be found.

use std::process::{Command, Stdio};

const MARK: &str = "__velox_path__";

/// Call before any thread starts: it changes the process environment.
pub fn adopt_login_shell_path() {
    if !cfg!(target_os = "macos") {
        return;
    }
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/zsh".to_string());
    let output = Command::new(&shell)
        .args(["-ilc", &format!("printf '{MARK}%s{MARK}' \"$PATH\"")])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    match output {
        Ok(output) => {
            if let Some(path) = marked_path(&String::from_utf8_lossy(&output.stdout)) {
                std::env::set_var("PATH", path);
            }
        }
        Err(error) => eprintln!("Could not read the PATH of {shell}: {error}"),
    }
}

/// A shell profile may print its own lines around the value.
fn marked_path(output: &str) -> Option<&str> {
    output
        .split(MARK)
        .nth(1)
        .filter(|path| !path.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::marked_path;

    #[test]
    fn the_path_is_read_between_the_marks() {
        let output = "Bienvenue\n__velox_path__/opt/homebrew/bin:/usr/bin__velox_path__\nfin";
        assert_eq!(marked_path(output), Some("/opt/homebrew/bin:/usr/bin"));
        assert_eq!(marked_path("__velox_path____velox_path__"), None);
        assert_eq!(marked_path("rien"), None);
    }
}
