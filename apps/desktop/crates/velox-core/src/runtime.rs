use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;
use tokio::process::{Child, Command};

/// Pid of the managed runner. A quit signal can fire while the runtime lock is
/// held, so the exit path kills this pid without taking that lock.
static RUNNER_PID: AtomicU32 = AtomicU32::new(0);

fn note_runner_pid(pid: Option<u32>) {
    RUNNER_PID.store(pid.unwrap_or(0), Ordering::SeqCst);
}

/// Stops the managed runner even when the runtime lock is busy.
/// The kernel still delivers this if the desktop process is killed on Linux,
/// via the parent-death signal armed at spawn.
pub fn kill_noted_runner() {
    let pid = RUNNER_PID.swap(0, Ordering::SeqCst);
    if pid != 0 {
        force_kill_pid(pid);
    }
}

fn force_kill_pid(pid: u32) {
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, libc::SIGKILL);
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[cfg(unix)]
fn install_quit_handler() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        libc::signal(
            libc::SIGTERM,
            quit_handler as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGHUP,
            quit_handler as *const () as libc::sighandler_t,
        );
    });
}

#[cfg(unix)]
extern "C" fn quit_handler(sig: i32) {
    kill_noted_runner();
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

/// The runner dies with this process: on drop, on a quit signal, and on Linux
/// even if the desktop is killed before those handlers run.
fn bind_runner_lifetime(command: &mut Command) {
    command.kill_on_drop(true);
    #[cfg(unix)]
    {
        install_quit_handler();
    }
    #[cfg(target_os = "linux")]
    unsafe {
        command.pre_exec(|| {
            arm_linux_parent_death();
            Ok(())
        });
    }
}

#[cfg(target_os = "linux")]
fn arm_linux_parent_death() {
    // PR_SET_PDEATHSIG: the kernel signals this process when its parent dies,
    // including SIGKILL and a crash, which never run Drop.
    const PR_SET_PDEATHSIG: i32 = 1;
    unsafe {
        libc::prctl(PR_SET_PDEATHSIG, libc::SIGKILL as u64);
        if libc::getppid() == 1 {
            libc::raise(libc::SIGKILL);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub state: String,
    pub base_url: String,
    pub active_model_id: Option<String>,
    pub active_model_path: Option<String>,
    #[serde(default)]
    pub active_context_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_backend: Option<String>,
    pub llama_server_bin: Option<String>,
    pub managed_pid: Option<u32>,
    pub error: Option<String>,
    #[serde(default)]
    pub error_details: Option<String>,
}

/// What was true the last time the managed runner was started.
/// A later message reuses the process when this still matches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedLaunch {
    pub model_id: String,
    pub model_path: String,
    pub context_size: u32,
    pub bin: String,
    pub run_where: String,
    pub graphics_share: String,
    pub offload_args: Vec<String>,
    /// The engine path from Settings, not the build that was actually launched.
    pub settings_bin: Option<String>,
}

pub fn same_loaded_launch(live: bool, current: &LoadedLaunch, next: &LoadedLaunch) -> bool {
    live && current == next
}

/// True when the loaded launch is using graphics offload (not `--device none`).
pub fn launch_uses_graphics(loaded: &LoadedLaunch) -> bool {
    !loaded
        .offload_args
        .windows(2)
        .any(|pair| pair[0] == "--device" && pair[1] == "none")
        && loaded
            .offload_args
            .iter()
            .any(|arg| arg == "--device" || arg == "--gpu-layers")
}

pub struct ModelLaunch<'a> {
    pub model_id: &'a str,
    pub model_path: &'a Path,
    pub context_size: u32,
    pub custom_bin: Option<&'a str>,
    pub offload_args: &'a [String],
    pub run_where: &'a str,
    pub graphics_share: &'a str,
    pub settings_bin: Option<&'a str>,
}

pub struct RuntimeManager {
    child: Option<Child>,
    pub base_url: String,
    pub active_model_id: Option<String>,
    pub active_model_path: Option<String>,
    pub active_context_size: Option<u32>,
    pub external_backend: Option<String>,
    pub llama_server_bin: Option<String>,
    pub port: u16,
    log_path: Option<PathBuf>,
    last_error: Option<String>,
    last_error_details: Option<String>,
    loaded: Option<LoadedLaunch>,
}

impl Default for RuntimeManager {
    fn default() -> Self {
        Self::new(18180)
    }
}

impl RuntimeManager {
    pub fn new(port: u16) -> Self {
        let llama_server_bin = find_llama_server(None).map(|p| p.to_string_lossy().to_string());
        Self {
            child: None,
            base_url: format!("http://127.0.0.1:{port}/v1"),
            active_model_id: None,
            active_model_path: None,
            active_context_size: None,
            external_backend: None,
            llama_server_bin,
            port,
            log_path: None,
            last_error: None,
            last_error_details: None,
            loaded: None,
        }
    }

    pub fn set_external_url(&mut self, url: &str, model_id: Option<String>) {
        self.stop_sync();
        self.base_url = url.trim_end_matches('/').to_string();
        self.active_model_id = model_id.or_else(|| Some("default".to_string()));
        self.active_model_path = None;
        self.active_context_size = None;
        self.external_backend = None;
        self.loaded = None;
    }

    /// Records the detected external server backend (for example `"fastflowlm"`).
    pub fn set_external_backend(&mut self, backend: Option<String>) {
        self.external_backend = backend;
    }

    /// Records the real context window an external llama.cpp server reported
    /// via `/props` (`n_ctx`), so budgeting and the footer stop assuming 8K.
    /// `None` keeps whatever the probe left (nothing), and callers fall back.
    pub fn set_external_context_size(&mut self, ctx: u32) {
        if ctx > 0 {
            self.active_context_size = Some(ctx);
        }
    }

    pub fn is_managed(&self) -> bool {
        self.child.is_some()
    }

    /// The launch identity of the keep-alive / managed runner, when one is loaded.
    pub fn loaded_launch(&self) -> Option<&LoadedLaunch> {
        self.loaded.as_ref()
    }

    /// True when the managed runner is already serving this model, context,
    /// placement, and (when the person set one) engine path.
    pub fn still_loaded(
        &mut self,
        model_id: &str,
        model_path: &str,
        context_size: u32,
        run_where: &str,
        graphics_share: &str,
        settings_bin: Option<&str>,
    ) -> bool {
        if self.status().state != "running" {
            return false;
        }
        let Some(loaded) = &self.loaded else {
            return false;
        };
        let wanted_bin = settings_bin.filter(|bin| !bin.trim().is_empty());
        loaded.model_id == model_id
            && loaded.model_path == model_path
            && loaded.context_size == context_size
            && loaded.run_where == run_where
            && loaded.graphics_share == graphics_share
            && loaded.settings_bin.as_deref() == wanted_bin
    }

    pub async fn start_model(&mut self, launch: ModelLaunch<'_>) -> Result<RuntimeStatus> {
        if !launch.model_path.is_file() {
            bail!("This model isn't downloaded yet. Download it in Models first.");
        }
        let bin = find_llama_server(launch.custom_bin).context(
            "llama-server was not found. Set its path in Settings. Velox does not download it.",
        )?;
        let next = LoadedLaunch {
            model_id: launch.model_id.to_string(),
            model_path: launch.model_path.to_string_lossy().into_owned(),
            context_size: launch.context_size,
            bin: bin.to_string_lossy().into_owned(),
            run_where: launch.run_where.to_string(),
            graphics_share: launch.graphics_share.to_string(),
            offload_args: launch.offload_args.to_vec(),
            settings_bin: launch
                .settings_bin
                .filter(|bin| !bin.trim().is_empty())
                .map(str::to_string),
        };
        let live = self.status().state == "running";
        if live {
            if let Some(current) = &self.loaded {
                if same_loaded_launch(true, current, &next) {
                    return Ok(self.status());
                }
            }
        }
        self.stop().await;
        self.llama_server_bin = Some(next.bin.clone());
        // A leftover runner (or a second Keel window) can still hold the usual
        // port; take a free one instead of failing with "exit status 1".
        let reserved_port =
            reserve_port(self.port).context("Could not prepare a local slot for the AI engine")?;
        self.port = reserved_port.local_addr()?.port();
        self.base_url = format!("http://127.0.0.1:{}/v1", self.port);

        let log_dir = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("velox");
        std::fs::create_dir_all(&log_dir)?;
        let log_path = log_dir.join("model-runner.log");
        self.log_path = Some(log_path.clone());
        let log = std::fs::File::create(&log_path)?;
        let mut command = Command::new(&bin);
        apply_tokio_runner_env(&mut command, &bin);
        command
            .arg("-m")
            .arg(launch.model_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(self.port.to_string())
            .arg("-c")
            .arg(launch.context_size.to_string())
            .arg("--parallel")
            .arg("1")
            .arg("--alias")
            .arg(launch.model_id)
            .arg("--jinja");
        if sleeps_when_idle(&bin) {
            command.args(["--sleep-idle-seconds", LLAMA_IDLE_SLEEP_SECONDS]);
        }
        // Quantize KV cache to Q8_0 for 32K+ context windows so long sessions fit in
        // VRAM/RAM with half the memory footprint and negligible quality loss.
        if launch.context_size >= 32_768 {
            command.arg("-ctk").arg("q8_0").arg("-ctv").arg("q8_0");
        }
        // Graphics-or-processor flags from hardware::advise. They stay out of the UI.
        for arg in launch.offload_args {
            command.arg(arg);
        }
        command.stdout(Stdio::null()).stderr(Stdio::from(log));
        bind_runner_lifetime(&mut command);
        // llama-server binds its own socket. Keep the reservation until the
        // command and its log are ready, then release it immediately before spawn.
        drop(reserved_port);
        let child = command
            .spawn()
            .context("The local engine could not start.")?;
        note_runner_pid(child.id());

        self.child = Some(child);
        self.active_model_id = Some(next.model_id.clone());
        self.active_model_path = Some(next.model_path.clone());
        self.active_context_size = Some(next.context_size);
        self.loaded = Some(next);

        let health_url = format!("http://127.0.0.1:{}/health", self.port);
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()?;

        // Allow up to 120 seconds for large 16 GB+ GGUF models to load on cold disk or GPU.
        for _ in 0..240 {
            if let Some(ref mut ch) = self.child {
                if let Ok(Some(_exit)) = ch.try_wait() {
                    self.child = None;
                    self.active_model_id = None;
                    self.active_model_path = None;
                    self.active_context_size = None;
                    self.loaded = None;
                    let details = std::fs::read_to_string(&log_path)
                        .unwrap_or_default()
                        .lines()
                        .rev()
                        .take(16)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join("\n");
                    self.last_error = Some(friendly_runner_exit_message(&details, &os_release()));
                    self.last_error_details = (!details.trim().is_empty()).then_some(details);
                    bail!(
                        "{}",
                        self.last_error
                            .as_deref()
                            .unwrap_or("This model couldn't start on this computer.")
                    );
                }
            }
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    self.last_error = None;
                    self.last_error_details = None;
                    return Ok(self.status());
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        self.stop().await;
        bail!("Your AI took too long to wake up. Try a lighter model in Models.");
    }

    pub async fn stop(&mut self) {
        self.kill_child();
        if let Some(mut child) = self.child.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        self.clear_loaded();
    }

    pub fn stop_sync(&mut self) {
        self.kill_child();
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
            for _ in 0..50 {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        self.clear_loaded();
    }

    fn kill_child(&mut self) {
        let Some(pid) = self.child.as_ref().and_then(|child| child.id()) else {
            return;
        };
        if RUNNER_PID.load(Ordering::SeqCst) == pid {
            kill_noted_runner();
        } else {
            force_kill_pid(pid);
        }
    }

    fn clear_loaded(&mut self) {
        self.active_model_path = None;
        self.active_model_id = None;
        self.active_context_size = None;
        self.loaded = None;
        self.last_error = None;
        self.last_error_details = None;
    }

    pub fn status(&mut self) -> RuntimeStatus {
        if let Some(child) = &mut self.child {
            let pid = child.id();
            if let Ok(Some(_exit)) = child.try_wait() {
                if pid.is_some_and(|pid| RUNNER_PID.load(Ordering::SeqCst) == pid) {
                    note_runner_pid(None);
                }
                self.child = None;
                self.active_model_id = None;
                self.active_model_path = None;
                self.active_context_size = None;
                self.loaded = None;
                let details = self
                    .log_path
                    .as_deref()
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .map(|raw| {
                        raw.lines()
                            .rev()
                            .take(16)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .unwrap_or_default();
                let msg = if details.trim().is_empty() {
                    "Your AI stopped unexpectedly. Send a message or click Start to wake it back up, or try a lighter model."
                        .to_string()
                } else {
                    friendly_runner_exit_message(&details, &os_release())
                };
                self.last_error = Some(msg);
                self.last_error_details = (!details.trim().is_empty()).then_some(details);
            }
        }
        let state = if self.child.is_some() {
            "running"
        } else if self.active_model_id.is_some() {
            "external"
        } else if self.last_error.is_some() {
            "error"
        } else {
            "stopped"
        };
        RuntimeStatus {
            state: state.to_string(),
            base_url: self.base_url.clone(),
            active_model_id: self.active_model_id.clone(),
            active_model_path: self.active_model_path.clone(),
            active_context_size: self.active_context_size,
            external_backend: if state == "external" {
                self.external_backend.clone()
            } else {
                None
            },
            llama_server_bin: self.llama_server_bin.clone(),
            managed_pid: self.child.as_ref().and_then(|c| c.id()),
            error: self.last_error.clone(),
            error_details: self.last_error_details.clone(),
        }
    }

    pub fn log_tail(&self, max_lines: usize) -> String {
        let Some(path) = &self.log_path else {
            return String::new();
        };
        let raw = std::fs::read_to_string(path).unwrap_or_default();
        let lines: Vec<&str> = raw.lines().collect();
        let start = lines.len().saturating_sub(max_lines);
        lines[start..].join("\n")
    }

    /// Starts `velox serve`. The binary is never downloaded.
    pub async fn start_velox(
        &mut self,
        bin: &Path,
        model_dir: &Path,
        port: u16,
        model_id: &str,
        context_window: u32,
    ) -> Result<RuntimeStatus> {
        if !bin.is_file() {
            bail!("Velox binary not found. Set VELOX_BIN or the path in Settings.");
        }
        self.stop().await;
        let reserved = reserve_port(port).context("Could not bind a port for Velox")?;
        self.port = reserved.local_addr()?.port();
        self.base_url = format!("http://127.0.0.1:{}/v1", self.port);
        let log_dir = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("velox");
        std::fs::create_dir_all(&log_dir)?;
        let log_path = log_dir.join("velox-serve.log");
        self.log_path = Some(log_path.clone());
        let log = std::fs::File::create(&log_path)?;
        let mut command = Command::new(bin);
        command
            .arg("serve")
            .arg("--model-dir")
            .arg(model_dir)
            .arg("--port")
            .arg(self.port.to_string())
            .args(["--idle-unload-minutes", VELOX_IDLE_UNLOAD_MINUTES])
            .args(["--max-model-memory", &velox_model_memory(crate::setup::system_ram_gb())])
            .stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log));
        bind_runner_lifetime(&mut command);
        drop(reserved);
        let child = command.spawn().context("Velox could not start.")?;
        note_runner_pid(child.id());
        self.child = Some(child);
        self.active_model_id = Some(if model_id.is_empty() {
            "velox".to_string()
        } else {
            model_id.to_string()
        });
        self.active_model_path = Some(model_dir.to_string_lossy().into_owned());
        self.external_backend = Some("velox".into());
        self.active_context_size = Some(if context_window > 0 {
            context_window
        } else {
            VELOX_CONTEXT_SIZE
        });
        self.loaded = None;
        let health_url = format!("http://127.0.0.1:{}/health", self.port);
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()?;
        for _ in 0..60 {
            if let Some(child) = &mut self.child {
                if let Ok(Some(_)) = child.try_wait() {
                    self.child = None;
                    self.last_error = Some(self.log_tail(20));
                    bail!("Velox exited while starting.");
                }
            }
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    self.last_error = None;
                    self.last_error_details = None;
                    return Ok(self.status());
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        self.stop().await;
        bail!("Velox took too long to become ready. See the engine log in Settings.");
    }
}

impl Drop for RuntimeManager {
    fn drop(&mut self) {
        self.stop_sync();
    }
}

/// Locates `llama-server` from an explicit setting, PATH, or common local build folders.
pub fn find_llama_server(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(p) = explicit.filter(|s| !s.trim().is_empty()) {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        let bin_name = if cfg!(target_os = "windows") {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(bin_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        let common = [
            home.join(".local/bin/llama-server"),
            home.join("Projects/llama.cpp/build/bin/llama-server"),
            home.join("Projects/llama.cpp-b12367/build/bin/llama-server"),
        ];
        for cand in common {
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Context given to the Velox engine when Settings leave it on automatic.
const VELOX_CONTEXT_SIZE: u32 = 32_768;
/// The model uses over 30 GB: it leaves memory when nobody talks to it.
const VELOX_IDLE_UNLOAD_MINUTES: &str = "15";

/// Memory the engine may give to its models: half of the Mac, so choosing another large
/// model frees the previous one instead of keeping both and leaving the Mac short.
fn velox_model_memory(ram_gb: u64) -> String {
    format!("{}GB", (ram_gb / 2).max(1))
}

const LLAMA_IDLE_SLEEP_SECONDS: &str = "900";

/// Older llama-server builds refuse to start with an option they do not know.
fn sleeps_when_idle(bin: &Path) -> bool {
    Command::new(bin)
        .arg("--help")
        .as_std_mut()
        .output()
        .is_ok_and(|help| String::from_utf8_lossy(&help.stdout).contains("--sleep-idle-seconds"))
}

/// An engine shipped inside `Velox.app`.
fn bundled_engine(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let contents = exe.parent()?.parent()?;
    Some(contents.join("Resources/engine").join(name)).filter(|path| path.is_file())
}

/// Folder of the models when Settings name none: Velox's own, else the one oMLX filled.
pub fn default_velox_model_dir() -> PathBuf {
    let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    let own = home.join(".velox/models");
    let shared = home.join(".omlx/models");
    if !has_model_folder(&own) && has_model_folder(&shared) {
        return shared;
    }
    own
}

pub fn has_model_folder(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            let path = entry.path();
            path.is_dir() || path.extension().is_some_and(|extension| extension == "gguf")
        })
    })
}

/// Locates the Velox inference binary from an explicit path, `VELOX_BIN`, the app itself,
/// `PATH`, or `target/release/velox`.
pub fn find_velox_bin(explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(path) = explicit.filter(|s| !s.trim().is_empty()) {
        let path = PathBuf::from(path.trim());
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(env) = std::env::var_os("VELOX_BIN") {
        let path = PathBuf::from(env);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(path) = bundled_engine("velox") {
        return Some(path);
    }
    let name = if cfg!(target_os = "windows") {
        "velox.exe"
    } else {
        "velox"
    };
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("target/release").join(name));
        candidates.push(cwd.join("target/debug").join(name));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(|path| path.to_path_buf());
        for _ in 0..6 {
            let Some(current) = dir else { break };
            candidates.push(current.join("target/release").join(name));
            candidates.push(current.join("target/debug").join(name));
            dir = current.parent().map(|path| path.to_path_buf());
        }
    }
    candidates.into_iter().find(|path| path.is_file())
}

/// Detailed result from probing an OpenAI-compatible `/v1/models` endpoint.
#[derive(Debug, Clone, Default)]
pub struct ExternalModelsProbe {
    pub ids: Vec<String>,
    /// Detected server backend when identifiable (e.g. `"fastflowlm"`).
    pub backend: Option<String>,
    /// Raw JSON body so callers can extract backend-specific metadata (like context length).
    pub raw_json: String,
}

/// Queries `/v1/models` on an OpenAI-compatible server to list available model IDs.
/// Asks for a single token, so the engine loads the model before the first real question.
pub async fn warm_up_model(base_url: &str, model: &str) -> Result<()> {
    reqwest::Client::new()
        .post(format!("{base_url}/chat/completions"))
        .timeout(Duration::from_secs(120))
        .json(&serde_json::json!({
            "model": model,
            "messages": [{ "role": "user", "content": "." }],
            "max_tokens": 1
        }))
        .send()
        .await?
        .error_for_status()?;
    Ok(())
}

pub async fn probe_openai_models(base_url: &str) -> Result<Vec<String>> {
    probe_openai_models_with_auth(base_url, None).await
}

/// Like [`probe_openai_models`], optionally sending `Authorization: Bearer <key>`.
pub async fn probe_openai_models_with_auth(
    base_url: &str,
    api_key: Option<&str>,
) -> Result<Vec<String>> {
    Ok(probe_openai_models_details_with_auth(base_url, api_key)
        .await?
        .ids)
}

/// Like [`probe_openai_models_with_auth`], also identifying FastFlowLM and
/// returning the raw `/v1/models` JSON payload.
pub async fn probe_openai_models_details_with_auth(
    base_url: &str,
    api_key: Option<&str>,
) -> Result<ExternalModelsProbe> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let parsed =
        reqwest::Url::parse(trimmed).context("Enter a valid http:// or https:// server URL")?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        bail!("Server URL must use http:// or https://");
    }
    let url = format!("{trimmed}/models");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let mut request = client.get(&url);
    if let Some(auth) = crate::remote::bearer_authorization(api_key) {
        request = request.header(reqwest::header::AUTHORIZATION, auth);
    }
    let mut resp = request.send().await?.error_for_status()?;
    let mut body = Vec::new();
    const MAX_PROBE_BYTES: usize = 2 * 1024 * 1024;
    while let Some(chunk) = resp.chunk().await? {
        if body.len() + chunk.len() > MAX_PROBE_BYTES {
            bail!("Server returned an unexpectedly large models list");
        }
        body.extend_from_slice(&chunk);
    }
    let raw_json = String::from_utf8(body).context("Server returned non-UTF-8 models response")?;
    let val: serde_json::Value = serde_json::from_str(&raw_json)?;
    let ids = parse_openai_model_ids_value(&val);
    let backend = is_fastflowlm_models_response(&raw_json).then(|| "fastflowlm".to_string());
    Ok(ExternalModelsProbe {
        ids,
        backend,
        raw_json,
    })
}

/// Extracts usable model IDs from an OpenAI-compatible `/v1/models` payload.
///
/// FastFlowLM lists its entire catalog in `/v1/models` and marks unpulled entries
/// with `"installed": false`; those are excluded so Keel only picks ready models.
pub fn parse_openai_model_ids(json: &str) -> Vec<String> {
    serde_json::from_str::<serde_json::Value>(json)
        .map(|val| parse_openai_model_ids_value(&val))
        .unwrap_or_default()
}

fn parse_openai_model_ids_value(val: &serde_json::Value) -> Vec<String> {
    val.get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|m| m.get("installed").and_then(|v| v.as_bool()) != Some(false))
                .filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// Returns `true` when a `/v1/models` response comes from FastFlowLM (`flm serve`).
pub fn is_fastflowlm_models_response(json: &str) -> bool {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(json) else {
        return false;
    };
    val.get("data")
        .and_then(|d| d.as_array())
        .is_some_and(|arr| {
            arr.iter().any(|m| {
                m.get("owned_by").and_then(|v| v.as_str()) == Some("FastFlowLM")
                    || m.get("backend").and_then(|v| v.as_str()) == Some("flm")
            })
        })
}

/// FastFlowLM `/v1/models`: returns the `context_length` reported for the chosen
/// model (or for the sole installed model when none is named).
pub fn parse_fastflowlm_models_ctx(json: &str, model: Option<&str>) -> Option<u32> {
    let val: serde_json::Value = serde_json::from_str(json).ok()?;
    let models = val.get("data")?.as_array()?;
    let is_flm = models.iter().any(|m| {
        m.get("owned_by").and_then(|v| v.as_str()) == Some("FastFlowLM")
            || m.get("backend").and_then(|v| v.as_str()) == Some("flm")
    });
    if !is_flm {
        return None;
    }
    let entry = match model {
        Some(name) => models
            .iter()
            .find(|m| m.get("id").and_then(|v| v.as_str()) == Some(name))?,
        None => {
            let installed: Vec<&serde_json::Value> = models
                .iter()
                .filter(|m| m.get("installed").and_then(|v| v.as_bool()) == Some(true))
                .collect();
            if installed.len() == 1 {
                installed[0]
            } else {
                return None;
            }
        }
    };
    positive_ctx(entry.get("context_length"))
}

/// The context window an external server is really running the model with,
/// asked the way each app reports it: llama.cpp `/props` (`n_ctx`, the `-c`
/// it booted with), Ollama `/api/ps` (`context_length` of the loaded model)
/// and LM Studio `/api/v1/models` (`loaded_instances[].config.context_length`).
/// `None` when none of them says (e.g. the model isn't loaded yet), so the
/// caller keeps its fallback and can ask again later. `base_url` is the
/// OpenAI-compatible root (`…/v1`); these endpoints live at the server root.
pub async fn probe_external_context_size(
    base_url: &str,
    api_key: Option<&str>,
    model: Option<&str>,
) -> Option<u32> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let parsed = reqwest::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;
    let get = |path: &'static str| {
        let mut request = client.get(root_url(&parsed, path));
        if let Some(auth) = crate::remote::bearer_authorization(api_key) {
            request = request.header(reqwest::header::AUTHORIZATION, auth);
        }
        async move {
            request
                .send()
                .await
                .ok()?
                .error_for_status()
                .ok()?
                .text()
                .await
                .ok()
        }
    };
    let model = model
        .map(str::trim)
        .filter(|m| !m.is_empty() && *m != "default");
    if let Some(ctx) = get("/props").await.and_then(|b| parse_llama_n_ctx(&b)) {
        return Some(ctx);
    }
    if let Some(ctx) = get("/api/ps")
        .await
        .and_then(|b| parse_ollama_ps_ctx(&b, model))
    {
        return Some(ctx);
    }
    if let Some(ctx) = get("/api/v1/models")
        .await
        .and_then(|b| parse_lmstudio_loaded_ctx(&b, model))
    {
        return Some(ctx);
    }
    get("/v1/models")
        .await
        .and_then(|b| parse_fastflowlm_models_ctx(&b, model))
}

/// A path at the server root (not under `/v1`). Keeping the parsed URL rather
/// than rebuilding it from the host keeps IPv6 brackets, ports and userinfo.
fn root_url(base: &reqwest::Url, path: &str) -> reqwest::Url {
    let mut url = base.clone();
    url.set_path(path);
    url.set_query(None);
    url.set_fragment(None);
    url
}

fn positive_ctx(value: Option<&serde_json::Value>) -> Option<u32> {
    u32::try_from(value?.as_u64()?).ok().filter(|ctx| *ctx > 0)
}

/// Ollama `/api/ps`: the running window of the chosen model, or of the only
/// loaded one when no model is named. Not loaded → `None`.
pub fn parse_ollama_ps_ctx(json: &str, model: Option<&str>) -> Option<u32> {
    let val: serde_json::Value = serde_json::from_str(json).ok()?;
    let models = val.get("models")?.as_array()?;
    let entry = match model {
        Some(name) => models.iter().find(|m| {
            m.get("name").and_then(|v| v.as_str()) == Some(name)
                || m.get("model").and_then(|v| v.as_str()) == Some(name)
        })?,
        None if models.len() == 1 => &models[0],
        None => return None,
    };
    positive_ctx(entry.get("context_length"))
}

/// LM Studio `/api/v1/models`: the loaded instance's `config.context_length`
/// for the chosen model (matched on `key` or instance `id`), or for the only
/// loaded model when none is named. `max_context_length` is the model's
/// ceiling, not what it runs with, so it is not used.
pub fn parse_lmstudio_loaded_ctx(json: &str, model: Option<&str>) -> Option<u32> {
    let val: serde_json::Value = serde_json::from_str(json).ok()?;
    let loaded: Vec<&serde_json::Value> = val
        .get("models")?
        .as_array()?
        .iter()
        .flat_map(|m| {
            let key = m.get("key").and_then(|v| v.as_str()).unwrap_or_default();
            m.get("loaded_instances")
                .and_then(|v| v.as_array())
                .into_iter()
                .flatten()
                .map(move |instance| (key, instance))
        })
        .filter(|(key, instance)| {
            model.is_none_or(|name| {
                *key == name || instance.get("id").and_then(|v| v.as_str()) == Some(name)
            })
        })
        .map(|(_, instance)| instance)
        .collect();
    if model.is_none() && loaded.len() != 1 {
        return None;
    }
    positive_ctx(loaded.first()?.get("config")?.get("context_length"))
}

/// Pulls a positive `n_ctx` out of a `/props` (or `/v1/props`) JSON body.
pub fn parse_llama_n_ctx(json: &str) -> Option<u32> {
    let val: serde_json::Value = serde_json::from_str(json).ok()?;
    let n_ctx = val
        .get("default_generation_settings")?
        .get("n_ctx")?
        .as_u64()?;
    u32::try_from(n_ctx).ok().filter(|ctx| *ctx > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_os = "linux")]
    fn a_bare_program_name_adds_no_empty_library_entry() {
        assert_eq!(runner_ld_library_path(Path::new("lspci")), None);
        let full = runner_ld_library_path(Path::new("/opt/keel/llama-server")).unwrap();
        assert!(full.to_string_lossy().starts_with("/opt/keel"), "{full:?}");
    }

    #[test]
    fn the_same_launch_stays_loaded_and_a_new_placement_does_not() {
        let current = LoadedLaunch {
            model_id: "bonsai-4b".into(),
            model_path: "/models/bonsai.gguf".into(),
            context_size: 8192,
            bin: "/runtime/llama-server".into(),
            run_where: "auto".into(),
            graphics_share: "auto".into(),
            offload_args: vec![
                "--device".into(),
                "CUDA0".into(),
                "--gpu-layers".into(),
                "all".into(),
            ],
            settings_bin: None,
        };
        assert!(same_loaded_launch(true, &current, &current.clone()));
        assert!(!same_loaded_launch(false, &current, &current.clone()));
        assert!(launch_uses_graphics(&current));
        let mut processor = current.clone();
        processor.run_where = "processor".into();
        processor.offload_args = vec![
            "--device".into(),
            "none".into(),
            "--gpu-layers".into(),
            "0".into(),
        ];
        assert!(!same_loaded_launch(true, &current, &processor));
        assert!(!launch_uses_graphics(&processor));
    }

    #[tokio::test]
    async fn stopping_clears_identity_instead_of_turning_local_into_external() {
        let mut runtime = RuntimeManager::new(18180);
        runtime.active_model_id = Some("local-model".into());
        runtime.active_model_path = Some("model.gguf".into());
        runtime.stop().await;
        assert_eq!(runtime.status().state, "stopped");
        assert!(runtime.active_model_id.is_none());
        assert!(runtime.active_model_path.is_none());
        runtime.set_external_url("http://127.0.0.1:8080/v1/", Some("external-model".into()));
        assert_eq!(runtime.status().state, "external");
        assert_eq!(runtime.base_url, "http://127.0.0.1:8080/v1");
        runtime.stop_sync();
        assert_eq!(runtime.status().state, "stopped");
    }

    #[test]
    fn fastflowlm_filters_uninstalled_models_and_reads_context_length() {
        let payload = r#"{
            "data": [
                {"id": "deepseek-r1:8b", "owned_by": "FastFlowLM", "backend": "flm", "device": "npu", "context_length": 16384, "installed": false},
                {"id": "qwen3.5:4b", "owned_by": "FastFlowLM", "backend": "flm", "device": "npu", "context_length": 32768, "installed": true}
            ]
        }"#;
        assert!(is_fastflowlm_models_response(payload));
        assert_eq!(parse_openai_model_ids(payload), vec!["qwen3.5:4b"]);
        assert_eq!(
            parse_fastflowlm_models_ctx(payload, Some("qwen3.5:4b")),
            Some(32768)
        );
        assert_eq!(parse_fastflowlm_models_ctx(payload, None), Some(32768));
        assert_eq!(
            parse_fastflowlm_models_ctx(payload, Some("missing:1b")),
            None
        );

        let generic = r#"{"data":[{"id":"gpt-4o","context_length":128000}]}"#;
        assert!(!is_fastflowlm_models_response(generic));
        assert_eq!(parse_openai_model_ids(generic), vec!["gpt-4o"]);
        assert_eq!(parse_fastflowlm_models_ctx(generic, Some("gpt-4o")), None);
    }

    #[tokio::test]
    async fn probe_external_context_size_reads_fastflowlm_models() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let (status, body) = if req.starts_with("GET /v1/models ") {
                    (
                        "200 OK",
                        r#"{"data":[{"id":"qwen3.5:4b","owned_by":"FastFlowLM","backend":"flm","device":"npu","context_length":32768,"installed":true}]}"#,
                    )
                } else if req.starts_with("GET /api/ps ") {
                    (
                        "200 OK",
                        r#"{"models":[{"name":"qwen3.5:4b","details":{"backend":"flm","device":"npu"}}]}"#,
                    )
                } else {
                    ("404 Not Found", r#"{"error":"not found"}"#)
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        let url = format!("http://{addr}/v1");
        let details = probe_openai_models_details_with_auth(&url, None)
            .await
            .unwrap();
        assert_eq!(details.ids, vec!["qwen3.5:4b"]);
        assert_eq!(details.backend.as_deref(), Some("fastflowlm"));

        let ctx = probe_external_context_size(&url, None, Some("qwen3.5:4b")).await;
        assert_eq!(ctx, Some(32768));

        server.abort();
    }

    #[test]
    fn n_ctx_comes_from_props_default_generation_settings() {
        assert_eq!(
            parse_llama_n_ctx(
                r#"{"default_generation_settings":{"n_ctx":131072,"model":"x"}}"
            ),
            Some(131072)
        );
        // Missing field, zero, or a non-llama.cpp body all mean "server didn't say".
        assert_eq!(parse_llama_n_ctx(r#"{"default_generation_settings":{}}"#
            ),
            None
        );
        assert_eq!(
            parse_llama_n_ctx(r#"{"default_generation_settings":{"n_ctx":0}}"#),
            None
        );
        assert_eq!(parse_llama_n_ctx(r#"{"data":[]}"#), None);
        assert_eq!(parse_llama_n_ctx("not json"), None);
    }

    #[test]
    fn ollama_reports_the_loaded_models_running_window() {
        // Real /api/ps from Ollama 0.32 after a /v1/chat/completions call.
        let ps = r#"{"models":[{"name":"qwen2.5:1.5b","model":"qwen2.5:1.5b","size":1169980128,"details":{"family":"qwen2"},"size_vram":0,"context_length":4096}]}"#;
        assert_eq!(parse_ollama_ps_ctx(ps, Some("qwen2.5:1.5b")), Some(4096));
        assert_eq!(parse_ollama_ps_ctx(ps, None), Some(4096));
        // Another model loaded, or nothing loaded yet: don't guess.
        assert_eq!(parse_ollama_ps_ctx(ps, Some("llama3:8b")), None);
        assert_eq!(parse_ollama_ps_ctx(r#"{"models":[]}"#, None), None);
        assert_eq!(
            parse_ollama_ps_ctx(r#"{"default_generation_settings":{}}"#, None),
            None
        );
    }

    #[test]
    fn lm_studio_reports_the_loaded_instances_window_not_the_maximum() {
        // Shape from LM Studio's documented GET /api/v1/models (0.4+).
        let models = r#"{"models":[
            {"type":"llm","key":"google/gemma-4-26b-a4b","loaded_instances":[{"id":"google/gemma-4-26b-a4b","config":{"context_length":4096,"parallel":4}}],"max_context_length":262144},
            {"type":"llm","key":"deepseek-r1","loaded_instances":[],"max_context_length":131072}]}"#;
        assert_eq!(
            parse_lmstudio_loaded_ctx(models, Some("google/gemma-4-26b-a4b")),
            Some(4096)
        );
        assert_eq!(parse_lmstudio_loaded_ctx(models, None), Some(4096));
        assert_eq!(parse_lmstudio_loaded_ctx(models, Some("deepseek-r1")), None);
        // An Ollama or llama.cpp body is not mistaken for LM Studio.
        assert_eq!(
            parse_lmstudio_loaded_ctx(r#"{"models":[{"name":"x","context_length":4096}]}"#, None),
            None
        );
    }

    #[test]
    fn props_url_is_the_server_root_for_any_host() {
        let props =
            |base: &str| root_url(&reqwest::Url::parse(base).unwrap(), "/props").to_string();
        assert_eq!(
            props("http://127.0.0.1:8099/v1"),
            "http://127.0.0.1:8099/props"
        );
        assert_eq!(props("http://[::1]:8080/v1/"), "http://[::1]:8080/props");
        assert_eq!(
            props("https://ai.example.com/v1?x=1"),
            "https://ai.example.com/props"
        );
    }

    #[tokio::test]
    async fn external_llama_server_props_reports_its_real_context_window() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = socket.read(&mut buf).await.unwrap();
            let request = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"default_generation_settings":{"n_ctx":131072}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = socket.write_all(response.as_bytes()).await;
            request
        });
        let ctx = probe_external_context_size(&format!("http://{addr}/v1"), None, None)
            .await
            .expect("llama-server answers /props");
        assert_eq!(ctx, 131072);
        let request = server.await.unwrap();
        // /props lives at the server root, not under the OpenAI-compatible /v1 prefix.
        assert!(
            request.starts_with("GET /props"),
            "unexpected request: {request}"
        );
    }

    #[tokio::test]
    async fn external_context_probe_stays_silent_for_a_server_that_does_not_say() {
        let mut runtime = RuntimeManager::new(18180);
        runtime.set_external_url("http://127.0.0.1:9/v1", Some("remote".into()));
        assert_eq!(runtime.status().active_context_size, None);
        // Nothing reachable on port 9: the probe must answer None, not an error.
        assert_eq!(
            probe_external_context_size("http://127.0.0.1:9/v1", None, None).await,
            None
        );
        runtime.set_external_context_size(131072);
        assert_eq!(runtime.status().active_context_size, Some(131072));
        // A non-positive report never overwrites a good answer.
        runtime.set_external_context_size(0);
        assert_eq!(runtime.status().active_context_size, Some(131072));
    }
}

/// Hold the preferred loopback port or an OS-assigned fallback until launch.
fn reserve_port(preferred: u16) -> std::io::Result<std::net::TcpListener> {
    match std::net::TcpListener::bind(("127.0.0.1", preferred)) {
        Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
            std::net::TcpListener::bind(("127.0.0.1", 0))
        }
        result => result,
    }
}

#[cfg(target_os = "linux")]
fn runner_ld_library_path(bin: &Path) -> Option<std::ffi::OsString> {
    // A bare name (`lspci`) has an empty parent; an empty LD_LIBRARY_PATH
    // entry means "the current directory", so leave it out.
    let dir = bin.parent().filter(|dir| !dir.as_os_str().is_empty())?;
    let mut paths = vec![dir.to_path_buf()];
    if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
        paths.extend(std::env::split_paths(&existing));
    }
    std::env::join_paths(paths).ok()
}

pub(crate) fn apply_std_runner_env(cmd: &mut std::process::Command, bin: &Path) {
    #[cfg(target_os = "linux")]
    if let Some(val) = runner_ld_library_path(bin) {
        cmd.env("LD_LIBRARY_PATH", val);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (cmd, bin);
}

fn apply_tokio_runner_env(cmd: &mut Command, bin: &Path) {
    #[cfg(target_os = "linux")]
    if let Some(val) = runner_ld_library_path(bin) {
        cmd.env("LD_LIBRARY_PATH", val);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (cmd, bin);
}

/// Parses the `llama-server --version` build number (e.g. `(build 12772, ...)`).
pub fn runner_build_number(bin: &Path) -> Option<u64> {
    let mut cmd = std::process::Command::new(bin);
    apply_std_runner_env(&mut cmd, bin);
    let output = cmd.arg("--version").stdin(Stdio::null()).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let idx = text.find("(build ")?;
    let rest = &text[idx + 7..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Starts the model runner once with `--version` to prove it can load on this
/// computer. A Linux build can fail here when the system lacks a shared
/// library it was linked against (current Fedora ships OpenSSL 4, while the
/// llama.cpp Linux build needs OpenSSL 3), so the person gets the fix before
/// a multi-gigabyte model download instead of a silent "model won't load".
pub fn check_runner_starts(bin: &Path) -> Result<()> {
    let mut cmd = std::process::Command::new(bin);
    apply_std_runner_env(&mut cmd, bin);
    let output = cmd
        .arg("--version")
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("Velox's engine could not be started ({})", bin.display()))?;
    if output.status.success() {
        return Ok(());
    }
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    if let Some(hint) = missing_library_hint(&text, &os_release()) {
        bail!("{hint}");
    }
    bail!(
        "Velox's engine could not start on this computer: {}",
        text.trim()
    );
}

/// Turns a dynamic-loader failure into a plain sentence with the exact command
/// that installs the missing library on this Linux distribution.
pub fn missing_library_hint(output: &str, os_release: &str) -> Option<String> {
    let marker = "error while loading shared libraries: ";
    let start = output.find(marker)? + marker.len();
    let library = output[start..].split(':').next()?.trim().to_string();
    let field = |key: &str| {
        os_release
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{key}=")))
            .unwrap_or("")
            .trim_matches('"')
            .to_lowercase()
    };
    let family = format!("{} {}", field("ID"), field("ID_LIKE"));
    let is = |name: &str| family.split_whitespace().any(|w| w == name);
    let package = |fedora: &str, debian: &str, arch: &str| {
        if is("fedora") || is("rhel") {
            Some(format!("sudo dnf install {fedora}"))
        } else if is("debian") || is("ubuntu") {
            Some(format!("sudo apt install {debian}"))
        } else if is("arch") {
            Some(format!("sudo pacman -S {arch}"))
        } else {
            None
        }
    };
    let command = match library.as_str() {
        "libssl.so.3" | "libcrypto.so.3" => package("openssl3-libs", "libssl3", "openssl"),
        "libgomp.so.1" => package("libgomp", "libgomp1", "gcc-libs"),
        "libstdc++.so.6" => package("libstdc++", "libstdc++6", "gcc-libs"),
        "libzstd.so.1" => package("libzstd", "libzstd1", "zstd"),
        "libz.so.1" => package("zlib-ng-compat", "zlib1g", "zlib"),
        _ => None,
    };
    Some(match command {
        Some(cmd) => format!(
            "Velox's engine needs a system library this computer doesn't have yet ({library}). Open a terminal, run: {cmd} — then press Try again."
        ),
        None => format!(
            "Velox's engine needs a system library this computer doesn't have yet ({library}). Install it with your system's package manager, then press Try again."
        ),
    })
}

fn os_release() -> String {
    std::fs::read_to_string("/etc/os-release").unwrap_or_default()
}

/// Returns true if a URL points to the local machine (127.x.x.x, localhost, or ::1).
pub fn is_loopback_url(raw: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(raw.trim()) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_matches(['[', ']']).to_ascii_lowercase();
    host == "localhost"
        || host == "::1"
        || host
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Detects Keel's own default internal runner address (`127.0.0.1:18180`).
/// If saved as an "external" endpoint from an older session or config, it would
/// trap the app in a broken state because nothing listens there until Keel starts.
pub fn is_default_managed_loopback(raw: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(raw.trim()) else {
        return false;
    };
    is_loopback_url(raw) && url.port() == Some(18180)
}

/// Converts raw runner stderr into a plain-language explanation without dumping
/// exit codes, ports, or internal tool names to the user.
pub fn friendly_runner_exit_message(details: &str, os_release: &str) -> String {
    if let Some(hint) = missing_library_hint(details, os_release) {
        return hint;
    }
    let lower = details.to_ascii_lowercase();
    if [
        "out of memory",
        "failed to allocate",
        "bad_alloc",
        "cannot allocate memory",
        "mmap failed",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return "This computer doesn't have enough free memory to load this model. Try a lighter model in Models."
            .to_string();
    }
    if lower.contains("unknown model architecture") || lower.contains("unknown pre-tokenizer type") {
        return "This model uses an architecture that your current engine doesn't support yet. Update the engine or pick a different model."
            .to_string();
    }
    if [
        "failed to load model",
        "invalid gguf",
        "gguf_init_from_file",
        "not a gguf",
        "corrupt",
        "truncated",
        "unexpected eof",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return "This model file looks damaged and couldn't load. Repair it in Models, or pick a different model."
            .to_string();
    }
    "This model couldn't start on this computer. Try a lighter model in Models.".to_string()
}

#[cfg(test)]
mod runner_check_tests {
    use super::*;

    const FEDORA: &str = "NAME=\"Fedora Linux\"\nID=fedora\nVERSION_ID=45\n";
    const UBUNTU: &str = "ID=ubuntu\nID_LIKE=debian\n";

    #[test]
    fn two_large_models_never_share_the_engine() {
        // Two 35 GB models on a 96 GB Mac: the second one evicts the first.
        assert_eq!(velox_model_memory(96), "48GB");
        assert_eq!(velox_model_memory(1), "1GB");
    }

    #[test]
    fn fedora_openssl3_gap_names_the_compat_package() {
        let out = "/r/llama-server: error while loading shared libraries: libssl.so.3: cannot open shared object file: No such file or directory";
        let hint = missing_library_hint(out, FEDORA).unwrap();
        assert!(hint.contains("libssl.so.3"), "{hint}");
        assert!(hint.contains("sudo dnf install openssl3-libs"), "{hint}");
    }

    #[test]
    fn debian_family_gets_apt() {
        let out = "x: error while loading shared libraries: libgomp.so.1: cannot open";
        let hint = missing_library_hint(out, UBUNTU).unwrap();
        assert!(hint.contains("sudo apt install libgomp1"), "{hint}");
    }

    #[test]
    fn unknown_library_still_explains_without_a_guess() {
        let out = "x: error while loading shared libraries: libweird.so.9: cannot open";
        let hint = missing_library_hint(out, FEDORA).unwrap();
        assert!(
            hint.contains("libweird.so.9") && !hint.contains("sudo"),
            "{hint}"
        );
    }

    #[test]
    fn other_failures_are_not_called_missing_libraries() {
        assert!(missing_library_hint("Segmentation fault", FEDORA).is_none());
    }

    #[test]
    fn runner_exit_messages_stay_plain_language() {
        let oom =
            friendly_runner_exit_message("ggml_backend_alloc: failed to allocate buffer", FEDORA);
        assert!(
            oom.contains("enough free memory") && !oom.contains("ggml"),
            "{oom}"
        );

        let bad_file = friendly_runner_exit_message(
            "llama_model_load: failed to load model from x.gguf",
            FEDORA,
        );
        assert!(
            bad_file.contains("damaged") && !bad_file.contains("gguf"),
            "{bad_file}"
        );

        let too_recent = friendly_runner_exit_message(
            "error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'\nfailed to load model",
            FEDORA,
        );
        assert!(too_recent.contains("Update the engine"), "{too_recent}");
        let generic = friendly_runner_exit_message("exit status 1", FEDORA);
        assert!(
            !generic.contains("exit status") && !generic.contains("llama-server"),
            "{generic}"
        );
    }

    #[test]
    fn detects_loopback_and_default_managed_port() {
        assert!(is_default_managed_loopback("http://127.0.0.1:18180/v1"));
        assert!(is_default_managed_loopback("http://localhost:18180/v1"));
        assert!(is_default_managed_loopback("http://[::1]:18180/v1"));
        assert!(!is_default_managed_loopback("http://127.0.0.1:11434/v1"));
        assert!(!is_default_managed_loopback("http://127.0.0.1:1234/v1"));
        assert!(!is_default_managed_loopback(
            "https://models.example.com:18180/v1"
        ));
        assert!(is_loopback_url("http://127.0.0.1:11434/v1"));
        assert!(!is_loopback_url("https://models.example.com/v1"));
    }

    #[tokio::test]
    async fn probe_sends_authorization_bearer_when_key_set() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = socket.read(&mut buf).await.unwrap();
            let request = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"data":[{"id":"remote-model"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = socket.write_all(response.as_bytes()).await;
            request
        });
        let ids =
            probe_openai_models_with_auth(&format!("http://{addr}/v1"), Some("sk-fixture-key"))
                .await
                .unwrap();
        assert_eq!(ids, vec!["remote-model".to_string()]);
        let request = server.await.unwrap();
        assert!(
            request
                .to_ascii_lowercase()
                .contains("authorization: bearer sk-fixture-key"),
            "missing auth header in: {request}"
        );
        assert!(
            request.starts_with("GET /v1/models"),
            "unexpected request: {request}"
        );
    }

    #[test]
    fn a_busy_port_is_swapped_for_a_reserved_one() {
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let busy = held.local_addr().unwrap().port();
        let reserved = reserve_port(busy).unwrap();
        let address = reserved.local_addr().unwrap();
        assert_ne!(address.port(), busy);
        assert!(address.ip().is_loopback());
        let client = std::net::TcpStream::connect(address).unwrap();
        assert_eq!(reserved.accept().unwrap().1, client.local_addr().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn a_working_program_passes_the_check() {
        check_runner_starts(Path::new("/usr/bin/true")).unwrap();
        assert!(check_runner_starts(Path::new("/usr/bin/false")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn kill_noted_runner_stops_the_process_without_the_child_handle() {
        use std::os::unix::process::ExitStatusExt;
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        note_runner_pid(Some(child.id()));
        kill_noted_runner();
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(libc::SIGKILL));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn linux_runner_dies_when_its_parent_dies() {
        let mut command = Command::new("python3");
        command
            .arg("-c")
            .arg(
                "import ctypes; libc=ctypes.CDLL(None); sig=ctypes.c_int(); \
                 libc.prctl(2, ctypes.byref(sig)); raise SystemExit(0 if sig.value==9 else 1)",
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        bind_runner_lifetime(&mut command);
        let status = command.status().await.unwrap();
        assert!(
            status.success(),
            "runner was not armed with parent-death SIGKILL"
        );
    }
}

/// The four engines Velox Desktop can drive. There is no fifth mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineMode {
    Omlx,
    VeloxNative,
    LlamaServer,
    External,
}

impl EngineMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Omlx => "oMLX",
            Self::VeloxNative => "Velox",
            Self::LlamaServer => "llama-server",
            Self::External => "Externe",
        }
    }

    pub fn as_config(self) -> &'static str {
        match self {
            Self::Omlx => "omlx",
            Self::VeloxNative => "velox",
            Self::LlamaServer => "llama",
            Self::External => "external",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "omlx" => Some(Self::Omlx),
            "velox" => Some(Self::VeloxNative),
            "llama" | "llama-server" => Some(Self::LlamaServer),
            "external" | "externe" => Some(Self::External),
            _ => None,
        }
    }
}

/// Owns the selected engine and the process runtime behind Velox or llama-server.
pub struct EngineManager {
    pub mode: Option<EngineMode>,
    pub runtime: RuntimeManager,
}

impl EngineManager {
    pub fn new() -> Self {
        Self {
            mode: None,
            runtime: RuntimeManager::default(),
        }
    }
}

impl Default for EngineManager {
    fn default() -> Self {
        Self::new()
    }
}
