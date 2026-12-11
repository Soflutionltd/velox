pub mod routes;
pub mod sse;
pub mod middleware;
pub mod grpc;

use crate::config::ServerConfig;
use crate::backend;
use crate::engine::pool::EnginePool;
use crate::engine::scheduler::Scheduler;
use crate::metrics::ServerMetrics;
use axum::Router;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tower_http::cors::CorsLayer;

/// Shared application state
#[derive(Clone)]
pub struct AppState {
    pub pool: Arc<EnginePool>,
    pub scheduler: Arc<Scheduler>,
    pub metrics: ServerMetrics,
    pub config: ServerConfig,
}

pub async fn run(config: ServerConfig) -> anyhow::Result<()> {
    // Detect and create the inference backend
    let inference_backend = backend::detect_backend();
    let backend_name = inference_backend.backend_name().to_string();
    tracing::info!("Using inference backend: {backend_name}");

    // Expand ~ in model_dir
    let model_dir = shellexpand::tilde(&config.model_dir).to_string();
    let model_path = PathBuf::from(&model_dir);
    std::fs::create_dir_all(&model_path)?;

    // Bootstrap: if no model is discovered, download a small default Qwen3 model
    let initial_models = crate::model::discovery::discover_models(&model_path);
    if initial_models.is_empty() {
        // Pick a default repo per backend. Candle reads stock HF safetensors,
        // MLX reads the mlx-community quantized variants.
        let default_repo = match backend_name.as_str() {
            "mlx" => "mlx-community/Qwen3-0.6B-bf16",
            _ => "Qwen/Qwen3-0.6B",
        };
        tracing::info!(
            "No model found in {:?}. Downloading {} (default for {} backend)…",
            model_path, default_repo, backend_name
        );
        let req = crate::model::download::DownloadRequest {
            repo_id: default_repo.to_string(),
            target_dir: model_path.clone(),
            revision: None,
        };
        match crate::model::download::download_model(&req, |p| {
            tracing::info!("[download] {}/{} {}", p.files_done, p.files_total, p.current_file);
        })
        .await
        {
            Ok(dir) => tracing::info!("Default model ready at {:?}", dir),
            Err(e) => tracing::error!("Default model download failed: {e:#}"),
        }
    }

    // Create engine pool
    let pool = Arc::new(EnginePool::new(
        inference_backend,
        model_path,
        parse_memory_limit(&config.max_model_memory),
    ));

    if config.idle_unload_minutes > 0 {
        let pool = pool.clone();
        let idle = std::time::Duration::from_secs(config.idle_unload_minutes * 60);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                pool.unload_idle(idle).await;
            }
        });
    }

    // Create scheduler
    let scheduler = Arc::new(Scheduler::new(config.max_concurrent));

    let state = AppState {
        pool,
        scheduler,
        metrics: ServerMetrics::new(),
        config: config.clone(),
    };

    // Clone state for each consumer (HTTP router + gRPC service);
    // it's just an Arc bundle so the clone is cheap.
    let state_for_router = state.clone();
    let app = Router::new()
        .merge(routes::openai_routes())
        .merge(routes::anthropic_routes())
        .merge(routes::admin_routes())
        .layer(CorsLayer::permissive())
        .layer(axum::middleware::from_fn(private_network_cors))
        .with_state(state_for_router);

    let addr = SocketAddr::from((config.host, config.port));
    tracing::info!("Velox Inference Server listening on http://{addr}");
    tracing::info!("OpenAI API: http://{addr}/v1");
    tracing::info!("Anthropic API: http://{addr}/v1/messages");
    tracing::info!("Admin: http://{addr}/admin/status");

    let tcp_listener = tokio::net::TcpListener::bind(addr).await?;
    let tcp_app = app.clone();
    let tcp_handle = tokio::spawn(async move {
        if let Err(e) = axum::serve(tcp_listener, tcp_app).await {
            tracing::error!("TCP listener died: {e}");
        }
    });

    // Optional Unix domain socket. Enabled with --socket /path/to/sock.
    // Uses tokio::net::UnixListener wrapped through axum's serve. Saves
    // ~30µs/round-trip over localhost TCP — measurable for chatty
    // local apps doing many small requests.
    let uds_handle = if let Some(sock_path) = &config.socket_path {
        let path = std::path::PathBuf::from(sock_path);
        // Best-effort cleanup of a stale socket from a previous run.
        // Anyone with rights to write to the dir could already replace
        // this file, so this is a convenience, not a security measure.
        let _ = std::fs::remove_file(&path);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let listener = tokio::net::UnixListener::bind(&path).map_err(|e| {
            anyhow::anyhow!("bind UDS at {}: {e}", path.display())
        })?;
        tracing::info!("Velox UDS listening on {}", path.display());
        let uds_app = app.clone();
        let path_owned = path.clone();
        Some(tokio::spawn(async move {
            if let Err(e) = serve_uds(listener, uds_app).await {
                tracing::error!("UDS listener died: {e}");
            }
            let _ = std::fs::remove_file(&path_owned);
        }))
    } else {
        None
    };

    // Optional gRPC listener. Different port from HTTP because tonic
    // wants exclusive control of an HTTP/2 socket — colocating with
    // axum on the same port is doable via a tower router, but the
    // ergonomic + perf hit isn't worth it for a side-channel.
    let grpc_handle = if let Some(grpc_port) = config.grpc_port {
        let grpc_addr: SocketAddr = (config.host, grpc_port).into();
        tracing::info!("Velox gRPC listening on grpc://{grpc_addr}");
        let svc = grpc::VeloxService::new(state.clone()).into_server();
        Some(tokio::spawn(async move {
            if let Err(e) = tonic::transport::Server::builder()
                .add_service(svc)
                .serve(grpc_addr)
                .await
            {
                tracing::error!("gRPC server died: {e}");
            }
        }))
    } else {
        None
    };

    // Wait for any listener to terminate (typically Ctrl-C handler in
    // the future). For now we just keep them all alive forever.
    let _ = tcp_handle.await;
    if let Some(h) = uds_handle {
        let _ = h.await;
    }
    if let Some(h) = grpc_handle {
        let _ = h.await;
    }
    Ok(())
}

/// Serve `app` over a Unix domain socket. We hand-roll the accept loop
/// because axum's `serve` helper takes a `TcpListener` specifically;
/// the underlying machinery is just `hyper::server::conn` + a tower
/// service, which works fine over any AsyncRead+AsyncWrite stream.
async fn serve_uds(
    listener: tokio::net::UnixListener,
    app: Router,
) -> anyhow::Result<()> {
    use hyper::body::Incoming;
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use hyper_util::server::conn::auto::Builder;
    use tower::Service;

    loop {
        let (stream, _peer) = match listener.accept().await {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("UDS accept error: {e}");
                continue;
            }
        };
        let io = TokioIo::new(stream);
        let tower_service = app.clone();
        // hyper expects a Service<Request<Incoming>, Response = Response<…>>.
        // We re-clone the (cheap) Router on every request so the closure
        // can be `Fn` rather than `FnMut`.
        let hyper_service =
            hyper::service::service_fn(move |req: hyper::Request<Incoming>| {
                let mut svc = tower_service.clone();
                async move { svc.call(req).await }
            });
        tokio::spawn(async move {
            if let Err(e) = Builder::new(TokioExecutor::new())
                .serve_connection(io, hyper_service)
                .await
            {
                tracing::debug!("UDS conn closed: {e}");
            }
        });
    }
}

/// Append `Access-Control-Allow-Private-Network: true` so Chrome 2026
/// Local Network Access (e.g. LightFrame) can reach `velox serve` directly.
async fn private_network_cors(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let mut resp = next.run(req).await;
    resp.headers_mut().insert(
        axum::http::header::HeaderName::from_static("access-control-allow-private-network"),
        axum::http::HeaderValue::from_static("true"),
    );
    resp
}

fn parse_memory_limit(s: &str) -> u64 {
    if s == "auto" {
        // Use 80% of available RAM
        let total = sysinfo_total_memory();
        (total as f64 * 0.8) as u64
    } else if s.ends_with("GB") {
        s.trim_end_matches("GB").parse::<u64>().unwrap_or(32) * 1024 * 1024 * 1024
    } else {
        32 * 1024 * 1024 * 1024 // Default 32 GB
    }
}

fn sysinfo_total_memory() -> u64 {
    // Simple fallback: assume 96 GB if we can't detect
    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        if let Ok(output) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = String::from_utf8(output.stdout) {
                return s.trim().parse().unwrap_or(96 * 1024 * 1024 * 1024);
            }
        }
    }
    96 * 1024 * 1024 * 1024
}
