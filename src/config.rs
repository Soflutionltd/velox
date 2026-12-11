use serde::{Deserialize, Serialize};
use std::net::{IpAddr, Ipv4Addr};

fn local_host() -> IpAddr {
    IpAddr::V4(Ipv4Addr::LOCALHOST)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub model_dir: String,
    pub port: u16,
    /// Address to listen on. The server has no password, so it stays on this machine
    /// unless another address is given.
    #[serde(default = "local_host")]
    pub host: IpAddr,
    /// Minutes without a request after which models leave memory. 0 keeps them loaded.
    #[serde(default)]
    pub idle_unload_minutes: u64,
    pub max_model_memory: String,
    pub ssd_cache_dir: String,
    pub hot_cache_pct: u8,
    pub max_concurrent: usize,
    /// Optional Unix domain socket path. When set, Velox binds to this
    /// path instead of (or in addition to, depending on serve mode)
    /// the TCP port. UDS skips the kernel TCP stack — measured ~30µs
    /// per round-trip saved versus localhost TCP, useful for
    /// latency-sensitive local apps integrating Velox.
    #[serde(default)]
    pub socket_path: Option<String>,
    /// Optional gRPC port. When set, Velox spins up a tonic-based
    /// gRPC server alongside the HTTP one. Useful for typed clients
    /// (Rust/Go/Swift/Python) that want HTTP/2 multiplexing without
    /// JSON parsing on every chunk.
    #[serde(default)]
    pub grpc_port: Option<u16>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_dir: "~/.aura/models".into(),
            port: 8000,
            host: local_host(),
            idle_unload_minutes: 0,
            max_model_memory: "auto".into(),
            ssd_cache_dir: "~/.aura/cache".into(),
            hot_cache_pct: 20,
            max_concurrent: 8,
            socket_path: None,
            grpc_port: None,
        }
    }
}
