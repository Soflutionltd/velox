//! Native Rust MLX implementation of `qwen4_moe` (Qwen4-35B-A3B-oQ4e-mtp).
//!
//! Zero Python runtime: loads safetensors or GGUF files directly into Apple MLX GPU arrays,
//! runs Hyper-Connections (`hc_count=4`), Layer-1 Sharded N-gram PLE, 30x Gated
//! DeltaNet layers (using custom Metal kernels), 10x Full/QSA Sparse Attention
//! layers, and 40x 256-expert Top-8 MoE layers via `gather_qmm`.

pub mod config;
mod exact;
mod gguf;
pub mod model;
pub mod tokenizer;
