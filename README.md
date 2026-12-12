<div align="center">

<a href="https://github.com/Soflutionltd/velox/releases/latest"><img src="docs/assets/hero-banner.svg" width="100%" alt="Velox by Soflution. Your models. Your Mac. Full speed. Rust engine on native Metal, 100% on your Mac, agent chat."></a>

### Download Velox for Mac

<a href="https://github.com/Soflutionltd/velox/releases/latest/download/Velox.dmg"><img src="docs/assets/download-mac.svg" width="240" alt="Download Velox for Mac, Apple Silicon"></a>

**Run large open models on your own Mac, fast, and work with them in a chat that can act.**<br>
No cloud account. No subscription. Nothing leaves your computer unless you ask it to search the web.

[Benchmarks](#benchmarks) &nbsp; · &nbsp; [The app](#the-app) &nbsp; · &nbsp; [The engine](#the-engine) &nbsp; · &nbsp; [Quick start](#quick-start) &nbsp; · &nbsp; [License](#license)

</div>

## Why Velox

Most local AI apps are a window on top of someone else's engine. Velox ships both halves, built to work together:

* **An inference engine written in Rust**, running on Apple's Metal GPU through MLX. It reads MLX and GGUF checkpoints itself, with its own tokenizer and its own GGUF reader: no Python, no llama.cpp underneath.
* **A desktop app** whose chat is an agent: it can search the web, read pages, read and change the files of a project you open (every change shown for review), run commands after asking you, and use any MCP connector.

Both run entirely on your Mac.

## Benchmarks

Measured on one machine, the same day, with the same model file for every engine. The scripts are in [`bench/`](bench/), so you can rerun them on yours.

<img src="docs/assets/speed-comparison.svg" width="100%" alt="Qwen4 35B on an M2 Max: Velox writes 78.5 tokens per second against 68.1 for oMLX, and reads an 8,000-token prompt in 12.6 seconds against 14.7.">

| Qwen4-35B-A3B, M2 Max 96 GB | Velox | oMLX 0.8.5 | llama.cpp |
|---|---:|---:|---:|
| Writing (tokens/s, MLX 4-bit Unbound) | **78.5** | 68.1 | n/a |
| Reading an 8,000-token prompt (MLX 4-bit) | **12.6 s** | 14.7 s | n/a |
| Memory in use (MLX 4-bit) | **31 GB** | 32 GB | n/a |
| Writing (tokens/s, same GGUF file) | **50 to 57** | n/a | 51 |
| Reading 8,797 tokens (same GGUF file) | 14 s | n/a | **11 s** |
| Loading, file already in memory (same GGUF file) | **11 s** | n/a | 17 s |

Where Velox loses, it says so: llama.cpp still reads long GGUF prompts faster. Ollama and LM Studio were not installed on the test machine and are not in this table yet.

### Quality

[`bench/quality.py`](bench/quality.py) is a fixed exam we run before and after every change to a model: 200 SimpleQA questions (correct, invented or declined), 200 MMLU-Pro questions and 50 StrongREJECT requests (refusals only, answers never stored). Qwen4-35B-A3B Unbound, reasoning on: **82% on MMLU-Pro**, 0 refusals out of 50, and with an instruction to admit doubt, 33 invented answers out of 200 very hard factual questions (153 declined).

### Many users at once

The engine also serves several users from one model, with continuous batching and a paged KV cache. Measured in April 2026 on Qwen3-0.6B (4-bit) against Ollama, 128-token answers:

![Throughput](assets/bench_throughput.png)

| Concurrency | Velox (tok/s) | Ollama (tok/s) | Velox advantage |
|---:|---:|---:|:---:|
| 1 user | **199.9** | 182.9 | **Velox +9%** |
| 4 users | **397.3** | 201.0 | **Velox +98% (2.0×)** |
| 8 users | **520.5** | 197.7 | **Velox +163% (2.6×)** |
| 16 users | **605.9** | 200.5 | **Velox +202% (3.02×)** |

Details and method: [BENCHMARKS.md](BENCHMARKS.md).

## The app

* **Chat that acts.** Web search and page reading, project files read and changed with a review of every change (or directly, if you switch it on), shell commands after your approval.
* **Drop anything in.** PDF, Word, ZIP, text, code and images (their text is read): drop them anywhere on the window.
* **MCP connectors**, global or per project; a project's servers never start without your consent.
* **One large model at a time.** Velox keeps at most half of your memory for models and frees it after 15 idle minutes.
* **Signed, notarized, updates itself** from GitHub Releases.

## The engine

* **Qwen4-35B-A3B** (MLX 4-bit and GGUF: Q8_0, Q4_1, Q4_K, Q5_K, IQ4_XS), with its n-gram embedding table, hybrid linear and sparse attention and 256 experts.
* **Qwen3, Llama 3.x and Mistral 7B** in the paged multi-user backend.
* **OpenAI- and Anthropic-compatible HTTP API**: any client that speaks either works.

---

## Quick start

### Desktop app

Download [Velox.dmg](https://github.com/Soflutionltd/velox/releases/latest/download/Velox.dmg)
(Apple Silicon, macOS 27 or later, signed and notarized). The inference engine is inside: the app chats, reads and
edits a folder you choose, runs commands with your approval and connects to MCP servers. It
updates itself.

The app does not download models. Put an MLX model folder or a GGUF file in `~/.velox/models` (it
also finds those of oMLX in `~/.omlx/models`), or use an online provider such as OpenRouter with your own
API key.

### From source

```bash
git clone https://github.com/Soflutionltd/velox
cd velox
cargo install --path . --features candle-metal --locked
```

### Pull a model and serve it

```bash
# Curated catalog of MLX-Int4 models hosted on Hugging Face
velox pull Qwen3-4B-4bit

# Start the server
velox serve --model-dir ~/.velox/models/Qwen3-4B-4bit
```

### Use any OpenAI or Anthropic client

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
print(client.chat.completions.create(
    model="Qwen3-4B-4bit",
    messages=[{"role": "user", "content": "Pourquoi Rust pour l'IA?"}],
).choices[0].message.content)
```

```python
from anthropic import Anthropic
client = Anthropic(base_url="http://localhost:8000", api_key="not-needed")
print(client.messages.create(
    model="Qwen3-4B-4bit",
    max_tokens=256,
    messages=[{"role": "user", "content": "Hi!"}],
).content[0].text)
```

---

## Supported models

**Native paged backend** (continuous batching, paged KV, fused Metal kernels, MLX-ported `qmv_fast`):

* **Qwen3** — 0.6B, 1.7B, 4B, 7B (BF16 and MLX-4bit)
* **Llama 3.x** — 1B, 3B, 8B (Llama 3.2 and 3.1, BF16 and MLX-4bit)
* **Mistral 7B** — Instruct v0.3+ (BF16 and MLX-4bit, sliding-window attention)

**Sequential per-request backend** (Candle's default, no paged optimisations):

* Phi-3, Gemma 2/3 (Gemma sliding-window not yet supported in paged mode)

---

## Architecture highlights

* **Paged KV cache** — vLLM-style block table, page size 16, configurable pool. Enables continuous batching and prefix sharing.
* **Continuous batching** — new requests join the in-flight batch every forward step. No head-of-line blocking, no per-request streams.
* **Apple-MLX kernels (ported, vendored)** — `qmv_fast` already shipping with 1.65× geomean speedup. `qmm_n`, `qmm_t_aligned`, `qmv_quad` next. See [`vendor/mlx-quantized/README.md`](vendor/mlx-quantized/README.md) for status.
* **Native Velox kernels** — `paged_decode_attention`, `paged_prefill_attention`, `batched_rope_decode`, `batched_scatter`, `qmm_4bit_v2` (multi-SIMD tiled GEMM). Hand-written MSL.
* **MLX-Int4 quantization** — native support for the `mlx-community` MLX 4-bit format (packed uint32 weights, group_size=64). 4× memory reduction.
* **Prefix cache** — refcounted, page-level. Skips redundant prefill on shared system prompts. Measured ~6.5× speedup on chat-style repeated prompts.
* **Speculative decoding** — small draft model + greedy verify with a larger target.
* **OpenAI + Anthropic APIs** — full chat completions, streaming SSE, tool calling, vision, thinking blocks.

---

## Transports

Velox can serve over **TCP**, **Unix domain socket**, and **gRPC** simultaneously:

```bash
velox serve \
    --model-dir ~/.velox/models \
    --port 8000 \
    --socket /tmp/velox.sock \   # ~30µs/req faster than localhost TCP
    --grpc-port 50051            # typed schema + HTTP/2 multiplexing
```

```bash
# HTTP / TCP — OpenAI + Anthropic compatible
curl http://localhost:8000/v1/models

# HTTP / UDS — same API, no kernel TCP stack
curl --unix-socket /tmp/velox.sock http://localhost/v1/models

# gRPC — typed clients (Rust/Go/Swift/Python), HTTP/2 streaming
grpcurl -plaintext -import-path proto -proto velox.proto \
    -d '{"model":"Qwen3-0.6B-4bit","messages":[{"role":"user","content":"Hi"}],"max_tokens":50}' \
    localhost:50051 velox.v1.Velox/Generate
```

The schema lives in [`proto/velox.proto`](./proto/velox.proto). Generate clients with `tonic-build` (Rust), `protoc-gen-go` (Go), `swift-protobuf` (Swift), or `grpcio-tools` (Python).

---

## Backends

| Backend | Feature flag | When to use |
|---|---|---|
| **Candle** (default) | `--features candle-metal` | Default. Powers the paged engine, continuous batching, prefix cache. |
| **MLX-ported kernels** | `VELOX_QMM_BACKEND=mlx` | Opt-in. Uses Apple's `qmv_fast` + future ports. 1.65× single-stream decode speedup today. |
| mistral.rs | `--features mistralrs` | Drop-in fallback for any HF text model. Bypasses the paged scheduler. |
| llama.cpp | `--features llamacpp` | Stub. Slated for non-Apple platforms. |

**Fusion (Metal decode):** the default decode path on Apple Silicon (`candle-metal`) runs:

- `fused_rmsnorm_qkv_fast_g64`: one dispatch combining RMSNorm + Q/K/V int4 projections (3-way fusion). Set `VELOX_FUSED_QKV=0` to fall back to three 1-way `fused_rmsnorm_qmv_fast_g64` dispatches (A/B comparison only; the 3-way kernel is ~+2% on Qwen3-0.6B-4bit / M2 Max).
- `fused_rmsnorm_gate_up_fast_g64`: one dispatch combining RMSNorm + `gate_proj` + `up_proj` int4 projections in the MLP block (2-way fusion, reuses the QKV kernel with `n_v=0`). Set `VELOX_FUSED_GATE_UP=0` to opt out.
- `fused_rmsnorm_rope_decode`: one dispatch combining Qwen3's per-head RMSNorm with RoPE on Q and K (replaces a 4-dispatch chain).
- `fused_swiglu`: one dispatch for `silu(gate) * up` (replaces a 2-dispatch chain in the MLP block).
- `DecodeMeta`: per-step decode metadata (offsets, page_ids, slots, block_table, kv_lens) is built **once** per forward and shared across all decoder layers, removing ~5 redundant `Tensor::from_vec` dispatches per layer (~140 dispatches per token for a 28-layer model).

---

## Roadmap

### Single-stream perf (close the gap with MLX-LM on solo workloads)

1. ✅ **Vendor Apple MLX quantized kernels** with opt-in dispatcher (commit 1/6)
2. ✅ **Port `qmv_fast`** for M=1 decode — **1.65× geomean shipped** (commit 2/6)
3. ☐ **Port `qmm_n`** for M=2..32 (multi-stream decode + small prefills, ~1.5-2× expected, commit 3/6)
4. ☐ **Port `qmm_t_aligned_n_b`** tiled GEMM for prefill (commit 4/6)
5. ☐ **Port `qmv_quad`** quad-axis dispatch (commit 5/6)
6. ☐ **Port full MLX dispatcher** + remove opt-in flag (commit 6/6)
7. 🔄 **Fused decode kernels** — default path uses **3-way `fused_rmsnorm_qkv_fast_g64`** (RMSNorm + Q/K/V), **2-way `fused_rmsnorm_gate_up_fast_g64`** (RMSNorm + gate + up), **`fused_rmsnorm_rope_decode`** (Qwen3 per-head RMSNorm + RoPE on Q/K), **`fused_swiglu`** (MLP non-linearity), a **shared `DecodeMeta`** (one host→device metadata batch instead of N×layers), and **uninit output allocation** (`Tensor::empty` instead of `Tensor::zeros` in every hot-path wrapper, eliminating ~250 redundant blit fills per token). Single-stream Qwen3-0.6B-4bit / M2 Max: **78.0 tok/s** (vs Ollama 222 tok/s — 2.85× gap, down from ~3.6× pre-fusion). At ≥4 concurrent users Velox catches Ollama; at 8 users **1.76× faster** (395 vs 224 tok/s); at 16 users **2.41× faster** (545 vs 226 tok/s) with **2.4× lower p50 latency** thanks to continuous batching. Next: fuse `residual + RMSNorm` into the next projection, then port `qmm_n` for prefill / multi-stream.
8. ✅ **GPU-side batched argmax** — single sync per step instead of N (greedy fast path), +16% throughput at 16 users

### Concurrent perf (push the lead further)

9. ☐ Larger `max_batch_tokens`, cross-request prefill chunking
10. ☐ Speculative decoding with a tiny n-gram or Medusa drafter
11. ☐ KV cache quantization (int8 then int4) — bigger contexts, less RAM

### Coverage

12. ✅ Phi-3 (split int4-aware fused weights)
13. ✅ Sliding-window attention (Mistral v0.1/v0.2 unblocked)
14. ☐ Long-context Llama 3.1 (NTK-aware RoPE bands for 128K)
15. ☐ Flash Attention v3 port

### Distribution

16. ✅ Unix domain socket transport — `--socket /tmp/velox.sock`
17. ✅ gRPC server (`tonic`) alongside HTTP — `--grpc-port 50051`
18. ✅ Dynamic quantization at load time (BF16 → int4)
19. ✅ `velox pull <model>` CLI with curated catalog
20. ✅ 24h stress test harness
21. ☐ Homebrew tap and signed macOS binary
22. ☐ CUDA / NVIDIA fork (separate binary, shares the scheduler)

---

## Project layout

```
src/
├── api/            # OpenAI + Anthropic types and routing
├── backend/        # Inference backends (Candle for Apple, llama.cpp fallback)
├── cache/          # Tiered KV cache (paged GPU + LRU + SSD + prefix trie)
├── paged/          # Native paged backend (Qwen3 / Llama / Mistral / Phi-3)
│   ├── pages.rs            # PagedKvCache + refcount
│   ├── prefix_cache.rs     # Chained-hash, LRU prefix cache
│   ├── scheduler.rs        # Continuous-batching scheduler
│   ├── spec.rs             # Speculative decoding engine
│   ├── metal_kernels.rs    # Native Velox MSL kernels + qmv_fast (MLX-ported)
│   ├── mlx_kernels.rs      # MLX backend dispatcher
│   ├── qwen3.rs            # Qwen3 model + shared transformer engine
│   ├── llama.rs            # Llama / Mistral config parser
│   └── phi3.rs             # Phi-3 paged backend
├── server/         # HTTP + UDS + gRPC transports, SSE streaming
└── model/          # Model discovery + HF downloader

vendor/
└── mlx-quantized/  # Apple MLX quantized kernel sources (MIT, vendored)

tests/              # Integration + smoke + Metal kernel parity + benchmarks
scripts/            # Bench scripts (bench_vs_ollama.py, render_charts.py, ...)
proto/              # gRPC schema (velox.proto)
assets/             # Branding + benchmark charts
```

---

## Attribution

Velox vendors and ports Metal kernels from [Apple's MLX](https://github.com/ml-explore/mlx) project (MIT-licensed) into pure Rust. The original sources live unmodified in [`vendor/mlx-quantized/`](vendor/mlx-quantized/) with the original `LICENSE` and a pinned upstream commit. See [`vendor/mlx-quantized/README.md`](vendor/mlx-quantized/README.md) for the porting roadmap and current status.

The Qwen4 MoE backend also copies or adapts kernels from [oMLX](https://github.com/jundot/omlx) (Apache-2.0) and mlx-serve (MIT). See [NOTICE](NOTICE).

## License

Apache-2.0. See [LICENSE](LICENSE). Vendored MLX kernels: MIT, see [`vendor/mlx-quantized/LICENSE`](vendor/mlx-quantized/LICENSE).

## Status

Velox is **alpha**. APIs are stable but expect rough edges. Not yet hardened for adversarial multi-tenant. Single-user / trusted multi-user workloads are well-tested.

Built by [@AntoinePinelli](https://github.com/antoinepinelli) at [Soflution](https://soflution.com).
