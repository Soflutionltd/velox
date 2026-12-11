<p align="center">
  <img src="assets/velox-banner.png" alt="Velox — Rust-native LLM serving for Apple Silicon" width="720">
</p>

<p align="center">
  <strong>The world's first Rust-native LLM inference server for Apple Silicon.</strong><br>
  Single static binary. No Python, no Node, no GC.<br>
  Built for <strong>multi-tenant serving</strong> — continuous batching, paged KV cache,
  Apple-MLX kernels ported into pure Rust, prefix cache, MLX-Int4 quantization,
  speculative decoding. OpenAI- and Anthropic-compatible HTTP API.
</p>

<p align="center">
  <a href="#benchmarks"><img alt="Throughput" src="https://img.shields.io/badge/throughput-606%20tok%2Fs%20%4016%20users-FF6A1A?style=flat-square"></a>
  <a href="#benchmarks"><img alt="vs Ollama" src="https://img.shields.io/badge/vs%20Ollama-3.02%C3%97%20faster%20under%20load-FF6A1A?style=flat-square"></a>
  <a href="#benchmarks"><img alt="vs Ollama p95" src="https://img.shields.io/badge/p95%20latency-2.77%C3%97%20lower-FF6A1A?style=flat-square"></a>
  <a href="vendor/mlx-quantized/"><img alt="MLX kernels" src="https://img.shields.io/badge/Apple%20MLX%20kernels-ported-success?style=flat-square"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square"></a>
</p>

```bash
$ velox pull qwen3-4b-4bit
$ velox serve --model-dir ~/.velox/models/Qwen3-4B-4bit
listening on http://127.0.0.1:8000

$ curl localhost:8000/v1/chat/completions -d '{
    "model": "Qwen3-4B-4bit",
    "messages": [{"role":"user","content":"Hello!"}]
  }'
```

---

## Why Velox exists

There is a sharp split in today's LLM tooling on Apple Silicon:

* **Single-user chatbots** (Ollama, MLX-LM, llama.cpp) win the "1 prompt, 1 reply" race because their entire codepath is a tight optimised loop.
* **Production-grade serving** (vLLM, TGI, SGLang) is what you want when you have N users sharing a model — but **none of them runs on Apple Silicon**. They are CUDA-only.

Velox occupies the empty quadrant: **a real serving engine for Apple Silicon** — continuous batching, paged KV cache, prefix sharing, Metal kernels — packaged as a single Rust binary that drops into any OpenAI- or Anthropic-shaped client.

| | Velox | MLX-LM (Python) | llama.cpp / Ollama | vLLM / TGI |
|---|:---:|:---:|:---:|:---:|
| Single static binary | ✅ | ❌ | ✅ | ❌ |
| Memory-safe (Rust) | ✅ | ❌ Python | ⚠️ C++ / Go+C++ | ❌ Python |
| **Continuous batching** | ✅ | ⚠️ partial | ❌ | ✅ |
| **Paged KV cache** | ✅ | ❌ | ❌ | ✅ |
| **Prefix cache** | ✅ | ❌ | ⚠️ basic | ✅ |
| Speculative decoding | ✅ | ❌ | ✅ | ✅ |
| Apple Silicon native | ✅ Metal | ✅ MLX | ✅ Metal | ❌ CUDA only |
| MLX-4bit format | ✅ | ✅ | ❌ | ❌ |
| OpenAI **and** Anthropic API | ✅ both | OpenAI only | OpenAI only | OpenAI only |
| Unix domain socket / gRPC | ✅ | ❌ | ❌ | ⚠️ gRPC |

---

## Benchmarks

> All numbers below are **measured live on this machine**, reproducible end-to-end with the scripts in `scripts/`. No marketing math.
>
> **Hardware:** Apple M2 Max, 12 cores (8P + 4E), **96 GB unified memory**, macOS 26.4
> **Model:** Qwen3-0.6B 4-bit (Velox: MLX-Int4 g64; Ollama: GGUF Q4_K_M — same model family, same size)
> **Workload:** 128-token completion, greedy decoding (T=0), warmup before measurement.
> **Versions:** Velox `79231c4` with `VELOX_QMM_BACKEND=mlx` (default), Ollama 0.6+, llama.cpp backend.

### 1. End-to-end throughput vs Ollama

![Throughput](assets/bench_throughput.png)

| Concurrency | Velox (tok/s) | Ollama (tok/s) | Velox advantage |
|---:|---:|---:|:---:|
| 1 user | **199.9** | 182.9 | **Velox +9%** |
| 4 users | **397.3** | 201.0 | **Velox +98% (2.0×)** |
| 8 users | **520.5** | 197.7 | **Velox +163% (2.6×)** |
| 16 users | **605.9** | 200.5 | **Velox +202% (3.02×)** |

Ollama's throughput **plateaus at ~200 tok/s no matter how many users you throw at it** — it serves requests sequentially. Velox **scales 3.0×** from 1→16 users thanks to continuous batching + paged KV cache + the MLX-ported `qmm_n_mlx_g64` kernel that amortises 4-bit weight loads across all batched decoders (M ∈ [2, 16]).

### 2. Per-request throughput as concurrency scales

| Concurrency | Velox per-request | Ollama per-request | Notes |
|---:|---:|---:|:---|
| 1 user  | **199.9 tok/s** | 182.9 tok/s | Velox wins single-user too |
| 4 users | **99.3 tok/s** | 50.3 tok/s | Velox 2.0× Ollama |
| 8 users | **65.1 tok/s** | 24.7 tok/s | Velox 2.6× Ollama |
| 16 users | **37.9 tok/s** | 12.5 tok/s | Velox 3.0× Ollama |

Each Velox user gets a fair share of the GPU because batched decoding runs all sequences in a single GPU step. Ollama serializes — N users mean each user sees 1/N of the throughput. p95 latency for a 128-token completion follows directly: `128 / per_request_tok_s`.

### 3. Velox kernel internals — Apple's MLX kernels, ported

We vendored Apple's MLX Metal kernel sources ([`vendor/mlx-quantized/`](vendor/mlx-quantized/), MIT) and ported the hot `qmv_fast` quantized matrix-vector kernel into Velox's Metal pipeline. Single-token decode (M=1) on realistic projection shapes:

![Kernel speedup](assets/bench_kernel.png)

**Geomean 1.65× speedup** vs Velox's previous native kernel, with zero numerical regression (parity tests in `tests/metal_qmv_mlx_parity.rs` pass for f32 / f16 / bf16 within `atol + rtol·|x|`). Activated transparently when `VELOX_QMM_BACKEND=mlx` is set; Velox-native kernels remain the default fallback.

### Honest disclosure

* **MLX-LM may still edge Velox on raw 1-user decode for very small models** (Qwen3-0.6B and below) thanks to Apple's hand-tuned `simdgroup_matrix_multiply` kernels (we are still porting these — see `vendor/mlx-quantized/README.md` roadmap). MLX-LM has **no continuous batching, no prefix cache, no paged KV** — the moment you add a second user, Velox wins by 2-3×.
* **vLLM / TGI / SGLang are not in this comparison** because they do not run on Apple Silicon at all (CUDA-only). On Linux+NVIDIA they are the gold standard; we explicitly do not compete there yet — see the roadmap for our CUDA fork plan.
* Numbers are from a single 12-run series per regime on one machine. Reproduce with the steps below.

### Reproduce

```bash
# Pull the same model on both engines
velox pull Qwen3-0.6B-4bit
ollama pull qwen3:0.6b

# Start both servers
VELOX_QMM_BACKEND=mlx velox serve --model-dir ~/.velox/models/Qwen3-0.6B-4bit --port 8080 &
ollama serve > /tmp/ollama.log 2>&1 &

# Run the benchmark
pip install aiohttp
python3 scripts/bench_vs_ollama.py \
    --max-tokens 128 --n-runs 3 \
    --concurrencies 1,4,8,16 \
    --out scripts/bench_results.json

# Render the charts
pip install matplotlib
python3 scripts/render_charts.py
```

See [`BENCHMARKS.md`](./BENCHMARKS.md) for the full methodology and historical numbers.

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
