# Fused W4A16 decode kernels in Triton, with a `torch.compile`-friendly `nn.Module`

[![CI](https://github.com/SCDO-MEL/triton-w4a16-decode/actions/workflows/ci.yml/badge.svg)](https://github.com/SCDO-MEL/triton-w4a16-decode/actions/workflows/ci.yml)

Fused INT4 weight / fp16 activation (W4A16) decode kernels in Python + Triton, benchmarked against `torch.compile` and native fp16 `F.linear`, plus a drop-in `W4A16Linear` module tested end to end on a real Hugging Face model and on Whisper.

## What's new in v2.10.0 (True Token-by-Token OpenAI SSE Streaming)

- **Token-by-token `ContinuousBatchingEngine` streaming (`generate_stream`, `submit_streaming`, `StreamToken`)**: each decoded token ID and UTF-8-safe text delta is yielded immediately after the decode step that produced it. Streaming works with base models, Multi-LoRA (`lora_id`), CoW prefix caching, `PagedCUDAGraphPool` decode, and `fp16`/`int4` KV caches. Early cancellation frees 100% of the request's KV blocks. Stream events report `ttft_ms`, `prompt_tokens`, `completion_tokens`, and `tok_per_sec`.
- **OpenAI SSE (`stream: true`)**: `w4a16-serve` returns `text/event-stream` with `X-Accel-Buffering: no`, emits `chat.completion.chunk` role / delta / finish events, optional `stream_options.include_usage` usage chunks, and `data: [DONE]`. LoRA can be selected with `model: "<base>:<lora_id>"` or an explicit `lora_id` field. Client disconnect mid-stream aborts generation and releases KV blocks.

```bash
# Stream tokens as they are decoded
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Hi"}],"stream":true,"stream_options":{"include_usage":true}}'
```

## What's new in v2.9.0 (Multi-LoRA Concurrent Serving on W4A16 + Adapter-Isolated CoW Prefix Caching)

- **Multi-Tenant Multi-LoRA on Fused W4A16 (`LoRAAdapter`, `LoRAManager`, `attach_lora_manager`)**:
  - Load standard HuggingFace PEFT LoRA directories (`safetensors` or `.bin`/`.pt` fallback) and serve multiple adapters concurrently in the same `ContinuousBatchingEngine` batch across `W4A16Linear`, fused `W4A16QKV`, and fused `W4A16SwiGLU` (exact deltas applied before `silu(gate) * up`) with zero overhead on base-model CUDA-Graph decode (`624 tok/s` non-regression).
  - **Adapter-Isolated CoW Prefix Caching**: `PagedKVCache` scopes rolling `blake2b` block hashes by `namespace=lora_id`, giving 100% CoW prefix reuse within each adapter while guaranteeing **0 cross-adapter KV contamination**.
  - **Dynamic Serving APIs**: `w4a16-serve` supports repeatable `--lora NAME=PATH`, lists adapters on `GET /v1/models`, adds live `POST /v1/lora/load` & `POST /v1/lora/unload`, and routes `/v1/chat/completions` & `/v1/completions` by `"model"` (JSON & SSE streaming, compatible with `--continuous-batching` and `response_format`).
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, `N=16`, `max_new_tokens=64`, 4 rank-16 adapters across all 7 projections; prefill mixed vs isolated `max_abs_diff = 0.000000`)**:

| Mode | KV Dtype | Reqs (N) | Throughput (tok/s) | LoRA VRAM (MiB) | Prefix Hit | Exact Match | Cross-Adapter Isolation | Leaked Blocks |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Base (CUDA-Graph) | fp16 | 16 | 837.72 | 0.00 | 68.2% | 100.0% | PASS (5/5 distinct) | 0 |
| Single-LoRA (r=16) | fp16 | 16 | 269.20 | 16.78 | 68.2% | 100.0% | PASS (5/5 distinct) | 0 |
| Multi-LoRA (4×r=16 mixed) | fp16 | 16 | 135.78 | 67.12 | 54.5% | 100.0% | PASS (5/5 distinct, 0 cross-hit) | 0 |
| Base (CUDA-Graph) | int4 | 16 | 809.14 | 0.00 | 68.2% | 100.0% | PASS (5/5 distinct) | 0 |
| Single-LoRA (r=16) | int4 | 16 | 257.85 | 16.78 | 68.2% | 100.0% | PASS (5/5 distinct) | 0 |
| Multi-LoRA (4×r=16 mixed) | int4 | 16 | 133.78 | 67.12 | 54.5% | 100.0% | PASS (5/5 distinct, 0 cross-hit) | 0 |

```bash
# Serve base model + multiple PEFT LoRA adapters concurrently with Continuous Batching
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --fuse-all --continuous-batching --kv-cache-dtype int4 \
  --lora sql=/path/to/sql_lora --lora code=/path/to/code_lora

# Dynamically hot-load or unload an adapter at runtime
curl -X POST http://127.0.0.1:8000/v1/lora/load -H "Content-Type: application/json" \
  -d '{"name":"finance","path":"/path/to/finance_lora"}'

# Benchmark Base vs Single-LoRA vs Mixed Multi-LoRA on your GPU
w4a16-bench --multi-lora --model Qwen/Qwen2.5-0.5B-Instruct --lora-rank 16 --lora-num-adapters 4
```

## What's new in v2.8.0 (Continuous Batching Overhaul — 627 tok/s on RTX 4060 + Native OpenAI Structured Outputs)

- **2.8× Higher Multi-Request Throughput (`ContinuousBatchingEngine` + `PagedCUDAGraphPool`)**:
  - Vectorized GPU batch sampling (`_sample_batch`), pinned CPU staging with zero-allocation `.numpy()` writes and compact async H2D copies in `PagedCUDAGraphPool`, and exact same-shape batched prefill after shared-prefix population.
  - Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, `N=16` concurrent requests, shared system prefix + mixed lengths `[32, 64, 48, 80]`):
    - `fp16`: **627.76 tok/s** (**24.57×** vs sequential, **2.81×** vs `v2.7.0` `223.57 tok/s`), `896/896` exact match, `0` leaked blocks.
    - `int8`: **614.96 tok/s** (**24.08×** vs sequential, **2.78×** vs `v2.7.0`), `6.77 MiB` peak KV (`-46.9%`), `896/896` exact match, `0` leaked blocks.
    - `int4`: **613.40 tok/s** (**24.12×** vs sequential, **2.80×** vs `v2.7.0`), `3.59 MiB` peak KV (`-71.8%`), `896/896` exact match, `0` leaked blocks.
- **Zero-Dependency Native OpenAI Structured Outputs (`response_format`: `json_object` & `json_schema`)**:
  - `JsonObjectLogitsProcessor`, `JsonSchemaLogitsProcessor`, `validate_json_schema`, and `build_logits_processor_from_response_format` enforce RFC 8259 JSON objects and JSON Schema (`object`, `array`, `string`, `integer`, `number`, `boolean`, `null`, `properties`, `required`, `additionalProperties: false`, `items`, `enum`) with cached vocabulary buckets and per-state GPU allowed-token masks.
  - Wired into `SamplingParams`, `ContinuousBatchingEngine`, `CUDAGraphDecoder.stream_generate`, `w4a16-serve` (`/v1/chat/completions` & `/v1/completions`, JSON & SSE streaming, HTTP 400 validation), and `w4a16-bench --structured-json` (**8/8 valid JSON**, **4/4 schema pass**, `0` leaked blocks on RTX 4060).

## What's new in v2.7.0 (Multi-Bucket Shared-Pool CUDA-Graph Continuous Batching)

- **Multi-Bucket Paged CUDA-Graph Pool (`PagedCUDAGraphPool`)**: Eliminates Python and kernel-launch overhead inside `ContinuousBatchingEngine` by capturing power-of-two batch buckets (e.g., `1, 2, 4, 8, 16`) into a single shared `torch.cuda.graphs.graph_pool_handle()` across `fp16`, `bf16`, `int8`, and `int4` `PagedKVCache`, with `slot_mapping = -1` zero-corruption padding for non-power-of-two active batches and seamless eager chunked prefill interoperability.
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, `w4a16-bench --continuous-batching`, shared system prefix + mixed output lengths `[32, 64, 48, 80]`)**:
  - `fp16` (`N=4/8/16`): **172.59 tok/s (7.03x vs seq / 2.94x vs eager)** / **206.77 tok/s (8.40x / 2.13x)** / **223.57 tok/s (9.03x / 1.53x)**, `12.75 MiB` peak KV, **896/896** exact match, **0** leaked blocks.
  - `int8` (`N=4/8/16`): **160.63 tok/s (6.68x / 2.79x)** / **195.68 tok/s (7.97x / 2.05x)** / **221.59 tok/s (8.97x / 1.56x)**, `6.77 MiB` peak KV (**-46.9%** vs fp16), **896/896** exact match (`N=16`), **0** leaked blocks.
  - `int4` (`N=4/8/16`): **164.06 tok/s (6.83x / 2.84x)** / **198.10 tok/s (8.23x / 2.07x)** / **219.02 tok/s (9.04x / 1.55x)**, `3.59 MiB` peak KV (**-71.8%** vs fp16), **896/896** exact match (`N=16`), **0** leaked blocks.
- **Server & Benchmark Integration**: `w4a16-serve --continuous-batching` enables multi-bucket CUDA-Graph decode by default on CUDA (`--cb-cuda-graph` / `--no-cb-cuda-graph`, `--cb-cuda-graph-buckets`) and reports live `cuda_graph_enabled`, `cuda_graph_buckets`, `cuda_graph_decode_steps`, and `eager_decode_steps` on `/health` and `/v1/metrics` (4-way concurrent JSON+SSE smoke test completed in **1.16s** vs 2.34s eager in v2.6.0).

```bash
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --fuse-all --continuous-batching --max-batch-size 16 --kv-cache-dtype int4
w4a16-bench --continuous-batching --model Qwen/Qwen2.5-0.5B-Instruct --cb-requests 4,8,16 --cb-kv-dtypes fp16,int8,int4
```

## What's new in v2.6.0 (Iteration-Level Continuous Batching + Automatic CoW Prefix Caching + Chunked Prefill)

- **Iteration-Level Continuous Batching Engine (`ContinuousBatchingEngine`)**: Schedules dynamic mixed-length concurrent requests (`add_request`, `abort_request`, `step`, `generate_batch`, `stats`) with **chunked prefill** (`prefill_chunk_size`) and a single `B`-wide zero-copy Triton PagedAttention decode pass across `fp16`, `bf16`, `int8`, and `int4` paged KV caches, immediately releasing KV blocks on completion or abort.
- **Automatic Block-Level CoW Prefix Caching in `PagedKVCache`**: Deterministic rolling `blake2b` hashing per 16-token KV block (`match_prefix`, `register_prefix_blocks`) with reference-counted Copy-on-Write sharing and LRU eviction for unreferenced blocks (`0.000000` bit-exact across `fp16`/`int8`/`int4`, **0 leaked blocks**).
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, `w4a16-bench --continuous-batching`, shared system prefix + mixed output lengths `[32, 64, 48, 80]`)**:
  - `fp16` (`N=4/8/16`): **57.75 tok/s (2.36x)** / **90.01 tok/s (3.66x)** / **141.63 tok/s (5.76x)** vs sequential (`24.6 tok/s`), `75.0%` prefix hit rate, `12.75 MiB` peak KV, **96/96** exact match, **0** leaked blocks.
  - `int8` (`N=4/8/16`): **57.50 tok/s (2.36x)** / **94.91 tok/s (3.95x)** / **141.90 tok/s (5.87x)**, `6.77 MiB` peak KV (**-46.9%** vs fp16), **96/96** exact match, **0** leaked blocks.
  - `int4` (`N=4/8/16`): **57.56 tok/s (2.39x)** / **94.54 tok/s (3.91x)** / **141.78 tok/s (5.89x)**, `3.59 MiB` peak KV (**-71.8%** vs fp16), **96/96** exact match, **0** leaked blocks.

```bash
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --fuse-all --continuous-batching --max-batch-size 16 --kv-cache-dtype int8
w4a16-bench --continuous-batching --model Qwen/Qwen2.5-0.5B-Instruct --cb-requests 4,8,16 --cb-kv-dtypes fp16,int8,int4
```

## What's new in v2.5.0 (Lossless Speculative Decoding + `PagedKVCache.truncate_seq`)

- **Lossless Speculative Decoding (`SpeculativeDecoder`, `NgramPromptProposer`)**: Supports both zero-VRAM **N-gram / Prompt-Lookup self-speculation** (`draft_model=None`) and **Draft-Model speculation** (`draft_model=<nn.Module>`), verifying `[last_token, d_0, ..., d_{m-1}]` in a single W4A16 target forward pass with mathematically lossless greedy & Leviathan rejection sampling, dual `T=1`/`T=K+1` CUDA-Graph acceleration on `StaticCache`, and CoW-safe `PagedKVCache.truncate_seq` rollback across `fp16`/`bf16`/`int8`/`int4` pools.
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, 128 greedy tokens, `K=5`, `w4a16-bench --speculative`)**:
  - `code_refactor`: **119.70 -> 198.15 tok/s (1.66x)**, **79.3%** accept, **3.26 tok/step**, **128/128** exact match.
  - `rag_extract`: **120.18 -> 180.50 tok/s (1.50x)**, **74.3%** accept, **2.76 tok/step**, **128/128** exact match.
  - `summarize`: **119.24 -> 129.89 tok/s (1.09x)**, **58.8%** accept, **1.65 tok/step**, **128/128** exact match.
  - `PagedKVCache` rollback (`truncate_seq`) & Self-Draft (`draft_model=target_model`, **100.0%** accept, **5.77 tok/step**): all **128/128** exact match with **0 leaked blocks**.

```bash
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --fuse-all --speculative-ngram --speculative-k 5
w4a16-bench --speculative --model Qwen/Qwen2.5-0.5B-Instruct --speculative-k 5
```

## What's new in v2.4.0 (Quantized INT8 & INT4 Zero-Copy GQA PagedAttention + CoW `PagedKVCache`)

- **On-the-Fly Quantized PagedAttention Decode (`triton_int8_paged_decode_attn`, `triton_int4_paged_decode_attn`)**: Single-stage + deterministic SM-aware Split-KV Triton kernels reading non-contiguous INT8/UINT8 or packed 4-bit physical KV pools via `block_tables` and `seq_lens`, unpacking & dequantizing K/V directly inside SRAM registers during online FP32 softmax (`torch.library.custom_op` + `opcheck` PASS, CUDA-Graph safe).
  - Verified on RTX 4060 (`w4a16-bench --int8-paged-decode --int4-paged-decode`, `fp16`, shuffled `block_size=16` pools vs contiguous Dequant+`repeat_kv`+SDPA across `B=1,4,8,16`, `L=128..2048`):
    - **INT8 PagedAttention**: **1.77×–36.08×** (`qwen0.5b`, **46.9%** pool VRAM saved) and **2.64×–94.04×** (`llama8b`, **48.4%** pool VRAM saved).
    - **INT4 PagedAttention**: **2.61×–141.69×** (`qwen0.5b`, **71.9%** pool VRAM saved) and **4.39×–257.31×** (`llama8b`, **73.4%** pool VRAM saved).
- **Fused Single-Launch Quantized Paged Scatter & `PagedKVCache(kv_cache_dtype="fp16" | "bf16" | "int8" | "int4")`**: `triton_paged_kv_quant_scatter_int8` / `triton_paged_kv_quant_scatter_int4` (**32/32 bit-exact**) write new K+V tokens + scales/zeros into physical slots in one launch, with full Copy-on-Write (`fork_prefix`) cloning of quantized blocks + scales + zeros and automatic Hugging Face `"w4a16_flash_decode"` dispatch.
- **End-to-end `Qwen/Qwen2.5-0.5B-Instruct` on RTX 4060** (`fuse_all=True`, 64 greedy tokens):
  - `B=1` `PagedKVCache`: INT8 **123.93 tok/s** CUDA-Graph (**64/64** eager==CG, **0.5977 MiB** active KV, **-97.51%** vs `StaticCache(2048)`); INT4 **123.97 tok/s** CUDA-Graph (**64/64** eager==CG, **0.3164 MiB** active KV, **-98.68%** vs `StaticCache(2048)`).
  - `B=4` CoW Shared-Prefix (`110`-token shared system prompt): INT8 **355.41 tok/s** CUDA-Graph (**2.9883 MiB** active KV, **-96.89%** vs `StaticCache(2048)`); INT4 **358.76 tok/s** CUDA-Graph (**1.5820 MiB** active KV, **-98.35%** vs `StaticCache(2048)`).

## What's new in v2.3.0 (Zero-Copy GQA PagedAttention Decode + `PagedKVCache` with CoW Prefix Sharing)

- **Pure-Triton Zero-Copy GQA PagedAttention Decode (`triton_paged_decode_attn`)**: Single-stage (`_triton_paged_decode_attn_kernel`) and deterministic SM-aware Split-KV (`_triton_paged_decode_splitk_kernel`, reusing `_triton_flash_decode_reduce_kernel`) Triton kernels reading directly from non-contiguous `[num_blocks, H_kv, block_size, D]` physical KV pools via `block_tables` and per-sequence `seq_lens` — **zero `repeat_kv` and zero contiguous KV gathering** (`torch.library.custom_op` + `opcheck` PASS, CUDA-Graph safe, supports `block_size=16, 32`, `fp16`/`bf16`, GQA, `D in (32, 64, 128, 256)`).
  - **RTX 4060 (`w4a16-bench --paged-decode`, shuffled non-contiguous `block_size=16` pool vs contiguous PyTorch `repeat_kv+SDPA`)**:
    - `qwen0.5b` (`14/2/64`): **2.86x-7.12x** (`B=1`, `24.6-60.4 us`), **2.13x-13.88x** (`B=4`), **3.87x-24.11x** (`B=8`), **4.72x-41.29x** (`B=16`, `28.7-249.9 us`) across `L=128..2048`.
    - `llama8b` (`32/8/128`): **2.40x-12.23x** (`B=1`, `38.4-193.5 us`), **2.48x-29.50x** (`B=4`), **4.86x-64.32x** (`B=8`), **4.98x-71.61x** (`B=16`, `145.4-2091.0 us`) across `L=128..2048`.
- **Fused Single-Launch Paged KV Scatter (`triton_paged_kv_scatter`) & `PagedKVCache`**:
  - Writes new K+V tokens into physical `(block_id, block_offset)` slots in one Triton launch (`16/16` bit-exact vs PyTorch reference, CUDA-Graph safe).
  - `PagedKVCache` / `PagedKVLayer` manages dynamic 16-token physical block allocation (`allocate_seq`, `free_seq`, `append_slots`), **zero-copy Copy-on-Write (CoW) shared system-prompt prefix blocks** (`fork_prefix` with reference counting), static GPU decode buffers for CUDA-Graph capture, and native Hugging Face `Cache` + `"w4a16_flash_decode"` integration.
- **End-to-end `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_all=True`, RTX 4060, 64 greedy tokens)**:
  - `B=1` `PagedKVCache`: **64/64 exact greedy match** vs `StaticCache`, CUDA-Graph throughput **125.57 tok/s** (vs `118.04 tok/s` `StaticCache` CG at `max_cache_len=2048`) with **-96.1% active KV VRAM** (`0.938 MiB` vs `24.00 MiB`).
  - `B=4` CoW Shared System-Prompt Prefix (`111`-token shared prefix forked across 4 sequences): **392.25 tok/s** CUDA-Graph decode, **-94.14% active KV VRAM** vs `StaticCache(2048)` (`5.625 MiB` vs `96.00 MiB`) and **-37.5% physical blocks** vs unshared `PagedKVCache` (`30` vs `48` blocks).

```bash
w4a16-bench --preset llama8b --batch 1,4,8,16 --paged-decode --seq-lens 128,512,1024,2048
```

## What's new in v2.2.0 (Packed INT4 Static KV Cache + Native On-the-Fly INT4 KV Flash-Decode)

- **Native Packed INT4 KV Cache (`Int4StaticCache`, `kv_cache_dtype="int4"`)**: Packs 2x 4-bit quantized KV values per `uint8` byte (`[B, H_kv, max_len, D // 2]` uint8 + `fp16`/`bf16` scales & zeros), cutting KV cache VRAM by **68.8%-73.4%** vs FP16 with a fused single-launch `T=1` Triton quantize-pack-scatter kernel (`16/16` bit-exact vs PyTorch reference, 100% CUDA-Graph safe).
- **Native On-the-Fly INT4 KV Flash-Decode (`triton_int4_flash_decode_attn`)**: Pure-Triton single-stage + deterministic Split-KV decode attention that reads packed 4-bit K/V directly from HBM and unpacks + dequantizes inside SRAM registers during online FP32 softmax — **zero FP16 KV materialization** (`torch.library.custom_op` + `opcheck` PASS, supports `B=1` & masked `B>1` batched decode).
  - **RTX 4060 (`w4a16-bench --int4-flash-decode`, `max_len=2048`)**: **4.24x-43.44x** faster than dequant+`repeat_kv`+SDPA on `qwen0.5b` (`14/2/64`, **71.9% KV VRAM saved**) and **9.06x-379.14x** faster on `llama8b` (`32/8/128`, **73.4% KV VRAM saved**) across `B=1..8, L=128..2048`.
- **End-to-end `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_all=True`, RTX 4060, `max_cache_len=2048`)**:
  - `B=1, kv_cache_dtype="int4"`: **47.92 -> 114.47 tok/s (2.39x)** vs Dequant+SDPA INT4 (`116.62 tok/s` FP16) at **71.88% less KV VRAM** (`6.75 MiB` vs `24.00 MiB`).
  - `B=4, kv_cache_dtype="int4"`: **153.28 -> 426.62 tok/s (2.78x)** vs Dequant+SDPA INT4 (`431.35 tok/s` FP16) at **71.88% less KV VRAM** (`27.00 MiB` vs `96.00 MiB`).

```bash
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --fuse-all --kv-cache-dtype int4 --max-cache-len 2048
w4a16-bench --preset llama8b --batch 1,4,8 --int4-flash-decode --seq-lens 128,512,1024,2048
```

## What's new in v2.1.0 (Native On-the-Fly INT8 KV Flash-Decode + Batched `B > 1` Flash-Decode)

- **Native On-the-Fly INT8/UINT8 KV Flash-Decode (`triton_int8_flash_decode_attn`)**: Pure-Triton single-stage + deterministic Split-KV decode attention that reads quantized `int8`/`uint8` KV tensors and dequantizes inside SRAM registers during online FP32 softmax — **zero FP16 KV cache materialization in HBM** (`torch.library.custom_op` + `opcheck` PASS), paired with a fused single-launch `T=1` KV quantize-and-scatter kernel in `Int8StaticLayer`.
  - **RTX 4060 (`w4a16-bench --int8-flash-decode`, `max_len=2048`)**: **4.08×–31.38×** faster than dequant+`repeat_kv`+SDPA on `qwen0.5b` (`14/2/64`, **46.9% KV VRAM saved**) and **6.12×–138.44×** faster on `llama8b` (`32/8/128`, **48.4% KV VRAM saved**) across `B=1..8, L=128..2048`.
- **Batched `B > 1` Zero-Copy Flash-Decode (`CUDAGraphDecoder` & `w4a16-serve`)**: Both `triton_flash_decode_attn` and `triton_int8_flash_decode_attn` now accept optional additive `attn_mask` tensors, unlocking zero-copy FP16 and native INT8 Flash-Decode for batched `B > 1` decode (left-padded prompts and continuous-batching `prefill_slot`).
  - **End-to-end `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_all=True`, RTX 4060, 64 greedy tokens)**:
    - `B=1, max_cache_len=2048, kv_cache_dtype="int8"`: **64/64 exact match**, **58.20 → 116.22 tok/s (2.00×)** — matching FP16 (`116.67 tok/s`) at **46.9% less KV VRAM** (`12.75 MB` vs `24.00 MB`).
    - `B=4, max_cache_len=2048, kv_cache_dtype="fp16"`: **256/256 (64/64 per slot) exact match**, **263.63 → 434.32 tok/s (1.65×)**.
    - `B=4, max_cache_len=2048, kv_cache_dtype="int8"`: **206.57 → 435.74 tok/s (2.11×)** at **46.9% less KV VRAM** (`51.00 MB` vs `96.00 MB`).

## What's new in v2.0.0 (Zero-Copy GQA Triton Flash-Decode Attention + `w4a16-serve --fuse-all`)

- **Pure-Triton Zero-Copy GQA Flash-Decode Attention (`triton_flash_decode_attn`)**: CUDA-Graph-safe online-softmax decode attention kernel (single-stage + deterministic SM-aware Split-KV for long contexts) reading static `[B, H_kv, max_len, D]` KV caches directly via `q_head // (H_q // H_kv)` with **zero `repeat_kv` HBM copy** and dynamic in-place GPU `cache_lens` (`torch.library.custom_op` + `opcheck` PASS).
  - Verified on RTX 4060 (`fp16`, `max_len=2048` static cache vs PyTorch `repeat_kv + SDPA`): **4.17×–8.14×** (`qwen0.5b`, `B=1`) up to **39.47×** (`B=8, L=128`); **5.04×–18.71×** (`llama8b`, `B=1`) up to **112.93×** (`B=8, L=128`).
- **`CUDAGraphDecoder` Flash-Decode & `w4a16-serve --fuse-all`**: Automatically accelerates `B=1` static KV decode (`use_flash_decode=True`, works with both `fp16` and `int8` KV caches) and adds `--fuse-all` to `w4a16-serve` plus `--flash-decode --seq-lens` to `w4a16-bench`.
- **End-to-end `Qwen2.5-0.5B-Instruct` on RTX 4060** (`fuse_all=True`, 64 greedy tokens): **64/64 exact greedy match**, keeping CUDA-Graph throughput flat at **~118.5 tok/s** across cache sizes: **112.46 → 118.57 tok/s (1.05×)** at `max_cache_len=256`, **81.09 → 118.53 tok/s (1.46×)** at `1024`, and **62.11 → 118.45 tok/s (1.91×)** at `2048`.

```bash
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --fuse-all --max-cache-len 2048
w4a16-bench --preset llama8b --batch 1,4,8 --flash-decode --seq-lens 128,512,1024,2048
```

## What's new in v1.9.0 (Fused Triton `RoPE` + `Residual+RMSNorm` + `fuse_all=True`)

- **Pure-Triton Fused `RoPE` (`triton_rotary_emb`, `fuse_rope=True`)**: Single-launch CUDA-Graph-safe Triton kernel applying half-rotated RoPE to both Q and K simultaneously (GQA, `fp16`/`bf16`, `torch.library.custom_op` + `opcheck` PASS). On RTX 4060 (`fp16`): **3.67×–4.00×** faster than PyTorch on `qwen0.5b` (`14/2/64`, `9.2 µs`) and **3.90×–4.22×** on `llama8b` (`32/8/128`, `9.2–10.2 µs`).
- **Pure-Triton Fused `Residual + RMSNorm` (`triton_add_rms_norm`, `fuse_residual_rmsnorm=True`)**: Single-pass CUDA-Graph-safe Triton kernel computing `updated_residual = x + residual` and `rms_norm(updated_residual, weight, eps)` in one launch (`0 / 17,920` bit-exact parity on both outputs, `opcheck` PASS). On RTX 4060 (`fp16`): **3.79×–4.11×** faster than unfused PyTorch on `H=896` (`9.2–9.7 µs`) and **3.60×–4.00×** on `H=4096` (`10.2 µs`).
- **One-flag `fuse_all=True` & `w4a16-bench` CLI**: Enables all 5 fusions (`SwiGLU + QKV + RMSNorm + RoPE + Residual+RMSNorm`) in one flag and adds `--rope` / `--add-rmsnorm` to `w4a16-bench`.
- **End-to-end `Qwen2.5-0.5B-Instruct` on RTX 4060** (`fuse_all=True`): **64/64 exact greedy match**, eager **28.06 → 40.26 tok/s (1.43×)**, CUDA-Graph **78.73 → 112.45 tok/s (1.43×)**.

```python
from w4a16_triton import quantize_model_w4a16

model, report = quantize_model_w4a16(model, group_size=128, fuse_all=True)
```

## What's new in v1.8.0 (Fused `W4A16QKV` + Pure-Triton `RMSNorm`)

- **Fused `W4A16QKV` (`fuse_qkv=True`)**: Packs `q_proj`, `k_proj`, and `v_proj` into one contiguous W4A16 projection (GQA + optional per-projection biases + zero-copy `torch.split` + checkpoint save/reload). On RTX 4060 (`fp16`): **1.70×–2.04×** vs 3× separate `W4A16Linear` on `qwen0.5b` (`896→896+128+128`) and **1.87×–2.42×** on `llama8b` (`4096→4096+1024+1024`, **2.54×–2.98×** vs dense eager).
- **Pure-Triton `RMSNorm` (`triton_rms_norm`, `W4A16RMSNorm`, `fuse_rmsnorm=True`)**: Single-pass CUDA-Graph-safe Triton kernel registered via `torch.library.custom_op` (`opcheck` PASS, bit-exact `0/17,920` diff vs `Qwen2RMSNorm`). On RTX 4060 (`fp16`): **3.78×–4.11×** faster than PyTorch on `H=896` (`9.2 µs`) and **3.30×–4.76×** faster on `H=4096` (`9.2–10.8 µs`).
- **End-to-end `Qwen2.5-0.5B-Instruct` on RTX 4060** (`fuse_swiglu=True, fuse_qkv=True, fuse_rmsnorm=True`): **64/64 exact greedy match**, eager **30.05 → 39.75 tok/s (1.32×)**, CUDA-Graph **80.86 → 111.73 tok/s (1.38×)**.
- **`w4a16-bench` CLI**: Added `--qkv` and `--rmsnorm` benchmark modes.

```python
from w4a16_triton import quantize_model_w4a16

model, report = quantize_model_w4a16(
    model, group_size=128, fuse_swiglu=True, fuse_qkv=True, fuse_rmsnorm=True
)
```

## v1.7.0: Tensor-Core Tiled W4A16 GEMM (`M > 16`) & Fused `W4A16SwiGLU` MLP

v1.7.0 closes the `M > 16` prefill / speculative-verification / high-concurrency gap and adds a fused SwiGLU MLP front-end:

- **Tensor-Core Tiled W4A16 GEMM (`_w4a16_gemm_tiled_kernel`, `17 <= M <= 512`)**: unpacks INT4 weights on the fly in registers directly to `x.dtype` (`fp16`/`bf16`) and accumulates via `tl.dot(..., out_dtype=tl.float32)` with L2-swizzled `GROUP_SIZE_M=8` tiling — **without materializing the full `[K, N]` dense weight tensor in HBM**. Deterministic, AWQ `input_scale`-aware, and CUDA-Graph safe.
- **Fused `W4A16SwiGLU` MLP module & `quantize_model_w4a16(..., fuse_swiglu=True)`**: packs `gate_proj` + `up_proj` into a single contiguous `[K//8, 2 * N_inter]` W4A16 weight so forward reads `x` once, executes one W4A16 projection, and computes `F.silu(gate) * up`. `fuse_swiglu=True` automatically fuses standard Hugging Face Llama/Qwen2/Mistral MLP blocks while keeping `down_proj` as `W4A16Linear` (100% compatible with `torch.compile`, CUDA Graphs, and `StaticCache`).
- **`w4a16-bench` CLI upgrades**: reports the active kernel `Mode` (`gemv1` / `dot` / `tiled_gemm` / `dequant_cublas`) across `--batch 1,4,8,16,32,64` and adds `--swiglu` to benchmark fused `W4A16SwiGLU` vs separate `gate_proj + up_proj + SiLU`.

### v1.7.0 Verified RTX 4060 Results (`fp16`, `group_size=128`)

**Tensor-Core Tiled W4A16 GEMM (`M=32, 64, 128`) vs old dequant+`F.linear` fallback & eager dense:**

| Shape (`K×N`) | `M` | Tiled GEMM (µs / peak extra VRAM) | Old Dequant Fallback (µs / peak VRAM) | vs Old Fallback | Eager Dense (µs) | vs Eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama8b gate_up` (`4096×14336`) | 32 | **243.7 µs** (`0.9 MB`) | 1172.5 µs (`112.9 MB`) | **4.81×** | 514.6 µs | **2.11×** |
| `llama8b gate_up` (`4096×14336`) | 64 | **444.4 µs** (`1.8 MB`) | 1217.5 µs (`113.8 MB`) | **2.74×** | 568.3 µs | **1.28×** |
| `llama8b gate_up` (`4096×14336`) | 128 | **828.4 µs** (`3.5 MB`) | 1265.2 µs (`115.5 MB`) | **1.53×** | 676.9 µs | 0.82× |
| `llama8b down_proj` (`14336×4096`) | 32 | **353.3 µs** (`0.2 MB`) | 1176.1 µs (`112.2 MB`) | **3.33×** | 529.4 µs | **1.50×** |
| `llama8b down_proj` (`14336×4096`) | 64 | **645.1 µs** (`0.5 MB`) | 1165.3 µs (`112.5 MB`) | **1.81×** | 546.8 µs | 0.85× |
| `llama8b down_proj` (`14336×4096`) | 128 | **944.1 µs** (`1.0 MB`) | 1288.2 µs (`113.0 MB`) | **1.36×** | 674.8 µs | 0.71× |
| `qwen7b gate_up` (`3584×18944`) | 32 | **290.8 µs** (`1.2 MB`) | 1393.7 µs (`130.7 MB`) | **4.79×** | 624.6 µs | **2.15×** |
| `qwen7b gate_up` (`3584×18944`) | 64 | **527.4 µs** (`2.3 MB`) | 1432.6 µs (`131.8 MB`) | **2.72×** | 674.8 µs | **1.28×** |
| `qwen7b gate_up` (`3584×18944`) | 128 | **932.9 µs** (`4.6 MB`) | 1500.2 µs (`134.1 MB`) | **1.61×** | 772.1 µs | 0.83× |
| `qwen0.5b gate_up` (`896×4864`) | 32 | **32.8 µs** (`0.3 MB`) | 63.5 µs (`8.6 MB`) | **1.94×** | 54.3 µs | **1.66×** |

**Fused `W4A16SwiGLU` microbenchmark & `Qwen/Qwen2.5-0.5B-Instruct` E2E (RTX 4060, `fp16`):**

| MLP (`K -> N_inter`) | `M=1` Fused vs Separate / Eager | `M=8` Fused vs Separate / Eager | `M=32` Fused vs Separate / Eager |
| --- | --- | --- | --- |
| `qwen0.5b` (`896 -> 4864`) | **46.1 µs** (**1.27×** sep / **2.43×** eager) | **55.3 µs** (**1.19×** sep / **1.96×** eager) | **72.7 µs** (**1.04×** sep / **1.48×** eager) |
| `llama8b` (`4096 -> 14336`) | **287.2 µs** (**1.04×** sep / **3.28×** eager) | **365.1 µs** (**1.05×** sep / **2.70×** eager) | **473.1 µs** (**1.05×** sep / **2.15×** eager) |
| `qwen7b` (`3584 -> 18944`) | **324.6 µs** (**1.05×** sep / **3.32×** eager) | **407.6 µs** (**1.12×** sep / **2.79×** eager) | **532.5 µs** (**1.10×** sep / **2.32×** eager) |

- **`Qwen/Qwen2.5-0.5B-Instruct` E2E** (`fuse_swiglu=True`, 24 MLP blocks fused, 64-token greedy decode): **64/64 exact token match** in both eager and `CUDAGraphDecoder`; eager throughput **28.22 → 30.02 tok/s (+6.4%)**, CUDA-Graph **78.70 → 79.15 tok/s**.

```python
from w4a16_triton import quantize_model_w4a16, W4A16SwiGLU
model, report = quantize_model_w4a16(model, group_size=128, fuse_swiglu=True)
```

```bash
w4a16-bench --preset qwen0.5b --batch 1,4,8,16,32,64 --swiglu
```

## v1.6.1: Data-Driven Split-K Auto Heuristic & Fused Single-Pass Reduction Kernel

v1.6.1 refines the Split-K decode path using the H100 SXM5 and A100 SXM4 `v1.6.0` benchmark matrix:

- **Calibrated `choose_split_k("auto")`**: on high-SM GPUs (`sm_count >= 64`: H100, A100, L40S, RTX 4090), `"auto"` now picks `split_k=8` for all tall-`K` / 70B shapes (`K >= 8192`, including `llama70b` and 7B/8B `down_proj`, capturing **1.15×–2.45×** over `split_k=1`), `split_k=4` for wide-`N` batched MLP (`M >= 2`, `N >= 14336`, `K >= 3584`), and `split_k=1` for small projections (`q_proj`, `k_proj`, `M=1` `gate_up`) to eliminate two-stage overhead regressions. Consumer GPUs (`sm_count < 64`: RTX 4060, RTX 3060) stay at `split_k=1`.
- **Fused Triton Split-K reduction (`_w4a16_splitk_reduce_kernel`)**: replaces `workspace.sum(dim=0).to(dtype)` with a single deterministic, CUDA-Graph-safe Triton kernel that unrolls `SPLIT_K` FP32 partial loads in fixed order and stores directly to `fp16`/`bf16` output — cutting end-to-end `split_k=4/8` latency by **25–28 µs** on RTX 4060 (**up to 1.34× faster** than `v1.6.0`), paired with decode plan caching (`_DECODE_PLAN_CACHE`) to minimize Python dispatch overhead.

## v1.6.0: High-SM Deterministic Split-K Decode Kernel & Cross-Architecture Multi-GPU Benchmark Matrix

v1.6.0 introduces a **deterministic, CUDA-Graph-safe two-stage Split-K W4A16 decode path** (`_w4a16_gemv1_splitk_kernel` for `M=1` and `_w4a16_dot_splitk_kernel` for `2 <= M <= 16`) with an **SM-aware adaptive heuristic (`choose_split_k`)**, an expanded `sm_80` / `sm_89` / `sm_90` autotune config space (`BLOCK_N in {32, 64, 128}`, `num_warps in {4, 8}`, `num_stages in {2, 3, 4}`), and `--split-k auto|1|2|4|8` in `w4a16-bench`.

- **Deterministic & CUDA-Graph safe**: Instead of `tl.atomic_add` contention on a zeroed output buffer, each K-slice processes contiguous, quantization-group-aligned chunks of `K` and writes FP32 partial sums to a reusable `[SPLIT_K, M, N]` workspace buffer reduced via `sum(dim=0).to(out_dtype)` (with per-capture allocations inside `torch.cuda.is_current_stream_capturing()`). Bit-exact across repeated runs for both `fp16` and `bf16`.
- **Zero regression on consumer GPUs**: `choose_split_k(..., split_k="auto")` checks `cdiv(N, BLOCK_N)` against `2 * sm_count`; on consumer GPUs like RTX 4060 (24 SMs) and RTX 3060 (28 SMs) where `N >= 4096` already saturates SMs, it keeps `split_k=1` (avoiding reduction overhead), while on high-SM data-center GPUs (H100 132 SMs, A100 108 SMs, L40S 142 SMs, RTX 4090 128 SMs) it automatically picks `split_k in {2, 4, 8}` so `cdiv(N, BLOCK_N) * split_k` fills SMs while keeping at least 2 full quantization groups per slice.
- **Direct CLI & API control**: Pass `split_k="auto" | 1 | 2 | 4 | 8` to `W4A16Linear`, `W4A16Linear.from_linear`, `w4a16_linear_triton`, `w4a16_linear_op`, or `w4a16-bench --split-k`.

```bash
# Compare split_k=1 vs SM-aware auto vs explicit split_k=4/8 on high-SM GPUs
w4a16-bench --preset llama8b --dtype bf16 --batch 1,4,8 --split-k auto --compare-compile
w4a16-bench --preset llama8b --dtype bf16 --batch 1,4,8 --split-k 4
```

### v1.6.0 Split-K Re-Benchmark on H100 SXM5 & A100 SXM4 (`bf16`, `M=1`)

Latency in µs (lower is better), measured with `w4a16-triton==1.6.0`; dimensions are `K×N`. Before: `split_k=1`; after: `auto` and `split_k=8`. Raw data: [`v1.6.0-h100-sxm5.json`](benchmarks/results/v1.6.0-h100-sxm5.json) and [`v1.6.0-a100-sxm4.json`](benchmarks/results/v1.6.0-a100-sxm4.json).

| GPU | Shape (`K×N`) | `eager` | `split_k=1` (before) | `auto` (resolved `sk`) | `split_k=8` |
| --- | --- | ---: | ---: | ---: | ---: |
| **H100 SXM5** | `llama70b` (`8192×28672`) | 172.1 | 160.2 (1.07× eager) | 159.6 (1.07× eager) · sk=1 | 139.2 (1.22× eager) · **1.15×** vs `split_k=1` |
| **H100 SXM5** | `llama70b` (`28672×8192`) | 175.3 | 356.4 (0.49× eager) | 157.1 (1.12× eager) · sk=4 | 145.6 (1.20× eager) · **2.45×** vs `split_k=1` |
| **H100 SXM5** | `llama8b` `down_proj` (`14336×4096`) | 54.6 | 197.9 (0.28× eager) | 106.5 (0.52× eager) · sk=8 | 98.4 (0.55× eager) · **2.01×** vs `split_k=1` |
| **H100 SXM5** | `qwen7b` `down_proj` (`18944×3584`) | 60.2 | 216.2 (0.28× eager) | 112.9 (0.54× eager) · sk=4 | 92.8 (0.65× eager) · **2.33×** vs `split_k=1` |
| **A100 SXM4** | `llama70b` (`8192×28672`) | 306.7 | 302.1 (1.02× eager) | 304.1 (1.01× eager) · sk=1 | 257.0 (1.19× eager) · **1.18×** vs `split_k=1` |
| **A100 SXM4** | `llama70b` (`28672×8192`) | 325.6 | 550.9 (0.59× eager) | 426.0 (0.76× eager) · sk=2 | 255.0 (1.28× eager) · **2.16×** vs `split_k=1` |
| **A100 SXM4** | `llama8b` `down_proj` (`14336×4096`) | 105.0 | 340.0 (0.31× eager) | 186.4 (0.56× eager) · sk=4 | 172.0 (0.61× eager) · **1.98×** vs `split_k=1` |
| **A100 SXM4** | `qwen7b` `down_proj` (`18944×3584`) | 124.9 | 360.4 (0.35× eager) | 251.4 (0.50× eager) · sk=2 | 171.0 (0.74× eager) · **2.11×** vs `split_k=1` |

Each mode ran separately and remeasured eager; the `eager` column shows the baseline from the `split_k=1` run, while each cell's speedup over eager uses the eager latency measured in that same mode's run.

- **Gains and correctness**: `split_k=8` delivers **1.98×–2.45×** over `split_k=1` on the tall-K projections shown above (`K > N`), reaching **1.20×–1.22× eager** on H100 and **1.19×–1.28× eager** on A100 for both 70B shapes. The wider 70B `8192×28672` shape gains less (1.15×–1.18×). All parity checks produced finite and deterministic outputs: **48/48** on each GPU.
- **Next targets for v1.6.1/v1.7.0**: (1) Refine the `auto` heuristic to avoid splitting small `q_proj`/`k_proj` matrices, where `auto` increased latency by 6.7%–37.9% over `split_k=1` across the 7B/8B `bf16`, `M=1` cases, and to pick `split_k=8` on 70B shapes. (2) Reduce two-stage launch overhead on 7B/8B shapes: even with `split_k=8`, the 7B/8B `down_proj` cases above reach only 0.55×–0.74× of eager speed.

### Cross-Architecture Multi-GPU Benchmark Matrix (v1.5.0 Verified)

All 4 data-center / workstation cloud runs were verified with `w4a16-triton==1.5.0` (12/12 accuracy checks finite, zero NaNs: `fp16 max_abs_diff <= 0.0078125`, `bf16 max_abs_diff <= 0.0625`). Full JSON bundles are committed under [`benchmarks/results/`](benchmarks/results/). Key `bf16`, `M=1` decode numbers:

| GPU (Arch / VRAM / SMs) | `llama8b` `gate_up` (`4096×14336`) | `qwen7b` `gate_up` (`3584×18944`) | `llama70b` `8192×28672` | Raw JSON / Notes |
| --- | --- | --- | --- | --- |
| **L40S** (`sm_89`, 48 GB, 142 SMs) | **97.3 µs** · 321.0 GB/s · **1.76×** eager / **5.82×** compile | **97.3 µs** · 371.2 GB/s · **2.00×** eager (`M=8` **2.03×**) | — | [`v1.5.0-l40s.json`](benchmarks/results/v1.5.0-l40s.json) |
| **H100 SXM5** (`sm_90`, 80 GB, 132 SMs) | 84.2 µs · 370.9 GB/s · 0.60× eager / **2.27×** compile | 83.0 µs · 435.3 GB/s · 0.73× eager | **156.5 µs** · **798.0 GB/s** · **1.14×** eager / **3.98×** compile | [`v1.5.0-h100-sxm5.json`](benchmarks/results/v1.5.0-h100-sxm5.json) |
| **A100 SXM4** (`sm_80`, 80 GB, 108 SMs) | 144.4 µs · 216.3 GB/s · 0.70× eager / **2.31×** compile | 152.6 µs · 236.7 GB/s · 0.75× eager | **244.2 µs** · **511.2 GB/s** · **1.24×** eager / **4.06×** compile | [`v1.5.0-a100-sxm4.json`](benchmarks/results/v1.5.0-a100-sxm4.json) |
| **RTX 4090** (`sm_89`, 24 GB, 128 SMs) | 158.7 µs · 196.8 GB/s · 0.99× eager / **3.08×** compile | **155.6 µs** · 232.0 GB/s · **1.14×** eager (`M=8` **1.18×**) | — | [`v1.5.0-rtx4090.json`](benchmarks/results/v1.5.0-rtx4090.json) |
| **RTX 4060** (`sm_89`, 8 GB, 24 SMs, Linux) | **147.5 µs** · **211.8 GB/s** · **3.19×** eager (`v1.6.0`) | `qwen0.5b` continuous batch **107.25 tok/s** (**1.99×** serial) | — | [`bench_v150_continuous_batch.json`](bench_v150_continuous_batch.json) |
| **RTX 3060** (`sm_86`, 12 GB, 28 SMs, Windows) | **196.6 µs** · 159 GB/s · **2.04×** bf16 / **2.07×** fp16 | — | — | Verified with `triton-windows` |
| **GeForce 940MX** (`sm_50`, 2 GB) | Unsupported (`sm_70+` required by Triton) | — | — | Compatibility floor verified |

**Why v1.6.0 adds SM-aware Split-K**: On consumer/mid-bandwidth GPUs (RTX 3060, RTX 4060, L40S), `v1.5.0` already delivered **1.7×–3.1×** decode speedups over dense eager. On ultra-high-bandwidth, high-SM data-center GPUs (H100 132 SMs, A100 108 SMs), `v1.5.0` beat dense eager on 70B shapes (**1.14×–1.24×**) and beat `torch.compile` by **~4×**, but 7B/8B shapes launched too few `N`-blocks (`cdiv(N, BLOCK_N)` = 32–224 CTAs) with `atomic_add` contention. `v1.6.0`'s deterministic two-stage Split-K and `sm_80`/`sm_89`/`sm_90` tile selection directly address this high-SM occupancy bottleneck while preserving zero-regression performance on RTX 4060 (`llama8b gate_up M=1`: `151.6 µs` → `147.5 µs`, `3.19×` vs eager; `qwen0.5b gate_up M=1`: `29.7 µs` → `28.7 µs`, `1.89×` vs eager).

## v1.5.0: Iteration-level continuous batching, `json_schema` structured outputs, `n > 1`, and production server hardening

v1.5.0 upgrades `w4a16-serve` from static micro-batching to **iteration-level continuous batching (dynamic slot refill)** so short requests no longer wait behind long ones, adds OpenAI `json_schema` structured outputs and `n > 1` multi-choice generation, and hardens the server with `--api-key` auth, mid-stream SSE disconnect cancellation, and `--request-timeout-s`.

```bash
# Install or upgrade from PyPI:
pip install -U w4a16-triton

# Serve with iteration-level continuous batching, INT8 KV cache, Bearer auth, and timeout:
PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
  w4a16-serve --checkpoint org/model-awq --dtype bf16 --kv-cache-dtype int8 \
  --max-batch-size 4 --api-key "$W4A16_API_KEY" --request-timeout-s 60 --port 8000
```

- **Iteration-level continuous batching (`CUDAGraphDecoder.prefill_slot`)**: whenever any slot finishes (EOS, `max_tokens`, stop sequence, balanced JSON, or client disconnect), queued requests are immediately prefilled into the freed slot's slice of the batched `StaticCache` or `Int8StaticCache` and resume lockstep CUDA-Graph decoding without disturbing active slots.
- **Structured Outputs (`json_schema`) & Multi-Choice (`n = 1..8`)**: supports `response_format: {"type": "json_schema", "json_schema": {...}}` with early balanced-JSON stopping and pure-Python `validate_json_schema()`, plus concurrent `n > 1` fan-out (JSON and multiplexed SSE with `include_usage`).
- **Production hardening**: constant-time `--api-key` (`Authorization: Bearer`, `GET /health` exempt), immediate slot release on SSE client disconnect (`w4a16_cancelled_requests_total`), `--request-timeout-s`, and `w4a16_slot_refills_total` in `/metrics` and `/metrics/prometheus`.

### Verified RTX 4060 results (`Qwen/Qwen2.5-0.5B-Instruct`, `g=128`, `bf16` + `int8` KV, `B=4`, `bench_v150_continuous_batch.json`)

8 concurrent mixed-length requests (4 short `max_tokens=16` + 4 long `max_tokens=96`, greedy):

| mode | wall time | aggregate throughput | short p50 latency | `slot_refills_total` |
| --- | ---: | ---: | ---: | ---: |
| Serial (`B=1`) | 7.61 s | 54.00 tok/s | 201.7 ms | 0 |
| Static micro-batch (`B=4`, `--no-continuous-batching`) | 4.79 s | 86.63 tok/s (1.60x) | 1530.8 ms | 0 |
| **Continuous batch (`B=4`, v1.5.0 default)** | **3.83 s** | **107.25 tok/s (1.99x / +23.8% vs static)** | **515.6 ms (-66.3% vs static)** | **4** |

- **Exact greedy parity (`fp16`, `B=1` vs Continuous `B=4`, `slot_refills_total=4`)**: **8/8** exact match.
- **Live E2E**: `--api-key` (`200`/`401`/`200`), `json_schema` (`{"city": "Tokyo", "country": "Japan"}`, 0 schema errors), `n=3` multi-choice, mid-stream SSE disconnect cancellation (`cancelled_requests_total: 0 -> 1`, `active_requests: 0`), and Prometheus counters verified.
- **Regressions**: **96/96** CPU unit tests (7 `PYTHONHASHSEED` values), `check_fused.py` **64/64 PASS**, `test_checkpoint.py` **`ALL_OK True`**.

## v1.4.0: OpenAI API parity (`logprobs`, `stream_options`, penalties), Prometheus metrics, and HF Hub checkpoint auto-loading

v1.4.0 brings `w4a16-serve` to full OpenAI client parity across both `B=1` serial and `B>1` dynamic micro-batching (JSON and SSE), adds Prometheus metrics scraping, and lets `from_checkpoint()` / `w4a16-serve --checkpoint` load pre-quantized W4A16, AutoAWQ, and GPTQ checkpoints directly by HuggingFace Hub repo ID.

```bash
# Install from PyPI:
pip install w4a16-triton

# Load a quantized checkpoint directly by HuggingFace Hub repo ID (with optional --revision):
PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
  w4a16-serve --checkpoint org/model-awq --revision main --dtype bf16 --kv-cache-dtype int8 --max-batch-size 4 --port 8000

# Scrape Prometheus metrics alongside JSON /metrics:
curl http://127.0.0.1:8000/metrics/prometheus
```

- **OpenAI `stream_options: {"include_usage": true}`**: emits the final usage SSE chunk (`choices: []`, `usage: {prompt_tokens, completion_tokens, total_tokens}`) right before `data: [DONE]` on `/v1/chat/completions` and `/v1/completions`.
- **OpenAI `presence_penalty` & `frequency_penalty`** (`-2.0` to `2.0`): exact per-generated-token logit penalties in `sample_next_token()`, `CUDAGraphDecoder.stream_generate()`, and batched `w4a16-serve` with strict per-slot isolation.
- **OpenAI `logprobs` & `top_logprobs` (`0..20`)**: standard `choices[0].logprobs.content` (chat JSON & SSE) and `{tokens, token_logprobs, top_logprobs}` (completions JSON & SSE), with zero overhead when disabled.
- **Prometheus endpoint (`GET /metrics/prometheus`)**: exposes `w4a16_requests_total`, `w4a16_prompt_tokens_total`, `w4a16_completion_tokens_total`, `w4a16_active_requests`, `w4a16_batches_total`, `w4a16_batch_size_avg`, `w4a16_prefix_cache_hits_total`, `w4a16_prefix_cache_misses_total`, `w4a16_gpu_memory_allocated_bytes`, and `w4a16_model_info`.
- **HF Hub Repo-ID auto-loading**: `from_checkpoint("org/repo", revision=...)` and `w4a16-serve --checkpoint org/repo --revision ...` resolve Hub checkpoints via `huggingface_hub.snapshot_download` and respect `HF_HUB_OFFLINE`.

### Verified RTX 4060 results (`Qwen/Qwen2.5-0.5B-Instruct`, `g=128`, `bf16` + `int8` KV, `B=4`, `bench_v140_openai_parity.json`)

| check | result |
| --- | --- |
| SSE `stream_options.include_usage` | **PASS** (`choices: []` final usage chunk verified before `[DONE]`) |
| `logprobs: true, top_logprobs: 3` (JSON + SSE) | **PASS** (7/7 tokens, all finite `<= 0`, sorted descending, exact greedy top-1 match) |
| `presence_penalty=1.0, frequency_penalty=0.5` | **PASS** (repetition reduced `48 -> 13` occurrences, unique word ratio `0.021 -> 0.732`, 0 NaN) |
| `logprobs` throughput (`max_tokens=64`) | `logprobs=False`: **51.23 tok/s** (zero overhead); `logprobs=True, top_logprobs=5`: **45.55 tok/s** |
| `GET /metrics/prometheus` | **PASS** (HTTP 200 `text/plain; version=0.0.4`, live counters & `512.03 MB` GPU memory) |
| Regressions | **92/92** CPU tests (7 `PYTHONHASHSEED` values), `check_fused.py` **64/64**, `test_checkpoint.py` **`ALL_OK True`** |

## v1.3.0: `w4a16-bench` CLI, end-to-end `bfloat16`, batched INT8 KV serving, and PyPI Trusted Publishing

v1.3.0 ships a one-command GPU benchmark CLI (`w4a16-bench`), full end-to-end `bfloat16` support across kernels, checkpoints, and `w4a16-serve`, verified batched INT8 KV-cache serving, and PyPI-ready packaging with OIDC Trusted Publishing.

```bash
# Install from PyPI (once published) or directly from GitHub Releases wheel:
pip install w4a16-triton

# One-command GPU benchmark in FP16 or BF16:
w4a16-bench --preset qwen0.5b --batch 1,4,8 --dtype fp16
w4a16-bench --preset qwen0.5b --batch 1,4,8 --dtype bf16 --json bench_bf16.json

# Serve in bfloat16 with batched INT8 KV cache:
PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
  w4a16-serve --checkpoint ./qwen05b-w4a16 --dtype bf16 --kv-cache-dtype int8 --max-batch-size 4 --port 8000
```

- **`w4a16-bench`**: supports `--preset qwen0.5b|qwen7b|llama8b|custom`, `--shapes KxN,...`, `--batch`, `--dtype fp16|bf16`, `--group-size`, `--warmup`, `--iters`, `--compare-compile`, and `--json`.
- **End-to-end `bfloat16`**: `W4A16Linear`, `Int8StaticCache`, `CUDAGraphDecoder`, `from_checkpoint()` (native, AutoAWQ, and GPTQ including `desc_act=True`), and `w4a16-serve --dtype bf16` all run natively in `torch.bfloat16`. `GET /health` and `GET /metrics` report `dtype`.
- **PyPI packaging & OIDC**: `ci.yml` runs `twine check dist/*` on every push, and `release.yml` includes an OIDC Trusted Publishing `publish-pypi` job (enabled via repository variable `PYPI_PUBLISH_ENABLED=true` or manual `workflow_dispatch` with `publish_pypi=true`).

### Verified RTX 4060 results (Qwen/Qwen2.5-0.5B-Instruct, g=128, `bench_v130_bf16_cli.json`)

**`w4a16-bench --preset qwen0.5b --batch 1,4,8` (`M=1` highlights):**

| projection (`KxN`) | `fp16` W4A16 (us) | `fp16` vs eager | `bf16` W4A16 (us) | `bf16` vs eager |
| --- | --- | --- | --- | --- |
| `q_proj` (`896x896`) | 17.4 | 1.41x | 16.4 | 1.25x |
| `gate_up` (`896x4864`) | 23.0 (101.0 GB/s) | **2.36x** | 28.7 (81.2 GB/s) | **1.89x** |
| `down_proj` (`4864x896`) | 41.0 | 1.23x | 36.4 (64.0 GB/s) | **1.38x** |

**End-to-end `bfloat16` `from_checkpoint()`:** 168/168 `W4A16Linear` layers loaded in `bfloat16`, 0 leftover meta tensors, peak load VRAM `647.29 MB` (`2.605 s`), `0.0` max dequantized weight diff, `0` NaN logits, and `19/19` greedy decode match.

**Concurrent HTTP serving with INT8 KV cache (`--max-batch-size 4 --kv-cache-dtype int8`, 4 concurrent `/v1/chat/completions`, `max_tokens=64`, 2 SSE + 2 JSON, shared GPU):**

| dtype | `B=1` serial | `B=4` batched | speedup | avg client TTFT | peak VRAM |
| --- | --- | --- | --- | --- | --- |
| `fp16` + INT8 KV | 7.63 tok/s (21.89 s) | **18.69 tok/s (8.08 s)** | **2.45x** | -58.4% | 946.37 MB (-30.8% vs FP16 KV) |
| `bf16` + INT8 KV | 7.35 tok/s (21.63 s) | **18.69 tok/s (8.08 s)** | **2.54x** | -53.6% | 873.09 MB (-36.2% vs FP16 KV) |

Regression checks: 86 CPU tests passed across 7 `PYTHONHASHSEED` values, `check_fused.py` passed 64/64, and `test_checkpoint.py` reported `ALL_OK True`.

## v1.2.0: Dynamic concurrent micro-batching and GPTQ `desc_act=True`

v1.2.0 adds concurrent request micro-batching to `w4a16-serve` (`--max-batch-size`, `--batch-wait-ms`) and native support for GPTQ `desc_act=True` (`g_idx` activation-order) checkpoints.

```bash
# Serve up to 4 concurrent requests in a single captured B=4 CUDA Graph.
PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
  w4a16-serve --checkpoint ./qwen05b-w4a16 --max-batch-size 4 --batch-wait-ms 10 --port 8000
```

- Heterogeneous prompt lengths are left-padded with 4D causal/pad attention masks and per-slot RoPE `position_ids` inside the captured `B = max_batch_size` CUDA Graph.
- Each slot supports independent `temperature`, `top_k`, `top_p`, `repetition_penalty`, `max_tokens`, `stop` sequences, `tools` / `tool_calls`, `json_object`, and SSE streaming with immediate per-slot completion. Seeded requests (`seed`) are isolated onto the deterministic `SPLIT_K=1` path.
- `GET /metrics` exposes `max_batch_size`, `batches_total`, `avg_batch_size`, and `active_requests`.
- `from_checkpoint()` and `from_gptq_checkpoint()` now load 4-bit GPTQ `desc_act=True` checkpoints directly by reordering packed weights by `argsort(g_idx)` and storing an optional CUDA-Graph-safe `in_perm` buffer on `W4A16Linear` (zero overhead when `desc_act=False`).

### Verified RTX 4060 results (Qwen/Qwen2.5-0.5B-Instruct, g=128, `bench_v120_batch_serve.json`)

**Concurrent HTTP serving (4 simultaneous `/v1/chat/completions` requests, `max_tokens=64`, 2 SSE + 2 JSON, heterogeneous prompts):**

| mode | wall time | aggregate throughput | avg client TTFT | peak VRAM | greedy text match vs B=1 |
| --- | --- | --- | --- | --- | --- |
| `--max-batch-size 1` (serial) | 2.724 s | 56.53 tok/s | 1,577.65 ms | 1,351.66 MB | baseline |
| `--max-batch-size 4` (batched) | 1.420 s | **108.46 tok/s (1.92x)** | **518.03 ms (-67.2%)** | 1,367.91 MB | **4/4 exact** |

**GPTQ `desc_act=True` (shuffled `g_idx`, 168 layers):** peak load VRAM `756.80 MB` (-37.2% vs `1,204.70 MB` FP16 load+quantize), `0.0` max dequantized weight diff, `0` leftover meta tensors, `32/32` greedy decode match. Regression checks: 81 CPU tests passed, `check_fused.py` passed 64/64, and `test_checkpoint.py` reported `ALL_OK True`.

## v1.1.0: Native AutoAWQ and GPTQ checkpoint loading

v1.1.0 loads Hugging Face AutoAWQ (4-bit GEMM) and GPTQ (4-bit, `desc_act=False`) safetensors checkpoints directly into `W4A16Linear`. `from_checkpoint()` detects the format (`w4a16`, `awq`, or `gptq`), builds the model on the meta device, and repacks the INT4 weights, so the dense FP16 weights are never materialized. Single-file and sharded (`model.safetensors.index.json`) checkpoints are supported. `w4a16-serve --checkpoint` accepts the same directories.

```python
import w4a16_triton as W

# Auto-detects AutoAWQ, GPTQ, or a native w4a16 checkpoint.
model = W.from_checkpoint("./Qwen2.5-0.5B-Instruct-AWQ", device="cuda")

# Or select the format explicitly.
model = W.from_awq_checkpoint("./Qwen2.5-0.5B-Instruct-AWQ", device="cuda")
model = W.from_gptq_checkpoint("./Qwen2.5-0.5B-Instruct-GPTQ", device="cuda")
```

```bash
PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
  w4a16-serve --checkpoint ./Qwen2.5-0.5B-Instruct-AWQ --port 8000
```

Limits: 4-bit only; AutoAWQ `version="gemm"` only (GPTQ `desc_act=True` added in v1.2.0). Group size must be divisible by 8.

### Verified RTX 4060 results (Qwen/Qwen2.5-0.5B-Instruct exported as AutoAWQ and GPTQ, g=128, `bench_v110_awq_gptq.json`)

| checkpoint | detected | peak VRAM | vs `from_pretrained()` + quantize (1,204.70 MB) | reload s | W4A16 layers | leftover meta | weight max diff | greedy 32-token match | prefill logits max diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AutoAWQ | `awq` | 451.77 MB | -752.93 MB (-62.5%) | 3.413 | 168 | 0 | 0.0 | 32/32 | 0.189453 |
| GPTQ | `gptq` | 451.77 MB | -752.93 MB (-62.5%) | 1.657 | 168 | 0 | 0.0 | 32/32 | 0.189453 |

The logits difference is measured against a dense FP16 Hugging Face model holding the same dequantized weights. It comes from FP16 accumulation order and fused-bias rounding in `nn.Linear`; the loaded INT4 weights themselves match the reference exactly. `w4a16-serve --checkpoint <awq_dir>` returned `/health` with `status: ok` and `checkpoint_format: awq`, answered `/v1/chat/completions`, and reported `loaded_from_checkpoint: true` and `checkpoint_format: awq` on `/metrics`. Regression checks: 74 CPU tests passed, `check_fused.py` passed 64/64, and `test_checkpoint.py` reported `ALL_OK True`.

## v1.0.0: Reproducible sampling, repetition penalty, checkpoint serving, and /metrics

v1.0.0 is the first stable release. `CUDAGraphDecoder.generate` / `stream_generate` and `sample_next_token` accept `seed` and `repetition_penalty`. A `seed` creates a local `torch.Generator`, so it does not change the global RNG. Seeded sampling also disables prefix reuse and uses eager `SPLIT_K=1` decode, because split-K atomic reductions and INT8 prefix reuse otherwise changed repeated samples. `repetition_penalty` uses the Hugging Face / Keskar rule on tokens from the prompt and the generated output.

`w4a16-serve` accepts the same `seed` and `repetition_penalty` fields on `POST /v1/chat/completions` and `POST /v1/completions`, and exposes `GET /metrics`.

### Quickstart

```bash
pip install "w4a16-triton[safetensors,transformers] @ git+https://github.com/SCDO-MEL/triton-w4a16-decode.git"

# Quantize once and save packed weights, config.json, and the tokenizer.
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --save-checkpoint ./qwen05b-w4a16

# Start from the packed checkpoint. Dense FP16 weights are not materialized on the GPU.
PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
  w4a16-serve --checkpoint ./qwen05b-w4a16 --port 8000
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"temperature":0.8,"top_p":0.9,"seed":42,"repetition_penalty":1.1}'

curl http://127.0.0.1:8000/metrics
```

### Feature summary

- Fused W4A16 Triton decode, AWQ input scaling, and packed checkpoints.
- `CUDAGraphDecoder` with streaming sampling, prefix KV-cache reuse, and CUDA-Graph chunked prefill.
- Optional INT8 static KV cache.
- OpenAI-compatible `w4a16-serve`: chat and text completions, SSE, stop sequences, tools, JSON mode, `seed`, `repetition_penalty`, checkpoint loading, and `/metrics`.

## v0.9.0: CUDA-Graph Chunked Prefill, OpenAI Tool Calling & JSON Mode

v0.9.0 adds an optional CUDA-Graphed short-suffix prefill to CUDAGraphDecoder (B=1). prefill_chunk_size=32 (the default) captures fixed-shape prefill graphs for 32, 16, 8, 4 and 2 tokens that share the decode graph's memory pool and the same static KV cache; prefill_chunk_size=0 or None keeps the v0.8.0 eager prefill. For a suffix that can be covered by at most two captured graph replays (including the existing 1-token decode graph), the suffix is replayed through those graphs; otherwise, and for long cold prefills, the eager path is used. Prefix KV-cache reuse, stale-tail zeroing, fp16 StaticCache and int8 Int8StaticCache all work unchanged.

~~~python
decoder = CUDAGraphDecoder(model, batch_size=1, max_cache_len=2048, prefill_chunk_size=32)
logits = decoder.prefill(turn2_ids, reuse_prefix=True)
~~~

w4a16-serve enables prefill_chunk_size=32 by default (--prefill-chunk-size 0 disables it) and adds OpenAI tools / tool_choice ("auto", "none", "required", or a named function) to POST /v1/chat/completions. Tool definitions are passed to tokenizer.apply_chat_template(..., tools=tools), with a system-prompt fallback when a tokenizer does not accept tools. Qwen2.5/Hermes-style <tool_call> blocks are returned as message.tool_calls (id "call_...", type "function", arguments as a JSON string) with finish_reason "tool_calls", for stream: false and as delta.tool_calls for stream: true. Malformed tool-call text is returned as normal assistant content. response_format {"type": "json_object"} asks for a single JSON object and strips markdown fences or surrounding text when a valid object can be extracted.

### Verified RTX 4060 CUDA-Graph Prefill TTFT (Qwen/Qwen2.5-0.5B-Instruct, w4a16 g=128, bench_v090_cg_prefill.json)

Median prefill() time over 9 runs. Warm turns reuse the system prompt and prefill a 32-token or 4-token suffix.

| KV cache | System prompt | Case | Eager TTFT (ms) | CUDA-Graph TTFT (ms) | Speedup |
| --- | ---: | --- | ---: | ---: | ---: |
| fp16 | 256 | cold | 45.65 | 45.68 | 1.00x |
| fp16 | 256 | warm +32 | 38.59 | 21.37 | 1.81x |
| fp16 | 256 | warm +4 | 38.83 | 16.94 | 2.29x |
| fp16 | 512 | warm +32 | 38.65 | 21.36 | 1.81x |
| fp16 | 512 | warm +4 | 38.87 | 16.96 | 2.29x |
| fp16 | 1024 | cold | 120.46 | 120.45 | 1.00x |
| fp16 | 1024 | warm +32 | 38.66 | 21.37 | 1.81x |
| fp16 | 1024 | warm +4 | 38.86 | 17.04 | 2.28x |
| int8-asym | 256 | warm +32 | 50.10 | 25.06 | 2.00x |
| int8-asym | 256 | warm +4 | 50.09 | 20.87 | 2.40x |
| int8-asym | 512 | warm +32 | 50.00 | 25.13 | 1.99x |
| int8-asym | 512 | warm +4 | 50.08 | 20.82 | 2.41x |
| int8-asym | 1024 | cold | 125.30 | 125.27 | 1.00x |
| int8-asym | 1024 | warm +32 | 49.93 | 25.23 | 1.98x |
| int8-asym | 1024 | warm +4 | 50.13 | 20.87 | 2.40x |

Exactness: warm CUDA-Graph or eager prefix-reuse prefill vs cold eager prefill matched 32/32 greedy tokens for grow (200 -> 260), shrink (300 -> 272, 256 shared), identical prompts, and divergence after 150 shared tokens, for both fp16 and int8-asym. Logits max_diff was 0.016-0.036 (fp16) and 0.051-0.285 (int8-asym), from fp16 kernel-shape rounding on a shorter suffix.

Capture and memory: the extra prefill graphs share the decode graph pool. Decoder peak allocation was 43.1 MB eager vs 35.4 MB with chunked graphs (fp16) and 18.4 MB vs 27.3 MB (int8-asym); capture time was 1.38 s vs 0.98 s (fp16) and 0.25 s vs 1.18 s (int8-asym), with the first decoder also paying one-time kernel startup.

Live w4a16-serve multi-turn /v1/chat/completions (about 1100-token system prompt): int8-asym warm HTTP TTFT 52.62 ms with chunked prefill vs 60.34 ms eager on the turn whose suffix fit two graph replays; later turns with a 14-token suffix stayed on eager prefill (about 60 ms both). fp16 warm HTTP TTFT was 47.42-49.00 ms with chunked prefill vs 48.74-49.05 ms eager. Tool calls returned get_weather with arguments {"city": "Sydney"} and finish_reason "tool_calls" for stream: false and stream: true, including a named tool_choice; tool_choice "none" returned plain text. response_format json_object returned valid JSON such as {"name": "Sydney", "population": 3000000} for both streaming and non-streaming requests.

## v0.8.0: Multi-Turn Prefix KV-Cache Reuse, Stop Sequences & /v1/completions

v0.8.0 adds **prefix KV-cache reuse** to CUDAGraphDecoder: with reuse_prefix=True (B=1), the longest common prefix between the tokens already in the static KV cache and the new prompt is kept, the cache is rewound to that prefix, and only the new suffix is prefilled (at least one token is always recomputed so the last-token logits are fresh). KV entries at positions >= prompt_len are zeroed on reuse, so a longer previous turn can never leak stale keys/values into attention (verified with a shorter-turn-after-longer-turn case and by poisoning the stale tail). Works with both fp16 StaticCache and int8 Int8StaticCache.

w4a16-serve now reuses prefixes across requests by default (disable with --no-prefix-cache), reports usage.prompt_tokens_details.cached_tokens, supports OpenAI-style stop (string or list) for stream: false and stream: true (streaming holds back up to max(len(stop)) - 1 characters so a stop sequence split across chunks is never sent), and adds POST /v1/completions.

```python
out = decoder.generate(turn2_ids, 64, reuse_prefix=True)
print(decoder.last_cached_tokens)  # prompt tokens reused from the previous turn
```

### Verified RTX 4060 Prefix-Cache TTFT (Qwen/Qwen2.5-0.5B-Instruct, w4a16 g=128, bench_v080_prefix_cache.json)

System prompt of 256 / 512 / 1024 tokens + 32-token new user turn; median prefill TTFT over 10 runs.

| KV cache | System prompt | Reused tokens | Cold TTFT (ms) | Warm TTFT (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 | 256 | 256 | 45.74 | 39.84 | 1.15x |
| fp16 | 512 | 512 | 68.16 | 39.71 | 1.72x |
| fp16 | 1024 | 1024 | 120.59 | 42.02 | 2.87x |
| int8-asym | 256 | 256 | 52.95 | 51.22 | 1.03x |
| int8-asym | 512 | 512 | 72.61 | 52.24 | 1.39x |
| int8-asym | 1024 | 1024 | 125.50 | 52.30 | 2.40x |

Exactness: warm prefix-reuse prefill vs cold full prefill gives 32/32 greedy token matches in every case, including turn 1 = 300 tokens followed by turn 2 = 272 tokens (256 shared + 16 new), and a divergence after 150 shared tokens. Logits max_diff is 0.024-0.055 (fp16) and 0.047-0.289 (int8-asym); this is fp16 kernel-shape rounding from running a shorter suffix, not stale-cache leakage (poisoning the stale tail leaves the warm logits unchanged).

Live w4a16-serve (int8-asym): multi-turn /v1/chat/completions turn 2 reused 516-530 of 531 prompt tokens, HTTP TTFT 58.6-76.2 ms warm vs 97.4-99.4 ms cold, identical output text. Stop sequences were trimmed identically for stream: false and stream: true with finish_reason "stop"; /v1/completions streaming and non-streaming outputs matched byte for byte.

## v0.7.0: High-Accuracy Asymmetric / Groupwise `Int8StaticCache` & OpenAI-Compatible `w4a16-serve`

v0.7.0 upgrades `Int8StaticCache` with **asymmetric affine INT8** (`kv_quant_mode="asymmetric"`, default) and optional **head-dim groupwise quantization** (`kv_group_size=16`/`32`) backed by bit-exact fused Triton dequant kernels (`max_diff = 0.0`), and ships a zero-extra-dependency OpenAI-compatible local streaming server (`w4a16-serve`).

### One-Liner Local Server (`w4a16-serve`)

```bash
w4a16-serve --model Qwen/Qwen2.5-0.5B-Instruct --group-size 128 --kv-cache-dtype int8 --kv-quant-mode asymmetric --port 8000
```

Query `/health`, `/v1/models`, or stream `/v1/chat/completions` with `curl` or any OpenAI SDK:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "What is INT4 weight quantization for LLMs?"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "stream": true
  }'
```

### Verified RTX 4060 Results (`Qwen/Qwen2.5-0.5B-Instruct`, `w4a16 g=128`, `bench_v070_kv_server.json`)

- **Triton KV dequant kernels**: `max_diff = 0.0` vs FP32 reference across `D=64/128`, `g=None/32`, symmetric & asymmetric.
- **Live HTTP + SSE server (`w4a16-serve`, `127.0.0.1`)**: `/health` and `/v1/models` return `200 OK`; `/v1/chat/completions` (`stream: true`) streams 33 OpenAI SSE chunks + `data: [DONE]` at **52.7 ms HTTP TTFT** and **46.7 tok/s** (37 prompt / 31 completion tokens), byte-for-byte identical to `stream: false`.
- **KV cache accuracy & throughput** (224-token PPL after 32-token prefill; speed/VRAM at `L=2048, P=256`):

| KV Mode | 224-tok PPL (vs fp16) | Teacher-Forced Top-1 | KV VRAM @ B=8, L=2048 | Peak VRAM @ B=8 | Decode @ B=1 / B=4 / B=8 (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp16` | 34.23 (+0.00) | 100.0% (224/224) | 192.0 MB | 857.7 MB | 65.8 / 239.8 / 476.0 |
| `int8-sym` (v0.6.0) | 34.86 (+0.63) | 89.7% (201/224) | 99.0 MB (-48.4%) | 773.6 MB | 59.9 / 198.3 / 355.4 |
| `int8-asym` (default) | **34.01 (-0.22)** | 85.7% (192/224) | 102.0 MB (-46.9%) | 792.9 MB | 57.4 / 192.2 / 346.0 |
| `int8-sym-g16` | **34.17 (-0.06)** | **92.9% (208/224)** | 108.0 MB (-43.8%) | 790.7 MB | 54.4 / 147.6 / 219.8 |
| `int8-asym-g32` | 35.12 (+0.89) | 87.5% (196/224) | 108.0 MB (-43.8%) | 807.0 MB | 55.8 / 172.9 / 289.0 |

*Tip:* Use `kv_quant_mode="asymmetric"` for lowest PPL and ~47% KV savings at near-`int8-sym` speed (`346 tok/s` @ B=8), or `kv_quant_mode="symmetric", kv_group_size=16` for highest top-1 token fidelity (`92.9%`) on models with per-channel key outliers.

## Summary of the current release: v0.5.0

v0.5.0 adds `CUDAGraphDecoder` (drop-in `transformers.StaticCache` + `torch.cuda.CUDAGraph` single-token decode runner) and a single-pass fused Triton `fast_dequant` kernel for eager prefill (~6x-10x faster dequant, bit-exact `max_diff = 0.0`). Both work directly on eager `W4A16Linear` models with ~0.24-0.26 s capture time and zero `torch.compile` startup wait.

- **Qwen2.5-1.5B-Instruct (RTX 4060, ~2.4 GB free VRAM):** `w4a16-triton` AWQ g=128 + `CUDAGraphDecoder` reaches **53.3 / 169.2 / 304.1 tok/s** end-to-end (**57.8 / 196.0 / 387.2 tok/s** pure decode) at B=1 / B=4 / B=8 — jumping from 41.2 tok/s (v0.4.0 compiled) to match `bitsandbytes` NF4 at B=1 e2e (53.4 tok/s) and beat it on B=1 pure decode (56.3 tok/s), while beating both `bitsandbytes` NF4 and `TorchAO` int4 at B=4/8 e2e and B=8 pure decode with the lowest peak VRAM (1481.8 MB vs 1524.6 / 1651.0 MB) and 100% greedy token match.
- **Qwen2.5-0.5B-Instruct:** `w4a16-triton` AWQ g=128 + `CUDAGraphDecoder` reaches **93.3 / 320.3 / 599.1 tok/s** end-to-end (**102.3 / 353.7 / 700.0 tok/s** pure decode) — 1.94x faster than v0.4.0 compiled at B=1, 1.29x faster than dense `fp16` at B=1, and fastest overall end-to-end at B=4 and B=8 with 100% greedy token match.
- **Verification:** `check_fused.py` passed 64/64 correctness cases and all 4 `torch.library.opcheck` checks, `test_checkpoint.py` passed on Qwen2.5-0.5B, and `torch._dynamo.explain` confirmed 0 graph breaks.

## v0.6.0: Streaming / Sampling CUDAGraphDecoder, logits_to_keep=1 Prefill & Int8StaticCache

v0.6.0 extends CUDAGraphDecoder with a production streaming/sampling API, cuts long-prompt prefill peak VRAM via logits_to_keep=1, and adds a CUDA-Graph-compatible Int8StaticCache (kv_cache_dtype=int8) that halves KV-cache memory at long context.

`python
import torch
from w4a16_triton import CUDAGraphDecoder

with CUDAGraphDecoder(model, batch_size=1, max_cache_len=2048, kv_cache_dtype=int8) as dec:
    for token_id in dec.stream_generate(
        input_ids,
        max_new_tokens=64,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        eos_token_id=tokenizer.eos_token_id,
    ):
        print(tokenizer.decode([token_id]), end=", flush=True)
`

### Verified RTX 4060 Results (Qwen/Qwen2.5-0.5B-Instruct, w4a16 g=128, `bench_v060_kv_stream.json`)

- **Streaming & sampling regression**: `b1_greedy_exact, `b1_stream_exact, `b1_sampling_reproducible, `b1_sampling_diverse, `b1`/`b4` eos_token_id early-stop, int8_stream_exact, and int8_sampling_passed all passed.
- **Prefill logits_to_keep=1**: reduced B=4, L=2048, P=512 peak VRAM from 1,819.6 MB to **727.9 MB** (`fp16`) / **689.5 MB** (int8), unlocking B=8, L=2048 and B=4, L=4096 within ~2.4 GB free VRAM.
- **Int8StaticCache (dequant max_diff = 0.0)**: cuts KV-cache buffers by **48.4%** (192.0 -> 99.0 MB at B=8, L=2048 and B=4, L=4096), with 128-token PPL 28.99 -> 30.23 (+1.24) and teacher-forced top-1 match 87.5%-90.6% (trading ~10-25% decode throughput for lower VRAM on memory-bound long-context batches):

| Config (B, max_cache_len, prompt_len) | `fp16` KV (MB) | int8 KV (MB) | `fp16` Peak (MB) | int8 Peak (MB) | `fp16` Decode (tok/s) | int8 Decode (tok/s) | Teacher-Forced Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B=1, L=256, P=32 | 3.0 | 1.55 (-48.3%) | 519.2 | 525.9 | 101.0 | 88.4 | 90.6% |
| B=4, L=256, P=32 | 12.0 | 6.19 (-48.4%) | 549.0 | 551.3 | 351.8 | 303.0 | 90.6% |
| B=1, L=2048, P=512 | 24.0 | 12.38 (-48.4%) | 585.1 | 581.6 | 66.0 | 59.7 | 87.5% |
| B=4, L=2048, P=512 | 96.0 | 49.50 (-48.4%) | 727.9 | 689.5 | 239.8 | 198.3 | 90.6% |
| B=8, L=2048, P=512 | 192.0 | 99.00 (-48.4%) | 910.3 | 825.5 | 476.4 | 354.9 | 90.6% |
| B=4, L=4096, P=512 | 192.0 | 99.00 (-48.4%) | 856.8 | 771.5 | 176.0 | 142.5 | 90.6% |

## v0.5.0: StaticCache + CUDA Graph decode and fused Triton prefill dequant

Data: `bench_v050_cudagraph.json`, script: `bench_cudagraph.py`. RTX 4060 8 GB (~2.4 GB free VRAM), PyTorch 2.9.1+cu128, Triton 3.5.1, transformers 5.27.1, bitsandbytes 0.51.0, TorchAO 0.15.0. One isolated process per variant, prompt length 64, 32 greedy generated tokens, median of 3 runs after 2 warmups.

**Usage:**

```python
# Set before importing torch (Triton 3.5.1 cannot capture cudaMallocAsync pointers):
#   PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native
import w4a16_triton as W

with W.CUDAGraphDecoder(model, batch_size=1, max_cache_len=256) as dec:
    generated = dec.generate_greedy(prompt_ids, max_new_tokens=32)
```

### v0.5.0: Qwen2.5-1.5B-Instruct (same `CUDAGraphDecoder`, zero `torch.compile`)

Dense `fp16` (2944.4 MB) does not fit in the ~2.4 GB free VRAM. End-to-end (`e2e`) includes the 64-token prefill + 31 graphed decode steps; `pure dec` measures the 31 graphed decode steps only.

| variant | dtype | weight MB | peak MB (B=8) | cap (s) | B=1 e2e / dec (tok/s) | B=4 e2e / dec (tok/s) | B=8 e2e / dec (tok/s) | greedy match |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **w4a16 AWQ g=128** | float16 | **1110.2** | **1481.8** | 0.25 | **53.3 / 57.8** | **169.2** / 196.0 | **304.1 / 387.2** | 100% |
| **w4a16 AWQ g=64** | float16 | 1149.2 | 1520.9 | 0.26 | 47.3 / 50.7 | 161.8 / 185.7 | 291.0 / 366.9 | 100% |
| bnb NF4 | float16 | 1148.3 | 1524.6 | 0.26 | **53.4** / 56.3 | 112.7 / 122.6 | 202.6 / 232.2 | 100% |
| TorchAO int4 g=128 | bfloat16 | 1271.0 | 1651.0 | 0.26 | 51.1 / **58.8** | 140.5 / **220.1** | 188.0 / 367.5 | 100% |

### v0.5.0: Qwen2.5-0.5B-Instruct (same `CUDAGraphDecoder`, zero `torch.compile`)

| variant | dtype | weight MB | peak MB (B=8) | cap (s) | B=1 e2e / dec (tok/s) | B=4 e2e / dec (tok/s) | B=8 e2e / dec (tok/s) | greedy match |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 (dense) | float16 | 942.3 | 1305.1 | 0.20 | 72.4 / 74.3 | 281.9 / 299.9 | 528.8 / 594.5 | 100% |
| **w4a16 AWQ g=128** | float16 | **441.6** | **792.0** | 0.24 | 93.3 / 102.3 | **320.3** / 353.7 | **599.1** / 700.0 | 100% |
| **w4a16 AWQ g=64** | float16 | 452.2 | 802.6 | 0.24 | 83.0 / 89.7 | 306.7 / 336.8 | 571.9 / 666.4 | 100% |
| bnb NF4 | float16 | 451.8 | 805.2 | 0.23 | 99.3 / 108.1 | 250.0 / 268.6 | 413.0 / 453.3 | 100% |
| TorchAO int4 g=128 | bfloat16 | 462.2 | 823.5 | 0.23 | **103.2 / 113.8** | 315.5 / **409.9** | 480.5 / **734.7** | 31%* |

*\*TorchAO uses `bfloat16`; the 0.1875 step-1 logit difference between eager `DynamicCache` and `StaticCache` SDPA paths flipped a greedy tie-break at token 10 on this prompt. All `float16` variants matched 100% across all batch sizes.*

### Honest tradeoffs in v0.5.0

- **Allocator requirement:** Triton 3.5.1's driver rejects `cudaMallocAsync` virtual pointers during CUDA graph capture (`ValueError: Pointer argument (at 0) cannot be accessed from Triton`). `CUDAGraphDecoder` detects `cudaMallocAsync` on `W4A16Linear` models and raises an actionable `RuntimeError` instructing users to set `PYTORCH_ALLOC_CONF=backend:native`.
- **Where baselines still lead:** On the tiny 0.5B model at B=1, `bnb` NF4 (99.3 / 108.1 tok/s) and `TorchAO` (103.2 / 113.8 tok/s) remain 6%-11% faster than `w4a16` AWQ g=128 (93.3 / 102.3 tok/s). On pure graphed decode (excluding prefill), `TorchAO` C++ tinygemm leads on 0.5B B=4/8 (409.9 / 734.7 tok/s) and 1.5B B=4 (220.1 vs 196.0 tok/s), while `w4a16` leads on 1.5B B=8 pure decode (387.2 vs 367.5 tok/s) and all 1.5B/0.5B B=4/8 end-to-end timings.
- **Static batch/cache shape:** Like all CUDA Graph runners, `CUDAGraphDecoder` is captured for a fixed `batch_size` and `max_cache_len`.

## Summary of v0.4.0

v0.4.0 adds a grouped small-batch decode kernel and single-launch paths for small matrices. On the Llama-3-8B 32-layer projection stack at M=4 and M=8, AWQ fused latency drops from 43.73-45.81 ms to 28.05-28.25 ms. Compiled Qwen2.5-0.5B-Instruct decoding is 21.6%-30.6% faster than in v0.3.0, while eager Qwen2.5-1.5B-Instruct decoding shows no meaningful improvement.

v0.4.0 verification: `check_fused.py` passed 64/64 correctness cases and all `torch.library.opcheck` checks. All three cases of `test_checkpoint.py` passed after moving the logit conversion to CPU: the original test first ran out of GPU memory during the initial reference logits computation in case 1. All checkpoint assertions are unchanged.

## v0.4.0: small-batch and small-matrix decode

Data: `bench_v040_synth.json`, `bench_v040_qwen05b.json`, `bench_v040_qwen1p5b.json`. RTX 4060 8 GB, shared with another process (about 2.4 GB free), PyTorch 2.9.1+cu128, Triton 3.5.1, bitsandbytes 0.51.0, TorchAO 0.15.0. The previous version is v0.3.0.

For 2 <= M <= 16, the new grouped `tl.dot` kernel aligns K tiles with quantization groups and loads each scale and zero once per output column per tile. For K <= 2048 it writes the output directly in a single launch. For larger K, split-K partial sums are combined with fp32 `atomic_add`, removing the separate reduction kernel. M=1 on small matrices (K <= 2048) also uses a single launch. The M > 1 path still uses `tl.dot` with a 16-row tile, and the split-K path still needs a buffer initialization and a final cast.

### v0.4.0: Llama-3-8B projection shapes, 32-layer stack

Same shapes and method as the later section 'Comparison against bitsandbytes and TorchAO'. Times in ms, lower is better. All baseline columns are from the same v0.4.0 run; previous columns are from v0.3.0.

The initial fp16 M=4 `4096x14336` measurement was inconsistent with the other rows (RTN 0.2632 ms, AWQ 0.2698 ms, both slower than the corresponding M=8 row). The tables use a recheck of that row for every variant; the initial values remain in `bench_v040_synth.json`. Without the recheck, the fp16 M=4 stack would be 31.62 ms (RTN), 32.15 ms (AWQ), 79.36 ms (bnb NF4) and 78.87 ms (bnb NF4 dq).

**float16**, ms:

| M | dense | v0.3.0 RTN | v0.4.0 RTN | v0.3.0 AWQ fused | v0.4.0 AWQ fused | bnb NF4 | bnb NF4 dq |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58.33 | 22.71 | 22.81 | 22.25 | 22.22 | 22.81 | 22.38 |
| 4 | 65.86 | 43.65 | 27.82 | 43.73 | 28.05 | 76.94 | 75.66 |
| 8 | 67.04 | 45.29 | 27.92 | 45.61 | 28.21 | 78.61 | 77.40 |

**bfloat16**, ms:

| M | dense | v0.3.0 RTN | v0.4.0 RTN | v0.3.0 AWQ fused | v0.4.0 AWQ fused | bnb NF4 | TorchAO int4 g128 | TorchAO int4 g128 compiled |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58.39 | 22.35 | 22.38 | 22.33 | 22.22 | 22.87 | 23.10 | 20.51 |
| 4 | 66.09 | 43.58 | 27.79 | 43.79 | 28.11 | 76.74 | 23.40 | 20.77 |
| 8 | 67.76 | 45.47 | 27.92 | 45.81 | 28.25 | 78.58 | 27.69 | 25.03 |

At M=4 and M=8, v0.4.0 is 1.56x-1.63x faster than v0.3.0 on this stack, and AWQ fused is 2.73x-2.79x faster than bitsandbytes NF4 in the same run. M=1 is essentially unchanged. TorchAO is still faster on bf16 at M=4 and M=8 in both eager and compiled form, although the gap at M=8 to eager TorchAO is now small (28.25 vs 27.69 ms). bitsandbytes NF4 remains faster on the narrow `4096x1024` shape at M=1.

### v0.4.0: Qwen2.5-0.5B-Instruct

Same end-to-end method as below, one process per variant. Only the four AWQ variants were rerun; the dense, bitsandbytes and TorchAO rows are the unchanged measurements from the v0.3.0 comparison.

| variant | v0.3.0 tok/s B=1 / B=4 / B=8 | v0.4.0 tok/s B=1 / B=4 / B=8 | change B=1 / B=4 / B=8 |
|---|---:|---:|---:|
| w4a16 AWQ fused g=128 | 25.12 / 93.31 / 180.27 | 28.58 / 108.05 / 210.66 | +13.8% / +15.8% / +16.9% |
| w4a16 AWQ fused g=128 + fullgraph | 39.65 / 141.48 / 276.05 | 48.21 / 181.90 / 360.57 | +21.6% / +28.6% / +30.6% |
| w4a16 AWQ fused g=64 | 25.15 / 93.30 / 180.78 | 28.01 / 105.68 / 204.86 | +11.4% / +13.3% / +13.3% |
| w4a16 AWQ fused g=64 + fullgraph | 39.96 / 141.81 / 278.34 | 48.68 / 181.08 / 357.77 | +21.8% / +27.7% / +28.5% |

| variant | dtype | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | graph breaks | out-of-sample PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| w4a16 AWQ fused g=128 | float16 | 441.6 | 607.5 | 28.58 | 108.05 | 210.66 | 0 | 33.95 |
| w4a16 AWQ fused g=128 + fullgraph | float16 | 441.6 | 617.9 | 48.21 | 181.90 | 360.57 | 0 | 33.95 |
| w4a16 AWQ fused g=64 | float16 | 452.2 | 618.1 | 28.01 | 105.68 | 204.86 | 0 | 32.47 |
| w4a16 AWQ fused g=64 + fullgraph | float16 | 452.2 | 629.8 | 48.68 | 181.08 | 357.77 | 0 | 32.48 |
| fp16 | float16 | 942.3 | 1108.2 | 49.96 | 188.38 | 360.31 | 0 | 29.73 |
| bf16 | bfloat16 | 942.3 | 1108.2 | 49.42 | 187.07 | 358.52 | 0 | 29.76 |
| bnb NF4 | float16 | 451.8 | 617.7 | 36.03 | 142.23 | 258.14 | 0 | 31.83 |
| bnb NF4 + fullgraph | float16 | 451.8 | 628.1 | 65.11 | 237.33 | 385.84 | 0 | 31.83 |
| bnb NF4 dq | float16 | 436.0 | 601.9 | 35.64 | 139.93 | 245.45 | 0 | 31.91 |
| bnb NF4 dq + fullgraph | float16 | 436.0 | 612.4 | 62.05 | 241.09 | 382.89 | 0 | 31.89 |
| TorchAO int4 g=128 | bfloat16 | 462.2 | 627.1 | 29.67 | 112.77 | 209.42 | 0 | 35.95 |
| TorchAO int4 g=128 + fullgraph | bfloat16 | 462.2 | 633.1 | 87.58 | 277.64 | 442.80 | 0 | 36.01 |

Perplexity is unchanged within rounding. On this model, eager v0.4.0 AWQ g=128 is still slower than eager bitsandbytes NF4 at every batch size. Compared with eager TorchAO, B=1: 28.58 vs 29.67 tok/s; B=4: 108.05 vs 112.77 tok/s; B=8: 210.66 vs 209.42 tok/s. After compilation, bitsandbytes NF4 (65.1 / 237.3 / 385.8 tok/s) and TorchAO (87.6 / 277.6 / 442.8 tok/s) remain faster than w4a16 AWQ g=64 (48.7 / 181.1 / 357.8 tok/s). bitsandbytes NF4 also has the lowest perplexity among the 4-bit methods (31.83), followed by w4a16 AWQ g=64 (32.47). w4a16 AWQ g=64 has substantially lower perplexity than TorchAO (35.95).

### v0.4.0: Qwen2.5-1.5B-Instruct

Qwen/Qwen2.5-1.5B-Instruct, one variant per process. 196 linear layers quantized, tied lm_head left unquantized. Decode: prompt 64, 32 greedy steps with KV cache, median of 3. Perplexity on the fixed 644-token bench_real_model.PARAS sample. AWQ calibration on CPU with the 1,149-token bench_awq.CALIB_TEXTS, max_tokens=512. Graph breaks from torch._dynamo.explain on the eager model; compile rows use whole-model torch.compile(fullgraph=True). The fp16 model (2944.4 MB) did not fit in the free GPU memory; its perplexity is the earlier CPU measurement.

| variant | v0.3.0 tok/s B=1 / B=4 / B=8 | v0.4.0 tok/s B=1 / B=4 / B=8 | change B=1 / B=4 / B=8 |
|---|---:|---:|---:|
| w4a16 AWQ fused g=128 | 20.31 / 75.08 / 141.47 | 19.80 / 71.65 / 140.86 | -2.5% / -4.6% / -0.4% |
| w4a16 AWQ fused g=128 + fullgraph | 35.36 / 122.31 / 229.76 | 41.21 / 142.11 / 261.67 | +16.5% / +16.2% / +13.9% |
| w4a16 AWQ fused g=64 | 20.33 / 75.45 / 143.90 | 19.81 / 76.79 / 146.06 | -2.6% / +1.8% / +1.5% |
| w4a16 AWQ fused g=64 + fullgraph | 35.69 / 122.98 / 229.40 | 36.26 / 138.75 / 253.91 | +1.6% / +12.8% / +10.7% |

The previous 1.5B results are from the earlier `bench_qwen1p5b_results.json` run.

| variant | dtype | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | graph breaks | out-of-sample PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 (CPU reference, earlier run) | float16 | 2944.4 | n/a | n/a | n/a | n/a | n/a | 19.48 |
| w4a16 AWQ fused g=128 | float16 | 1110.2 | 1283.2 | 19.80 | 71.65 | 140.86 | 0 | 21.98 |
| w4a16 AWQ fused g=128 + fullgraph | float16 | 1110.2 | 1308.5 | 41.21 | 142.11 | 261.67 | 0 | 21.97 |
| w4a16 AWQ fused g=64 | float16 | 1149.2 | 1322.3 | 19.81 | 76.79 | 146.06 | 0 | 21.41 |
| w4a16 AWQ fused g=64 + fullgraph | float16 | 1149.2 | 1347.5 | 36.26 | 138.75 | 253.91 | 0 | 21.43 |
| bnb NF4 | float16 | 1148.3 | 1324.6 | 29.77 | 91.87 | 166.15 | 0 | 21.45 |
| bnb NF4 + fullgraph | float16 | 1148.3 | 1338.6 | 50.71 | 108.57 | 187.03 | 0 | 21.44 |
| TorchAO int4 g=128 | bfloat16 | 1271.0 | 1444.0 | 23.99 | 81.62 | 133.00 | 0 | OOM |
| TorchAO int4 g=128 + fullgraph | bfloat16 | 1271.0 | 1469.3 | 51.19 | 138.15 | 183.36 | 0 | OOM |

Both TorchAO 1.5B runs completed decoding but ran out of GPU memory in the perplexity evaluation: the forward pass fit, and converting the full-vocabulary logits to fp32 did not. A diagnostic showed that moving the logits to CPU before the conversion works, but no TorchAO 1.5B perplexity was measured. The first compiled attempts for bitsandbytes NF4 and TorchAO ended without recording a result or an error; the second attempts produced the rows above. bitsandbytes NF4 with double quantization was not measured on 1.5B.

Eager 1.5B throughput compared with the earlier run: g=128 is 2.5% slower at B=1, 4.6% slower at B=4, 0.4% slower at B=8; g=64 is 2.6% slower at B=1, 1.8% faster at B=4, 1.5% faster at B=8. At B=1, compiled throughput changed by +1.6% to +16.5%.

- w4a16 AWQ fused g=64 is slower at B=1, B=4, B=8 than bnb NF4.
- w4a16 AWQ fused g=64 is faster at B=8 and slower at B=1, B=4 than TorchAO int4 g=128.
- w4a16 AWQ fused g=64 + fullgraph is faster at B=4, B=8 and slower at B=1 than bnb NF4 + fullgraph.
- w4a16 AWQ fused g=64 + fullgraph is faster at B=4, B=8 and slower at B=1 than TorchAO int4 g=128 + fullgraph.
- Eager perplexity: w4a16 AWQ g=64 21.41, bitsandbytes NF4 21.45, w4a16 AWQ g=128 21.98, fp16 CPU 19.48. The difference between AWQ g=64 and bitsandbytes NF4 is very small (0.04), and the compiled results reverse it slightly (21.43 vs 21.44).
- Memory: w4a16 AWQ g=128 uses the least weight memory (1110.2 MB), bitsandbytes NF4 and w4a16 AWQ g=64 use 1148.3 and 1149.2 MB, and TorchAO uses 1271.0 MB.

### Remaining gaps after v0.4.0

- TorchAO's C++ tinygemm remains faster on the isolated bf16 Llama-3-8B stack at M=4 and M=8, especially when compiled.
- The M > 1 kernel still computes a 16-row `tl.dot` tile even when only 2 to 8 rows are valid.
- Compiled bitsandbytes and TorchAO decode Qwen2.5-0.5B faster than compiled w4a16. All compiled w4a16 0.5B variants remain slower than plain eager fp16 at B=1 and B=4 and only match it at B=8.
- bitsandbytes NF4 has lower perplexity on Qwen2.5-0.5B, and double-quantized NF4 is the smallest 0.5B model.
- Eager Qwen2.5-1.5B decoding did not improve meaningfully over the earlier run.
- On Qwen2.5-1.5B at B=1, compiled bitsandbytes NF4 (50.71 tok/s) and compiled TorchAO (51.19 tok/s) are faster than compiled w4a16 AWQ g=128 (41.21 tok/s) and g=64 (36.26 tok/s).

## Summary of earlier releases

- **M=1, 32-layer Llama-3-8B projection stack (sum of per-layer medians):** the grouped GEMV takes **21.86 ms**, versus **31.11 ms** for the previous kernel and **24.48 ms** for `torch.compile(mode="max-autotune-no-cudagraphs")`. The new kernel is **1.42×** faster than the previous one and **1.12×** faster than max-autotune on this sum. It still loses on the narrow shapes `4096×4096` (0.92×) and `4096×1024` (0.89×).
- **M=4 and M=8:** unchanged `tl.dot` split-K kernel. The earlier measurement found it **2.62×–3.41×** faster than max-autotune and **1.40×–1.72×** faster than native fp16 `F.linear` on the four main shapes.
- **Integration:** `w4a16_triton::linear` is a `torch.library.custom_op`. `torch.library.opcheck` passes all four checks, and a 4-layer stack compiles with `torch.compile(fullgraph=True)` with **0 graph breaks**. `Qwen/Qwen2.5-0.5B-Instruct` quantized with `quantize_model_w4a16` also traces with 0 graph breaks and compiles as a whole model with `fullgraph=True`.
- **Real model, end to end:** W4A16 cuts weight memory from **942 MB to 441 MB**, but decode is **slower** than fp16 on this small model (batch 1: 28.7 vs 56.7 tok/s eager; 43.2 tok/s with whole-model compile). Perplexity on a fixed 644-token English sample rises from **29.73 to 36.20**.
- **Whisper-tiny drop-in:** 64 linear layers quantized, weights **72.0 MB → 48.9 MB**, encoder hidden-state cosine **0.960** versus fp16, and the quantized forward is **slower** than fp16 (0.50× at batch 1, 0.86× at batch 8).

The GPU was shared with another workload during measurement, so absolute latencies are environment-dependent.

## M=1 kernel change

The previous M=1 GEMV dequantized every element, loading scales and zeros as `[BLOCK_K, BLOCK_N]` tensors and accumulating into a `[BLOCK_K, BLOCK_N]` buffer.

The new kernel aligns each K tile with the quantization group (`BLOCK_K` divides `group_size=128`), loads **one** scale and **one** zero per output column per tile, and uses the identity

`sum_k x_k (q_k - z) s = s (sum_k x_k q_k - z sum_k x_k)`.

It reduces `sum(x*q)` and `sum(x)` inside the tile, applies the scale and zero once, and accumulates into a compact `[BLOCK_N]` fp32 vector. Split-K = 4 adds more parallel programs for narrow outputs; partial sums are combined with fp32 `atomic_add` into a zeroed buffer, so there is no second reduction kernel. Weight loads use `eviction_policy="evict_first"` except on `4096×4096`, where a `BLOCK_N=64` tile without that hint was faster.

Eight hand-picked configurations were timed; the tuning run took 23 seconds. All configurations passed `torch.allclose` against the fp32 reference at `rtol=atol=2e-2`.

### M=1 results (fp16, median ms, cold-L2 weight rotation, 20 warmup + 100 timed iterations)

| K×N | previous kernel | grouped kernel | compile max-autotune-no-cudagraphs | native fp16 | grouped vs previous | grouped vs max-autotune |
|---|---:|---:|---:|---:|---:|---:|
| 4096×4096 | 0.0840 | 0.0635 | 0.0584 | 0.1454 | 1.32× | 0.92× |
| 4096×1024 | 0.0461 | 0.0358 | 0.0317 | 0.0481 | 1.29× | 0.89× |
| 4096×14336 | 0.2079 | 0.1526 | 0.1997 | 0.4690 | 1.36× | 1.31× |
| 14336×4096 | 0.2964 | 0.1792 | 0.1853 | 0.4700 | 1.65× | 1.03× |
| 3584×18944 | 0.2314 | 0.1710 | 0.2519 | 0.5407 | 1.35× | 1.47× |

| 32-layer Llama-3-8B projection stack, M=1 | ms |
|---|---:|
| previous kernel | 31.11 |
| grouped kernel | **21.86** |
| compile max-autotune-no-cudagraphs | 24.48 |
| native fp16 F.linear | 57.44 |

These totals sum independently measured projection latencies (Q, K, V, O, gate, up, down). They are not an end-to-end model run. Max absolute error of the grouped kernel versus the fp32 reference on these shapes is 0.0016–0.0039.

## Why `torch.compile(max-autotune)` loses fusion at M > 1

Small-batch decode is mostly limited by weight bandwidth. With group size 128, one 4-bit weight costs 4 bits plus a shared fp16 scale and zero point: about 4.5 bits per weight, versus 16 bits for fp16.

- **M=1:** Inductor generates one reduction kernel that unpacks and dequantizes weights and consumes them in registers.
- **M=4, 8:** Inductor writes the dequantized fp16 weights to memory and then calls cuBLAS. That extra write and read costs more traffic than native fp16 `F.linear`.

The M>1 kernel reads packed int32 words, unpacks and dequantizes in registers, multiplies with `tl.dot`, and accumulates in fp32 (`BLOCK_M=16, BLOCK_N=32, BLOCK_K=32`, split-K 4/8/16).

### Earlier M=4 / M=8 measurements

Median milliseconds, fp16, synthetic weights, weight rotation to reduce L2 reuse. See `bench_results.json`.

| M | K×N | compile max-autotune-no-cudagraphs | native fp16 F.linear | Triton W4A16 | vs max-autotune | vs native fp16 |
|---:|---|---:|---:|---:|---:|---:|
| 4 | 4096×4096 | 0.3215 | 0.1976 | 0.1147 | 2.80× | 1.72× |
| 8 | 4096×4096 | 0.3215 | 0.1987 | 0.1229 | 2.62× | 1.62× |
| 4 | 4096×14336 | 1.1346 | 0.5140 | 0.3400 | 3.34× | 1.51× |
| 8 | 4096×14336 | 1.1356 | 0.5151 | 0.3574 | 3.18× | 1.44× |
| 4 | 14336×4096 | 1.1244 | 0.5222 | 0.3338 | 3.37× | 1.56× |
| 8 | 14336×4096 | 1.1264 | 0.5652 | 0.3461 | 3.25× | 1.63× |
| 4 | 3584×18944 | 1.3189 | 0.5868 | 0.3871 | 3.41× | 1.52× |
| 8 | 3584×18944 | 1.3302 | 0.5888 | 0.4198 | 3.17× | 1.40× |

## Drop-in module and custom op

```python
import torch
from transformers import AutoModelForCausalLM
from w4a16_triton import quantize_model_w4a16, W4A16Linear

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float16).cuda().eval()
model, report = quantize_model_w4a16(model, group_size=128, skip_modules=("lm_head",))

with torch.inference_mode():
    compiled = torch.compile(model, fullgraph=True)
```

- `W4A16Linear.from_linear(nn.Linear, group_size=128)` returns `None` when `in_features` is not divisible by the group size.
- `forward` accepts `[..., K]` and returns `[..., N]`, and adds the bias when present.
- On CPU, without Triton, for non-fp16/bf16 inputs, or when the number of rows exceeds 16, the module dequantizes and calls `F.linear`.
- The custom op has no autograd formula. Run compiled models under `torch.inference_mode()` or `torch.no_grad()`; otherwise AOTAutograd tries to build a backward graph and fails.
- `quantize_model_w4a16` converts one layer at a time and returns the model plus a report of replaced and skipped layers.

`torch.library.opcheck` on `torch.ops.w4a16_triton.linear`: schema, autograd registration, fake tensor, and AOT dispatch dynamic all succeeded.

## Real-model end-to-end benchmark

`Qwen/Qwen2.5-0.5B-Instruct`, fp16, RTX 4060, Transformers 5.27.1. 168 linear layers were quantized; `lm_head` was skipped. Decode: prompt length 64, 32 greedy steps with KV cache. Perplexity: fixed built-in English sample, 644 scored tokens.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 942.3 | 1116.1 | 56.75 | 224.34 | 448.85 | 29.73 |
| W4A16Linear | 441.1 | 607.4 | 28.66 | 105.78 | 207.15 | 36.20 |
| W4A16Linear + torch.compile(fullgraph=True) | 441.1 | 613.4 | 43.18 | 156.62 | 305.69 | 36.21 |

Whole-model `fullgraph=True` succeeded. Compiling each `W4A16Linear.forward` separately hit Dynamo's recompile limit, because the bound `forward` is one code object shared by layers with different shapes and bias settings; that variant produced no timings.

On this 0.5B model the linear layers are small, so kernel launch and Python overhead dominate, and the eager W4A16 path is about half the fp16 decode throughput. The memory saving is real (2.14× for the whole model, including the fp16 embedding and LM head). Round-to-nearest INT4 raises perplexity by 6.47. The kernel speedups measured on large isolated projections do not carry over to end-to-end decode of this small model.

## Non-LLM demo: Whisper-tiny

`python demo_audio_vision.py` loads `openai/whisper-tiny`, quantizes its linear layers except `proj_out`, and compares a forward pass on random log-mel input `[B, 80, 3000]` with a 32-token teacher-forced decoder input.

| batch | fp16 ms | W4A16 ms | W4A16 / fp16 | logits cosine vs fp16 | logits argmax match |
|---:|---:|---:|---:|---:|---:|
| 1 | 6.41 | 12.89 | 0.50× | 0.948 | 0.594 |
| 4 | 27.44 | 32.65 | 0.84× | 0.895 | 0.305 |
| 8 | 54.57 | 63.56 | 0.86× | 0.887 | 0.414 |

- 64 `nn.Linear` layers quantized; `proj_out` skipped.
- Weight memory 72.02 MB → 48.89 MB (1.47×), because convolutions, embeddings, and `proj_out` stay in fp16.
- Encoder hidden-state cosine similarity versus fp16 at batch 1: **0.960**.
- Median relative Frobenius error of the dequantized weights: 0.111 (max 0.159). Round-to-nearest INT4 is a poor fit for this small model, and random mel input is not real speech. Treat this as a drop-in and correctness smoke test, not a quality result.

## Reproduce

Tested on NVIDIA GeForce RTX 4060 8 GB, PyTorch 2.9.1+cu128, Triton 3.5.1, Python 3.12.

```bash
pip install torch triton
python bench_w4a16.py            # original layer benchmark
python bench_m1_v2.py            # M=1 tuning, 8 configs
python bench_m1_final.py         # M=1 previous vs grouped vs max-autotune

pip install transformers
python bench_real_model.py       # Qwen2.5-0.5B-Instruct end to end
python bench_awq.py              # fp16 vs round-to-nearest vs AWQ
python check_fused.py            # fused AWQ input_scale correctness + opcheck
python bench_fused_synth.py      # plain vs fused vs unfused AWQ, synthetic shapes
python bench_fused_eager.py      # real-model eager rows incl. fused AWQ g=128/64
python demo_audio_vision.py      # whisper-tiny drop-in
```

The recorded runs set `PYTORCH_ALLOC_CONF=backend:cudaMallocAsync`. `bench_v2_results.json` contains the M=1 tuning and final numbers, opcheck/fullgraph checks, the real-model benchmark, and the Whisper demo.


## Activation-aware scaling (AWQ)

`quantize_int4_awq` searches a per-input-channel scale before group-wise INT4 quantization. For each candidate `alpha` it sets `s = act_scale ** alpha`, normalizes `s` by the geometric mean of its minimum and maximum, quantizes `w * s`, and keeps the alpha with the lowest calibration reconstruction error. `alpha = 0` is exactly round-to-nearest, so the search includes the unscaled baseline.

`W4A16Linear` accepts an optional `input_scale` buffer of shape `[K]`. When it is present, the input is multiplied by that vector (`1 / s`) before the INT4 matmul. For decode (M <= 16) the multiply is fused into the Triton kernels (see below); the dequantize fallback used for prefill applies it in PyTorch. `quantize_model_w4a16_awq` records up to 512 input rows per linear layer with forward pre-hooks, removes the hooks, and replaces each layer with an AWQ-scaled `W4A16Linear`.

`python bench_awq.py` calibrates on 1,149 tokens of history, biology, cooking, economics, geography, and literature. That calibration text shares no sentence and no word 8-gram with the 644-token evaluation sample in `bench_real_model.py`.

`Qwen/Qwen2.5-0.5B-Instruct`, fp16, RTX 4060, group size 128, `lm_head` left in fp16. 168 layers were replaced. Decode uses a 64-token prompt and 32 greedy steps.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 942.3 | 1116.3 | 57.98 | 222.23 | 421.37 | 29.73 |
| W4A16 round-to-nearest | 441.1 | 607.4 | 28.56 | 107.31 | 211.03 | 36.20 |
| W4A16 AWQ | 441.6 | 612.4 | 26.75 | 99.76 | 194.04 | 33.95 |
| W4A16 AWQ + torch.compile(fullgraph=True) | 441.6 | 618.4 | 42.88 | 157.50 | 304.80 | 33.95 |

AWQ lowers out-of-sample perplexity from 36.20 to 33.95, which is 2.25 below round-to-nearest and still 4.22 above fp16. The extra `[K]` scale adds about 0.5 MB. Eager AWQ decode is slightly slower than round-to-nearest because of that extra multiply. Whole-model `torch.compile(fullgraph=True)` succeeded, and `torch._dynamo.explain` reported 0 graph breaks. `torch.library.opcheck` passed all four checks.

Chosen alpha across the 168 layers: mean 0.339. Histogram: 0 → 1, 0.25 → 112, 0.5 → 50, 0.65 → 2, 0.8 → 2, 1.0 → 1. Calibration plus quantization took 6.49 s.

This is a simplified AWQ search: it scales input channels and picks alpha from layer reconstruction error. It does not clip weights, and it is not the AutoAWQ or LLM-AWQ implementation.

## Fused AWQ input scale

Previously, an AWQ `W4A16Linear` ran `x = x * input_scale` in PyTorch before calling the W4A16 kernel. That is one extra elementwise kernel launch and one extra read/write of the activation per linear layer.

The optional scale is now an argument of the custom op, `torch.ops.w4a16_triton.linear(x, qweight, scales, zeros, group_size, input_scale=None)`, and both decode kernels apply it in registers:

- **M=1 grouped GEMV:** inside the K loop, `xv = xv * load(in_scale_ptr + kidx)` in fp32 before the grouped reduction. Because the weight scale and zero are constant inside a tile, `s * (sum(x*q) - z * sum(x))` stays exact with the scaled `x`.
- **M>1 `tl.dot` kernel:** inside the K loop, `x = x * ins[None, :]` in the activation dtype before `tl.dot`.

`HAS_INPUT_SCALE: tl.constexpr` selects the scaled variant, so the plain W4A16 path compiles without the extra load. `W4A16Linear.fuse_input_scale = False` restores the separate multiply, which is used as the unfused baseline below.

`group_size=64`: the grouped M=1 kernel needs `BLOCK_K` to divide the group size, so `BLOCK_K=128` is reduced to 64. With that shorter tile the default 4-warp configuration was slow, especially with a fused scale, so `group_size=64` uses `BLOCK_N=64, BLOCK_K=64, SPLIT_K=8, num_warps=2` unless the caller passes a config. `group_size=128` keeps its previous configurations.

Checks on RTX 4060: 64/64 correctness cases passed (`M` in 1, 4, 8, 16, 32; group size 64 and 128; six shapes including the Qwen2.5-0.5B and Llama-3-8B projections), comparing the fused op and the module with fp32 `(x * input_scale) @ dequant(W)` at `rtol=atol=2e-2`. The largest relative error was 6.4e-4. For M>1 the fused result is bit-identical to the unfused result; for M=1 it differs by at most 0.0156 because the GEMV multiplies the scale in fp32 while the unfused path rounds the product to fp16. `torch.library.opcheck` passed all four checks with `input_scale` omitted, `None`, and a tensor. `torch._dynamo.explain` reported 0 graph breaks for RTN and for fused AWQ at group size 128 and 64, and whole-model `torch.compile(fullgraph=True)` succeeded for both fused AWQ models.

Synthetic Llama-3-8B projection shapes, fp16, cold L2 (weights rotated across copies), median ms of CUDA-event timings:

| group | M | K x N | plain W4A16 | AWQ fused | AWQ unfused | unfused / fused |
|---|---:|---|---:|---:|---:|---:|
| 128 | 1 | 4096x4096 | 0.0645 | 0.0635 | 0.0635 | 1.000 |
| 128 | 4 | 4096x4096 | 0.1106 | 0.1126 | 0.1167 | 1.036 |
| 128 | 8 | 4096x4096 | 0.1198 | 0.1208 | 0.1239 | 1.025 |
| 128 | 1 | 4096x1024 | 0.0379 | 0.0369 | 0.0358 | 0.972 |
| 128 | 4 | 4096x1024 | 0.0481 | 0.0476 | 0.0543 | 1.140 |
| 128 | 8 | 4096x1024 | 0.0481 | 0.0492 | 0.0543 | 1.104 |
| 128 | 1 | 4096x14336 | 0.1526 | 0.1536 | 0.1567 | 1.020 |
| 128 | 4 | 4096x14336 | 0.3389 | 0.3441 | 0.3471 | 1.009 |
| 128 | 8 | 4096x14336 | 0.3574 | 0.3625 | 0.3615 | 0.997 |
| 128 | 1 | 14336x4096 | 0.1802 | 0.1638 | 0.1659 | 1.013 |
| 128 | 4 | 14336x4096 | 0.3277 | 0.3318 | 0.3400 | 1.025 |
| 128 | 8 | 14336x4096 | 0.3430 | 0.3471 | 0.3502 | 1.009 |
| 64 | 1 | 4096x4096 | 0.0645 | 0.0645 | 0.0635 | 0.984 |
| 64 | 4 | 4096x4096 | 0.1126 | 0.1147 | 0.1208 | 1.054 |
| 64 | 8 | 4096x4096 | 0.1178 | 0.1188 | 0.1239 | 1.043 |
| 64 | 1 | 4096x1024 | 0.0379 | 0.0348 | 0.0358 | 1.029 |
| 64 | 4 | 4096x1024 | 0.0471 | 0.0481 | 0.0532 | 1.106 |
| 64 | 8 | 4096x1024 | 0.0492 | 0.0492 | 0.0553 | 1.125 |
| 64 | 1 | 4096x14336 | 0.1587 | 0.1597 | 0.1577 | 0.987 |
| 64 | 4 | 4096x14336 | 0.3379 | 0.3410 | 0.3451 | 1.012 |
| 64 | 8 | 4096x14336 | 0.3579 | 0.3625 | 0.3666 | 1.011 |
| 64 | 1 | 14336x4096 | 0.1659 | 0.1649 | 0.1618 | 0.981 |
| 64 | 4 | 14336x4096 | 0.3364 | 0.3410 | 0.3420 | 1.003 |
| 64 | 8 | 14336x4096 | 0.3492 | 0.3533 | 0.3564 | 1.009 |

At M=4 and M=8 the fused kernel is within about 2% of plain W4A16 and removes most of the unfused multiply overhead, which is largest on the narrow `4096x1024` shape (11-14%). At M=1 the separate multiply costs little, and fused and unfused are within about 3% of each other, with unfused slightly ahead on some shapes.

`Qwen/Qwen2.5-0.5B-Instruct`, fp16, RTX 4060, `lm_head` left in fp16, same 1,149-token calibration and 644-token evaluation sample as above. Eager rows were measured back to back in one run.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 | 942.3 | 1116.1 | 58.12 | 224.31 | 426.44 | 29.73 |
| W4A16 RTN, g=128 | 441.1 | 607.4 | 27.74 | 103.92 | 204.87 | 36.20 |
| W4A16 AWQ unfused, g=128 | 441.6 | 609.3 | 26.62 | 98.44 | 192.40 | 33.95 |
| W4A16 AWQ fused, g=128 | 441.6 | 609.3 | 27.96 | 103.46 | 202.60 | 33.95 |
| W4A16 AWQ fused, g=128, compile fullgraph | 441.6 | 618.4 | 42.75 | 151.82 | 299.85 | 33.95 |
| W4A16 RTN, g=64 | 451.8 | 618.1 | 27.95 | 104.18 | 204.97 | 35.88 |
| W4A16 AWQ fused, g=64 | 452.2 | 619.1 | 27.90 | 102.51 | 200.71 | 32.47 |
| W4A16 AWQ fused, g=64, compile fullgraph | 452.2 | 629.3 | 42.58 | 151.84 | 296.04 | 32.48 |

Fusing the scale brings eager AWQ decode back to about RTN speed (B=1 27.96 vs 26.62 unfused and 27.74 RTN; B=8 202.60 vs 192.40 unfused and 204.87 RTN) while keeping the AWQ perplexity of 33.95.

Group size 64 with AWQ lowers out-of-sample perplexity from 33.95 to 32.47, which is 2.74 above fp16 instead of 4.22. It costs about 10.7 MB more weight memory (452.2 vs 441.6 MB) and about 10 MB more peak inference memory, and eager decode speed is within about 1% of fused AWQ at group size 128. Group size 64 alone, without AWQ, barely changes RTN perplexity (35.88 vs 36.20).

Scripts: `check_fused.py` (correctness and opcheck), `bench_fused_synth.py` (synthetic shapes), `bench_fused_eager.py` (eager real-model rows). Raw numbers are in `bench_fused_results.json`.

## Install and checkpoints

The repository is a single-module package (`w4a16_triton`, version 0.4.0):

```bash
pip install git+https://github.com/SCDO-MEL/triton-w4a16-decode.git
pip install "w4a16-triton[safetensors,transformers] @ git+https://github.com/SCDO-MEL/triton-w4a16-decode.git"   # optional extras
```

`torch` and `triton` are required. `safetensors` is used for checkpoint files when installed (otherwise `torch.save`), and `transformers` is needed for `build_model_skeleton` and the model helpers. On the test machine, both `pip install -e .` and installing the built wheel `w4a16_triton-0.3.0-py3-none-any.whl` into clean virtual environments succeeded, and `import w4a16_triton` worked from each.

Calibrate and quantize once, then save the packed weights and reload them later without repeating calibration:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import w4a16_triton as W

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
calib_ids = tok("some calibration text", return_tensors="pt").input_ids
model, report = W.quantize_model_w4a16_awq(model, calib_ids, group_size=64, skip_modules=("lm_head",))
W.save_w4a16_checkpoint(model, "qwen05b-awq-g64", meta={"base_model": name})

# Later: build an empty model on the meta device and load the packed checkpoint straight onto the GPU.
fresh = W.build_model_skeleton(name)
fresh = W.load_w4a16_checkpoint(fresh, "qwen05b-awq-g64", device="cuda")
```

A checkpoint directory holds `w4a16_config.json` (group size, dtype, each quantized layer, tied tensors, optional metadata) and `w4a16_weights.safetensors`. Tied weights such as `lm_head` and the embedding are stored once and re-tied on load. `load_w4a16_checkpoint` also accepts the original fp16 model instead of a meta skeleton; it replaces each recorded `nn.Linear` with a `W4A16Linear` and releases that layer's dense weight as it goes.

Round trip on RTX 4060, `python test_checkpoint.py` (`test_checkpoint_results.json`):

| model | checkpoint | skeleton | disk MB | reload s | tensors bit-exact | prefill logit max diff | graph breaks | fullgraph compile |
|---|---|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct | AWQ g=128 | meta | 441.7 | 1.66 | 797/797 | 0.0 | 0 | ok |
| Qwen2.5-0.5B-Instruct | AWQ g=64 | CPU fp16 | 452.4 | 1.87 | 797/797 | 0.0 | 0 | ok |
| Qwen2.5-0.5B-Instruct | RTN g=128 | meta | 441.2 | 1.11 | 629/629 | 0.0 | 0 | ok |
| Qwen2.5-1.5B-Instruct | AWQ g=64 | meta | 1149.4 | 2.12 | 929/929 | 0.0 | 0 | ok |

Reload time is skeleton construction plus loading. For 1.5B the checkpoint was saved in 1.24 s, the reloaded model reproduced the reference perplexity exactly (21.414), the tied `lm_head` stayed tied, and no tensor was left on the meta device. The 1.5B logit comparison was done on CPU because two full-vocabulary logit tensors did not fit in GPU memory next to the weights. The 0.5B fused-kernel regression (`check_fused.py`) still passed 64/64 correctness cases and all `torch.library.opcheck` checks.

## Qwen2.5-1.5B-Instruct (earlier results)

`python bench_qwen1p5b.py --step ...` (`bench_qwen1p5b_results.json`), RTX 4060, fp16, `lm_head` left in fp16, 196 linear layers replaced. Same 1,149-token calibration text and 644-token evaluation sample as the 0.5B runs; they share no sentence and no word 8-gram.

The fp16 weights are 2,944 MB, more than the 2,425 MB of GPU memory that was free while the GPU was shared with another process. The fp16 reference perplexity was therefore measured on CPU, and each quantized model was quantized on CPU before only the compact model was moved to the GPU. There is no fp16 GPU speed or peak-memory row for this model.

| variant | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | out-of-sample PPL |
|---|---:|---:|---:|---:|---:|---:|
| fp16 (CPU reference) | 2944.4 | n/a | n/a | n/a | n/a | 19.48 |
| W4A16 RTN, g=128 | 1109.2 | 1292.0 | 20.62 | 76.24 | 144.98 | 22.39 |
| W4A16 AWQ fused, g=128 | 1110.2 | 1293.0 | 20.31 | 75.08 | 141.47 | 21.98 |
| W4A16 AWQ fused, g=128, compile fullgraph | 1110.2 | 1317.8 | 35.36 | 122.31 | 229.76 | 21.97 |
| W4A16 AWQ fused, g=64 | 1149.2 | 1332.0 | 20.33 | 75.45 | 143.90 | 21.41 |
| W4A16 AWQ fused, g=64, compile fullgraph | 1149.2 | 1356.9 | 35.69 | 122.98 | 229.40 | 21.43 |

The quantized models use about 1.11-1.15 GB of weights and 1.29-1.36 GB peak inference memory, so they fit where fp16 did not. AWQ lowers out-of-sample perplexity from 22.39 (RTN) to 21.98 at group size 128 and to 21.41 at group size 64, which is 1.94 above the fp16 CPU reference instead of 2.91 for RTN. Eager AWQ decode is within about 2.5% of RTN. Whole-model `torch.compile(fullgraph=True)` succeeded for both AWQ models with 0 graph breaks and raised decode throughput by about 1.6-1.7x. Each variant ran as a separate process, so speed differences of a few percent between eager rows are within run-to-run variation. The g=64 compile step took about 630 s of wall time end to end, mostly CPU-side compilation and warm-up on this 8-core machine; the g=128 compile step took about 400 s.

## v0.3.0 comparison against bitsandbytes and TorchAO

`python bench_baselines.py --mode synth` and `--mode model --variant ...` (`bench_baselines_results.json`). RTX 4060, PyTorch 2.9.1+cu128, Triton 3.5.1, **bitsandbytes 0.51.0**, **TorchAO 0.15.0**. bitsandbytes and TorchAO were imported from a side directory on `PYTHONPATH`, not installed into the base environment. The GPU was shared with another process, so absolute times are environment-dependent; variants within one row were timed back to back.

Baselines: bitsandbytes `Linear4bit`, NF4, block size 64, fp16 or bf16 compute dtype, with `compress_statistics=False` (`bnb NF4`) and `True` (`bnb NF4 dq`, double-quantized scales). TorchAO `Int4WeightOnlyConfig(group_size=128, version=1)`, the bf16 tinygemm path. TorchAO int4 weight-only rejected fp16 activations in this version (`Expected Tensor argument zeros to have dtype torch.float16, but got torch.bfloat16`), so it is compared only in bf16. `w4a16-triton` runs in both fp16 and bf16.

### Synthetic Llama-3-8B projection shapes

Isolated projection modules, cold-L2 weight rotation, median CUDA-event time, eager module forwards. The 32-layer stack sums one decoder layer as 2x `4096x4096` (q, o), 2x `4096x1024` (k, v), 2x `4096x14336` (gate, up) and 1x `14336x4096` (down), times 32.

Data note: in the saved `synth.json`, four bf16 rows (`4096x1024` at M=1/4/8 and `4096x4096` at M=8) were 1.1x-3.5x slower for every variant than in a later repeat run. A recheck of those four rows (2 passes x 3 rounds) agreed with the repeat, so the bf16 tables use the recheck medians for those four rows and `synth.json` for the other rows. The original values are kept under `synth_json_ms` in the results file. All fp16 rows agreed across runs.

**float16**, 32-layer stack, ms (lower is better):

| M | fp16 dense | w4a16 RTN g128 | w4a16 AWQ fused g128 | bnb NF4 | bnb NF4 dq |
|---:|---:|---:|---:|---:|---:|
| 1 | 58.26 | 22.71 | 22.25 | 22.61 | 22.36 |
| 4 | 66.16 | 43.65 | 43.73 | 76.74 | 75.53 |
| 8 | 67.47 | 45.29 | 45.61 | 78.61 | 77.40 |

**float16**, per shape, median ms:

| shape (KxN) | M | fp16 dense | w4a16 RTN g128 | w4a16 AWQ fused g128 | bnb NF4 | bnb NF4 dq |
|---|---:|---:|---:|---:|---:|---:|
| 4096x4096 | 1 | 0.148 | 0.068 | 0.067 | 0.067 | 0.065 |
| 4096x4096 | 4 | 0.198 | 0.115 | 0.117 | 0.226 | 0.223 |
| 4096x4096 | 8 | 0.198 | 0.119 | 0.121 | 0.227 | 0.224 |
| 4096x1024 | 1 | 0.052 | 0.041 | 0.040 | 0.034 | 0.036 |
| 4096x1024 | 4 | 0.056 | 0.051 | 0.052 | 0.055 | 0.054 |
| 4096x1024 | 8 | 0.056 | 0.051 | 0.053 | 0.082 | 0.081 |
| 4096x14336 | 1 | 0.473 | 0.156 | 0.157 | 0.166 | 0.164 |
| 4096x14336 | 4 | 0.517 | 0.347 | 0.345 | 0.541 | 0.532 |
| 4096x14336 | 8 | 0.518 | 0.361 | 0.362 | 0.542 | 0.534 |
| 14336x4096 | 1 | 0.473 | 0.181 | 0.169 | 0.174 | 0.170 |
| 14336x4096 | 4 | 0.525 | 0.337 | 0.338 | 0.754 | 0.740 |
| 14336x4096 | 8 | 0.563 | 0.351 | 0.352 | 0.755 | 0.741 |

**bfloat16**, 32-layer stack, ms (lower is better):

| M | bf16 dense | w4a16 RTN g128 | w4a16 AWQ fused g128 | bnb NF4 | TorchAO int4 g128 | TorchAO int4 g128 compiled |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 58.39 | 22.35 | 22.33 | 22.81 | 23.13 | 20.40 |
| 4 | 66.26 | 43.58 | 43.79 | 76.71 | 23.36 | 20.61 |
| 8 | 68.01 | 45.47 | 45.81 | 78.51 | 27.43 | 25.17 |

**bfloat16**, per shape, median ms:

| shape (KxN) | M | bf16 dense | w4a16 RTN g128 | w4a16 AWQ fused g128 | bnb NF4 | TorchAO int4 g128 | TorchAO int4 g128 compiled |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096x4096 | 1 | 0.150 | 0.066 | 0.067 | 0.067 | 0.062 | 0.050 |
| 4096x4096 | 4 | 0.200 | 0.116 | 0.117 | 0.226 | 0.062 | 0.050 |
| 4096x4096 | 8 | 0.199 | 0.120 | 0.122 | 0.226 | 0.079 | 0.067 |
| 4096x1024 | 1 | 0.052 | 0.041 | 0.041 | 0.037 | 0.036 | 0.025 |
| 4096x1024 | 4 | 0.056 | 0.050 | 0.051 | 0.055 | 0.038 | 0.026 |
| 4096x1024 | 8 | 0.057 | 0.052 | 0.051 | 0.082 | 0.042 | 0.033 |
| 4096x14336 | 1 | 0.474 | 0.155 | 0.157 | 0.166 | 0.175 | 0.163 |
| 4096x14336 | 4 | 0.517 | 0.347 | 0.346 | 0.541 | 0.175 | 0.163 |
| 4096x14336 | 8 | 0.519 | 0.362 | 0.366 | 0.542 | 0.204 | 0.196 |
| 14336x4096 | 1 | 0.473 | 0.175 | 0.169 | 0.174 | 0.175 | 0.163 |
| 14336x4096 | 4 | 0.524 | 0.336 | 0.340 | 0.753 | 0.179 | 0.166 |
| 14336x4096 | 8 | 0.574 | 0.352 | 0.354 | 0.754 | 0.208 | 0.197 |

Weight bytes for one copy, from the packed storage (including bitsandbytes `quant_state` scales and TorchAO `scale_and_zero`):

| shape (KxN) | dense 16-bit | w4a16 RTN g128 | w4a16 AWQ fused g128 | bnb NF4 | bnb NF4 dq | TorchAO int4 g128 |
|---|---:|---:|---:|---:|---:|---:|
| 4096x4096 | 32.000 MB | 8.500 MB | 8.508 MB | 9.000 MB | 8.255 MB | 8.500 MB |
| 4096x1024 | 8.000 MB | 2.125 MB | 2.133 MB | 2.250 MB | 2.065 MB | 2.125 MB |
| 4096x14336 | 112.000 MB | 29.750 MB | 29.758 MB | 31.500 MB | 28.890 MB | 29.750 MB |
| 14336x4096 | 112.000 MB | 29.750 MB | 29.777 MB | 31.500 MB | 28.890 MB | 29.750 MB |

Relative L2 error against the dense matmul on random Gaussian weights, M=8, bf16: `4096x4096` RTN 0.101, bnb NF4 0.092, TorchAO 0.100, `4096x1024` RTN 0.101, bnb NF4 0.092, TorchAO 0.100, `4096x14336` RTN 0.101, bnb NF4 0.092, TorchAO 0.100, `14336x4096` RTN 0.100, bnb NF4 0.092, TorchAO 0.101. NF4 has the lowest error on random weights because its codebook is fitted to normally distributed values.

### Qwen2.5-0.5B-Instruct end to end

One variant per process. 168 linear layers quantized; `lm_head`, tied with the embedding, stays in 16-bit. Decode: prompt 64, 32 greedy steps with KV cache. Perplexity: the fixed 644-token sample (`bench_real_model.PARAS`). AWQ calibration: the 1,149-token `bench_awq.CALIB_TEXTS`, which shares no sentence and no word 8-gram with the evaluation sample. Weight MB counts packed storage, bitsandbytes scale state and TorchAO packed weights, with tied weights counted once. Graph breaks are from `torch._dynamo.explain` on the eager model. Compile rows are whole-model `torch.compile(fullgraph=True)`.

| variant | dtype | weight MB | peak inference MB | tok/s B=1 | tok/s B=4 | tok/s B=8 | graph breaks | out-of-sample PPL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | float16 | 942.3 | 1108.2 | 49.96 | 188.38 | 360.31 | 0 | 29.73 |
| bf16 | bfloat16 | 942.3 | 1108.2 | 49.42 | 187.07 | 358.52 | 0 | 29.76 |
| w4a16 AWQ fused g=128 | float16 | 441.6 | 607.5 | 25.12 | 93.31 | 180.27 | 0 | 33.95 |
| w4a16 AWQ fused g=128 + fullgraph | float16 | 441.6 | 617.9 | 39.65 | 141.48 | 276.05 | 0 | 33.95 |
| w4a16 AWQ fused g=64 | float16 | 452.2 | 618.1 | 25.15 | 93.30 | 180.78 | 0 | 32.47 |
| w4a16 AWQ fused g=64 + fullgraph | float16 | 452.2 | 628.6 | 39.96 | 141.81 | 278.34 | 0 | 32.48 |
| bnb NF4 | float16 | 451.8 | 617.7 | 36.03 | 142.23 | 258.14 | 0 | 31.83 |
| bnb NF4 + fullgraph | float16 | 451.8 | 628.1 | 65.11 | 237.33 | 385.84 | 0 | 31.83 |
| bnb NF4 dq | float16 | 436.0 | 601.9 | 35.64 | 139.93 | 245.45 | 0 | 31.91 |
| bnb NF4 dq + fullgraph | float16 | 436.0 | 612.4 | 62.05 | 241.09 | 382.89 | 0 | 31.89 |
| TorchAO int4 g=128 | bfloat16 | 462.2 | 627.1 | 29.67 | 112.77 | 209.42 | 0 | 35.95 |
| TorchAO int4 g=128 + fullgraph | bfloat16 | 462.2 | 633.1 | 87.58 | 277.64 | 442.80 | 0 | 36.01 |

Every quantized model, including both bitsandbytes variants and TorchAO, traced with 0 graph breaks, and every compile row is a successful whole-model `fullgraph=True` compile. The bitsandbytes and TorchAO compiled models recompiled for each new batch size, prefill/decode shape and perplexity chunk, so their compile processes took about 210-220 s and 510 s of wall time, against about 112 s for the compiled `w4a16-triton` models. That affects startup only, not the timed decode.

### Where each implementation wins

- **`w4a16-triton` vs bitsandbytes NF4, large projections, M=4 and M=8:** on the fp16 32-layer stack, `w4a16-triton` AWQ fused takes 43.73 ms at M=4 and 45.61 ms at M=8, against 76.74 ms and 78.61 ms for bitsandbytes NF4, about 1.75x and 1.72x faster. The bf16 stack shows the same pattern (1.75x and 1.71x). bitsandbytes is slower than dense fp16/bf16 at M=4 and M=8 on these shapes.
- **`w4a16-triton` at M=1 vs bitsandbytes:** roughly tied on the stack (fp16 22.25 vs 22.61 ms). bitsandbytes NF4 is faster on the narrow `4096x1024` shape at M=1 (fp16 0.034 vs 0.040 ms).
- **`w4a16-triton` features:** fp16 and bf16 activations, a pure Python/Triton implementation with a `torch.library` custom op, 0 graph breaks, AWQ calibration, and checkpoint save/load. Its AWQ weights are slightly smaller than bitsandbytes NF4 without double quantization and slightly larger than NF4 with double quantization.
- **TorchAO wins on bf16 at M=4 and M=8:** its C++ tinygemm kernel takes 23.36 ms (M=4) and 27.43 ms (M=8) on the bf16 stack, against 43.79 ms and 45.81 ms for `w4a16-triton`. At M=1 the two are close.
- **End to end on the small 0.5B model, the baselines win on decode speed.** Eager bitsandbytes NF4 decodes at 36.0 / 142.2 / 258.1 tok/s and eager TorchAO at 29.7 / 112.8 / 209.4 tok/s, against 25.1 / 93.3 / 180.3 tok/s for eager `w4a16-triton` AWQ g=128. After `fullgraph=True` compilation, TorchAO reaches 87.6 / 277.6 / 442.8 tok/s and bitsandbytes NF4 65.1 / 237.3 / 385.8 tok/s, against 39.7 / 141.5 / 276.1 tok/s for compiled `w4a16-triton`. Compiled bitsandbytes and TorchAO are faster than eager fp16 on this model. The isolated-kernel advantage over bitsandbytes on large shapes does not carry over to this model, whose projections are small (hidden size 896).
- **Perplexity:** bitsandbytes NF4 reaches 31.83, better than `w4a16-triton` AWQ g=128 (33.95) and AWQ g=64 (32.47). TorchAO int4 g=128 is the least accurate of the 4-bit methods here (35.95), close to `w4a16-triton` RTN g=128 (36.20 in earlier runs). fp16 is 29.73.
- **Memory:** all 4-bit variants land between 436 and 462 MB of weights, against 942 MB for fp16. bitsandbytes NF4 with double quantization is the smallest (436.0 MB).

## Limitations

- One GPU and one PyTorch/Triton version were tested. M=1 launch configs are hand-picked for the listed shapes; other shapes use the `4096×14336` choice.
- No comparison against Marlin, AWQ, GPTQ, or the quantized kernels in vLLM and SGLang.
- The default `quantize_model_w4a16` path is round-to-nearest min/max. The optional AWQ path uses activation-aware channel scaling, measured on one small model and one short evaluation sample.
- End-to-end decode of Qwen2.5-0.5B and the Whisper-tiny forward pass are slower than fp16 in these measurements.

## License

[MIT](LICENSE)
