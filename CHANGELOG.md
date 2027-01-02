# Changelog

All notable changes to `w4a16-triton` are listed here. Measurements are from an RTX 4060 unless noted, and the GPU was shared with another workload, so absolute latency depends on the machine.

## v2.10.0 (2027-01-02)

- **True Token-by-Token Streaming in `ContinuousBatchingEngine` (`generate_stream`, `submit_streaming`, `iter_stream_tokens`, `StreamToken`)**:
  - Yields each decoded token ID and UTF-8-safe incremental `text_delta` immediately after the decode (or final prefill) step that produced it, with no buffering until EOS.
  - Works with base W4A16 models and Multi-LoRA (`SamplingParams.lora_id`), adapter-isolated CoW prefix caching (`namespace=lora_id`), `PagedCUDAGraphPool` multi-bucket decode, and `fp16` / `int4` paged KV caches.
  - Tracks exact `ttft_ms`, `prompt_tokens`, `completion_tokens`, and `tok_per_sec` on stream events. Closing the generator or calling `abort_request()` immediately frees the request's KV blocks (0 leaked blocks on EOS, `max_tokens`, and mid-stream cancellation).
- **OpenAI SSE Streaming (`stream: true`) in `w4a16-serve`**:
  - `POST /v1/chat/completions` and `POST /v1/completions` emit `text/event-stream; charset=utf-8` with `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
  - Chat streams start with the OpenAI role chunk, then `delta.content` pieces as tokens arrive (holding back incomplete multi-byte UTF-8), then a final `finish_reason` of `"stop"` or `"length"`. `stream_options.include_usage` emits the standard usage chunk (`choices: []`) before `data: [DONE]`.
  - Streaming requests accept LoRA via `model: "<base>:<lora_id>"` or an explicit `lora_id` field. HTTP client disconnect mid-stream cancels generation and frees KV blocks.
- **Validation**: **180/180** CPU tests (`pytest tests/test_cpu.py`).

## v2.9.0 (2027-01-02)

- **Multi-LoRA Concurrent Serving on W4A16 (`LoRAAdapter`, `LoRAManager`, `attach_lora_manager`)**:
  - Added `LoRAAdapter` (supports standard HuggingFace PEFT directories via `from_peft_dir` with `safetensors` + `.bin`/`.pt` fallback, `from_state_dict`, `save_peft_dir`, `random_for_model`, and `memory_bytes`) and `LoRAManager` / `attach_lora_manager(model)` (exported in `__all__`).
  - Full `fuse_all=True` support across `W4A16Linear`, `W4A16QKV` (independent `q_proj`/`k_proj`/`v_proj` deltas), and `W4A16SwiGLU` (exact `gate_proj`/`up_proj` deltas applied before `silu(gate) * up`), with a zero-overhead base-model fast path when no adapter is active and coalesced per-adapter row-group matmuls for arbitrary mixed ranks (`r=8, 16, 32`) in the same batch.
  - Safe eager fallback in `CUDAGraphDecoder.decode_one` whenever an active LoRA adapter is set.
- **Adapter-Isolated CoW Prefix Caching & Mixed-Adapter Continuous Batching**:
  - Extended `hash_prefix_block(prev_hash, block_tokens, namespace=None)` and `PagedKVCache.match_prefix` / `register_prefix_blocks` with optional `namespace=req.sampling_params.lora_id`, strictly isolating Copy-on-Write prefix blocks per LoRA adapter (zero cross-adapter KV contamination).
  - Extended `SamplingParams` with `lora_id: str | None = None` and `EngineStats` with `lora_adapters_loaded` / `lora_memory_mib`; updated `ContinuousBatchingEngine` to validate adapter IDs, warm cold prefixes per adapter, batch same-shape/same-adapter prefills, keep the full-speed `PagedCUDAGraphPool` path for base-only decode batches, and run mixed-adapter batched decode cleanly.
- **`w4a16-serve` & `w4a16-bench` Integration**:
  - `w4a16-serve` adds repeatable `--lora NAME=PATH`, exposes loaded adapters in `GET /v1/models` (with `"parent": base_model`), adds dynamic `POST /v1/lora/load` & `POST /v1/lora/unload`, routes `/v1/chat/completions` & `/v1/completions` by `"model"` (JSON & SSE streaming, compatible with `--continuous-batching` and `response_format`), and reports `lora_adapters` & `lora_memory_mib` on `/health` and `/v1/metrics`.
  - `w4a16-bench` adds `--multi-lora` (`--lora-rank`, `--lora-num-adapters`, `--lora-requests`, `--lora-kv-dtypes`) comparing Base (CUDA-Graph) vs Single-LoRA vs Multi-LoRA Mixed across `fp16` and `int4` paged KV caches.
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, `N=16`, `max_new_tokens=64`, 4 rank-16 adapters across all 7 projections)**:
  - Direct mixed vs isolated Multi-LoRA prefill logit `max_abs_diff = 0.000000`.
  - `fp16`: Base (CUDA-Graph) **837.72 tok/s** (`0.00 MiB` LoRA, `68.2%` prefix hit, `100.0%` exact, `0` leaked) · Single-LoRA (`r=16`) **269.20 tok/s** (`16.78 MiB`, `68.2%` hit, `100.0%` exact, `0` leaked) · Multi-LoRA (`4×r=16` mixed) **135.78 tok/s** (`67.12 MiB`, `54.5%` hit, `100.0%` exact, `PASS 5/5 distinct, 0 cross-hit`, `0` leaked).
  - `int4`: Base (CUDA-Graph) **809.14 tok/s** (`100.0%` exact, `0` leaked) · Single-LoRA (`r=16`) **257.85 tok/s** (`16.78 MiB`, `100.0%` exact, `0` leaked) · Multi-LoRA (`4×r=16` mixed) **133.78 tok/s** (`67.12 MiB`, `54.5%` hit, `100.0%` exact, `PASS 5/5 distinct, 0 cross-hit`, `0` leaked).
  - Base `--continuous-batching` `N=16` non-regression: `fp16` **624.08 tok/s** (`24.39×` vs seq, `896/896`, `0` leaked), `int4` **612.87 tok/s** (`24.01×` vs seq, `3.59 MiB` peak KV, `896/896`, `0` leaked).
  - Live `w4a16-serve --continuous-batching` GPU smoke (base + 2 startup `--lora` + dynamic `/v1/lora/load` & `/v1/lora/unload`, 4 concurrent JSON+SSE requests): **4/4 distinct outputs** in `3.28s`, `kv_blocks_used=0`.
  - Full test suite: **173/173** CPU tests + `check_fused.py` (`64/64` + OPCHECK) + `test_checkpoint.py` (`ALL_OK True`).

## v2.8.0 (2027-01-02)

- **Continuous Batching Throughput Overhaul (`ContinuousBatchingEngine` + `PagedCUDAGraphPool`)**:
  - **Vectorized GPU Sampling (`_sample_batch`)**: eliminates per-request sequential `.item()` host syncs and redundant float32 casts on greedy batches (`36.76 ms/step -> 2.33 ms/step` on RTX 4060 `B=16`, **15.8×** sampling speedup), while still batching greedy rows into a single GPU `argmax` even in mixed/constrained batches.
  - **Pinned CPU Staging & Compact Async H2D Copies in `PagedCUDAGraphPool`**: allocates `pin_memory()` staging buffers, writes active block tables via zero-allocation `.numpy()` views, and transfers only active rows/columns (`[:copy_rows, :copy_cols]`) with `non_blocking=True` and lazy padded-row reset.
  - **Exact Same-Shape Batched Prefill**: after populating cold shared prefix blocks on the first request, groups remaining prefill chunks with identical `(prev_len, chunk_len)` into zero-padding batched `model(...)` passes with exact causal attention and bit-exact parity.
- **Zero-Dependency Native OpenAI Structured Outputs (`response_format`: `json_object` & `json_schema`)**:
  - Added `JsonObjectLogitsProcessor`, `JsonSchemaLogitsProcessor`, `validate_json_schema`, and `build_logits_processor_from_response_format` (exported in `__all__`) with cached per-tokenizer decoded vocabulary buckets (`_VocabIndex`) and per-state GPU allowed-token tensor caches.
  - Enforces RFC 8259 JSON objects (`json_object`) and practical JSON Schema (`type`: `object`, `array`, `string`, `integer`, `number`, `boolean`, `null`, `properties`, `required`, `additionalProperties: false`, `items`, `enum`), forbidding premature EOS and forcing EOS upon completion.
  - Extended `SamplingParams` with `response_format` and `logits_processors`, wired into `ContinuousBatchingEngine`, `CUDAGraphDecoder.stream_generate`, `w4a16-serve` (both `/v1/chat/completions` and `/v1/completions`, JSON & SSE streaming, HTTP 400 validation), and `w4a16-bench --structured-json`.
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, shared system prefix + mixed lengths `[32, 64, 48, 80]`)**:
  - `fp16` (`N=4/8/16`): **222.79** (`8.82×` vs seq) / **358.09** (`14.04×`) / **627.76 tok/s** (**24.57×** vs seq, **2.81×** vs `v2.7.0` `223.57 tok/s`), `12.75 MiB` peak KV, **896/896** exact match, `0` leaked blocks.
  - `int8` (`N=4/8/16`): **201.76** (`7.93×`) / **336.85** (`13.20×`) / **614.96 tok/s** (**24.08×** vs seq, **2.78×** vs `v2.7.0` `221.59 tok/s`), `6.77 MiB` peak KV (`-46.9%`), **896/896** exact match, `0` leaked blocks.
  - `int4` (`N=4/8/16`): **207.52** (`8.16×`) / **338.35** (`13.27×`) / **613.40 tok/s** (**24.12×** vs seq, **2.80×** vs `v2.7.0` `219.02 tok/s`), `3.59 MiB` peak KV (`-71.8%`), **896/896** exact match, `0` leaked blocks.
  - **Structured Outputs GPU Verification (`w4a16-bench --structured-json`, `N=8` mixed `json_object` + nested `json_schema`)**: **8/8 (100%) valid JSON**, **4/4 (100%) schema pass**, `41.16 tok/s` (incl. cold 151k-vocab index build), `0` leaked blocks.
  - **Live `w4a16-serve --continuous-batching` GPU Smoke (4 concurrent `json_schema` requests: 2 JSON + 2 SSE)**: **4/4 HTTP 200 & schema valid** in `4.99s`, `129` CUDA-Graph decode steps, `0` eager fallback steps, `0` leaked blocks.
  - Full test suite: **168/168** CPU tests + `check_fused.py` (`64/64`) + `test_checkpoint.py` (`ALL_OK True`).

## v2.7.0 (2027-01-02)

- **Multi-Bucket Shared-Pool CUDA-Graph Continuous Batching (`PagedCUDAGraphPool`, `default_cuda_graph_buckets`, `select_cuda_graph_bucket`)**:
  - Added `PagedCUDAGraphPool` and wired `enable_cuda_graph`, `cuda_graph_batch_sizes`, `cuda_graph_capture_mode` (`"lazy"` | `"eager"`), and `capture_cuda_graphs()` into `ContinuousBatchingEngine` across `fp16`, `bf16`, `int8`, and `int4` `PagedKVCache`.
  - Captures one CUDA Graph per power-of-two batch bucket (e.g., `(1, 2, 4, 8, 16)`) in descending order into a single shared `torch.cuda.graphs.graph_pool_handle()` for minimal VRAM overhead, while seamlessly alternating between eager chunked prefill and zero-Python-overhead `T=1` PagedAttention CUDA-Graph decode.
  - Zero-corruption padded-row safety: for active batches `B < B_pad`, padded rows `B .. B_pad - 1` use `slot_mapping = -1` (cleanly skipped by all fp16/bf16/int8/int4 Triton paged scatter kernels), `block_tables = 0`, `seq_lens = 1`, and `input_ids = position_ids = 0`. Warmup and capture use all `-1` slots so physical block 0 is never mutated.
  - Extended `EngineStats` with `cuda_graph_enabled`, `cuda_graph_buckets`, `cuda_graph_decode_steps`, and `eager_decode_steps`.
- **`w4a16-serve` & `w4a16-bench` Integration**:
  - `w4a16-serve` adds `--cb-cuda-graph` / `--no-cb-cuda-graph` (enabled by default with `--continuous-batching` on CUDA) and `--cb-cuda-graph-buckets`, exposing `cuda_graph_enabled`, `cuda_graph_buckets`, `cuda_graph_decode_steps`, and `eager_decode_steps` on `GET /health` and `GET /v1/metrics`. Live 4-way concurrent JSON+SSE smoke test on RTX 4060 (`int4` KV, 48 tokens each) completed in **1.16s** (vs 2.34s eager in v2.6.0, **>2.0x faster**), `90` CG steps, `0` eager steps, `45.0%` prefix hit, `0` leaked blocks.
  - `w4a16-bench --continuous-batching` now benchmarks **Sequential** vs **CB Eager** vs **CB CUDA-Graph** (add `--cb-no-cuda-graph` to skip CG).
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, shared system prefix + mixed lengths `[32, 64, 48, 80]`)**:
  - `fp16` (`N=4/8/16`): **172.59** (`7.03x` vs seq / `2.94x` vs eager) / **206.77** (`8.40x` / `2.13x`) / **223.57 tok/s** (`9.03x` / `1.53x`), `12.75 MiB` peak KV, **224/224**, **448/448**, **896/896** exact match, `0` leaked blocks.
  - `int8` (`N=4/8/16`): **160.63** (`6.68x` / `2.79x`) / **195.68** (`7.97x` / `2.05x`) / **221.59 tok/s** (`8.97x` / `1.56x`), `6.77 MiB` peak KV, **448/448** (`N=8`) & **896/896** (`N=16`) exact match, `0` leaked blocks.
  - `int4` (`N=4/8/16`): **164.06** (`6.83x` / `2.84x`) / **198.10** (`8.23x` / `2.07x`) / **219.02 tok/s** (`9.04x` / `1.55x`), `3.59 MiB` peak KV, **448/448** (`N=8`) & **896/896** (`N=16`) exact match, `0` leaked blocks.
  - Non-power-of-two bucket padding exactness (`N=3->4`, `N=5->8`, `N=12->16`, lazy capture, chunk=64): `fp16` (`96/96`, `168/168`, `432/432`), `int8` (`96/96`, `168/168`, `432/432`), `int4` (`N=12: 432/432`), all `0` leaked blocks.
  - Full test suite: **161/161** CPU tests + `check_fused.py` + `test_checkpoint.py` pass.

## v2.6.0 (2027-01-02)

- **Automatic Block-Level CoW Prefix Caching in `PagedKVCache` (`hash_prefix_block`, `match_prefix`, `register_prefix_blocks`, `clear_prefix_cache`, `prefix_cache_stats`)**:
  - Deterministic 64-bit rolling `blake2b` hashing across `block_size`-aligned (16-token) KV blocks (`enable_prefix_caching=True`), with Copy-on-Write reference counting and an LRU eviction pool for unreferenced cached blocks (`ref_count == 0`) so free blocks are allocated first and oldest cached prefix blocks are cleanly evicted under memory pressure with **0 physical block leaks**.
  - Always leaves at least 1 prompt token uncached so logits for the final prompt token are always computed; works identically across `fp16`, `bf16`, `int8`, and `int4` paged KV pools (`0.000000` bit-exact KV gather).
- **Iteration-Level Continuous Batching Engine (`ContinuousBatchingEngine`, `SamplingParams`, `RequestState`, `StepOutput`, `GenerationOutput`, `EngineStats`)**:
  - Dynamic iteration-level scheduler (`add_request`, `abort_request`, `step`, `generate_batch`, `stats`) combining automatic block-level prefix caching (including lazy same-batch prefix sharing), **chunked prefill** (`prefill_chunk_size`), and a **single batched `B`-wide decode forward pass** across mixed-length active sequences via Triton PagedAttention (`fp16`/`bf16`/`int8`/`int4`).
  - Immediately retires finished or aborted requests and releases their physical KV blocks so waiting requests enter on the very next step.
- **CLI, Serving & Benchmark Integration**:
  - `w4a16-serve` adds `--continuous-batching`, `--prefix-caching` / `--no-prefix-caching`, and `--max-num-blocks`, running a dedicated background worker thread driving `ContinuousBatchingEngine.step()` with per-request streaming/non-streaming queues, plus live KV block & prefix-cache telemetry on `GET /health` and `GET /v1/metrics`.
  - `w4a16-bench` adds `--continuous-batching`, `--cb-requests`, `--cb-kv-dtypes`, and `--cb-prefill-chunk` with `format_continuous_batching_markdown_table` and JSON field `continuous_batching_results`.
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, shared system prefix + mixed output lengths `[32, 64, 48, 80]`)**:
  - `fp16` paged KV: `N=4` **24.48 -> 57.75 tok/s (2.36x)**, `N=8` **24.63 -> 90.01 tok/s (3.66x)**, `N=16` **24.60 -> 141.63 tok/s (5.76x)** (`75.0%` prefix hit rate, `12.75 MiB` peak KV, **96/96** exact match, **0** leaked blocks).
  - `int8` paged KV: `N=4` **24.31 -> 57.50 tok/s (2.36x)**, `N=8` **24.03 -> 94.91 tok/s (3.95x)**, `N=16` **24.16 -> 141.90 tok/s (5.87x)** (`75.0%` prefix hit rate, `6.77 MiB` peak KV / **-46.9%**, **96/96** exact match, **0** leaked blocks).
  - `int4` paged KV: `N=4` **24.12 -> 57.56 tok/s (2.39x)**, `N=8` **24.17 -> 94.54 tok/s (3.91x)**, `N=16` **24.06 -> 141.78 tok/s (5.89x)** (`75.0%` prefix hit rate, `3.59 MiB` peak KV / **-71.8%**, **96/96** exact match, **0** leaked blocks).
  - **Live `w4a16-serve --continuous-batching` GPU smoke test**: 4 concurrent requests (2 JSON + 2 SSE streaming, `int8` KV) completed cleanly in `2.34s` with `50%` prefix cache hit rate and **0** leaked blocks.
  - **Validation**: `156/156` CPU unit tests (`pytest tests/test_cpu.py`), `check_fused.py` (`64/64`), and `test_checkpoint.py` (`ALL_OK True`).

## v2.5.0 (2027-01-02)

- **Lossless Speculative Decoding (`SpeculativeDecoder`, `NgramPromptProposer`)**:
  - Added `NgramPromptProposer(max_ngram=4, min_ngram=2, num_draft_tokens=5)`: zero-VRAM `O(L)` prompt-lookup suffix matcher scanning prompt + generated history from the end for the longest matching n-gram and proposing up to `K` continuation tokens from the most recent occurrence.
  - Added `SpeculativeDecoder(target_model, draft_model=None, ...)` supporting both **Prompt-Lookup / N-gram Self-Speculative** mode (`draft_model=None`, zero extra VRAM) and **Draft-Model Speculative** mode (`draft_model=<nn.Module>`), verifying `[last_token, d_0, ..., d_{m-1}]` in a single W4A16 target forward pass.
  - Mathematically lossless verification for both `do_sample=False` (exact greedy match) and `do_sample=True` (Leviathan et al. rejection sampling with residual distribution resampling, including exact delta-distribution rejection sampling for deterministic N-gram drafts).
  - Supports `StaticCache`, `Int8StaticCache`, `Int4StaticCache`, and `PagedKVCache`, plus dual CUDA-Graph capture (`T=1` Flash-Decode fallback and `T=K+1` causal verification) on `StaticCache`.
  - Exposes `generate(..., return_stats=False)` and `stream(...)` reporting `generated_tokens`, `target_forward_passes`, `proposed_tokens`, `accepted_tokens`, `acceptance_rate`, `mean_tokens_per_step`, and `tokens_per_sec`.
- **CoW-Safe Physical Block Rollback (`PagedKVCache.truncate_seq`)**:
  - Added `PagedKVCache.truncate_seq(seq_id, new_len)` to roll back sequences to `0 <= new_len <= current_len`, releasing trailing physical blocks back to the free list while strictly respecting Copy-on-Write `_ref_counts` across `fp16`, `bf16`, `int8`, and `int4` block pools.
- **CLI & Benchmark Integration**:
  - `w4a16-serve` adds `--speculative-ngram` and `--speculative-k` (default `5`) for single-request speculative serving, surfaced in `/health`.
  - `w4a16-bench` adds `--speculative`, `--model`, `--speculative-k`, and `--speculative-tokens` with Markdown table formatting (`format_speculative_markdown_table`) and JSON field `speculative_results`.
- **Verified on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `fuse_all=True`, 128 greedy tokens, `K=5`)**:
  - **N-gram `SpeculativeDecoder` (`StaticCache` + dual `T=1`/`T=K+1` CUDA-Graph vs `CUDAGraphDecoder` baseline)**:
    - `code_refactor`: **119.70 -> 198.15 tok/s (1.66x)**, **79.3%** accept, **3.26 tok/step**, **128/128** exact match (40 target passes).
    - `rag_extract`: **120.18 -> 180.50 tok/s (1.50x)**, **74.3%** accept, **2.76 tok/step**, **128/128** exact match (47 target passes).
    - `summarize`: **119.24 -> 129.89 tok/s (1.09x)**, **58.8%** accept, **1.65 tok/step**, **128/128** exact match (78 target passes).
  - **N-gram `SpeculativeDecoder` (`PagedKVCache`, eager)**: **128/128** exact match across all 3 prompts (`code_refactor` 48.29 tok/s, `rag_extract` 44.84 tok/s, `summarize` 35.89 tok/s) with **0 leaked physical blocks** after `truncate_seq` rollbacks (`18/18`, `15/15`, `11/11` blocks).
  - **Self-Draft (`draft_model=target_model`)**: **100.0%** acceptance rate, **5.77 tok/step**, **128/128** exact match in 23 target forward passes.
  - **Validation**: `149/149` CPU unit tests (`pytest tests/test_cpu.py`), `check_fused.py` (`64/64`), and `test_checkpoint.py` (`ALL_OK True`).

## v2.4.0 (2027-01-02)

- **Quantized INT8 & INT4 Zero-Copy GQA PagedAttention Decode (`triton_int8_paged_decode_attn`, `triton_int4_paged_decode_attn`)**:
  - Added single-stage and deterministic SM-aware Split-KV Triton kernels (reusing `_triton_flash_decode_reduce_kernel`) that read directly from non-contiguous quantized physical KV block pools via `block_tables` (`[B, max_blocks]`) and `seq_lens` (`[B]`), unpacking and dequantizing INT8/UINT8 or packed 4-bit K/V inside SRAM registers during online FP32 softmax — zero FP16 KV materialization, zero `repeat_kv`, and zero contiguous gather.
  - Supports both asymmetric (`uint8` + scale + zero) and symmetric (`int8` / offset-binary `uint8` + scale) modes, optional head-dim grouping (`G >= 1`), `block_size=16, 32`, GQA (`H_q % H_kv == 0`), `fp16`/`bf16`, `D in (32, 64, 128, 256)`, and CPU fallback.
  - Registered as `torch.ops.w4a16_triton.int8_paged_decode_attn` and `torch.ops.w4a16_triton.int4_paged_decode_attn` via `torch.library.custom_op` (**4/4 `torch.library.opcheck`**, **144/144** GPU parity + determinism checks across shuffled blocks, variable `seq_lens`, and shared prefix blocks with `max_err_int8=0.000977`, `max_err_int4=0.001953`, and **4/4** CUDA-Graph capture+replay checks).
  - Verified on RTX 4060 (`w4a16-bench --int8-paged-decode --int4-paged-decode`, `fp16`, shuffled `block_size=16` pools vs contiguous Dequant+`repeat_kv`+SDPA across `B=1,4,8,16`, `L=128..2048`):
    - **INT8 PagedAttention**: `qwen0.5b` (`14/2/64`) **1.77x-36.08x** faster (`25.6-385.5 us`, **46.9%** pool VRAM saved); `llama8b` (`32/8/128`) **2.64x-94.04x** faster (`38.9-4446.7 us`, **48.4%** pool VRAM saved).
    - **INT4 PagedAttention**: `qwen0.5b` (`14/2/64`) **2.61x-141.69x** faster (`24.6-345.1 us`, **71.9%** pool VRAM saved); `llama8b` (`32/8/128`) **4.39x-257.31x** faster (`35.8-4576.3 us`, **73.4%** pool VRAM saved).
- **Fused Single-Launch Quantized Paged KV Scatter & `PagedKVCache(kv_cache_dtype="fp16" | "bf16" | "int8" | "int4")`**:
  - Added `triton_paged_kv_quant_scatter_int8` and `triton_paged_kv_quant_scatter_int4` writing new K+V tokens directly into quantized physical `(block_id, block_offset)` slots + scales/zeros in one Triton launch (**32/32 bit-exact** vs PyTorch reference, CUDA-Graph safe, negative slot skipping).
  - Extended `PagedKVCache` / `PagedKVLayer` with `kv_cache_dtype`, `kv_quant_mode`, and `kv_group_size`, preserving full Copy-on-Write (`fork_prefix`) ref-counting (cloning quantized blocks + scales + zeros on CoW split), accurate `vram_bytes()` / `active_vram_bytes()` / `fp16_static_equivalent_bytes()`, static CUDA-Graph decode mode, and automatic Hugging Face `"w4a16_flash_decode"` attention dispatch.
- **End-to-end `Qwen/Qwen2.5-0.5B-Instruct` on RTX 4060** (`fuse_all=True`, 64 greedy tokens):
  - `B=1` `PagedKVCache`: INT8 achieves **123.93 tok/s** CUDA-Graph (**64/64** eager==CG match, **0.5977 MiB** active KV VRAM — **-46.87%** vs FP16 `PagedKVCache`, **-97.51%** vs `StaticCache(2048)`); INT4 achieves **123.97 tok/s** CUDA-Graph (**64/64** eager==CG match, **0.3164 MiB** active KV VRAM — **-71.88%** vs FP16 `PagedKVCache`, **-98.68%** vs `StaticCache(2048)`).
  - `B=4` CoW Shared-Prefix (`110`-token system prompt forked across 4 sequences, 30 physical blocks with 6 shared): INT8 reaches **355.41 tok/s** CUDA-Graph (**2.9883 MiB** active KV — **-96.89%** vs `StaticCache(2048)`), INT4 reaches **358.76 tok/s** CUDA-Graph (**1.5820 MiB** active KV — **-98.35%** vs `StaticCache(2048)`).
- **`w4a16-bench` CLI & Tests**:
  - Added `--int8-paged-decode` and `--int4-paged-decode` to `w4a16-bench` (Markdown tables with `Pool VRAM Saved` + `int8_paged_decode_results` / `int4_paged_decode_results` JSON fields).
  - Expanded CPU unit test suite to **142 tests** (`pytest tests/test_cpu.py`: 142 passed), with `check_fused.py` and `test_checkpoint.py` (`ALL_OK True`) passing.

## v2.3.0 (2027-01-02)

- **Pure-Triton Zero-Copy GQA PagedAttention Decode (`triton_paged_decode_attn`)**:
  - Added single-stage (`_triton_paged_decode_attn_kernel`) and deterministic SM-aware Split-KV (`_triton_paged_decode_splitk_kernel`, reusing `_triton_flash_decode_reduce_kernel`) Triton kernels that read directly from non-contiguous `[num_blocks, H_kv, block_size, D]` physical KV pools via `block_tables` (`[B, max_blocks]`) and `seq_lens` (`[B]`) with online FP32 softmax — zero `repeat_kv` and zero contiguous KV gathering.
  - Supports `[B, H_q, 1, D]` and `[B, H_q, D]` queries, GQA (`H_q % H_kv == 0`), `fp16`/`bf16`, `D in (32, 64, 128, 256)`, power-of-2 `block_size` (default `16`, also `32`), and clean PyTorch fallback on CPU.
  - Registered as `torch.ops.w4a16_triton.paged_decode_attn` via `torch.library.custom_op` (**4/4 `torch.library.opcheck`**, **124/124** GPU parity + determinism checks across shuffled physical blocks, variable `seq_lens`, and shared prefix blocks with `max_err_fp16=0.000977`, `max_err_bf16=0.001953`, and **4/4** CUDA-Graph capture+replay checks).
  - Verified on RTX 4060 (`w4a16-bench --paged-decode`, `fp16`, shuffled non-contiguous `block_size=16` pool vs contiguous PyTorch `repeat_kv + SDPA` across `L=128..2048`):
    - `qwen0.5b` (`14/2/64`): `B=1` **24.6-60.4 us** (**2.86x-7.12x**), `B=4` **25.1-162.8 us** (**2.13x-13.88x**), `B=8` **28.7-178.2 us** (**3.87x-24.11x**), `B=16` **28.7-249.9 us** (**4.72x-41.29x**).
    - `llama8b` (`32/8/128`): `B=1` **38.4-193.5 us** (**2.40x-12.23x**), `B=4` **51.2-608.3 us** (**2.48x-29.50x**), `B=8` **80.9-1070.1 us** (**4.86x-64.32x**), `B=16` **145.4-2091.0 us** (**4.98x-71.61x**).
- **Fused Single-Launch Paged KV Scatter (`triton_paged_kv_scatter`) & `PagedKVCache`**:
  - Added `_reshape_and_cache_paged_kernel` writing new K and V tokens (`[num_tokens, H_kv, D]` or `[B, H_kv, T, D]`) into physical `(block_id, block_offset)` slots in one Triton launch (**16/16 bit-exact** vs PyTorch reference, CUDA-Graph safe, negative slot skipping).
  - Added `PagedKVCache` / `PagedKVLayer` with dynamic physical block allocation (`allocate_seq`, `free_seq`, `append_slots`), zero-copy **Copy-on-Write (CoW) shared system-prompt prefix blocks** (`fork_prefix` with reference counting), `block_tables_tensor()`, `seq_lens_tensor()`, `utilization()`, `vram_bytes()` / `active_vram_bytes()`, static GPU decode buffers (`prepare_static_decode_buffers` / `step_decode_static`), and native Hugging Face `Cache` + `"w4a16_flash_decode"` attention dispatch.
- **End-to-end `Qwen/Qwen2.5-0.5B-Instruct` on RTX 4060** (`fuse_all=True`, 64 greedy tokens):
  - `B=1` `PagedKVCache`: **64/64 exact greedy match** vs `StaticCache` (both eager and CUDA-Graph), **125.57 tok/s** CUDA-Graph throughput (vs `118.04 tok/s` `StaticCache` CG at `max_cache_len=2048`) with **-96.1% active KV VRAM** (`0.938 MiB` vs `24.00 MiB`).
  - `B=4` CoW Shared-Prefix (`111`-token shared system prompt forked across 4 sequences): **392.25 tok/s** CUDA-Graph decode, **-94.14% active KV VRAM** vs `StaticCache(2048)` (`5.625 MiB` vs `96.00 MiB`), and **-37.5% physical blocks** vs unshared `PagedKVCache` (`30` vs `48` blocks).
- **`w4a16-bench` CLI & Tests**:
  - Added `--paged-decode` to `w4a16-bench` (Markdown table + `paged_decode_results` JSON field).
  - Expanded CPU unit test suite to **137 tests** (`pytest tests/test_cpu.py`: 137 passed), with `check_fused.py` and `test_checkpoint.py` (`ALL_OK True`) passing.

## v2.2.0 (2027-01-02)

- **Native Packed INT4 Static KV Cache (`Int4StaticCache` / `Int4StaticLayer` / `kv_cache_dtype="int4"`)**:
  - Packs **2x 4-bit quantized KV values per `uint8` byte** (`[B, H_kv, max_len, D // 2]` uint8, even-low / odd-high nibble layout) with per-token or per-group (`kv_group_size`) asymmetric (`0..15` + `scale` + `zero`) or offset-binary symmetric (`-7..7` stored as `+8`) quantization, cutting KV cache VRAM by **68.8%-73.4%** vs FP16 while remaining 100% CUDA-Graph safe and API-compatible with `StaticCache` / `Int8StaticCache`.
  - Added fused single-launch `_quantize_scatter_kv_int4_t1_kernel` (IEEE `tl.div_rn` + `rint`, **16/16 bit-exact** vs PyTorch `_quantize_kv_int4`) inside `Int4StaticLayer.update(...)` so `T=1` decode quantizes, packs, and scatters K+V+scales+zeros in one Triton launch and passes raw packed `uint8` buffers directly to `triton_int4_flash_decode_attn`.
- **Native On-the-Fly INT4 KV Flash-Decode Attention (`triton_int4_flash_decode_attn`)**:
  - Pure-Triton single-stage (`_triton_int4_flash_decode_attn_kernel`) and deterministic SM-aware Split-KV (`_triton_int4_flash_decode_splitk_kernel`, reusing `_triton_flash_decode_reduce_kernel`) kernels reading packed `[B, H_kv, max_len, D // 2]` uint8 K/V directly from HBM and **unpacking + dequantizing 4-bit nibbles inside SRAM registers on the fly** during online FP32 softmax — zero FP16 KV cache materialization in HBM.
  - Supports `[B, H_q, 1, D]` and `[B, H_q, D]` queries, GQA (`H_q % H_kv == 0`), `fp16`/`bf16`, `D in (32, 64, 128, 256)`, asymmetric & symmetric modes, optional head-dim grouping, optional additive `attn_mask` (`HAS_MASK`) for `B > 1` batched decode, and clean PyTorch fallback on CPU.
  - Registered as `torch.ops.w4a16_triton.int4_flash_decode_attn` via `torch.library.custom_op` (**4/4 `torch.library.opcheck`**, **192/192** GPU parity + determinism checks with `max_err_fp16=0.000488`, `max_err_bf16=0.003906`, and **4/4** CUDA-Graph capture+replay checks).
  - Verified on RTX 4060 (`w4a16-bench --int4-flash-decode`, `fp16`, `max_len=2048` vs dequant + `repeat_kv` + SDPA):
    - `qwen0.5b` (`14/2/64`, **71.9% KV VRAM saved**): `B=1` **23.6-55.3 us** (**4.67x-10.91x**), `B=4` **24.6-122.9 us** (**4.24x-21.35x**), `B=8` **25.6-208.9 us** (**5.34x-43.44x**) across `L=128..2048`.
    - `llama8b` (`32/8/128`, **73.4% KV VRAM saved**): `B=1` **25.6-96.3 us** (**9.06x-33.80x**), `B=4` **33.8-267.8 us** (**35.45x-281.29x**), `B=8` **50.2-503.8 us** (**37.76x-379.14x**) across `L=128..2048`.
- **End-to-End Integration (`CUDAGraphDecoder`, `w4a16-serve`, `w4a16-bench`)**:
  - Wired `kv_cache_dtype="int4"` into `CUDAGraphDecoder` (routing `"w4a16_flash_decode"` directly to `triton_int4_flash_decode_attn` for both `B=1` and `B>1`), `w4a16-serve --kv-cache-dtype int4`, and `w4a16-bench --int4-flash-decode` (with `KV VRAM Saved` column and JSON field `int4_flash_decode_results`).
  - End-to-end `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_all=True`, RTX 4060, `fp16`, `max_cache_len=2048`, 64 greedy tokens):
    - `B=1, kv_cache_dtype="int4"`: **47.92 -> 114.47 tok/s (2.39x)** vs Dequant+SDPA INT4 (matching FP16 `116.62 tok/s` while cutting KV VRAM by **71.88%**, `24.00 -> 6.75 MiB`; Layer 0 attention max diff `0.000015` vs Dequant+SDPA; `kv_group_size=32` gives `113.98 tok/s` at **68.75%** saved, `24.00 -> 7.50 MiB`).
    - `B=4` left-padded, `kv_cache_dtype="int4"`: **153.28 -> 426.62 tok/s (2.78x)** vs Dequant+SDPA INT4 (matching FP16 `431.35 tok/s` while cutting KV VRAM by **71.88%**, `96.00 -> 27.00 MiB`).
- **Tests**: `132/132` CPU unit tests (`pytest tests/test_cpu.py`), `192/192` GPU parity & determinism checks, `16/16` bit-exact `T=1` quantize-pack-scatter checks, `4/4` `opcheck`, `4/4` CUDA-Graph, `check_fused.py`, and `test_checkpoint.py` (`ALL_OK True`).

## v2.1.0 (2027-01-01)

- **Native On-the-Fly INT8/UINT8 KV Cache Flash-Decode Attention (`triton_int8_flash_decode_attn`)**:
  - Pure-Triton single-stage (`_triton_int8_flash_decode_attn_kernel`) and deterministic SM-aware Split-KV (`_triton_int8_flash_decode_splitk_kernel`, reusing `_triton_flash_decode_reduce_kernel`) kernels that read quantized `int8`/`uint8` KV tensors and per-token/per-group `scales` (+ `zeros` in asymmetric mode) directly from HBM and **dequantize inside SRAM registers on the fly** during online FP32 softmax — **zero FP16 KV cache materialization in HBM**, cutting KV memory traffic nearly in half.
  - Supports `[B, H_q, 1, D]` and `[B, H_q, D]` queries, GQA (`H_q % H_kv == 0`), `fp16`/`bf16`, power-of-2 head dims (`32, 64, 128, 256`), symmetric (`int8`) and asymmetric (`uint8`) modes, optional head-dim grouping (`num_groups`), optional additive `attn_mask`, and clean PyTorch fallback on CPU.
  - Registered as `torch.ops.w4a16_triton.int8_flash_decode_attn` via `torch.library.custom_op` (passes `torch.library.opcheck`, 120/120 GPU parity + determinism checks across `fp16`/`bf16`, `B=1,4,8`, `L=16..2048` with variable per-batch `cache_lens`, and 4/4 CUDA-Graph capture+replay checks).
  - Added fused single-launch `_quantize_scatter_kv_t1_kernel` (using IEEE `tl.div_rn` + `rint`, bit-exact vs PyTorch `_quantize_kv`) inside `Int8StaticLayer.update(...)` so `T=1` INT8 KV decode quantizes and scatters K+V in one Triton launch and passes raw `uint8`/`int8` buffers directly to `triton_int8_flash_decode_attn`.
  - Verified on RTX 4060 (`w4a16-bench --int8-flash-decode`, `fp16`, `max_len=2048` vs dequant + `repeat_kv` + SDPA):
    - `qwen0.5b` (`14/2/64`, **46.9% KV VRAM saved**): `B=1` **21.5–44.0 µs** (**4.37×–8.95×**), `B=4` **15.4–94.2 µs** (**4.08×–25.13×**), `B=8` **24.6–128.0 µs** (**6.05×–31.38×**) across `L=128..2048`.
    - `llama8b` (`32/8/128`, **48.4% KV VRAM saved**): `B=1` **24.6–85.5 µs** (**6.12×–21.27×**), `B=4` **25.6–235.5 µs** (**7.70×–70.96×**), `B=8` **42.0–409.6 µs** (**14.20×–138.44×**) across `L=128..2048`.
- **Batched `B > 1` Zero-Copy Flash-Decode in `CUDAGraphDecoder` & `w4a16-serve`**:
  - Added optional additive `attn_mask` (`HAS_MASK`) support to both `triton_flash_decode_attn` and `triton_int8_flash_decode_attn`, enabling `CUDAGraphDecoder(..., batch_size > 1, use_flash_decode=True)` (and `w4a16-serve` continuous batching) to run zero-copy Flash-Decode with left-padded prompts, inactive slots, and `prefill_slot` holes.
  - Registered `"w4a16_flash_decode"` in `transformers.masking_utils.ALL_MASK_ATTENTION_FUNCTIONS` (mirroring `"sdpa"`) and updated `_static_cache_lens` for single-token chunked prefill steps, ensuring bit-exact multi-chunk CUDA-Graph prefill parity.
- **`w4a16-bench --int8-flash-decode` CLI**:
  - Added `--int8-flash-decode` to `w4a16-bench` with Markdown tables (`format_int8_flash_decode_markdown_table`, including `KV VRAM Saved`) and JSON report field `int8_flash_decode_results`.
- **End-to-End `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_all=True`, RTX 4060, `fp16`, 64 greedy tokens)**:
  - `B=1`, `max_cache_len=2048`, `kv_cache_dtype="int8"`: **64/64 exact greedy match**, **58.20 → 116.22 tok/s (2.00×)** — matching FP16 (`116.67 tok/s`) while cutting KV VRAM by **46.9%** (`24.00 → 12.75 MB`).
  - `B=4` left-padded batched decode, `kv_cache_dtype="fp16"`: **256/256 (64/64 per slot) exact match**, **330.09 → 437.19 tok/s (1.32×)** at `max_cache_len=1024` and **263.63 → 434.32 tok/s (1.65×)** at `max_cache_len=2048`.
  - `B=4` left-padded batched decode, `kv_cache_dtype="int8"`: **257.62 → 435.57 tok/s (1.69×)** at `max_cache_len=1024` (`25.50 MB` KV) and **206.57 → 435.74 tok/s (2.11×)** at `max_cache_len=2048` (`51.00 MB` vs `96.00 MB` FP16, **46.9% KV VRAM saved**).

## v2.0.0 (2027-01-01)

- **Pure-Triton CUDA-Graph-Safe Zero-Copy GQA Flash-Decode Attention (`triton_flash_decode_attn`)**:
  - Single-token decode attention kernels (`_triton_flash_decode_attn_kernel`, plus static SM-aware deterministic Split-KV `_triton_flash_decode_splitk_kernel` + `_triton_flash_decode_reduce_kernel` for long contexts) using online FP32 softmax over `BLOCK_N` KV tiles.
  - Maps `q_head_idx // (H_q // H_kv)` directly to `kv_head_idx` with **zero HBM `repeat_kv` materialization**, reading only `0..cache_lens[b]` active KV entries via a static GPU `cache_lens` tensor updated in-place before CUDA-Graph replay.
  - Supports `[B, H_q, 1, D]` and `[B, H_q, D]` queries, `fp16`/`bf16`, GQA (`H_q % H_kv == 0`), power-of-2 head dims (`32, 64, 128, 256`), and clean PyTorch fallback on CPU or unsupported shapes.
  - Registered as `torch.ops.w4a16_triton.flash_decode_attn` via `torch.library.custom_op` (passes `torch.library.opcheck`, 48/48 GPU parity + determinism checks across `fp16`/`bf16`, `B=1,4,8`, `L=16..2048` with variable per-batch `cache_lens`, and CUDA-Graph capture+replay).
  - Verified on RTX 4060 (`fp16`, `max_len=2048` static KV cache vs PyTorch `repeat_kv + F.scaled_dot_product_attention`):
    - `qwen0.5b` (`14/2/64`): `B=1` **21.5–42.0 µs** (**4.17×–8.14×**), `B=4` **15.4–93.2 µs** (**3.71×–22.67×**), `B=8` **17.4–113.7 µs** (**6.07×–39.47×**) across `L=128..2048`.
    - `llama8b` (`32/8/128`): `B=1` **24.6–91.6 µs** (**5.04×–18.71×**), `B=4` **28.7–242.7 µs** (**6.19×–52.46×**), `B=8` **46.1–455.2 µs** (**11.44×–112.93×**) across `L=128..2048`.
- **`CUDAGraphDecoder` Flash-Decode Integration & `w4a16-serve --fuse-all`**:
  - Wired zero-copy `triton_flash_decode_attn` directly into `CUDAGraphDecoder(..., use_flash_decode=True)` (default on for `B=1`, compatible with both `fp16` `StaticCache` and `int8` `Int8StaticCache`, while automatically delegating prefill `S > 1` and multi-slot masked batches to SDPA) and `quantize_model_w4a16(..., fuse_flash_decode=True / fuse_all=True)`.
  - Added `--fuse-all` CLI flag to `w4a16-serve` (`W4A16ServerEngine.from_pretrained`, `from_checkpoint`, and `--save-checkpoint`) to activate all 6 fusions (`SwiGLU + QKV + RMSNorm + RoPE + Residual+RMSNorm + Flash-Decode`) in one flag.
- **`w4a16-bench --flash-decode` CLI**:
  - Added `--flash-decode` and `--seq-lens` (default `128,512,1024,2048`) to `w4a16-bench` with Markdown tables and JSON report field `flash_decode_results`.
- **End-to-End `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_all=True`, RTX 4060, `fp16`, 64 greedy tokens)**:
  - **64/64 exact greedy match** across all cache lengths and both `fp16` and `int8` KV caches, keeping CUDA-Graph decode flat at **~118.5 tok/s** even as `max_cache_len` grows:
    - `max_cache_len=256`: **112.46 → 118.57 tok/s (1.05×)**
    - `max_cache_len=1024`: **81.09 → 118.53 tok/s (1.46×)**
    - `max_cache_len=2048`: **62.11 → 118.45 tok/s (1.91×)**

## v1.9.0 (2027-01-01)

- **Pure-Triton CUDA-Graph-Safe Fused `RoPE` (`triton_rotary_emb`, `fuse_rope=True`)**:
  - Single-launch Triton kernel (`_triton_rotary_emb_kernel`) applying half-rotated RoPE to both Q `[B, H_q, S, D]` and K `[B, H_kv, S, D]` simultaneously in one launch with GQA (`H_q != H_kv`), `fp16`/`bf16`/`fp32`, arbitrary even `head_dim <= 512`, 2D/3D/4D `cos`/`sin` broadcast, and clean CPU fallback.
  - Registered as `torch.ops.w4a16_triton.rotary_emb` via `torch.library.custom_op` (passes `torch.library.opcheck` and CUDA-Graph capture+replay).
  - Wired per-instance into `quantize_model_w4a16(..., fuse_rope=True)` with zero global mutation and zero checkpoint `state_dict` changes, preserving HF `Cache` / `past_key_values` / SDPA / FlashAttention compatibility.
  - Verified on RTX 4060 (`fp16`): `qwen0.5b` (`14/2/64`) **9.2 µs** vs `33.8–36.9 µs` PyTorch (**3.67×–4.00×** across `S=1,4,8`); `llama8b` (`32/8/128`) **9.2–10.2 µs** vs `37.9–39.9 µs` PyTorch (**3.90×–4.22×**).
- **Pure-Triton CUDA-Graph-Safe Fused `Residual + RMSNorm` (`triton_add_rms_norm`, `fuse_residual_rmsnorm=True`)**:
  - Single-pass Triton kernel (`_triton_add_rms_norm_kernel`) computing `updated_residual = x + residual` and `normed = rms_norm(updated_residual, weight, eps)` (FP32 variance + IEEE `1.0 / tl.sqrt`) in one launch, eliminating 1 launch + 2 HBM round-trips per norm with **0 / 17,920** bit-exact parity on both outputs vs PyTorch (`20×896 fp16`).
  - Registered as `torch.ops.w4a16_triton.add_rms_norm` via `torch.library.custom_op` (`opcheck` PASS + CUDA-Graph safe) and wired into `quantize_model_w4a16(..., fuse_residual_rmsnorm=True)` for `Qwen2DecoderLayer` / `LlamaDecoderLayer` / `MistralDecoderLayer`.
  - Verified on RTX 4060 (`fp16`): `qwen0.5b` (`H=896`) **9.2–9.7 µs** vs `36.9–37.9 µs` PyTorch (**3.79×–4.11×** across `M=1,4,8`); `llama8b` (`H=4096`) **10.2 µs** vs `36.9–41.0 µs` PyTorch (**3.60×–4.00×**).
- **One-Flag `fuse_all=True` Preset & `w4a16-bench` CLI**:
  - `quantize_model_w4a16(..., fuse_all=True)` enables all 5 CUDA-Graph-safe fusions (`fuse_swiglu`, `fuse_qkv`, `fuse_rmsnorm`, `fuse_rope`, `fuse_residual_rmsnorm`) in one flag and reports all fused counts in `report`.
  - Added `--rope` and `--add-rmsnorm` flags to `w4a16-bench` with Markdown tables and JSON report fields (`rope_results`, `add_rmsnorm_results`).
- **End-to-End `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_all=True`, RTX 4060, `fp16`)**:
  - Fuses 24 MLPs + 24 QKV blocks + 49 RMSNorm layers + 24 RoPE attention blocks + 24 Residual+RMSNorm decoder layers with **64/64 exact greedy token match** in both eager and CUDA-Graph decode.
  - Eager decode: **28.06 → 40.26 tok/s** (**1.43×** vs baseline, vs `38.88 tok/s` in v1.8.0).
  - CUDA-Graph decode: **78.73 → 112.45 tok/s** (**1.43×** vs baseline, vs `86.28 tok/s` in v1.8.0 on the same run).
- **Verification**:
  - CPU unit tests **118/118**, GPU kernel parity/determinism/`opcheck`/CUDA-Graph **52/52**, `check_fused.py` **64/64 + OPCHECK**, and `test_checkpoint.py` **`ALL_OK True`**.

## v1.8.0 (2027-01-01)

- **Fused `W4A16QKV` Attention Projection & `quantize_model_w4a16(..., fuse_qkv=True)`**:
  - Packs `q_proj`, `k_proj`, and `v_proj` (`nn.Linear` or `W4A16Linear`) into one contiguous `[K//8, q_dim + k_dim + v_dim]` W4A16 weight with full GQA (`q_dim != k_dim == v_dim`), optional per-projection biases (e.g. Qwen2.5), AWQ `input_scale`, zero-copy `torch.split` output, and checkpoint save/reload support (`fused_qkv_modules`).
  - Eliminates 2 kernel launches and 2 redundant HBM reads of `x` per attention layer while preserving RoPE, KV cache, and Hugging Face attention forward compatibility.
  - Verified on RTX 4060 (`fp16`): `qwen0.5b` (`896 -> 896+128+128`, with biases) **1.70×–2.04×** faster than 3 separate `W4A16Linear` calls (`24.6–35.3 µs` vs `47.1–63.0 µs`, **1.03×–1.50×** vs dense eager); `llama8b` (`4096 -> 4096+1024+1024`) **1.87×–2.42×** faster than 3 separate `W4A16Linear` calls (`80.9–109.6 µs` vs `151.0–265.2 µs`, **2.54×–2.98×** vs dense eager).
- **Pure-Triton CUDA-Graph-Safe `RMSNorm` (`triton_rms_norm`, `W4A16RMSNorm`, `fuse_rmsnorm=True`)**:
  - Single-pass row-wise Triton kernel (`_triton_rms_norm_kernel`) with FP32 variance accumulation and IEEE `1.0 / tl.sqrt` for bit-exact parity (`0 / 17,920` differing elements vs PyTorch `Qwen2RMSNorm`), registered as `torch.ops.w4a16_triton.rms_norm` via `torch.library.custom_op` (passes all 4 `torch.library.opcheck` suites for `fp16` and `bf16`) with CPU fallback.
  - Drop-in `W4A16RMSNorm.from_module()` wired into `quantize_model_w4a16(..., fuse_rmsnorm=True)` for `Qwen2RMSNorm` / `LlamaRMSNorm` / `MistralRMSNorm` (excluding Gemma `1 + weight` norms).
  - Verified on RTX 4060 (`fp16`): `qwen0.5b` (`H=896`) **9.2 µs** vs `34.8–37.9 µs` PyTorch (**3.78×–4.11× faster** across `M=1,4,8,32`); `llama8b` (`H=4096`) **9.2–10.8 µs** vs `33.8–51.2 µs` PyTorch (**3.30×–4.76× faster**).
- **End-to-End `Qwen/Qwen2.5-0.5B-Instruct` (`fuse_swiglu=True, fuse_qkv=True, fuse_rmsnorm=True`, RTX 4060)**:
  - Fuses 24 MLPs + 24 QKV attention blocks + 49 RMSNorm layers with **64/64 exact greedy token match** vs baseline W4A16 across eager and CUDA-Graph decode.
  - Eager decode: **30.05 → 39.75 tok/s** (**1.32×**, vs `32.01 tok/s` in v1.7.0).
  - CUDA-Graph decode: **80.86 → 111.73 tok/s** (**1.38×**).
- **`w4a16-bench` CLI**:
  - Adds `--qkv` and `--rmsnorm` benchmark flags with Markdown tables and JSON report sections (`qkv_results`, `rmsnorm_results`).
- **Verification**:
  - CPU unit tests **114/114**, `W4A16QKV` GPU parity & determinism **8/8**, `triton_rms_norm` GPU parity & determinism **24/24**, `torch.library.opcheck` (`fp16` + `bf16`) **8/8 SUCCESS**, CUDA-Graph capture+replay bit-exact **PASS**, `check_fused.py` **64/64 + OPCHECK**, and `test_checkpoint.py` **PASS**.

## v1.7.0 (2027-01-01)

- **Tensor-Core Tiled W4A16 GEMM (`_w4a16_gemm_tiled_kernel`, `w4a16_gemm_tiled_triton`)**:
  - Covers `17 <= M <= TILED_GEMM_MAX_M` (512) for prefill, speculative verification, and high-concurrency batching without materializing the full `[K, N]` FP16/BF16 weight tensor in HBM.
  - Supports `fp16`/`bf16`, arbitrary `M > 16`, fused AWQ `input_scale`, L2-swizzled `GROUP_SIZE_M=8` tiling, bit-exact determinism, and CUDA-Graph capture/replay.
  - Verified on RTX 4060 (`fp16`): `llama8b gate_up` `M=32` **243.7 µs** (`0.9 MB` peak extra VRAM) vs old dequant fallback `1172.5 µs` (`112.9 MB`) — **4.81× faster** and **112 MB VRAM saved** (**2.11×** faster than eager dense); `M=64` **444.4 µs** (**2.74×** vs old / **1.28×** vs eager); `qwen7b gate_up` `M=32` **290.8 µs** (**4.79×** vs old / **2.15×** vs eager, **129.5 MB VRAM saved**).
- **Fused `W4A16SwiGLU` MLP module & `quantize_model_w4a16(..., fuse_swiglu=True)`**:
  - Packs `gate_proj` + `up_proj` (`nn.Linear` or `W4A16Linear`) into one contiguous `[K//8, 2 * N_inter]` W4A16 weight, reading `x` once and executing one W4A16 projection + `F.silu(gate) * up` with bias support and exported in `__all__`.
  - Verified on RTX 4060 (`fp16`): **1.02×–1.27×** faster than separate W4A16 `gate_proj + up_proj` (**1.25×–3.32×** vs eager dense) across `qwen0.5b`, `llama8b`, and `qwen7b`; `Qwen/Qwen2.5-0.5B-Instruct` E2E (`fuse_swiglu=True`, 24 MLPs fused) achieves **64/64 exact greedy token match** with eager **28.22 → 30.02 tok/s (1.064×)** and CUDA-Graph **78.70 → 79.15 tok/s**.
- **`w4a16-bench` CLI**:
  - Reports active kernel `Mode` (`gemv1` / `dot` / `tiled_gemm` / `dequant_cublas`) and adds `--swiglu` to benchmark `W4A16SwiGLU` vs separate projections.
- **Verification**:
  - CPU unit tests **108/108**, Tiled GEMM parity & determinism **100/100** + CUDA-Graph **4/4**, `W4A16SwiGLU` GPU parity **15/15**, `check_fused.py` **64/64 + OPCHECK**, and `test_checkpoint.py` **`ALL_OK True`**.

## v1.6.1

- **Data-driven `choose_split_k` (`"auto"`) heuristic**: calibrated directly from `v1.6.0` H100 SXM5 and A100 SXM4 Split-K benchmarks:
  - Consumer / low-SM GPUs (`sm_count < 64`, e.g. RTX 4060, RTX 3060): returns `1` for zero two-stage overhead.
  - High-SM GPUs (`sm_count >= 64`, e.g. H100, A100, L40S, RTX 4090): targets `split_k=8` on tall-K / 70B shapes (`K >= 8192`, including `llama70b` and 7B/8B `down_proj`, capturing `1.15x–2.45x` wins over `split_k=1`), targets `split_k=4` on wide-N batched MLP (`K < 8192`, `M >= 2`, `N >= 14336`, `K >= 3584`, capturing `1.10x–1.31x` wins on batched `gate_up`), and returns `1` on small projections (`q_proj`, `k_proj`, `M=1` `gate_up`), eliminating the 5–27% two-stage regression on small shapes.
- **Fused single-pass Triton Split-K reduction kernel (`_w4a16_splitk_reduce_kernel`)**: replaced the two-op `workspace.sum(dim=0).to(out_dtype)` (plus optional `out.copy_`) with a dedicated, static-unrolled FP32->FP16/BF16 Triton reduction kernel (`_reduce_splitk_triton`). 100% bit-deterministic, CUDA-Graph safe, and up to **1.34x faster** end-to-end on RTX 4060 for `split_k=4/8` (`q_proj M=1 sk=8`: `103.24 us` -> `77.15 us`, `gate_up M=4 sk=4`: `351.84 us` -> `323.90 us`).
- **Hot-path dispatch caching**: added `_DECODE_PLAN_CACHE` and fast-path `_get_device_props` / `parse_split_k` / `w4a16_linear_op` dispatch to eliminate per-token Python dict allocation and repeated heuristic parsing on the decode hot path.
- **Verification**: 104/104 CPU tests, 120/120 RTX 4060 Split-K parity & determinism cases (0 NaN), 8/8 bit-exact CUDA-Graph capture/replay (`split_k=4,8`, `M=1,4`, `fp16`/`bf16`), `check_fused.py` 64/64 + OPCHECK, `test_checkpoint.py` `ALL_OK True`, and `w4a16-bench` zero-regression verification (`llama8b gate_up bf16 M=1`: `149.5 us`, `3.14x` vs eager).

## v1.6.0

- **Deterministic two-stage Split-K W4A16 decode kernels**: added `_w4a16_gemv1_splitk_kernel` (`M=1`) and `_w4a16_dot_splitk_kernel` (`2 <= M <= 16`) with contiguous quantization-group-aligned K-slicing and a reusable per-device FP32 `[SPLIT_K, M, N]` workspace buffer (`_get_splitk_workspace`) reduced via `sum(dim=0).to(out_dtype)`. Eliminates `tl.atomic_add` non-determinism and contention while remaining 100% CUDA-Graph capture/replay safe for both `fp16` and `bf16`.
- **SM-aware adaptive Split-K heuristic & expanded autotune configs**: added `choose_split_k`, `parse_split_k`, `get_device_sm_count`, `get_device_arch`, `get_autotune_configs`, and `select_decode_tile_config` covering `BLOCK_N in {32, 64, 128}`, `num_warps in {4, 8}`, and `num_stages in {2, 3, 4}` for `sm_80` / `sm_89` / `sm_90`. Automatically saturates high-SM GPUs (H100, A100, L40S, RTX 4090) while keeping `split_k=1` on consumer GPUs (RTX 4060, RTX 3060) where `N` already fills SMs.
- **Public API & CLI `--split-k`**: exposed `split_k: int | str = "auto"` on `W4A16Linear`, `W4A16Linear.from_linear`, `w4a16_linear_triton`, `w4a16_linear_op`, `torch.ops.w4a16_triton.linear`, and `w4a16-bench --split-k auto|1|2|4|8` (with resolved `split_k` recorded in JSON rows and Markdown output).
- **Cross-architecture multi-GPU benchmark archive**: committed verified `v1.5.0` cloud benchmark JSON bundles for H100 SXM5, A100 SXM4, L40S, and RTX 4090 under `benchmarks/results/` and documented the 6-GPU + GeForce 940MX (`sm_50`) compatibility matrix in `README.md`.
- **Tests**: expanded CPU test suite to 103 passing tests (multi-GPU `choose_split_k` profiles, group-size alignment, autotune config space, `W4A16Linear` API, `w4a16-bench --split-k` CLI), plus RTX 4060 GPU verification (120/120 Split-K parity cases, bit-determinism, CUDA-Graph capture/replay with `split_k=4`, `check_fused.py` 64/64 + OPCHECK).

## v1.5.0

- **Iteration-level continuous batching (dynamic slot refill)** in `w4a16_triton.py` (`CUDAGraphDecoder.prefill_slot()`, `deactivate_slot()`, per-slot `_batched_active_mask_t`) and `w4a16_serve.py`:
  - Between decode steps, as soon as any slot finishes (EOS, `max_tokens`, stop sequence, balanced JSON object, client disconnect, or timeout), queued requests are immediately admitted into the freed slot(s) without waiting for the longest running request to finish.
  - Prefills only the newly admitted slot into its own slice of the batched static KV cache (supporting both `StaticCache` FP16/BF16 and `Int8StaticCache` with exact per-layer INT8 quantization parity) without disturbing active slots' KV entries, attention masks, or RoPE positions.
  - Adds `--no-continuous-batching` CLI toggle and exposes `slot_refills_total` / `w4a16_slot_refills_total` and `cancelled_requests_total` / `w4a16_cancelled_requests_total` on `GET /metrics` and `GET /metrics/prometheus`.
- **OpenAI Structured Outputs (`json_schema`) & Multi-Choice (`n > 1`)**:
  - `response_format: {"type": "json_schema", "json_schema": {"name": ..., "schema": ..., "strict": ...}}` on `/v1/chat/completions`: injects compact schema guidance, stops early on a complete balanced top-level JSON object, and provides zero-dependency `validate_json_schema()`.
  - `n` (`1..8`, default `1`) on `/v1/chat/completions` and `/v1/completions` (both non-streaming JSON and multiplexed SSE streaming with `stream_options.include_usage`), fanning out concurrently to coalesce into the batcher with summed `usage.completion_tokens`.
- **Production Server Hardening (`w4a16-serve`)**:
  - `--api-key <secret>` (or `W4A16_API_KEY` env var): constant-time `hmac.compare_digest` Bearer authentication on `/v1/*` and `/metrics*` (OpenAI-formatted `401 authentication_error`), keeping `GET /health` exempt for readiness probes.
  - **Client-disconnect cancellation**: mid-stream SSE disconnects immediately signal `cancel_event`, freeing the decode slot on the very next step and incrementing `cancelled_requests_total`.
  - `--request-timeout-s <float>`: optional per-request timeout returning `504 timeout_error` and freeing stalled slots cleanly.
  - Fixed missing `@torch.inference_mode()` on `CUDAGraphDecoder._decode_one_eager()` so deterministic seeded multi-choice requests run cleanly.
- **Verified RTX 4060 results** (`Qwen/Qwen2.5-0.5B-Instruct`, `g=128`, `bf16` + `int8` KV, `B=4`, 8 concurrent mixed-length requests: 4x16 + 4x96 `max_tokens`, `bench_v150_continuous_batch.json`):
  - **Continuous batching `B=4`**: **107.25 tok/s** (`3.83 s` wall, **1.99x** vs serial `B=1` at `54.00 tok/s`, **1.24x / +23.8%** vs static micro-batching `B=4` at `86.63 tok/s`), short-request p50 latency **`515.6 ms`** (**-66.3%** vs static `B=4` `1530.8 ms`), `slot_refills_total=4` (all 8 requests in 1 continuous batch).
  - **Exact greedy parity**: **8/8** exact match vs serial `B=1` in `fp16` (`slot_refills_total=4`).
  - **Live E2E**: `--api-key` (`200`/`401`/`200`), `json_schema` (`{"city": "Tokyo", "country": "Japan"}`, 0 validation errors), `n=3` multi-choice, mid-stream SSE disconnect cancellation (`cancelled_requests_total: 0 -> 1`, `active_requests: 0`), and Prometheus metrics all verified.
  - **Regressions**: **96/96** CPU unit tests across 7 `PYTHONHASHSEED` values, `check_fused.py` **64/64 PASS**, `test_checkpoint.py` **`ALL_OK True`**.

## v1.4.0

- **OpenAI API parity in `w4a16-serve` & `w4a16_triton.py`** (both `B=1` serial and `B>1` dynamic micro-batching, non-streaming JSON and SSE streaming):
  - `stream_options: {"include_usage": true}`: emits the standard final usage SSE chunk (`choices: []`, `usage: {prompt_tokens, completion_tokens, total_tokens}`) immediately before `data: [DONE]` on both `/v1/chat/completions` and `/v1/completions`.
  - `presence_penalty` & `frequency_penalty` (`-2.0` to `2.0`, default `0.0`): applies exact OpenAI logit penalties per generated token count (`logits[t] -= frequency_penalty * count[t] + presence_penalty * (count[t] > 0)`) in `apply_presence_frequency_penalty()`, `sample_next_token()`, `CUDAGraphDecoder.stream_generate()`, and batched `w4a16_serve` decoding with strict per-slot isolation.
  - `logprobs` & `top_logprobs` (`0..20`): returns OpenAI-standard `choices[0].logprobs.content` on `/v1/chat/completions` (JSON and per-token SSE deltas) and `choices[0].logprobs = {tokens, token_logprobs, top_logprobs}` on `/v1/completions`, with zero overhead when disabled.
  - `GET /metrics/prometheus`: exposes Prometheus text exposition (`text/plain; version=0.0.4; charset=utf-8`) with `w4a16_requests_total`, `w4a16_prompt_tokens_total`, `w4a16_completion_tokens_total`, `w4a16_active_requests`, `w4a16_batches_total`, `w4a16_batch_size_avg`, `w4a16_prefix_cache_hits_total`, `w4a16_prefix_cache_misses_total`, `w4a16_gpu_memory_allocated_bytes`, and `w4a16_model_info`.
- **HuggingFace Hub Repo-ID auto-loading**: `from_checkpoint()` and `w4a16-serve --checkpoint` now accept HuggingFace Hub repo IDs (`org/repo`) via `huggingface_hub.snapshot_download` with optional `revision` / `--revision`, respecting `HF_HUB_OFFLINE` with actionable offline errors.
- **Verification on RTX 4060 (`Qwen/Qwen2.5-0.5B-Instruct`, `g=128`, `bench_v140_openai_parity.json`)**: live `w4a16-serve --dtype bf16 --kv-cache-dtype int8 --max-batch-size 4` verified `stream_options.include_usage`, `logprobs=True, top_logprobs=3` (7/7 greedy top-1 match, finite negative logprobs), `presence_penalty=1.0, frequency_penalty=0.5` (repetition reduced from 48 to 13 occurrences, unique word ratio `0.021 -> 0.732`), `GET /metrics/prometheus` (HTTP 200, live GPU memory & counters), `logprobs=False` (`51.23 tok/s`) vs `logprobs=True, top_logprobs=5` (`45.55 tok/s`), 92/92 CPU tests across 7 `PYTHONHASHSEED` values, `check_fused.py` 64/64 PASS, and `test_checkpoint.py` `ALL_OK True`.

## v1.3.0

- Added `w4a16-bench` (`w4a16_bench.py`), a zero-extra-dependency GPU benchmark CLI registered in `[project.scripts]` and shipped inside the wheel (`--preset qwen0.5b|qwen7b|llama8b|custom`, `--shapes KxN,...`, `--batch 1,4,8`, `--dtype fp16|bf16`, `--group-size`, `--warmup`, `--iters`, `--compare-compile`, `--json`). Prints a Markdown table with latency, effective GB/s, and speedup vs eager (and optional `torch.compile(mode='max-autotune')`).
- Completed end-to-end `bfloat16` (`--dtype bf16` / `torch.bfloat16`) support across `W4A16Linear`, `Int8StaticCache`, `CUDAGraphDecoder`, `load_w4a16_checkpoint` / `from_checkpoint` (native, AutoAWQ, and GPTQ including `desc_act=True`), and `w4a16-serve`. Exposed `dtype` (`fp16` / `bf16`) in `GET /health` and `GET /metrics`.
- Fixed `CUDAGraphDecoder` initialization with Hugging Face `StaticCache` (`transformers` 5.x) by resetting `self.cache` before chunked-prefill warmup and graph capture so small `max_cache_len` values never overflow `cumulative_length`.
- Verified batched INT8 KV-cache serving (`w4a16-serve --max-batch-size 4 --kv-cache-dtype int8`) in both `fp16` and `bf16`.
- Added PyPI-ready packaging metadata (`pyproject.toml` `[project.urls]` / `w4a16-bench`), `twine check dist/*` validation in `.github/workflows/ci.yml`, and an OIDC Trusted Publishing `publish-pypi` job in `.github/workflows/release.yml` (gated by `vars.PYPI_PUBLISH_ENABLED == 'true'` or manual `workflow_dispatch` `publish_pypi=true`).
- Verified on RTX 4060 with `Qwen/Qwen2.5-0.5B-Instruct` (`g=128`, `bench_v130_bf16_cli.json`):
  - `w4a16-bench --preset qwen0.5b --batch 1,4,8`: up to **2.36x** vs eager in `fp16` (`gate_up` `896x4864` `M=1`: 23.0 us vs 54.3 us, 101.0 GB/s) and up to **1.89x** vs eager in `bf16` (`gate_up` `M=1`: 28.7 us vs 54.3 us, 81.2 GB/s; `down_proj` `M=1`: 36.4 us vs 50.2 us, 1.38x).
  - Native `from_checkpoint(..., dtype=torch.bfloat16)`: 168/168 `W4A16Linear` layers in `bfloat16`, 0 leftover meta tensors, peak load VRAM 647.29 MB (2.605 s), exact `0.0` max dequantized weight diff, 0 NaN logits, and 19/19 greedy decode match.
  - Live `w4a16-serve --max-batch-size 4 --kv-cache-dtype int8` (4 concurrent `/v1/chat/completions`, `max_tokens=64`, 2 SSE + 2 JSON, shared GPU):
    - `fp16`: 7.63 tok/s (`B=1`, 21.89 s) -> 18.69 tok/s (`B=4`, 8.08 s, **2.45x**), avg client TTFT -58.4%, peak VRAM 946.37 MB (-30.8% vs FP16 KV).
    - `bf16`: 7.35 tok/s (`B=1`, 21.63 s) -> 18.69 tok/s (`B=4`, 8.08 s, **2.54x**), avg client TTFT -53.6%, peak VRAM 873.09 MB (-36.2% vs FP16 KV).
- Regression: 86 CPU tests passed across 7 `PYTHONHASHSEED` values, `check_fused.py` passed 64/64, and `test_checkpoint.py` reported `ALL_OK True`.

## v1.2.0

- Added dynamic concurrent request micro-batching to `w4a16-serve` and `W4A16ServerEngine` via `--max-batch-size <int>` (default `1` for backward compatibility) and `--batch-wait-ms <float>` (default `10.0`).
- When `max_batch_size > 1`, a background micro-batcher coalesces concurrent `/v1/chat/completions` and `/v1/completions` requests (mix of streaming SSE and non-streaming JSON), left-pads heterogeneous prompt lengths, replays a single `B = max_batch_size` CUDA Graph with 4D causal/left-pad attention masks and per-slot RoPE `position_ids` in `CUDAGraphDecoder`, and streams per-slot tokens back with early completion on `eos_token_id`, `max_tokens`, and `stop` sequences. Requests specifying `seed` are isolated onto the deterministic `SPLIT_K=1` path.
- Added batching telemetry (`max_batch_size`, `batches_total`, `avg_batch_size`, `active_requests`) to `GET /metrics` and `max_batch_size` / `batch_wait_ms` to `GET /health`.
- Added native Hugging Face GPTQ `desc_act=True` (`g_idx` activation-order) checkpoint support in `repack_gptq_to_w4a16`, `from_gptq_checkpoint`, `from_checkpoint`, and `W4A16Linear` (via an optional `in_perm` input-channel permutation buffer with zero overhead when `desc_act=False` or `g_idx` is monotonic, plus native `save_w4a16_checkpoint` / `load_w4a16_checkpoint` roundtrip).
- Verified on RTX 4060 with `Qwen/Qwen2.5-0.5B-Instruct` (`g=128`, `bench_v120_batch_serve.json`):
  - 4 concurrent HTTP `/v1/chat/completions` requests (`max_tokens=64`, heterogeneous prompt lengths, 2 SSE + 2 JSON): `--max-batch-size 4` increased aggregate throughput from 56.53 tok/s (`B=1` serial, 2.724 s wall) to 108.46 tok/s (`B=4` batched, 1.420 s wall) — a **1.92x speedup** — while cutting average client TTFT by 67.2% (518.03 ms vs 1,577.65 ms) with 4/4 exact greedy text matches and +16.25 MB peak VRAM (1,367.91 MB vs 1,351.66 MB).
  - Native GPTQ `desc_act=True` (shuffled `g_idx` across all 168 linear layers): peak load VRAM 756.80 MB vs 1,204.70 MB for `from_pretrained()` + quantize (-37.2%), exact 0.0 max dequantized weight diff across all 168 layers, 0 leftover meta tensors, and 32/32 greedy decode match.
- Regression: 81 CPU tests passed across 7 `PYTHONHASHSEED` values, `check_fused.py` passed 64/64, and `test_checkpoint.py` reported `ALL_OK True`.

## v1.1.0

- Added native loading of Hugging Face AutoAWQ (4-bit GEMM, `zero_point` true or false) and GPTQ (4-bit, `desc_act=False`) safetensors checkpoints. `from_awq_checkpoint`, `from_gptq_checkpoint`, and the auto-detecting `from_checkpoint` unpack and repack the INT4 weights into `W4A16Linear`, including sharded `model.safetensors.index.json` checkpoints. Unsupported layouts (AWQ non-GEMM versions, GPTQ act-order, bits other than 4) raise a clear error.
- `detect_checkpoint_format` distinguishes native `w4a16`, AutoAWQ, and GPTQ directories.
- The model skeleton is built on the meta device when no model is passed, so dense FP16 weights are never materialized. Non-persistent meta buffers such as rotary `inv_freq` are rebuilt, and tied `lm_head` weights are re-tied.
- `w4a16-serve --checkpoint <dir>` and `W4A16ServerEngine.from_checkpoint` accept AutoAWQ and GPTQ directories as well as native W4A16 serving checkpoints. `/health` and `/metrics` report `checkpoint_format`.
- Verified on RTX 4060 with `Qwen/Qwen2.5-0.5B-Instruct` exported as AutoAWQ and GPTQ (`g=128`): `from_checkpoint()` peak VRAM 451.77 MB versus 1,204.70 MB for `from_pretrained()` followed by quantization (-752.93 MB, -62.5%). All 168 linear layers loaded as `W4A16Linear`, with 0 leftover meta tensors and the tied `lm_head` preserved. The dequantized weights matched the exported reference exactly (max abs diff 0.0), and 32-token greedy decode matched the dense FP16 reference 32/32 for both formats. Prefill logits differed from that dense reference by at most 0.189453 (mean 0.009867), from FP16 accumulation order and fused-bias rounding rather than the weights.
- `w4a16-serve --checkpoint <awq_dir>` answered `/health` (`status: ok`, `checkpoint_format: awq`), `/v1/chat/completions`, and `/metrics` (`loaded_from_checkpoint: true`).
- Regression: 74 CPU tests passed, `check_fused.py` passed 64/64, and `test_checkpoint.py` reported `ALL_OK True`.

## v1.0.0

- Added `seed` and `repetition_penalty` to `sample_next_token`, `CUDAGraphDecoder.generate`, and `CUDAGraphDecoder.stream_generate`.
- `seed` uses a local `torch.Generator` and does not change the global RNG. Seeded sampling recomputes the prompt (no prefix reuse) and runs eager prefill/decode with `SPLIT_K=1`, because split-K `atomic_add` and INT8 prefix reuse otherwise made repeated seeded samples differ.
- `repetition_penalty` follows the Hugging Face / Keskar rule: positive logits of tokens already seen in the prompt or generated output are divided by the penalty, and negative logits are multiplied by it.
- `w4a16-serve` accepts `seed` and `repetition_penalty` on `/v1/chat/completions` and `/v1/completions`.
- Added `W4A16ServerEngine.from_checkpoint`, `save_serving_checkpoint`, `--checkpoint`, and `--save-checkpoint`. A serving checkpoint stores packed W4A16 weights plus `config.json` and tokenizer files, and loads INT4 weights onto the GPU from a meta skeleton without materializing the dense FP16 weights on the GPU.
- Added `GET /metrics` with uptime, request counts, prompt/cached/completion token totals, prefix-cache hit rate, average TTFT, average decode tokens/s, KV cache dtype, and prefill chunk size.
- Added CPU tests, this changelog, and `.github/workflows/release.yml`.

## v0.9.0

- CUDA-Graph chunked prefill for short B=1 suffixes (`prefill_chunk_size=32` by default).
- OpenAI `tools` / `tool_choice` and `response_format: {"type": "json_object"}` in `w4a16-serve`.

## v0.8.0

- Multi-turn prefix KV-cache reuse.
- Stop sequences and `POST /v1/completions`.

## v0.7.0

- Asymmetric and optional groupwise `Int8StaticCache`.
- OpenAI-compatible local streaming server `w4a16-serve`.

## v0.6.0

- Streaming and sampling on `CUDAGraphDecoder` (`temperature`, `top_k`, `top_p`, EOS early stop).
- `logits_to_keep=1` prefill memory reduction and INT8 static KV cache.

## v0.5.0

- `CUDAGraphDecoder` on `StaticCache`.
- Fused Triton prefill dequantization.

## v0.4.0

- Small-batch and small-matrix decode improvements.

## Earlier

- Fused W4A16 Triton decode kernels, AWQ scaling, `W4A16Linear`, and packed checkpoints.
