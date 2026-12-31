# Changelog

All notable changes to `w4a16-triton` are listed here. Measurements are from an RTX 4060 unless noted, and the GPU was shared with another workload, so absolute latency depends on the machine.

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
