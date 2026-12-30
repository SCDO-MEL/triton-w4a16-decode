#!/usr/bin/env python3
"""v0.7.0 benchmark & live server smoke test on RTX 4060.

Compares:
  - fp16 StaticCache
  - int8-sym  (per-head symmetric INT8)
  - int8-asym (per-head asymmetric UINT8 + scale + zero_point)
  - int8-asym-g32 (group_size=32 asymmetric UINT8 + scale + zero_point)

And runs a live end-to-end HTTP + SSE smoke test against w4a16_serve.
"""
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:native")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import gc
import json
import math
import statistics
import sys
import threading
import time
import urllib.request

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W
import w4a16_serve as S
import bench_real_model as B


def verify_triton_dequant_exact() -> dict:
    """Verify Triton KV dequant kernels are bit-exact against PyTorch fp32 reference."""
    res = {}
    torch.manual_seed(0)
    for head_dim in (64, 128):
        for g in (None, 32):
            G = 1 if g is None else head_dim // g
            GD = head_dim // G
            # Asymmetric
            q_u8 = torch.randint(0, 256, (2, 4, 32, head_dim), dtype=torch.uint8, device="cuda")
            s = (torch.rand(2, 4, 32, G, dtype=torch.float16, device="cuda") * 0.1 + 1e-4).contiguous()
            z = (torch.randn(2, 4, 32, G, dtype=torch.float16, device="cuda") * 2.0).contiguous()
            out_tri = W._dequant_kv_uint8_asym(q_u8, s, z)
            if G == 1:
                out_ref = (q_u8.float() * s.float() + z.float()).to(torch.float16)
            else:
                out_ref = (q_u8.view(2, 4, 32, G, GD).float() * s.unsqueeze(-1).float() + z.unsqueeze(-1).float()).to(torch.float16).view(2, 4, 32, head_dim)
            diff = (out_tri - out_ref).abs().max().item()
            assert diff == 0.0, f"asym dequant mismatch D={head_dim} g={g}: {diff}"
            res[f"asym_D{head_dim}_g{g}_max_diff"] = float(diff)

            # Symmetric
            q_i8 = torch.randint(-127, 128, (2, 4, 32, head_dim), dtype=torch.int8, device="cuda")
            out_tri_s = W._dequant_kv_int8(q_i8, s)
            if G == 1:
                out_ref_s = (q_i8.float() * s.float()).to(torch.float16)
            else:
                out_ref_s = (q_i8.view(2, 4, 32, G, GD).float() * s.unsqueeze(-1).float()).to(torch.float16).view(2, 4, 32, head_dim)
            diff_s = (out_tri_s - out_ref_s).abs().max().item()
            assert diff_s == 0.0, f"sym dequant mismatch D={head_dim} g={g}: {diff_s}"
            res[f"sym_D{head_dim}_g{g}_max_diff"] = float(diff_s)
    return res


def load_w4a16_model(model_name: str, group_size: int = 128):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16)
    model.eval()
    model, report = W.quantize_model_w4a16(model, group_size=group_size)
    model.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    return tok, model, report


def build_prompt(tok, batch: int, prompt_len: int) -> torch.Tensor:
    ids = tok(" ".join(B.PARAS), return_tensors="pt").input_ids[0]
    if ids.numel() < prompt_len:
        ids = ids.repeat(prompt_len // ids.numel() + 1)
    return ids[:prompt_len].unsqueeze(0).repeat(batch, 1).to("cuda")


@torch.inference_mode()
def eval_kv_accuracy(model, tok, kv_configs: list[dict], prefill_len: int = 32, eval_len: int = 224, greedy_steps: int = 64) -> dict:
    """Evaluate 224-token PPL (after 32-token prefill), teacher-forced top-1 match vs fp16, and greedy match vs fp16."""
    ids_full = tok(" ".join(B.PARAS), return_tensors="pt").input_ids[0]
    total_need = prefill_len + eval_len + 1
    if ids_full.numel() < total_need:
        ids_full = ids_full.repeat(total_need // ids_full.numel() + 1)
    seq = ids_full[:total_need].unsqueeze(0).to("cuda")
    prompt_greedy = seq[:, :64]

    results = {}
    fp16_tf_preds = None
    fp16_greedy = None

    for cfg in kv_configs:
        name = cfg["name"]
        with W.CUDAGraphDecoder(
            model,
            batch_size=1,
            max_cache_len=512,
            warmup_steps=2,
            kv_cache_dtype=cfg["kv_cache_dtype"],
            kv_quant_mode=cfg.get("kv_quant_mode", "asymmetric"),
            kv_group_size=cfg.get("kv_group_size", None),
        ) as dec:
            nll_sum = 0.0
            preds = []
            logits = dec.prefill(seq[:, :prefill_len])
            for t in range(eval_len):
                target = seq[:, prefill_len + t]
                logp = F.log_softmax(logits[:, -1, :].float(), dim=-1)
                nll_sum += float(-logp[0, int(target[0].item())].item())
                preds.append(int(logits[:, -1, :].argmax(-1).item()))
                if t + 1 < eval_len:
                    logits = dec.decode_one(seq[:, prefill_len + t : prefill_len + t + 1])
            ppl = math.exp(nll_sum / eval_len)

            # Greedy 64-token generation
            greedy_out = dec.generate_greedy(prompt_greedy, greedy_steps)[0].tolist()
            kv_bytes = dec.cache_memory_bytes()

        if name == "fp16":
            fp16_tf_preds = preds
            fp16_greedy = greedy_out

        tf_match = sum(a == b for a, b in zip(preds, fp16_tf_preds))
        gr_match = sum(a == b for a, b in zip(greedy_out, fp16_greedy))
        # Also compute greedy exact prefix length
        prefix_len = 0
        for a, b in zip(greedy_out, fp16_greedy):
            if a == b:
                prefix_len += 1
            else:
                break

        results[name] = {
            "ppl_224": round(ppl, 4),
            "tf_top1_match": f"{tf_match}/{eval_len}",
            "tf_top1_pct": round(100.0 * tf_match / eval_len, 2),
            "greedy_match": f"{gr_match}/{greedy_steps}",
            "greedy_match_pct": round(100.0 * gr_match / greedy_steps, 2),
            "greedy_prefix_exact": prefix_len,
            "kv_mb_L512": round(kv_bytes / (1024 * 1024), 3),
        }
        print(f"  [acc] {name:14s}: PPL={ppl:.4f}  TF-top1={tf_match}/{eval_len} ({100*tf_match/eval_len:.1f}%)  greedy={gr_match}/{greedy_steps} (prefix={prefix_len})", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    return results


@torch.inference_mode()
def bench_kv_speed_vram(model, tok, kv_configs: list[dict], batches=(1, 4, 8), max_cache_len=2048, prompt_len=256, new_tokens=64, repeats=3) -> list[dict]:
    rows = []
    for batch in batches:
        prompt = build_prompt(tok, batch=batch, prompt_len=prompt_len)
        for cfg in kv_configs:
            name = cfg["name"]
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with W.CUDAGraphDecoder(
                model,
                batch_size=batch,
                max_cache_len=max_cache_len,
                warmup_steps=2,
                kv_cache_dtype=cfg["kv_cache_dtype"],
                kv_quant_mode=cfg.get("kv_quant_mode", "asymmetric"),
                kv_group_size=cfg.get("kv_group_size", None),
            ) as dec:
                kv_bytes = dec.cache_memory_bytes()
                # Warmup run
                dec.generate_greedy(prompt, 8)
                torch.cuda.synchronize()

                dec_times = []
                for _ in range(repeats):
                    logits = dec.prefill(prompt)
                    nxt = logits[:, -1:].argmax(-1)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(new_tokens - 1):
                        logits = dec.decode_one(nxt)
                        nxt = logits[:, -1:].argmax(-1)
                    torch.cuda.synchronize()
                    dec_times.append(time.perf_counter() - t0)

                peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                med_s = statistics.median(dec_times)
                tok_s = (batch * (new_tokens - 1)) / med_s
                row = {
                    "batch": batch,
                    "max_cache_len": max_cache_len,
                    "prompt_len": prompt_len,
                    "kv_mode": name,
                    "kv_mb": round(kv_bytes / (1024 * 1024), 2),
                    "peak_vram_mb": round(peak_mb, 1),
                    "decode_tok_s": round(tok_s, 1),
                    "capture_s": round(dec.capture_s, 2),
                }
                rows.append(row)
                print(f"  [perf] B={batch} L={max_cache_len} {name:14s}: kv={row['kv_mb']:6.2f} MB  peak={row['peak_vram_mb']:6.1f} MB  {row['decode_tok_s']:6.1f} tok/s", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def test_live_server(model, tok, model_name: str) -> dict:
    """Start w4a16_serve on 127.0.0.1 ephemeral port and run real HTTP + SSE tests."""
    gc.collect()
    torch.cuda.empty_cache()
    with W.CUDAGraphDecoder(
        model,
        batch_size=1,
        max_cache_len=2048,
        warmup_steps=2,
        kv_cache_dtype="int8",
        kv_quant_mode="asymmetric",
        kv_group_size=None,
    ) as dec:
        eos_ids = []
        for c in (
            getattr(tok, "eos_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        ):
            if isinstance(c, int) and c not in eos_ids:
                eos_ids.append(c)
            elif isinstance(c, (list, tuple)):
                for x in c:
                    if int(x) not in eos_ids:
                        eos_ids.append(int(x))

        engine = S.W4A16ServerEngine(
            decoder=dec,
            tokenizer=tok,
            model_name=model_name,
            group_size=128,
            eos_token_ids=tuple(eos_ids),
        )
        server = S.create_server(engine, host="127.0.0.1", port=0, quiet=True)
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        try:
            # 1. GET /health
            with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
                assert r.status == 200
                health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok" and health["kv_cache_dtype"] == "int8"

            # 2. GET /v1/models
            with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
                assert r.status == 200
                models = json.loads(r.read().decode("utf-8"))
            assert models["object"] == "list" and models["data"][0]["id"] == model_name

            # 3. POST /v1/chat/completions (stream: false)
            body_ns = json.dumps({
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "You are a concise technical assistant."},
                    {"role": "user", "content": "In two short sentences, what is INT4 weight quantization for LLMs?"},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": False,
            }).encode("utf-8")
            req_ns = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=body_ns,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req_ns, timeout=30) as r:
                assert r.status == 200
                ns_resp = json.loads(r.read().decode("utf-8"))
            ns_wall_ms = (time.perf_counter() - t0) * 1000.0
            ns_text = ns_resp["choices"][0]["message"]["content"]
            assert len(ns_text.strip()) > 10, f"empty non-stream text: {ns_text!r}"

            # 4. POST /v1/chat/completions (stream: true SSE)
            body_s = json.dumps({
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "You are a concise technical assistant."},
                    {"role": "user", "content": "In two short sentences, what is INT4 weight quantization for LLMs?"},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
            }).encode("utf-8")
            req_s = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=body_s,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t_s0 = time.perf_counter()
            ttft_http_ms = None
            sse_chunks = []
            sse_text_parts = []
            saw_done = False
            sse_usage = None
            with urllib.request.urlopen(req_s, timeout=30) as r:
                assert r.status == 200
                assert "text/event-stream" in r.headers.get("Content-Type", "")
                for raw_line in r:
                    line = raw_line.decode("utf-8").strip()
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        saw_done = True
                        break
                    chunk = json.loads(payload)
                    assert chunk["object"] == "chat.completion.chunk"
                    sse_chunks.append(chunk)
                    delta = chunk["choices"][0].get("delta", {})
                    if "content" in delta and delta["content"]:
                        if ttft_http_ms is None:
                            ttft_http_ms = (time.perf_counter() - t_s0) * 1000.0
                        sse_text_parts.append(delta["content"])
                    if "usage" in chunk:
                        sse_usage = chunk["usage"]
            sse_total_ms = (time.perf_counter() - t_s0) * 1000.0
            sse_text = "".join(sse_text_parts)
            assert saw_done, "missing data: [DONE]"
            assert sse_text == ns_text, f"stream vs non-stream mismatch:\nSSE: {sse_text!r}\nNS:  {ns_text!r}"

            n_comp = int(ns_resp["usage"]["completion_tokens"])
            sse_tok_s = n_comp / (sse_total_ms / 1000.0) if sse_total_ms > 0 else 0.0
            print(f"  [server] /health OK, /v1/models OK, non-stream={ns_resp['timings']}  SSE chunks={len(sse_chunks)} TTFT={ttft_http_ms:.1f}ms total={sse_total_ms:.1f}ms ({sse_tok_s:.1f} tok/s)", flush=True)
            print(f"  [server] sample output: {sse_text[:160]!r}", flush=True)
            return {
                "health": health,
                "models": models,
                "non_stream": {
                    "wall_ms": round(ns_wall_ms, 2),
                    "usage": ns_resp["usage"],
                    "timings": ns_resp.get("timings"),
                    "finish_reason": ns_resp["choices"][0]["finish_reason"],
                    "text": ns_text,
                },
                "stream_sse": {
                    "chunks": len(sse_chunks),
                    "saw_done": saw_done,
                    "matches_non_stream": sse_text == ns_text,
                    "http_ttft_ms": round(ttft_http_ms or 0.0, 2),
                    "http_total_ms": round(sse_total_ms, 2),
                    "http_tok_per_s": round(sse_tok_s, 1),
                    "usage": sse_usage,
                },
            }
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=5)


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    print("1. Verifying bit-exact Triton KV dequant kernels...", flush=True)
    dequant_check = verify_triton_dequant_exact()
    print("   ALL_EXACT:", dequant_check, flush=True)

    print(f"2. Loading {model_name} (W4A16 g=128)...", flush=True)
    tok, model, report = load_w4a16_model(model_name, group_size=128)

    kv_configs = [
        {"name": "fp16", "kv_cache_dtype": "fp16"},
        {"name": "int8-sym", "kv_cache_dtype": "int8", "kv_quant_mode": "symmetric", "kv_group_size": None},
        {"name": "int8-sym-g16", "kv_cache_dtype": "int8", "kv_quant_mode": "symmetric", "kv_group_size": 16},
        {"name": "int8-asym", "kv_cache_dtype": "int8", "kv_quant_mode": "asymmetric", "kv_group_size": None},
        {"name": "int8-asym-g32", "kv_cache_dtype": "int8", "kv_quant_mode": "asymmetric", "kv_group_size": 32},
    ]

    print("3. Evaluating 128-token PPL, teacher-forced top-1, and greedy match...", flush=True)
    acc = eval_kv_accuracy(model, tok, kv_configs, prefill_len=32, eval_len=224, greedy_steps=64)

    print("4. Benchmarking KV VRAM, Peak VRAM, and decode tok/s at B=1,4,8 L=2048...", flush=True)
    perf = bench_kv_speed_vram(model, tok, kv_configs, batches=(1, 4, 8), max_cache_len=2048, prompt_len=256, new_tokens=64, repeats=3)

    print("5. Running live HTTP + SSE server smoke test (w4a16_serve)...", flush=True)
    srv = test_live_server(model, tok, model_name)

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": W.triton.__version__ if W._HAS_TRITON else None,
        "model": model_name,
        "weight_quant": "w4a16_g128",
        "dequant_check": dequant_check,
        "kv_accuracy": acc,
        "kv_perf": perf,
        "live_server": srv,
    }
    out_path = os.path.join(HERE, "bench_v070_kv_server.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("DONE ->", out_path, flush=True)


if __name__ == "__main__":
    main()
