
"""v0.9.0 benchmark: CUDA-Graph chunked prefill vs eager prefill, plus live w4a16-serve smoke tests."""
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import w4a16_triton as w4
import w4a16_serve as srv

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LEN = 1400
REPS = 9


def sync():
    torch.cuda.synchronize()


def median_ms(fn, reps=REPS, prime=None):
    fn()
    sync()
    ts = []
    for _ in range(reps):
        if prime is not None:
            prime()
            sync()
        t = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t) * 1000.0)
    return round(statistics.median(ts), 2)


def greedy_after(dec, logits, prompt_len, n=32):
    toks = []
    nxt = logits[:, -1:].argmax(-1)
    toks.append(int(nxt.item()))
    for _ in range(n - 1):
        logits = dec.decode_one(nxt)
        nxt = logits[:, -1:].argmax(-1)
        toks.append(int(nxt.item()))
    return toks


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    w4.quantize_model_w4a16(model, group_size=128)
    g = torch.Generator().manual_seed(1234)
    pool = torch.randint(100, 20000, (4096,), generator=g)

    def ids(n, offset=0):
        return pool[offset : offset + n].clone()

    results = {
        "model": MODEL,
        "quantization": "w4a16 g=128",
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "max_cache_len": MAX_LEN,
        "reps": REPS,
        "timing": "median prefill() wall time in ms, CUDA synchronized, B=1",
        "configs": {},
        "exactness": [],
        "tail_crossover": [],
    }

    for kv in ("fp16", "int8"):
        label = "fp16" if kv == "fp16" else "int8-asym"
        decs = {}
        for name, chunk in (("eager", 0), ("cudagraph", 32)):
            sync()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t = time.perf_counter()
            d = w4.CUDAGraphDecoder(model, batch_size=1, max_cache_len=MAX_LEN, kv_cache_dtype=kv, prefill_chunk_size=chunk)
            sync()
            decs[name] = d
            results["configs"].setdefault(label, {})[name] = {
                "prefill_chunk_size": chunk or None,
                "prefill_graph_sizes": list(d.prefill_chunk_sizes),
                "capture_s": round(time.perf_counter() - t, 3),
                "decoder_peak_alloc_mb": round((torch.cuda.max_memory_allocated() - base) / 1e6, 1),
                "kv_cache_mb": round(d.cache_memory_bytes() / 1e6, 2),
            }
        e, c = decs["eager"], decs["cudagraph"]
        rows = []
        for sys_len in (256, 512, 1024):
            sys_ids = ids(sys_len)
            turn_a = torch.cat([sys_ids, ids(32, 1500), ids(40, 1600)])
            cases = {
                "cold": (None, torch.cat([sys_ids, ids(32, 1500)])),
                "warm+32": (turn_a, torch.cat([sys_ids, ids(32, 1700)])),
                "warm+4": (turn_a, torch.cat([sys_ids, ids(4, 1800)])),
            }
            for case, (first, prompt) in cases.items():
                row = {"system_tokens": sys_len, "case": case, "prompt_tokens": int(prompt.numel())}
                p = prompt.view(1, -1).cuda()
                for name, d in (("eager", e), ("cudagraph", c)):
                    reuse = first is not None
                    if reuse:
                        d.generate_greedy(first.view(1, -1).cuda(), 8, reuse_prefix=False)
                    prime = (lambda d=d: d.generate_greedy(first.view(1, -1).cuda(), 8, reuse_prefix=False)) if reuse else None
                    ms = median_ms(lambda: d.prefill(p, reuse_prefix=reuse), prime=prime)
                    if prime is not None:
                        prime()
                    logits = d.prefill(p, reuse_prefix=reuse).clone()
                    row[f"{name}_ttft_ms"] = ms
                    row[f"{name}_mode"] = d._last_prefill_mode
                    row[f"{name}_cached_tokens"] = d.last_cached_tokens
                    row[f"{name}_suffix_tokens"] = int(p.shape[1]) - d.last_cached_tokens
                    row[f"_{name}_logits"] = logits
                    row[f"_{name}_toks"] = greedy_after(d, logits, p.shape[1])
                    sync()
                    torch.cuda.reset_peak_memory_stats()
                    b0 = torch.cuda.memory_allocated()
                    d.prefill(p, reuse_prefix=reuse)
                    sync()
                    row[f"{name}_prefill_peak_extra_mb"] = round((torch.cuda.max_memory_allocated() - b0) / 1e6, 1)
                row["logits_max_diff"] = round(float((row.pop("_eager_logits") - row.pop("_cudagraph_logits")).abs().max()), 4)
                a, b = row.pop("_eager_toks"), row.pop("_cudagraph_toks")
                row["greedy_match_vs_eager"] = f"{sum(x == y for x, y in zip(a, b))}/32"
                row["speedup"] = round(row["eager_ttft_ms"] / row["cudagraph_ttft_ms"], 2)
                rows.append(row)
                print(label, row, flush=True)
        results["configs"][label]["rows"] = rows

        # Exactness cases: warm CUDA-graph prefill vs cold eager prefill of the same prompt.
        base = ids(300, 100)
        exact_cases = {
            "grow": (ids(200, 100), torch.cat([ids(200, 100), ids(60, 900)])),
            "shrink_300_to_272": (base, torch.cat([base[:256], ids(16, 950)])),
            "identical": (ids(300, 100), ids(300, 100)),
            "diverge_after_150": (ids(300, 100), torch.cat([ids(150, 100), ids(120, 1200)])),
        }
        for case, (first, prompt) in exact_cases.items():
            f = first.view(1, -1).cuda()
            p = prompt.view(1, -1).cuda()
            c.generate_greedy(f, 8, reuse_prefix=False)
            lw = c.prefill(p, reuse_prefix=True).clone()
            mode = c._last_prefill_mode
            cached = c.last_cached_tokens
            tw = greedy_after(c, lw, p.shape[1])
            lc = e.prefill(p, reuse_prefix=False).clone()
            tc = greedy_after(e, lc, p.shape[1])
            # stale-tail poisoning check: fill everything after the prompt with garbage and re-run warm.
            c.generate_greedy(f, 8, reuse_prefix=False)
            c.prefill(p, reuse_prefix=True)
            rec = {
                "kv": label,
                "case": case,
                "turn1_tokens": int(first.numel()),
                "turn2_tokens": int(prompt.numel()),
                "cached_tokens": cached,
                "prefill_mode": mode,
                "greedy_match_vs_cold_eager": f"{sum(x == y for x, y in zip(tw, tc))}/32",
                "logits_max_diff": round(float((lw - lc).abs().max()), 4),
            }
            results["exactness"].append(rec)
            print(rec, flush=True)

        # Tail crossover: suffix length vs eager, at position 512.
        for suffix in (1, 2, 3, 4, 5, 8, 16, 17, 32, 33, 36, 48, 64, 65, 96):
            prompt = torch.cat([ids(512), ids(suffix, 2000)]).view(1, -1).cuda()
            prefix = ids(512).view(1, -1).cuda()
            vals = {}
            for name, d in (("eager", e), ("cudagraph", c)):
                def f(d=d):
                    d.prefill(prefix, reuse_prefix=False)
                    d.prefill(prompt, reuse_prefix=True)
                vals[name] = median_ms(f, reps=7)
                vals[name + "_mode"] = d._last_prefill_mode
            plan = w4.plan_prefill_steps(suffix, (*c.prefill_chunk_sizes, 1), max_replays=2)
            rec = {"kv": label, "suffix_tokens": suffix, "plan": plan, **vals}
            results["tail_crossover"].append(rec)
            print(rec, flush=True)
        e.close()
        c.close()
        del e, c, decs
        torch.cuda.empty_cache()

    results["server"] = server_smoke(model, tok)
    with open("bench_v090_cg_prefill.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("saved bench_v090_cg_prefill.json")


def _post(url, body, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()), (time.perf_counter() - t) * 1000.0


def _post_sse(url, body, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    t = time.perf_counter()
    ttft = None
    text, calls, finish, usage = [], [], None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            ev = json.loads(line[6:])
            ch = ev["choices"][0]
            d = ch.get("delta", {})
            if d.get("content"):
                if ttft is None:
                    ttft = (time.perf_counter() - t) * 1000.0
                text.append(d["content"])
            if d.get("tool_calls"):
                if ttft is None:
                    ttft = (time.perf_counter() - t) * 1000.0
                calls.extend(d["tool_calls"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
    return {"text": "".join(text), "tool_calls": calls, "finish_reason": finish, "usage": usage, "http_ttft_ms": round(ttft or -1, 2)}


def server_smoke(model, tok):
    out = {}
    system = "You are a helpful assistant. " + " ".join(
        f"Rule {i}: always answer concisely and accurately, citing facts when relevant." for i in range(60)
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"],
                },
            },
        }
    ]
    for kv, chunk in (("int8", 32), ("int8", 0), ("fp16", 32), ("fp16", 0)):
        dec = w4.CUDAGraphDecoder(model, batch_size=1, max_cache_len=2048, kv_cache_dtype=kv, prefill_chunk_size=chunk)
        engine = srv.W4A16ServerEngine(decoder=dec, tokenizer=tok, model_name=MODEL, group_size=128, prefix_cache=True)
        server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        key = f"{'fp16' if kv == 'fp16' else 'int8-asym'}_{'cg' if chunk else 'eager'}"
        try:
            health = json.loads(urllib.request.urlopen(base + "/health", timeout=10).read().decode())
            turns = []
            history = [{"role": "system", "content": system}]
            questions = ["Say hello in one short sentence.", "Now say goodbye in one short sentence.", "Name one color.", "Name one animal."]
            for i, q in enumerate(questions):
                history = history + [{"role": "user", "content": q}]
                body = {"messages": history, "max_tokens": 24, "temperature": 0.0, "stream": True}
                r = _post_sse(base + "/v1/chat/completions", body)
                turns.append({
                    "turn": i + 1,
                    "http_ttft_ms": r["http_ttft_ms"],
                    "cached_tokens": r["usage"]["prompt_tokens_details"]["cached_tokens"],
                    "prompt_tokens": r["usage"]["prompt_tokens"],
                    "text": r["text"],
                })
                history = history + [{"role": "assistant", "content": r["text"]}]
            out[key] = {"health_prefill_chunk_size": health.get("prefill_chunk_size"), "turns": turns}
            if chunk == 32:
                tbody = {
                    "messages": [{"role": "user", "content": "What is the weather in Sydney? Use the tool."}],
                    "tools": tools,
                    "tool_choice": "auto",
                    "max_tokens": 64,
                    "temperature": 0.0,
                }
                ns, _ = _post(base + "/v1/chat/completions", tbody)
                st = _post_sse(base + "/v1/chat/completions", {**tbody, "stream": True})
                forced, _ = _post(base + "/v1/chat/completions", {**tbody, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
                none, _ = _post(base + "/v1/chat/completions", {**tbody, "tool_choice": "none", "max_tokens": 32})
                out[key]["tools"] = {
                    "non_stream": {"message": ns["choices"][0]["message"], "finish_reason": ns["choices"][0]["finish_reason"]},
                    "stream": {"text": st["text"], "tool_calls": st["tool_calls"], "finish_reason": st["finish_reason"]},
                    "named_tool_choice": {"message": forced["choices"][0]["message"], "finish_reason": forced["choices"][0]["finish_reason"]},
                    "tool_choice_none": {"message": none["choices"][0]["message"], "finish_reason": none["choices"][0]["finish_reason"]},
                }
                jbody = {
                    "messages": [{"role": "user", "content": "Return a JSON object with keys name and population for the city of Sydney."}],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 64,
                    "temperature": 0.0,
                }
                jn, _ = _post(base + "/v1/chat/completions", jbody)
                js = _post_sse(base + "/v1/chat/completions", {**jbody, "stream": True})
                content = jn["choices"][0]["message"]["content"]
                try:
                    valid = isinstance(json.loads(content), dict)
                except Exception:
                    valid = False
                try:
                    svalid = isinstance(json.loads(js["text"]), dict)
                except Exception:
                    svalid = False
                out[key]["json_object"] = {
                    "non_stream_content": content,
                    "non_stream_valid_json": valid,
                    "stream_content": js["text"],
                    "stream_valid_json": svalid,
                    "finish_reason": jn["choices"][0]["finish_reason"],
                }
            print(key, json.dumps(out[key], ensure_ascii=False)[:1500], flush=True)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=5)
            dec.close()
    return out


if __name__ == "__main__":
    main()
