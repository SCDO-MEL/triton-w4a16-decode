#!/usr/bin/env python3
"""StaticCache + CUDA Graph decode benchmark for w4a16-triton vs fp16, bitsandbytes, and TorchAO.

Run one variant per process (requires PYTORCH_ALLOC_CONF=backend:native):
  PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
    python bench_cudagraph.py --model Qwen/Qwen2.5-0.5B-Instruct --variant awq_g128 --out out.json
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W
import bench_real_model as B
import bench_awq as A


def model_weight_bytes(mod):
    seen, tot = set(), 0
    for t in list(mod.parameters()) + list(mod.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        tot += t.numel() * t.element_size()
    for p in mod.parameters():
        inner = getattr(p, "tensor_impl", None)
        if inner is not None and hasattr(inner, "packed_weight"):
            tot -= p.numel() * p.element_size()
            for attr in ("packed_weight", "scale_and_zero"):
                sub = getattr(inner, attr, None)
                if isinstance(sub, torch.Tensor) and id(sub) not in seen:
                    seen.add(id(sub))
                    tot += sub.numel() * sub.element_size()
        qs = getattr(p, "quant_state", None)
        if qs is not None:
            for t in (qs.absmax, qs.code, getattr(qs, "offset", None)):
                if isinstance(t, torch.Tensor) and id(t) not in seen:
                    seen.add(id(t))
                    tot += t.numel() * t.element_size()
            s2 = getattr(qs, "state2", None)
            if s2 is not None:
                for t in (s2.absmax, s2.code):
                    if isinstance(t, torch.Tensor) and id(t) not in seen:
                        seen.add(id(t))
                        tot += t.numel() * t.element_size()
    return tot


def load_cpu(model_path, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    return tok, model.eval()


def replace_linears_bnb_cpu_to_cuda(model, dtype, compress=False):
    import bitsandbytes as bnb
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or name.endswith("lm_head"):
            continue
        parent = model
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        lin = bnb.nn.Linear4bit(
            mod.in_features, mod.out_features, bias=(mod.bias is not None),
            compute_dtype=dtype, compress_statistics=compress, quant_type="nf4",
        )
        lin.weight = bnb.nn.Params4bit(
            mod.weight.data.to("cpu", dtype).clone(), requires_grad=False,
            quant_type="nf4", compress_statistics=compress,
        )
        if mod.bias is not None:
            lin.bias = nn.Parameter(mod.bias.data.to("cpu", dtype).clone(), requires_grad=False)
        lin = lin.to("cuda")
        setattr(parent, parts[-1], lin)
        del mod
        n += 1
    model.to("cuda")
    return n


def quantize_torchao_cpu_to_cuda(model):
    from torchao.quantization import quantize_, Int4WeightOnlyConfig
    names = []
    # Quantize linear layers one-by-one on GPU to stay within ~2.4 GB free VRAM on 1.5B.
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and not name.endswith("lm_head") and (mod.in_features % 128 == 0):
            mod.to("cuda")
            quantize_(mod, Int4WeightOnlyConfig(group_size=128, version=1))
            names.append(name)
    model.to("cuda")
    return len(names)


@torch.inference_mode()
def eager_greedy_ref(model, prompt, new_tokens):
    out = model(input_ids=prompt, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1:].argmax(-1)
    toks = [nxt.clone()]
    step1_logits = None
    for step in range(new_tokens - 1):
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        if step == 0:
            step1_logits = out.logits[:, -1:].detach().cpu().float().clone()
        nxt = out.logits[:, -1:].argmax(-1)
        toks.append(nxt.clone())
    del past
    return torch.cat(toks, dim=1), step1_logits


def build_prompt(tok, batch, prompt_len):
    ids = tok(" ".join(B.PARAS), return_tensors="pt").input_ids[0]
    if ids.numel() < prompt_len:
        ids = ids.repeat(prompt_len // ids.numel() + 1)
    return ids[:prompt_len].unsqueeze(0).repeat(batch, 1).to("cuda")


def bench_batch(model, tok, batch, prompt_len, new_tokens, reps):
    prompt = build_prompt(tok, batch, prompt_len)
    ref_seq, ref_step1 = eager_greedy_ref(model, prompt, new_tokens)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    max_cache_len = prompt_len + new_tokens + 4
    try:
        dec = W.CUDAGraphDecoder(model, batch_size=batch, max_cache_len=max_cache_len, warmup_steps=3)
    except Exception as e:
        return dict(batch=batch, error=f"capture failed: {type(e).__name__}: {str(e)[:300]}")

    try:
        # Correctness pass + step-1 logit diff
        with torch.inference_mode():
            logits0 = dec.prefill(prompt)
            nxt = logits0[:, -1:].argmax(-1)
            cg_toks = [nxt.clone()]
            cg_step1 = None
            for step in range(new_tokens - 1):
                logits = dec.decode_one(nxt)
                if step == 0:
                    cg_step1 = logits[:, -1:].detach().cpu().float().clone()
                nxt = logits[:, -1:].argmax(-1)
                cg_toks.append(nxt.clone())
            cg_seq = torch.cat(cg_toks, dim=1)

        n_match = int((cg_seq == ref_seq).sum().item())
        n_total = int(ref_seq.numel())
        step1_max_diff = float((cg_step1 - ref_step1).abs().max().item())

        # Warmup
        for _ in range(2):
            dec.generate_greedy(prompt, new_tokens)

        # Timed runs
        ts_e2e, ts_dec = [], []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = dec.prefill(prompt)
                nxt = logits[:, -1:].argmax(-1)
                torch.cuda.synchronize()
                td0 = time.perf_counter()
                for _ in range(new_tokens - 1):
                    logits = dec.decode_one(nxt)
                    nxt = logits[:, -1:].argmax(-1)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
            ts_e2e.append(t1 - t0)
            ts_dec.append(t1 - td0)

        med_e2e = statistics.median(ts_e2e)
        med_dec = statistics.median(ts_dec)
        peak_mb = torch.cuda.max_memory_allocated() / 2**20
        return dict(
            batch=batch,
            prompt_len=prompt_len,
            new_tokens=new_tokens,
            capture_s=dec.capture_s,
            e2e_median_s=med_e2e,
            e2e_tok_s=batch * new_tokens / med_e2e,
            decode_median_s=med_dec,
            decode_tok_s=batch * (new_tokens - 1) / med_dec,
            decode_ms_per_step=med_dec / (new_tokens - 1) * 1e3,
            peak_infer_mb=peak_mb,
            greedy_match=n_match,
            greedy_total=n_total,
            greedy_match_pct=100.0 * n_match / n_total,
            step1_max_logit_diff=step1_max_diff,
        )
    except Exception as e:
        return dict(batch=batch, error=f"run failed: {type(e).__name__}: {str(e)[:300]}")
    finally:
        dec.close()
        del dec
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-label", default=None)
    ap.add_argument("--variant", required=True,
                    choices=["fp16", "awq_g128", "awq_g64", "bnb_nf4", "torchao_int4_g128"])
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import triton, transformers
    v = args.variant
    dtype = torch.bfloat16 if v.startswith("torchao") else torch.float16
    info = dict(
        model=args.model_label or args.model,
        variant=v,
        dtype=str(dtype).replace("torch.", ""),
        allocator=torch.cuda.get_allocator_backend(),
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        triton=triton.__version__,
        transformers=transformers.__version__,
        free_vram_mb_start=torch.cuda.mem_get_info()[0] / 2**20,
    )
    if v.startswith("bnb"):
        import bitsandbytes
        info["bitsandbytes"] = bitsandbytes.__version__
    if v.startswith("torchao"):
        import torchao
        info["torchao"] = torchao.__version__

    tok, model = load_cpu(args.model, dtype)
    tq = time.perf_counter()
    if v == "fp16":
        model = model.to("cuda")
        info["n_replaced"] = 0
    elif v in ("awq_g128", "awq_g64"):
        G = int(v.split("g")[-1])
        _, calib_text = A.token_count(tok, A.CALIB_TEXTS)
        calib_ids = tok(calib_text, return_tensors="pt").input_ids
        model, rep = W.quantize_model_w4a16_awq(
            model, calib_ids, group_size=G, skip_modules=("lm_head",), max_tokens=512
        )
        model = model.to("cuda")
        info["n_replaced"] = rep["n_replaced"]
    elif v == "bnb_nf4":
        info["n_replaced"] = replace_linears_bnb_cpu_to_cuda(model, dtype, compress=False)
    elif v == "torchao_int4_g128":
        info["n_replaced"] = quantize_torchao_cpu_to_cuda(model)
    torch.cuda.synchronize()
    info["quantize_s"] = time.perf_counter() - tq
    gc.collect()
    torch.cuda.empty_cache()

    info["weight_mb"] = model_weight_bytes(model) / 2**20
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    info["decode"] = []
    for b in batches:
        r = bench_batch(model, tok, b, args.prompt_len, args.new_tokens, args.reps)
        info["decode"].append(r)
        print("BATCH", v, json.dumps(r), flush=True)

    info["peak_infer_mb"] = max(
        (r.get("peak_infer_mb", 0.0) for r in info["decode"] if "peak_infer_mb" in r),
        default=None,
    )
    with open(args.out, "w") as f:
        json.dump(info, f, indent=1)
    print("DONE", v, args.out, flush=True)


if __name__ == "__main__":
    main()
