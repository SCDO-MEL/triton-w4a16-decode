#!/usr/bin/env python3
"""v0.6.0 benchmark & verification: CUDAGraphDecoder streaming/sampling + Int8StaticCache.

Run with:
  PYTORCH_ALLOC_CONF=backend:native PYTORCH_CUDA_ALLOC_CONF=backend:native \
    python bench_v060.py --out bench_v060_kv_stream.json
"""
import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W
import bench_real_model as B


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


def verify_streaming_and_sampling(model, tok, model_name: str) -> dict:
    """Verify stream_generate, generate, temperature/top_k/top_p, and EOS early stop."""
    results = {}

    # 1. B=1 greedy parity, sampling determinism/diversity, and EOS early stop
    prompt1 = build_prompt(tok, batch=1, prompt_len=32)
    with W.CUDAGraphDecoder(model, batch_size=1, max_cache_len=128, warmup_steps=3, kv_cache_dtype="fp16") as dec:
        greedy_ref = dec.generate_greedy(prompt1, 32)
        gen_fast = dec.generate(prompt1, 32, do_sample=False, eos_token_id=None)
        streamed = list(dec.stream_generate(prompt1, 32, do_sample=False))
        stream_cat = torch.cat(streamed, dim=1)

        assert torch.equal(greedy_ref, gen_fast), "generate() greedy fast path mismatch"
        assert torch.equal(greedy_ref, stream_cat), "stream_generate() greedy mismatch"
        assert len(streamed) == 32 and all(t.shape == (1, 1) for t in streamed)

        # Sampling determinism (same seed -> identical) & diversity (diff seed -> differs)
        g_a = torch.Generator(device="cuda").manual_seed(1234)
        s_a = dec.generate(prompt1, 24, do_sample=True, temperature=0.9, top_k=40, top_p=0.9, generator=g_a)
        g_b = torch.Generator(device="cuda").manual_seed(1234)
        s_b = dec.generate(prompt1, 24, do_sample=True, temperature=0.9, top_k=40, top_p=0.9, generator=g_b)
        g_c = torch.Generator(device="cuda").manual_seed(5678)
        s_c = dec.generate(prompt1, 24, do_sample=True, temperature=0.9, top_k=40, top_p=0.9, generator=g_c)
        assert torch.equal(s_a, s_b), "seeded sampling not reproducible"
        sample_differs = not torch.equal(s_a, s_c)

        # Deterministic EOS early stop: pick first unique token at index >= 3 of greedy_ref
        early_eos = int(greedy_ref[0, 5].item())
        expected_len = int((greedy_ref[0] == early_eos).nonzero(as_tuple=False)[0].item()) + 1
        eos_out = dec.generate(prompt1, 32, do_sample=False, eos_token_id=early_eos)
        assert eos_out.shape == (1, expected_len), f"expected early stop at len {expected_len}, got {tuple(eos_out.shape)}"
        assert torch.equal(eos_out, greedy_ref[:, :expected_len])

        # List of EOS ids
        eos_list_out = list(dec.stream_generate(prompt1, 32, do_sample=False, eos_token_id=[999999, early_eos]))
        assert len(eos_list_out) == expected_len

        results["b1_greedy_exact"] = True
        results["b1_stream_exact"] = True
        results["b1_sampling_reproducible"] = True
        results["b1_sampling_diverse"] = bool(sample_differs)
        results["b1_eos_early_stop_len"] = int(eos_out.shape[1])

    gc.collect()
    torch.cuda.empty_cache()

    # 2. B=4 batched EOS early stop with staggered prompts
    ids_pool = tok(" ".join(B.PARAS), return_tensors="pt").input_ids[0]
    prompts = torch.stack([ids_pool[i * 7 : i * 7 + 32] for i in range(4)], dim=0).to("cuda")
    with W.CUDAGraphDecoder(model, batch_size=4, max_cache_len=128, warmup_steps=3, kv_cache_dtype="fp16") as dec4:
        g4 = dec4.generate_greedy(prompts, 24)
        # Pick row 0's token@3 and row 1..3's tokens@6 as multi-EOS set
        eos_set = [int(g4[0, 3].item()), int(g4[1, 6].item()), int(g4[2, 6].item()), int(g4[3, 6].item())]
        out4 = dec4.generate(prompts, 24, do_sample=False, eos_token_id=eos_set)
        assert out4.shape[0] == 4 and out4.shape[1] <= 7, f"unexpected B=4 EOS shape {tuple(out4.shape)}"
        # Verify row 0 was padded with eos_set[0] after step 3 if total length > 4
        if out4.shape[1] > 4:
            assert (out4[0, 4:] == eos_set[0]).all()
        results["b4_eos_early_stop_len"] = int(out4.shape[1])
        results["b4_eos_passed"] = True

    gc.collect()
    torch.cuda.empty_cache()
    return results


def _bench_kv_config(
    model,
    tok,
    *,
    batch: int,
    max_cache_len: int,
    prompt_len: int,
    new_tokens: int,
    kv_cache_dtype: str,
    reps: int = 5,
    fp16_ref_seq: torch.Tensor | None = None,
    fp16_ref_step1: torch.Tensor | None = None,
) -> tuple[dict, torch.Tensor | None, torch.Tensor | None]:
    prompt = build_prompt(tok, batch=batch, prompt_len=prompt_len)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    try:
        dec = W.CUDAGraphDecoder(
            model,
            batch_size=batch,
            max_cache_len=max_cache_len,
            warmup_steps=3,
            kv_cache_dtype=kv_cache_dtype,
        )
    except torch.cuda.OutOfMemoryError as e:
        gc.collect()
        torch.cuda.empty_cache()
        return dict(
            batch=batch,
            max_cache_len=max_cache_len,
            prompt_len=prompt_len,
            kv_cache_dtype=kv_cache_dtype,
            oom=True,
            error=str(e)[:200],
        ), None, None

    try:
        kv_bytes = dec.cache_memory_bytes()
        # Accuracy check on 32 tokens + step-1 logits
        acc_tokens = min(32, new_tokens)
        with torch.inference_mode():
            logits0 = dec.prefill(prompt)
            nxt = logits0[:, -1:].argmax(-1)
            toks = [nxt.clone()]
            step1_logits = None
            for step in range(acc_tokens - 1):
                logits = dec.decode_one(nxt)
                if step == 0:
                    step1_logits = logits[:, -1:].detach().cpu().float().clone()
                nxt = logits[:, -1:].argmax(-1)
                toks.append(nxt.clone())
            seq = torch.cat(toks, dim=1).cpu()

        # Throughput timing (decode-only, matching v0.5.0 methodology)
        times_s = []
        for _ in range(reps):
            logits = dec.prefill(prompt)
            nxt = logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(new_tokens - 1):
                logits = dec.decode_one(nxt)
                nxt = logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            times_s.append(time.perf_counter() - t0)

        med_s = statistics.median(times_s)
        decode_tok_s = round((batch * (new_tokens - 1)) / med_s, 1)
        ms_per_step = round(1000.0 * med_s / (new_tokens - 1), 3)
        peak_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1)

        rec = dict(
            batch=batch,
            max_cache_len=max_cache_len,
            prompt_len=prompt_len,
            new_tokens=new_tokens,
            kv_cache_dtype=kv_cache_dtype,
            capture_s=round(dec.capture_s, 3),
            kv_cache_mb=round(kv_bytes / 1024**2, 2),
            peak_vram_mb=peak_mb,
            decode_tok_s=decode_tok_s,
            ms_per_step=ms_per_step,
            oom=False,
        )
        if fp16_ref_seq is not None:
            match = (seq == fp16_ref_seq).float().mean().item()
            rec["greedy_match_32_pct"] = round(100.0 * match, 1)
            rec["greedy_match_32_exact"] = int((seq == fp16_ref_seq).sum().item())
            rec["greedy_match_32_total"] = int(seq.numel())
            # Compare predictions using the same FP16 reference token sequence.
            with torch.inference_mode():
                ref_gpu = fp16_ref_seq.to(prompt.device)
                l0 = dec.prefill(prompt)
                tf_hits = int((l0[:, -1:].argmax(-1).cpu() == fp16_ref_seq[:, :1]).sum().item())
                max_diff = 0.0
                for step in range(acc_tokens - 1):
                    ls = dec.decode_one(ref_gpu[:, step:step+1])
                    tf_hits += int((ls[:, -1:].argmax(-1).cpu() == fp16_ref_seq[:, step+1:step+2]).sum().item())
                    if step == 0 and fp16_ref_step1 is not None:
                        max_diff = (ls[:, -1:].detach().cpu().float() - fp16_ref_step1).abs().max().item()
            rec["teacher_forced_top1_32_pct"] = round(100.0 * tf_hits / fp16_ref_seq.numel(), 1)
            rec["teacher_forced_step1_logit_max_diff"] = round(max_diff, 4)
        if fp16_ref_step1 is not None and step1_logits is not None:
            rec["step1_logit_max_diff"] = round((step1_logits - fp16_ref_step1).abs().max().item(), 4)
            rec["step1_logit_mean_diff"] = round((step1_logits - fp16_ref_step1).abs().mean().item(), 5)
        return rec, seq, step1_logits
    finally:
        dec.close()
        del dec
        gc.collect()
        torch.cuda.empty_cache()


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or (
        isinstance(e, RuntimeError) and (
            "out of memory" in str(e).lower() or "NVML_SUCCESS" in str(e)
        )
    )


def bench_kv_config(model, tok, **kwargs):
    """Run one configuration, including out-of-memory failures during prefill or decode."""
    try:
        return _bench_kv_config(model, tok, **kwargs)
    except RuntimeError as e:
        if not is_oom(e):
            raise
        error = str(e)[:200]
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        batch=kwargs["batch"],
        max_cache_len=kwargs["max_cache_len"],
        prompt_len=kwargs["prompt_len"],
        kv_cache_dtype=kwargs["kv_cache_dtype"],
        oom=True,
        error=error,
    ), None, None


@torch.inference_mode()
def perplexity_check(model, tok):
    """Teacher-forced perplexity over 128 continuation tokens."""
    from transformers import StaticCache
    ids = build_prompt(tok, batch=1, prompt_len=256)
    result = {}
    reference = []
    max_diff = 0.0
    matches = 0
    for name in ("fp16", "int8"):
        cache = (StaticCache if name == "fp16" else W.Int8StaticCache)(
            config=model.config, max_cache_len=256
        )
        total = 0.0
        out = model(input_ids=ids[:, :128], cache=cache, use_cache=True, logits_to_keep=1)
        for i in range(128, 256):
            logits = out.logits[:, -1].float()
            total += torch.nn.functional.cross_entropy(logits, ids[:, i]).item()
            j = i - 128
            if name == "fp16":
                reference.append(logits.cpu())
            else:
                ref = reference[j].to(logits.device)
                matches += int((logits.argmax(-1) == ref.argmax(-1)).sum().item())
                max_diff = max(max_diff, (logits - ref).abs().max().item())
            if i < 255:
                out = model(input_ids=ids[:, i:i+1], cache=cache, use_cache=True, logits_to_keep=1)
        result[name] = round(math.exp(total / 128), 4)
        del out, cache, logits
        gc.collect()
        torch.cuda.empty_cache()
    result["delta"] = round(result["int8"] - result["fp16"], 4)
    result["logit_max_diff"] = round(max_diff, 4)
    result["top1_match_pct"] = round(100.0 * matches / 128, 1)
    result["prompt_tokens"] = 128
    result["evaluated_tokens"] = 128
    return result


@torch.inference_mode()
def additional_accuracy_check(model, tok):
    prompts = [
        "The capital of France is Paris, and the capital of Germany is",
        "def fibonacci(n):",
        "Once upon a time, in a small village near the mountains, there lived",
        "List three benefits of regular exercise.",
    ]
    rows = []
    with W.CUDAGraphDecoder(model, batch_size=1, max_cache_len=128, kv_cache_dtype="fp16") as a:
        refs = [a.generate_greedy(tok(p, return_tensors="pt").input_ids.cuda(), 32).cpu() for p in prompts]
    with W.CUDAGraphDecoder(model, batch_size=1, max_cache_len=128, kv_cache_dtype="int8") as b:
        for p, ref in zip(prompts, refs):
            got = b.generate_greedy(tok(p, return_tensors="pt").input_ids.cuda(), 32).cpu()
            rows.append(dict(prompt=p, matched=int((got == ref).sum().item()), total=32))
    matched = sum(r["matched"] for r in rows)
    total = sum(r["total"] for r in rows)
    return dict(matched=matched, total=total, greedy_match_pct=round(100.0 * matched / total, 1), prompts=rows)


@torch.inference_mode()
def verify_int8_streaming(model, tok):
    prompt = build_prompt(tok, 1, 32)
    with W.CUDAGraphDecoder(model, batch_size=1, max_cache_len=128, kv_cache_dtype="int8") as dec:
        ref = dec.generate(prompt, 32)
        stream = torch.cat(list(dec.stream_generate(prompt, 32)), dim=1)
        assert torch.equal(ref, stream)
        gen = torch.Generator(device="cuda").manual_seed(42)
        sampled = list(dec.stream_generate(
            prompt, 8, do_sample=True, temperature=0.8, top_k=20, top_p=0.9, generator=gen
        ))
        assert len(sampled) == 8
        assert all(0 <= int(t.item()) < model.config.vocab_size for t in sampled)
    gc.collect()
    torch.cuda.empty_cache()
    return dict(int8_stream_exact=True, int8_sampling_passed=True)


def run_model_suite(model_name: str, configs: list[tuple[int, int, int, int]], reps: int) -> dict:
    print(f"\n=== {model_name} ===", flush=True)
    tok, model, report = load_w4a16_model(model_name, group_size=128)
    try:
        stream_res = verify_streaming_and_sampling(model, tok, model_name)
        stream_res.update(verify_int8_streaming(model, tok))
        print("  streaming/sampling:", stream_res, flush=True)
        ppl = perplexity_check(model, tok)
        print("  perplexity:", ppl, flush=True)
        extra_acc = additional_accuracy_check(model, tok)
        print("  additional prompts:", extra_acc, flush=True)

        kv_rows = []
        for batch, max_cache_len, prompt_len, new_tokens in configs:
            fp16_rec, fp16_seq, fp16_s1 = bench_kv_config(
                model, tok,
                batch=batch, max_cache_len=max_cache_len, prompt_len=prompt_len,
                new_tokens=new_tokens, kv_cache_dtype="fp16", reps=reps,
            )
            int8_rec, _, _ = bench_kv_config(
                model, tok,
                batch=batch, max_cache_len=max_cache_len, prompt_len=prompt_len,
                new_tokens=new_tokens, kv_cache_dtype="int8", reps=reps,
                fp16_ref_seq=fp16_seq, fp16_ref_step1=fp16_s1,
            )
            if not fp16_rec.get("oom") and not int8_rec.get("oom") and fp16_rec["kv_cache_mb"] > 0:
                int8_rec["kv_savings_pct"] = round(
                    100.0 * (1.0 - int8_rec["kv_cache_mb"] / fp16_rec["kv_cache_mb"]), 1
                )
            kv_rows.append(dict(
                batch=batch,
                max_cache_len=max_cache_len,
                prompt_len=prompt_len,
                fp16=fp16_rec,
                int8=int8_rec,
            ))
            def fmt(r):
                if r.get("oom"):
                    return "OOM"
                return (
                    f"{r['kv_cache_mb']}MB kv, {r['peak_vram_mb']}MB peak, "
                    f"{r['decode_tok_s']} tok/s, capture={r['capture_s']}s"
                )


            print(
                f"  B={batch} L={max_cache_len} P={prompt_len} | "
                f"fp16: {fmt(fp16_rec)} | int8: {fmt(int8_rec)} | "
                f"greedy={int8_rec.get('greedy_match_32_pct', 'n/a')}% "
                f"teacher_forced={int8_rec.get('teacher_forced_top1_32_pct', 'n/a')}% "
                f"logit_diff={int8_rec.get('teacher_forced_step1_logit_max_diff', 'n/a')}",
                flush=True,
            )
        return dict(
            model=model_name,
            replaced_linears=len(report["replaced"]),
            streaming_verification=stream_res,
            perplexity=ppl,
            additional_prompts=extra_acc,
            kv_benchmarks=kv_rows,
        )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench_v060_kv_stream.json")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    import triton
    import transformers

    out = dict(
        version="0.6.0",
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        triton=triton.__version__,
        transformers=transformers.__version__,
        allocator_backend=torch.cuda.get_allocator_backend(),
        models={},
    )

    configs_05b = [
        (1, 256, 32, 64),
        (4, 256, 32, 64),
        (1, 2048, 512, 64),
        (4, 2048, 512, 64),
        (8, 2048, 512, 64),
        (4, 4096, 512, 64),
    ]
    configs_15b = [
        (1, 256, 32, 64),
        (4, 256, 32, 64),
        (1, 2048, 512, 64),
        (4, 2048, 512, 64),
        (4, 4096, 512, 64),
    ]

    out["models"]["Qwen/Qwen2.5-0.5B-Instruct"] = run_model_suite("Qwen/Qwen2.5-0.5B-Instruct", configs_05b, args.reps)
    try:
        out["models"]["Qwen/Qwen2.5-1.5B-Instruct"] = run_model_suite("Qwen/Qwen2.5-1.5B-Instruct", configs_15b, args.reps)
    except OSError as e:
        print(f"Skipping Qwen/Qwen2.5-1.5B-Instruct (not in offline cache): {e}")

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
