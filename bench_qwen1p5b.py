#!/usr/bin/env python3
"""Qwen2.5-1.5B-Instruct: fp16 CPU reference vs W4A16 RTN / fused AWQ on a small GPU.

The fp16 model (~3.1 GB) does not fit in the free VRAM of an 8 GB GPU that is
shared with another process, so the fp16 reference perplexity is measured on CPU
and every quantized variant is produced by quantizing the fp16 model on CPU and
then moving only the compact quantized model to the GPU.

Steps (run separately, each well under 3 minutes):
  python bench_qwen1p5b.py --step fp16_cpu
  python bench_qwen1p5b.py --step rtn_g128
  python bench_qwen1p5b.py --step awq_g128
  python bench_qwen1p5b.py --step awq_g128_compile
  python bench_qwen1p5b.py --step awq_g64
  python bench_qwen1p5b.py --step awq_g64_compile
  python bench_qwen1p5b.py --step checkpoint      # uses the AWQ g=64 model
  python bench_qwen1p5b.py --step summarize
"""
import argparse, gc, json, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W
import bench_real_model as B
import bench_awq as A

MODEL = os.environ.get("W4A16_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
WORK = os.environ.get("W4A16_WORKDIR", "/tmp/w4a16_1p5b_work")


def load_cpu(dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype)
    return tok, model.eval()


def free_vram_mb():
    return torch.cuda.mem_get_info()[0] / 2**20 if torch.cuda.is_available() else None


def partial_path(step):
    os.makedirs(WORK, exist_ok=True)
    return os.path.join(WORK, f"partial_{step}.json")


def save_partial(step, data):
    json.dump(data, open(partial_path(step), "w"), indent=1)
    print("STEP_DONE", step, flush=True)


@torch.inference_mode()
def cpu_perplexity(model, tok, seq_len=512):
    ids = tok("\n\n".join(B.PARAS), return_tensors="pt").input_ids
    nll, count = 0.0, 0
    for i in range(0, ids.numel() - 1, seq_len):
        chunk = ids[:, i:i + seq_len]
        if chunk.numel() < 2:
            break
        logits = model(input_ids=chunk, use_cache=False).logits.float()
        lp = torch.log_softmax(logits[:, :-1], dim=-1)
        tgt = chunk[:, 1:]
        nll += -lp.gather(-1, tgt.unsqueeze(-1)).sum().item()
        count += tgt.numel()
    return dict(tokens=count, nll=nll, ppl=float(torch.exp(torch.tensor(nll / count))))


def step_fp16_cpu():
    import transformers
    out = dict(model=MODEL, free_vram_mb=free_vram_mb(), gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, transformers=transformers.__version__, cpu_threads=8)
    torch.set_num_threads(8)
    tok, model = load_cpu(torch.float16)
    out["fp16_weight_mb"] = W.module_weight_bytes(model) / 2**20
    out["fp16_fits_in_free_vram"] = out["fp16_weight_mb"] < (out["free_vram_mb"] or 0)
    n_eval, _ = A.token_count(tok, B.PARAS)
    n_calib, _ = A.token_count(tok, A.CALIB_TEXTS)
    out["eval_tokens_raw"] = n_eval
    out["calib_tokens"] = n_calib
    out["overlap"] = A.overlap_report(tok)
    t = time.perf_counter()
    out["fp16_cpu_ppl"] = cpu_perplexity(model, tok)
    out["fp16_cpu_ppl_s"] = time.perf_counter() - t
    print("FP16_CPU", json.dumps(out), flush=True)
    save_partial("fp16_cpu", out)


def quantize_on_cpu(kind, group_size):
    tok, model = load_cpu(torch.float16)
    info = dict(kind=kind, group_size=group_size, quant_device="cpu", cpu_load_dtype="float16")
    t = time.perf_counter()
    if kind == "rtn":
        model, rep = W.quantize_model_w4a16(model, group_size=group_size, skip_modules=("lm_head",))
    else:
        _, calib_text = A.token_count(tok, A.CALIB_TEXTS)
        calib_ids = tok(calib_text, return_tensors="pt").input_ids
        model, rep = W.quantize_model_w4a16_awq(model, calib_ids, group_size=group_size,
                                                skip_modules=("lm_head",), max_tokens=512)
        info["alpha_hist"] = rep["alpha_hist"]
        info["alpha_mean"] = rep["alpha_mean"]
        info["missing_calibration"] = rep["missing_calibration"]
    info["quantize_s"] = time.perf_counter() - t
    info["n_replaced"] = rep["n_replaced"]
    info["skipped"] = rep["skipped"]
    info["cpu_quantized_weight_mb"] = W.module_weight_bytes(model) / 2**20
    t = time.perf_counter()
    model = model.to("cuda")
    torch.cuda.synchronize()
    info["to_cuda_s"] = time.perf_counter() - t
    gc.collect()
    return tok, model, info


def step_variant(kind, group_size, compile_too, eager=True, save_ckpt=True):
    step = f"{kind}_g{group_size}" + ("" if eager else "_compile")
    free0 = free_vram_mb()
    tok, model, info = quantize_on_cpu(kind, group_size)
    info["free_vram_mb_start"] = free0
    rows = []
    info["graph"] = B.graph_break_check(model, tok)
    print("GRAPH", json.dumps(info["graph"]), flush=True)
    if eager:
        rows.append(B.eval_variant(f"w4a16_{kind}_g{group_size}", model, tok))
    if compile_too:
        rows.append(B.eval_variant(f"w4a16_{kind}_g{group_size}_compile_fullgraph", model, tok, compile_mode="default"))
    if kind == "awq" and group_size == 64 and save_ckpt:
        ck = os.path.join(WORK, "ckpt_awq_g64")
        torch.cuda.synchronize(); t = time.perf_counter()
        man = W.save_w4a16_checkpoint(model, ck, meta=dict(base_model=MODEL, method="awq", group_size=64))
        torch.cuda.synchronize()
        info["checkpoint"] = dict(save_s=time.perf_counter() - t, bytes=man["bytes"], mb=man["bytes"] / 2**20,
                                  weights_file=man["weights_file"], version=man["version"],
                                  group_size=man["group_size"], dtype=man["dtype"],
                                  has_input_scale=man["has_input_scale"],
                                  n_quantized=len(man["quantized_modules"]), tied_tensors=man["tied_tensors"])
        print("CKPT", json.dumps(info["checkpoint"]), flush=True)
    save_partial(step, dict(info=info, results=rows))
    del model
    gc.collect(); torch.cuda.empty_cache()


def state_copy(model):
    out = {}
    for name, t in model.named_parameters(remove_duplicate=False):
        out[name] = t.detach().to("cpu").clone()
    for name, t in model.named_buffers(remove_duplicate=False):
        if t is not None:
            out[name] = t.detach().to("cpu").clone()
    return out


def step_checkpoint():
    """Reload the saved AWQ g=64 checkpoint into a meta skeleton and compare."""
    ck = os.path.join(WORK, "ckpt_awq_g64")
    tok, ref, info = quantize_on_cpu("awq", 64)
    ref_state = state_copy(ref)
    ids = tok("\n\n".join(B.PARAS), return_tensors="pt").input_ids.cuda()
    with torch.inference_mode():
        ref_logits = ref(input_ids=ids, use_cache=False).logits.float().cpu()  # keep on CPU: two full-vocab logit tensors do not fit next to the 1.5B weights
    ref_ppl = B.perplexity(ref, tok)
    del ref
    gc.collect(); torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    t = time.perf_counter()
    fresh = W.build_model_skeleton(MODEL)
    t1 = time.perf_counter()
    fresh = W.load_w4a16_checkpoint(fresh, ck, device="cuda")
    torch.cuda.synchronize(); t2 = time.perf_counter()
    out = dict(skeleton="meta", skeleton_build_s=t1 - t, load_s=t2 - t1, reload_total_s=t2 - t,
               load_peak_gpu_mb=(torch.cuda.max_memory_allocated() - base_alloc) / 2**20,
               checkpoint_mb=sum(os.path.getsize(os.path.join(ck, f)) for f in os.listdir(ck)) / 2**20)
    new_state = state_copy(fresh)
    missing = sorted(set(ref_state) ^ set(new_state))
    bad = [k for k in sorted(set(ref_state) & set(new_state))
           if ref_state[k].shape != new_state[k].shape or ref_state[k].dtype != new_state[k].dtype
           or not torch.equal(ref_state[k], new_state[k])]
    out["tensors"] = dict(n_tensors=len(ref_state), missing_names=missing, mismatched=bad, ok=not missing and not bad)
    out["tied_after"] = fresh.lm_head.weight.data_ptr() == fresh.model.embed_tokens.weight.data_ptr()
    out["meta_tensors_left"] = [n for n, p in list(fresh.named_parameters()) + list(fresh.named_buffers()) if p.is_meta]
    with torch.inference_mode():
        got = fresh(input_ids=ids, use_cache=False).logits.float().cpu()
    out["max_abs_diff"] = (ref_logits - got).abs().max().item()
    out["ppl_reference"] = ref_ppl
    out["ppl_reloaded"] = B.perplexity(fresh, tok)
    out["graph"] = B.graph_break_check(fresh, tok)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(fresh, fullgraph=True)
        with torch.inference_mode():
            compiled(input_ids=torch.ones(1, 8, dtype=torch.long, device="cuda"), use_cache=True)
        out["compiled_fullgraph_ok"] = True
    except Exception as e:
        out["compiled_fullgraph_ok"] = False
        out["compile_error"] = type(e).__name__ + ": " + str(e)[:300]
    out["ok"] = (out["max_abs_diff"] == 0.0 and out["tensors"]["ok"] and not out["meta_tensors_left"]
                 and out["graph"].get("graph_break_count") == 0 and out["compiled_fullgraph_ok"])
    print("CKPT_ROUNDTRIP", json.dumps(out), flush=True)
    save_partial("checkpoint", out)


def step_summarize(dest):
    data = {}
    for step in ("fp16_cpu", "rtn_g128", "awq_g128", "awq_g128_compile", "awq_g64", "awq_g64_compile", "checkpoint"):
        p = partial_path(step)
        if os.path.exists(p):
            data[step] = json.load(open(p))
    json.dump(data, open(dest, "w"), indent=1)
    print("WROTE", dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True,
                    choices=["fp16_cpu", "rtn_g128", "awq_g128", "awq_g64", "awq_g128_compile",
                             "awq_g64_compile", "checkpoint", "summarize"])
    ap.add_argument("--out", default=os.path.join(HERE, "bench_qwen1p5b_results.json"))
    args = ap.parse_args()
    t0 = time.time()
    if args.step == "fp16_cpu":
        step_fp16_cpu()
    elif args.step == "rtn_g128":
        step_variant("rtn", 128, compile_too=False)
    elif args.step == "awq_g128":
        step_variant("awq", 128, compile_too=False)
    elif args.step == "awq_g64":
        step_variant("awq", 64, compile_too=False)
    elif args.step == "awq_g128_compile":
        step_variant("awq", 128, compile_too=True, eager=False)
    elif args.step == "awq_g64_compile":
        step_variant("awq", 64, compile_too=True, eager=False, save_ckpt=False)
    elif args.step == "checkpoint":
        step_checkpoint()
    else:
        step_summarize(args.out)
    print("TOTAL", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
