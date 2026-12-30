#!/usr/bin/env python3
"""Round-trip test for save_w4a16_checkpoint / load_w4a16_checkpoint.

Quantizes a small causal LM with AWQ, saves it, reloads it into a fresh model
skeleton, and checks that the logits are bit-exact (max_abs_diff == 0), that the
reloaded model still compiles with torch.compile(fullgraph=True) and 0 graph
breaks, and reports checkpoint size and reload time.

Usage:
  python test_checkpoint.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--skeleton meta|cpu]
"""
import argparse, gc, json, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W
import bench_real_model as B
import bench_awq as A


def load_cpu(name, dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    return tok, model.eval()


def skeleton(name, kind):
    if kind == "meta":
        return W.build_model_skeleton(name)
    return load_cpu(name)[1]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.inference_mode()
def logits_of(model, ids):
    # Convert on CPU: full-vocabulary fp32 logits can exhaust a shared GPU.
    # The fp16-to-fp32 conversion is exact, so comparisons are unchanged.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logits = model(input_ids=ids, use_cache=False).logits
    return logits.detach().to("cpu").float().clone()


def max_diff(a, b):
    return (a - b).abs().max().item()


def state_copy(model):
    """CPU clones of every parameter and buffer, keyed by name (tied names kept)."""
    out = {}
    for name, t in model.named_parameters(remove_duplicate=False):
        out[name] = t.detach().to("cpu").clone()
    for name, t in model.named_buffers(remove_duplicate=False):
        if t is not None:
            out[name] = t.detach().to("cpu").clone()
    return out


def compare_states(a, b):
    missing = sorted(set(a) ^ set(b))
    bad = [k for k in sorted(set(a) & set(b))
           if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k])]
    return dict(n_tensors=len(a), missing_names=missing, mismatched=bad, ok=not missing and not bad)


@torch.inference_mode()
def decode_step(model, ids):
    o = model(input_ids=ids[:, :32], use_cache=True)
    nxt = o.logits[:, -1:].argmax(-1)
    return model(input_ids=nxt, past_key_values=o.past_key_values, use_cache=True).logits.detach().to("cpu").float().clone()


def run_case(name, group_size, awq, skel_kind, workdir, tok, calib_ids, ids_eval):
    res = dict(model=name, group_size=group_size, awq=awq, skeleton=skel_kind)
    _, model = load_cpu(name)
    model = model.cuda()
    if awq:
        model, rep = W.quantize_model_w4a16_awq(model, calib_ids, group_size=group_size, skip_modules=("lm_head",))
    else:
        model, rep = W.quantize_model_w4a16(model, group_size=group_size, skip_modules=("lm_head",))
    res["n_replaced"] = rep["n_replaced"]
    ref = logits_of(model, ids_eval)
    # Single-token decode step (M=1 GEMV kernel). The split-K GEMV reduces partial
    # sums with fp32 atomic_add, so two runs of the same model can differ in the
    # last bits; the decode check therefore allows a small tolerance (0.05), while
    # every saved tensor and the full-prompt prefill logits must be bit-exact.
    ref_step = decode_step(model, ids_eval)
    ref_step2 = decode_step(model, ids_eval)
    res["decode_step_rerun_diff_same_model"] = max_diff(ref_step, ref_step2)

    ck = os.path.join(workdir, f"ckpt_{'awq' if awq else 'rtn'}_g{group_size}")
    sync(); t = time.perf_counter()
    man = W.save_w4a16_checkpoint(model, ck, meta=dict(base_model=name, method="awq" if awq else "rtn"))
    sync(); res["save_s"] = time.perf_counter() - t
    res["checkpoint_bytes"] = man["bytes"]
    res["checkpoint_mb"] = man["bytes"] / 2**20
    res["weights_file"] = man["weights_file"]
    res["manifest"] = dict(version=man["version"], group_size=man["group_size"], dtype=man["dtype"],
                           has_input_scale=man["has_input_scale"], n_quantized=len(man["quantized_modules"]),
                           tied_tensors=man["tied_tensors"])
    res["weight_mb"] = W.module_weight_bytes(model) / 2**20
    state_before = state_copy(model)
    res["tied_before"] = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    del model
    gc.collect(); torch.cuda.empty_cache()

    # reload into a fresh skeleton; measure wall time including skeleton creation and the loader alone
    sync(); t = time.perf_counter()
    fresh = skeleton(name, skel_kind)
    t1 = time.perf_counter()
    fresh = W.load_w4a16_checkpoint(fresh, ck, device="cuda")
    sync(); t2 = time.perf_counter()
    res["skeleton_build_s"] = t1 - t
    res["load_s"] = t2 - t1
    res["reload_total_s"] = t2 - t
    res["loaded_weight_mb"] = W.module_weight_bytes(fresh) / 2**20
    res["tensors"] = compare_states(state_before, state_copy(fresh))
    res["tied_after"] = fresh.lm_head.weight.data_ptr() == fresh.model.embed_tokens.weight.data_ptr()
    del state_before
    devs = sorted({str(p.device) for p in fresh.parameters()} | {str(b.device) for b in fresh.buffers()})
    res["devices_after_load"] = devs
    meta_left = [n for n, p in list(fresh.named_parameters()) + list(fresh.named_buffers()) if p.is_meta]
    res["meta_tensors_left"] = meta_left

    got = logits_of(fresh, ids_eval)
    res["max_abs_diff"] = max_diff(ref, got)
    got_step = decode_step(fresh, ids_eval)
    res["max_abs_diff_decode_step"] = max_diff(ref_step, got_step)

    res["graph"] = B.graph_break_check(fresh, tok)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(fresh, fullgraph=True)
        cl = logits_of(compiled, ids_eval)
        res["compiled_fullgraph_ok"] = True
        res["max_abs_diff_compiled"] = max_diff(ref, cl)
    except Exception as e:
        res["compiled_fullgraph_ok"] = False
        res["compile_error"] = type(e).__name__ + ": " + str(e)[:300]
    res["ok"] = (res["max_abs_diff"] == 0.0 and res["tensors"]["ok"]
                 and res["tied_before"] == res["tied_after"]
                 and res["max_abs_diff_decode_step"] <= 0.05
                 and res["graph"].get("graph_break_count") == 0 and res["compiled_fullgraph_ok"]
                 and not meta_left)
    print("CASE", json.dumps(res), flush=True)
    del fresh, ref, ref_step, ref_step2, got, got_step
    compiled = None
    cl = None
    gc.collect(); torch.cuda.empty_cache()
    torch._dynamo.reset()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--workdir", default=os.environ.get("W4A16_WORKDIR", "/tmp/w4a16_ckpt_test"))
    ap.add_argument("--out", default=os.path.join(HERE, "test_checkpoint_results.json"))
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    tok, _ = load_cpu(args.model)
    _, calib_text = A.token_count(tok, A.CALIB_TEXTS)
    calib_ids = tok(calib_text, return_tensors="pt").input_ids
    ids_eval = tok("\n\n".join(B.PARAS), return_tensors="pt").input_ids.cuda()
    out = dict(model=args.model, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cases=[])
    for awq, g, sk in ((True, 128, "meta"), (True, 64, "cpu"), (False, 128, "meta")):
        torch._dynamo.reset()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out["cases"].append(run_case(args.model, g, awq, sk, args.workdir, tok, calib_ids, ids_eval))
    out["all_ok"] = all(c["ok"] for c in out["cases"])
    json.dump(out, open(args.out, "w"), indent=1)
    print("ALL_OK", out["all_ok"], flush=True)


if __name__ == "__main__":
    main()
