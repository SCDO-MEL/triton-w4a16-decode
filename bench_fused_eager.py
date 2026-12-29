#!/usr/bin/env python3
"""Eager Qwen2.5-0.5B rows, back to back: fp16, RTN g128, AWQ unfused/fused g128, RTN g64, AWQ fused g64."""
import gc, json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W
import bench_real_model as B
import bench_awq as A

def set_fuse(model, flag):
    for m in model.modules():
        if isinstance(m, W.W4A16Linear):
            m.fuse_input_scale = flag

def free(model):
    del model
    gc.collect(); torch.cuda.empty_cache()

t0 = time.time()
results, info = [], {}
tok, model = B.load_model()
_, calib_text = A.token_count(tok, A.CALIB_TEXTS)
calib_ids = tok(calib_text, return_tensors="pt").input_ids
results.append(B.eval_variant("fp16", model, tok)); free(model)

for G in (128, 64):
    tok, model = B.load_model()
    model, rep = W.quantize_model_w4a16(model, group_size=G, skip_modules=("lm_head",))
    gc.collect(); torch.cuda.empty_cache()
    info[f"rtn_g{G}_graph"] = B.graph_break_check(model, tok)
    results.append(B.eval_variant(f"w4a16_rtn_g{G}", model, tok)); free(model)

    tok, model = B.load_model()
    model, rep = W.quantize_model_w4a16_awq(model, calib_ids, group_size=G, skip_modules=("lm_head",), max_tokens=512)
    gc.collect(); torch.cuda.empty_cache()
    info[f"awq_g{G}_alpha_hist"] = rep["alpha_hist"]
    if G == 128:
        set_fuse(model, False)
        results.append(B.eval_variant("w4a16_awq_unfused_g128", model, tok))
        set_fuse(model, True)
    info[f"awq_g{G}_fused_graph"] = B.graph_break_check(model, tok)
    results.append(B.eval_variant(f"w4a16_awq_fused_g{G}", model, tok)); free(model)

json.dump(dict(info=info, results=results, total_s=time.time() - t0), open(os.path.join(HERE, "bench_fused_model_eager.json"), "w"), indent=1)
print("INFO", json.dumps(info), flush=True)
print("TOTAL", round(time.time() - t0, 1), flush=True)
