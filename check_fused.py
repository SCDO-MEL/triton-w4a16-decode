#!/usr/bin/env python3
"""Correctness + opcheck checks for fused AWQ input_scale."""
import json, sys, os
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W

torch.manual_seed(0)
out = {"correctness": [], "opcheck": {}}

def mk(K, N, G, awq=True):
    w = torch.randn(K, N, device="cuda", dtype=torch.float16) * 0.05
    if awq:
        xc = torch.randn(128, K, device="cuda", dtype=torch.float16) * torch.rand(K, device="cuda").add(0.2)
        qw, sc, zr, inv_s, alpha = W.quantize_int4_awq(w, xc, G)
    else:
        qw, sc, zr = W.quantize_int4_groupwise(w, G)
        inv_s = None
    return qw, sc, zr, inv_s

shapes = [(896, 896), (896, 4864), (4864, 896), (4096, 4096), (4096, 14336), (14336, 4096)]
for G in (64, 128):
    for (K, N) in shapes:
        qw, sc, zr, inv_s = mk(K, N, G)
        what = W.fast_dequant(qw, sc, zr, G, dtype=torch.float32)
        for M in (1, 4, 8, 16, 32):
            x = torch.randn(M, K, device="cuda", dtype=torch.float16)
            y_fused = W.w4a16_linear_op(x, qw, sc, zr, G, inv_s)
            xs = x * inv_s
            y_unf = W.w4a16_linear_op(xs, qw, sc, zr, G)
            ref = (xs.float() @ what)
            # module path
            mod = W.W4A16Linear(K, N, bias=False, group_size=G, dtype=torch.float16, device="cuda", input_scale=inv_s)
            mod.qweight.copy_(qw); mod.scales.copy_(sc); mod.zeros.copy_(zr)
            with torch.inference_mode():
                y_mod = mod(x)
            d_ref = (y_fused.float() - ref).abs().max().item()
            d_unf = (y_fused.float() - y_unf.float()).abs().max().item()
            d_mod = (y_mod.float() - ref).abs().max().item()
            rel = d_ref / ref.abs().max().item()
            ok = torch.allclose(y_fused.float(), ref, atol=2e-2, rtol=2e-2) and torch.allclose(y_mod.float(), ref, atol=2e-2, rtol=2e-2)
            r = dict(G=G, M=M, K=K, N=N, max_abs_vs_ref=d_ref, rel=rel, max_abs_fused_vs_unfused=d_unf,
                     max_abs_module_vs_ref=d_mod, ref_absmax=ref.abs().max().item(), ok=bool(ok))
            out["correctness"].append(r)
            print("CORR", json.dumps(r), flush=True)
        del qw, sc, zr, inv_s, what
        torch.cuda.empty_cache()

# RTN path unchanged (input_scale omitted)
for G in (64, 128):
    qw, sc, zr, _ = mk(4096, 4096, G, awq=False)
    what = W.fast_dequant(qw, sc, zr, G, dtype=torch.float32)
    for M in (1, 8):
        x = torch.randn(M, 4096, device="cuda", dtype=torch.float16)
        y = W.w4a16_linear_op(x, qw, sc, zr, G)
        ref = x.float() @ what
        r = dict(rtn=True, G=G, M=M, max_abs_vs_ref=(y.float() - ref).abs().max().item(),
                 ok=bool(torch.allclose(y.float(), ref, atol=2e-2, rtol=2e-2)))
        out["correctness"].append(r)
        print("CORR", json.dumps(r), flush=True)

qw, sc, zr, inv_s = mk(1024, 512, 128)
x = torch.randn(4, 1024, device="cuda", dtype=torch.float16)
for name, args in (("none_omitted", (x, qw, sc, zr, 128)),
                   ("none_explicit", (x, qw, sc, zr, 128, None)),
                   ("tensor", (x, qw, sc, zr, 128, inv_s))):
    try:
        res = torch.library.opcheck(torch.ops.w4a16_triton.linear, args)
        out["opcheck"][name] = {k: str(v) for k, v in res.items()}
    except Exception as e:
        out["opcheck"][name] = {"error": type(e).__name__ + ": " + str(e)[:500]}
    print("OPCHECK", name, json.dumps(out["opcheck"][name]), flush=True)

n = len(out["correctness"]); p = sum(r["ok"] for r in out["correctness"])
print("CORR_PASS", p, "/", n)
json.dump(out, open(os.path.join(HERE, "check_fused.json"), "w"), indent=1)
