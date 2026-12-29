#!/usr/bin/env python3
"""Gap 1: M=1 grouped-GEMV tuning with at most 8 hand-picked configs.

Cold-L2 weight rotation, CUDA events, median. Compares v1 GEMV, each candidate,
and torch.compile(max-autotune-no-cudagraphs) of dequant + F.linear.
"""
import json, os, statistics, sys, time
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W

DEV = "cuda"
G = 128
SHAPES = [(4096, 4096), (4096, 1024), (4096, 14336), (14336, 4096), (3584, 18944)]
torch.manual_seed(1234)

CONFIGS = [
    dict(name="g_bn32_bk128", kernel="grouped", BLOCK_N=32, BLOCK_K=128, SPLIT_K=1, EVICT_FIRST=False, num_warps=4, num_stages=2),
    dict(name="g_bn32_bk64", kernel="grouped", BLOCK_N=32, BLOCK_K=64, SPLIT_K=1, EVICT_FIRST=False, num_warps=4, num_stages=3),
    dict(name="g_evict_bn32_bk128", kernel="grouped", BLOCK_N=32, BLOCK_K=128, SPLIT_K=1, EVICT_FIRST=True, num_warps=4, num_stages=2),
    dict(name="g_evict_bn32_bk64", kernel="grouped", BLOCK_N=32, BLOCK_K=64, SPLIT_K=1, EVICT_FIRST=True, num_warps=4, num_stages=3),
    dict(name="g_sk4_bn32_bk128", kernel="grouped", BLOCK_N=32, BLOCK_K=128, SPLIT_K=4, EVICT_FIRST=False, num_warps=4, num_stages=2),
    dict(name="g_sk4_evict_bn32_bk128", kernel="grouped", BLOCK_N=32, BLOCK_K=128, SPLIT_K=4, EVICT_FIRST=True, num_warps=4, num_stages=2),
    dict(name="g_sk4_bn64_bk128", kernel="grouped", BLOCK_N=64, BLOCK_K=128, SPLIT_K=4, EVICT_FIRST=False, num_warps=4, num_stages=2),
    dict(name="g_bn64_bk128_w2", kernel="grouped", BLOCK_N=64, BLOCK_K=128, SPLIT_K=1, EVICT_FIRST=False, num_warps=2, num_stages=3),
]
assert len(CONFIGS) <= 8

def median_ms(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)

def n_copies(K, N, budget_bytes=500e6):
    per = K * N // 2 + K * N * 2 + 2 * (K // G) * N * 2
    return max(3, min(8, int(budget_bytes // per)))

def main():
    t0 = time.time()
    compiled = torch.compile(W.w4a16_linear_ref, mode="max-autotune-no-cudagraphs", dynamic=False)
    rows = []
    for (K, N) in SHAPES:
        copies = n_copies(K, N)
        ws = []
        for _ in range(copies):
            w = (torch.randn(K, N) * 0.02).half()
            qw, s, z = W.quantize_int4_groupwise(w, G)
            ws.append(dict(qw=qw.to(DEV), s=s.to(DEV), z=z.to(DEV), wf=w.t().contiguous().to(DEV)))
        xs = [torch.randn(1, K, device=DEV, dtype=torch.float16) for _ in range(copies)]
        # correctness of every config on this shape
        ref = W.w4a16_linear_fp32_ref(xs[0], ws[0]["qw"], ws[0]["s"], ws[0]["z"], G).float()
        checks = {}
        for c in CONFIGS:
            cfg = {k: v for k, v in c.items() if k != "name"}
            y = W.w4a16_linear_triton(xs[0], ws[0]["qw"], ws[0]["s"], ws[0]["z"], G, config=cfg).float()
            checks[c["name"]] = dict(max_abs_err=float((y - ref).abs().max()),
                                     allclose=bool(torch.allclose(y, ref, rtol=2e-2, atol=2e-2)))
        ctr = {"i": 0}
        def rot():
            i = ctr["i"] % copies
            ctr["i"] += 1
            return xs[i], ws[i]
        res = {}
        res["v1"] = median_ms(lambda: (lambda x, w: W.w4a16_linear_triton(x, w["qw"], w["s"], w["z"], G, config=dict(kernel="gemv1_v1")))(*rot()))
        for c in CONFIGS:
            cfg = {k: v for k, v in c.items() if k != "name"}
            res[c["name"]] = median_ms((lambda cfg: lambda: (lambda x, w: W.w4a16_linear_triton(x, w["qw"], w["s"], w["z"], G, config=cfg))(*rot()))(cfg))
        for i in range(copies):
            compiled(xs[i], ws[i]["qw"], ws[i]["s"], ws[i]["z"], G)
        res["compile_maxauto"] = median_ms(lambda: (lambda x, w: compiled(x, w["qw"], w["s"], w["z"], G))(*rot()))
        res["fp16"] = median_ms(lambda: (lambda x, w: F.linear(x, w["wf"]))(*rot()))
        row = dict(K=K, N=N, copies=copies, ms=res, checks=checks)
        rows.append(row)
        print("SHAPE", json.dumps(row), "elapsed", round(time.time() - t0, 1), flush=True)
        del ws, xs
        torch.cuda.empty_cache()
    out = dict(configs=CONFIGS, rows=rows, total_s=time.time() - t0,
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    with open(os.path.join(HERE, "m1_tune.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("TOTAL", round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
