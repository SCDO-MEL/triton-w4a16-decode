#!/usr/bin/env python3
"""Synthetic Llama-3-8B decode shapes: plain W4A16 vs fused AWQ vs unfused AWQ.

Cold-L2: weights rotate across copies so the working set exceeds the L2 cache.
Timing: CUDA events, median of timed iterations.
"""
import json, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W

DEV = "cuda"
SHAPES = [(4096, 4096), (4096, 1024), (4096, 14336), (14336, 4096)]
MS = (1, 4, 8)
torch.manual_seed(1234)


def median_ms(fn, warmup=15, iters=60):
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


def n_copies(K, N, G, budget=220e6):
    per = K * N // 2 + 2 * (K // G) * N * 2 + 2 * K
    return max(3, min(12, int(budget // per)))


def make(K, N, G, copies, M):
    ws, xs = [], []
    for _ in range(copies):
        w = (torch.randn(K, N) * 0.02).half()
        qw, s, z = W.quantize_int4_groupwise(w, G)
        ws.append(dict(qw=qw.to(DEV), s=s.to(DEV), z=z.to(DEV),
                       ins=(torch.rand(K) * 1.5 + 0.25).half().to(DEV)))
        xs.append(torch.randn(M, K, device=DEV, dtype=torch.float16))
    return ws, xs


def bench(M, K, N, G):
    copies = n_copies(K, N, G)
    ws, xs = make(K, N, G, copies, M)
    ctr = {"i": 0}

    def rot():
        i = ctr["i"] % copies
        ctr["i"] += 1
        return xs[i], ws[i]

    fns = {
        "plain_w4a16": lambda: (lambda x, w: W.w4a16_linear_op(x, w["qw"], w["s"], w["z"], G))(*rot()),
        "awq_fused": lambda: (lambda x, w: W.w4a16_linear_op(x, w["qw"], w["s"], w["z"], G, w["ins"]))(*rot()),
        "awq_unfused": lambda: (lambda x, w: W.w4a16_linear_op(x * w["ins"], w["qw"], w["s"], w["z"], G))(*rot()),
    }
    # interleave rounds to reduce drift: 3 rounds, take median of round medians
    rounds = {k: [] for k in fns}
    for _ in range(3):
        for k, fn in fns.items():
            rounds[k].append(median_ms(fn))
    ms = {k: statistics.median(v) for k, v in rounds.items()}
    out = dict(M=M, K=K, N=N, G=G, copies=copies, ms=ms, rounds=rounds,
               fused_overhead_vs_plain_pct=(ms["awq_fused"] / ms["plain_w4a16"] - 1) * 100,
               unfused_overhead_vs_plain_pct=(ms["awq_unfused"] / ms["plain_w4a16"] - 1) * 100,
               fused_speedup_vs_unfused=ms["awq_unfused"] / ms["awq_fused"])
    del ws, xs
    torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    res = []
    for G in (128, 64):
        for (K, N) in SHAPES:
            for M in MS:
                r = bench(M, K, N, G)
                res.append(r)
                print("SYN", json.dumps({k: r[k] for k in r if k != "rounds"}), flush=True)
    data = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, results=res, total_s=time.time() - t0)
    json.dump(data, open(os.path.join(HERE, "bench_fused_synth.json"), "w"), indent=1)
    print("TOTAL", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
