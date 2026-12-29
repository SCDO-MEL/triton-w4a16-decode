#!/usr/bin/env python3
"""Reproducible W4A16 decode benchmark.

Compares, for fp16 decode shapes:
  eager_w4a16     fast int32 dequant + F.linear (PyTorch eager)
  compile_w4a16   torch.compile(fast dequant + F.linear, mode="default")
  compile_maxauto torch.compile(fast dequant + F.linear, mode="max-autotune-no-cudagraphs")
  fp16_linear     native uncompressed fp16 F.linear (cuBLAS)
  triton_w4a16    fused Triton W4A16 (M=1 no-split GEMV, M>1 tl.dot split-K)

Weights rotate across copies so the working set exceeds the L2 cache.
Timing: CUDA events, 20 warmup + 100 timed iterations, median.

Usage:
  PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync python bench_w4a16.py [--out DIR]
"""
import argparse, json, os, platform, statistics, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W

DEV = "cuda"
G = 128
SHAPES = [(4096, 4096), (4096, 14336), (14336, 4096), (3584, 18944)]
MS = (1, 4, 8)
torch.manual_seed(1234)


def median_ms(fn, warmup=20, iters=100):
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


def make_weights(K, N, dtype, copies):
    """Quantize on CPU, keep packed W4 and original dense weights on GPU."""
    out = []
    for _ in range(copies):
        w = (torch.randn(K, N) * 0.02).to(dtype)
        qw, s, z = W.quantize_int4_groupwise(w, G)
        out.append(dict(qw=qw.to(DEV), s=s.to(DEV), z=z.to(DEV), wf=w.t().contiguous().to(DEV)))
        del w, qw, s, z
    return out


def n_copies(K, N, budget_bytes=700e6):
    per = K * N // 2 + K * N * 2 + 2 * (K // G) * N * 2
    return max(3, min(8, int(budget_bytes // per)))


def weight_bytes_w4(d):
    return d["qw"].numel() * 4 + (d["s"].numel() + d["z"].numel()) * 2


def correctness():
    rows = []
    for dtype in (torch.float16, torch.bfloat16):
        for (K, N) in SHAPES:
            w = (torch.randn(K, N) * 0.02).to(dtype)
            qw, s, z = W.quantize_int4_groupwise(w, G)
            qw, s, z = qw.to(DEV), s.to(DEV), z.to(DEV)
            for M in (1, 2, 4, 8):
                x = torch.randn(M, K, device=DEV, dtype=dtype)
                ref = W.w4a16_linear_fp32_ref(x, qw, s, z, G)
                y = W.w4a16_linear_triton(x, qw, s, z, G).float()
                e = W.w4a16_linear_ref(x, qw, s, z, G).float()
                d = (y - ref).abs()
                tol = 2e-2 if dtype == torch.float16 else 6e-2
                rows.append(dict(
                    dtype=str(dtype).split(".")[-1], M=M, K=K, N=N,
                    kernel="gemv1" if M == 1 else "dot_splitk",
                    max_abs_err=d.max().item(), mean_abs_err=d.mean().item(),
                    eager_max_abs_err=(e - ref).abs().max().item(),
                    eager_mean_abs_err=(e - ref).abs().mean().item(),
                    max_abs_err_vs_eager=(y - e).abs().max().item(),
                    allclose_fp32ref=bool(torch.allclose(y, ref, rtol=tol, atol=tol)),
                    allclose_strict_1e2=bool(torch.allclose(y, ref, rtol=1e-2, atol=1e-2)),
                    eager_allclose_fp32ref=bool(torch.allclose(e, ref, rtol=tol, atol=tol)),
                    finite=bool(torch.isfinite(y).all()),
                ))
            del w, qw, s, z
    q = torch.randint(0, 16, (512, 256), dtype=torch.int32)
    qw = W.pack_int4(q)
    ok = bool(torch.equal(W.unpack_int4(qw), q))
    rows.append(dict(dtype="int32", M=0, K=512, N=256, kernel="pack_roundtrip",
                     max_abs_err=0.0 if ok else 1.0, mean_abs_err=0.0,
                     allclose_fp32ref=ok, allclose_strict_1e2=ok,
                     eager_allclose_fp32ref=True, finite=True,
                     negative_packed_words=int((qw < 0).sum())))
    x = torch.randn(2, 256)
    w = torch.randn(256, 128)
    qw, s, z = W.quantize_int4_groupwise(w)
    y = W.w4a16_linear_triton(x, qw, s, z)
    ref = W.w4a16_linear_ref(x, qw, s, z)
    rows.append(dict(dtype="float32", M=2, K=256, N=128, kernel="cpu_fallback",
                     max_abs_err=float((y - ref).abs().max()), mean_abs_err=float((y - ref).abs().mean()),
                     allclose_fp32ref=bool(torch.equal(y, ref)), allclose_strict_1e2=bool(torch.equal(y, ref)),
                     eager_allclose_fp32ref=True, finite=True))
    return rows


COMPILED = {}

def compiled(mode):
    if mode not in COMPILED:
        COMPILED[mode] = torch.compile(W.w4a16_linear_ref, mode=mode, dynamic=False)
    return COMPILED[mode]


def bench_shape(M, K, N, dtype, modes):
    torch._dynamo.reset()
    COMPILED.clear()
    copies = n_copies(K, N)
    ws = make_weights(K, N, dtype, copies)
    xs = [torch.randn(M, K, device=DEV, dtype=dtype) for _ in range(copies)]
    ctr = {"i": 0}

    def rot():
        i = ctr["i"] % copies
        ctr["i"] += 1
        return xs[i], ws[i]

    fns = {}
    fns["eager_w4a16"] = lambda: (lambda x, w: W.w4a16_linear_ref(x, w["qw"], w["s"], w["z"], G))(*rot())
    for mode, name in modes:
        cf = compiled(mode)
        for i in range(copies):
            cf(xs[i], ws[i]["qw"], ws[i]["s"], ws[i]["z"], G)
        for _ in range(5):
            cf(xs[0], ws[0]["qw"], ws[0]["s"], ws[0]["z"], G)
        fns[name] = (lambda cf: lambda: (lambda x, w: cf(x, w["qw"], w["s"], w["z"], G))(*rot()))(cf)
    fns["fp16_linear"] = lambda: (lambda x, w: F.linear(x, w["wf"]))(*rot())
    fns["triton_w4a16"] = lambda: (lambda x, w: W.w4a16_linear_triton(x, w["qw"], w["s"], w["z"], G))(*rot())

    res = {name: median_ms(fn) for name, fn in fns.items()}
    w = ws[0]
    stored = {
        "w4_packed_plus_scales_zeros_MB": weight_bytes_w4(w) / 2**20,
        "fp16_weights_MB": w["wf"].numel() * 2 / 2**20,
    }
    bytes_w4 = weight_bytes_w4(w) + xs[0].numel() * 2 + M * N * 2
    bytes_fp16 = w["wf"].numel() * 2 + xs[0].numel() * 2 + M * N * 2
    bw = {}
    for name, ms in res.items():
        b = bytes_fp16 if name == "fp16_linear" else bytes_w4
        bw[name] = b / (ms * 1e-3) / 1e9
    tri = res["triton_w4a16"]
    out = dict(M=M, K=K, N=N, dtype=str(dtype).split(".")[-1], copies=copies,
               kernel="gemv1" if M == 1 else "dot_splitk",
               config=(W.gemv1_config(K, N) if M == 1 else W.dot_config(M, K, N)),
               ms=res, effective_GBps=bw, stored_MB=stored,
               speedup_vs_eager=res["eager_w4a16"] / tri,
               speedup_vs_compile=res["compile_w4a16"] / tri,
               speedup_vs_compile_maxauto=(res["compile_maxauto"] / tri) if "compile_maxauto" in res else None,
               speedup_vs_fp16=res["fp16_linear"] / tri)
    del ws, xs
    torch.cuda.empty_cache()
    return out


LLAMA = dict(layers=32, projs=[("Q", 4096, 4096, 1), ("K", 4096, 1024, 1), ("V", 4096, 1024, 1),
                               ("O", 4096, 4096, 1), ("Gate", 4096, 14336, 1), ("Up", 4096, 14336, 1),
                               ("Down", 14336, 4096, 1)])


def llama_stack(benches):
    by = {(b["M"], b["K"], b["N"]): b for b in benches if b["dtype"] == "float16"}
    methods = ["eager_w4a16", "compile_w4a16", "compile_maxauto", "fp16_linear", "triton_w4a16"]
    total = {m: 0.0 for m in methods}
    w4_bytes = 0.0
    fp16_bytes = 0.0
    per = []
    for name, K, N, cnt in LLAMA["projs"]:
        b = by[(1, K, N)]
        n = cnt * LLAMA["layers"]
        for m in methods:
            if m in b["ms"]:
                total[m] += n * b["ms"][m]
        w4_bytes += n * b["stored_MB"]["w4_packed_plus_scales_zeros_MB"]
        fp16_bytes += n * b["stored_MB"]["fp16_weights_MB"]
        per.append(dict(proj=name, K=K, N=N, count=n, ms={m: b["ms"].get(m) for m in methods}))
    return dict(model="Llama-3-8B", M=1, layers=32, n_linears=7 * 32,
                method="sum of per-projection median latencies; the full fp16 projection stack does not fit on the 8 GB RTX 4060, and the W4 stack does not fit in free VRAM while the GPU is shared with another workload",
                ms=total, tok_s={m: 1000.0 / v for m, v in total.items() if v > 0},
                w4_weight_GB=w4_bytes / 1000, fp16_weight_GB=fp16_bytes / 1000, per_proj=per,
                speedup_vs_eager=total["eager_w4a16"] / total["triton_w4a16"],
                speedup_vs_compile=total["compile_w4a16"] / total["triton_w4a16"],
                speedup_vs_compile_maxauto=(total["compile_maxauto"] / total["triton_w4a16"]) if total["compile_maxauto"] else None,
                speedup_vs_fp16=total["fp16_linear"] / total["triton_w4a16"])


def gemv_candidates():
    cands = [
        dict(BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=3),
        dict(BLOCK_N=32, BLOCK_K=64, num_warps=4, num_stages=3),
        dict(BLOCK_N=32, BLOCK_K=128, num_warps=4, num_stages=2),
        dict(BLOCK_N=64, BLOCK_K=32, num_warps=2, num_stages=3),
    ]
    rows = []
    for (K, N) in [(4096, 4096), (4096, 14336), (14336, 4096), (4096, 1024)]:
        ws = make_weights(K, N, torch.float16, 4)
        x = torch.randn(1, K, device=DEV, dtype=torch.float16)
        ref = W.w4a16_linear_fp32_ref(x, ws[0]["qw"], ws[0]["s"], ws[0]["z"], G)
        ctr = {"i": 0}
        def rot():
            i = ctr["i"] % 4
            ctr["i"] += 1
            return ws[i]
        dotc = W.dot_config(1, K, N)
        def fdot():
            w = rot(); return W.w4a16_dot_triton(x, w["qw"], w["s"], w["z"], G, config=dotc)
        yd = W.w4a16_dot_triton(x, ws[0]["qw"], ws[0]["s"], ws[0]["z"], G, config=dotc).float()
        rows.append(dict(K=K, N=N, kernel="dot_splitk", config=dotc, ms=median_ms(fdot),
                         max_abs_err=(yd - ref).abs().max().item(),
                         ok=bool(torch.allclose(yd, ref, rtol=1e-2, atol=1e-2))))
        for c in cands:
            y = W.w4a16_gemv1_triton(x, ws[0]["qw"], ws[0]["s"], ws[0]["z"], G, config=c).float()
            def f(c=c):
                w = rot(); return W.w4a16_gemv1_triton(x, w["qw"], w["s"], w["z"], G, config=c)
            rows.append(dict(K=K, N=N, kernel="gemv1", config=c, ms=median_ms(f),
                             max_abs_err=(y - ref).abs().max().item(),
                             ok=bool(torch.allclose(y, ref, rtol=1e-2, atol=1e-2))))
        del ws
        torch.cuda.empty_cache()
    return rows


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def summary_md(data):
    info = data["info"]
    L = []
    L.append("# W4A16 Triton vs torch.compile vs native fp16 F.linear\n")
    L.append(f"GPU: {info['gpu']} | torch {info['torch']} | Triton {info['triton']} | CUDA {info['cuda']} | Python {info['python']}\n")
    L.append("Timing: CUDA events, 20 warmup + 100 timed iterations, median ms. Weights rotated across copies to exceed L2.\n")
    L.append("Eager and torch.compile baselines both call fast_dequant (int32 nibble shifts) + F.linear.\n")
    L.append(f"Default Triton dispatch: M=1 no-split GEMV {data['gemv_config']}; M>1 tl.dot split-K.\n")
    if data.get("compile_maxauto_note"):
        L.append(data["compile_maxauto_note"] + "\n")
    L.append("\n## Correctness (vs exact fp32 reference)\n")
    L.append("| dtype | M | K | N | kernel | max_abs_err | mean_abs_err | eager max_abs_err | max_abs_err vs eager | pass |")
    L.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---|")
    for r in data["correctness"]:
        if r["kernel"] in ("pack_roundtrip", "cpu_fallback"):
            continue
        L.append(f"| {r['dtype']} | {r['M']} | {r['K']} | {r['N']} | {r['kernel']} | {r['max_abs_err']:.6g} | {r['mean_abs_err']:.6g} | {r['eager_max_abs_err']:.6g} | {r['max_abs_err_vs_eager']:.6g} | {'yes' if r['allclose_fp32ref'] else 'no'} |")
    for r in data["correctness"]:
        if r["kernel"] in ("pack_roundtrip", "cpu_fallback"):
            L.append(f"\n- {r['kernel']}: {'pass' if r['allclose_fp32ref'] else 'FAIL'}")
    L.append("\nPass uses dtype-aware tolerance (fp16 rtol=atol=2e-2, bf16 rtol=atol=6e-2) because the reference is fp32 and the stored output is rounded to fp16/bf16. Strict 1e-2 results are in bench_results.json.\n")
    L.append("\n## M=1 GEMV candidate check (hand-picked, <=4)\n")
    L.append("| K | N | kernel | config | ms | max_abs_err | ok |")
    L.append("|---:|---:|---|---|---:|---:|---|")
    for r in data["gemv_candidates"]:
        L.append(f"| {r['K']} | {r['N']} | {r['kernel']} | {json.dumps(r['config'])} | {r['ms']:.4f} | {r['max_abs_err']:.5g} | {'yes' if r['ok'] else 'no'} |")
    L.append("\n## Head-to-head (fp16, median ms)\n")
    L.append("| M | K | N | eager W4A16 | compile default | compile max-autotune | fp16 F.linear | Triton W4A16 | Triton GB/s | fp16 GB/s | vs eager | vs compile default | vs compile max-autotune | vs fp16 | W4 MB | fp16 MB |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in data["benches"]:
        ms = b["ms"]; bw = b["effective_GBps"]
        L.append("| {M} | {K} | {N} | {e} | {c} | {ma} | {f} | {t} | {tbw} | {fbw} | {se:.2f}x | {sc:.2f}x | {sm} | {sf:.2f}x | {w4:.1f} | {wf:.1f} |".format(
            M=b["M"], K=b["K"], N=b["N"],
            e=fmt(ms["eager_w4a16"]), c=fmt(ms["compile_w4a16"]), ma=fmt(ms.get("compile_maxauto")),
            f=fmt(ms["fp16_linear"]), t=fmt(ms["triton_w4a16"]),
            tbw=fmt(bw["triton_w4a16"], 1), fbw=fmt(bw["fp16_linear"], 1),
            se=b["speedup_vs_eager"], sc=b["speedup_vs_compile"],
            sm=("-" if b["speedup_vs_compile_maxauto"] is None else f"{b['speedup_vs_compile_maxauto']:.2f}x"),
            sf=b["speedup_vs_fp16"],
            w4=b["stored_MB"]["w4_packed_plus_scales_zeros_MB"], wf=b["stored_MB"]["fp16_weights_MB"]))
    s = data["llama_stack"]
    L.append("\n## 32-layer Llama-3-8B single-token decode projection stack (M=1)\n")
    L.append(s["method"] + "\n")
    L.append("| method | ms/token (linears only) | linear-layer tok/s | weight VRAM GB |")
    L.append("|---|---:|---:|---:|")
    for m, label, gb in [
        ("eager_w4a16", "eager W4A16", s["w4_weight_GB"]),
        ("compile_w4a16", "torch.compile default W4A16", s["w4_weight_GB"]),
        ("compile_maxauto", "torch.compile max-autotune W4A16", s["w4_weight_GB"]),
        ("fp16_linear", "native fp16 F.linear", s["fp16_weight_GB"]),
        ("triton_w4a16", "Triton W4A16", s["w4_weight_GB"]),
    ]:
        if m in s["ms"] and s["ms"][m] > 0:
            L.append(f"| {label} | {s['ms'][m]:.3f} | {s['tok_s'][m]:.1f} | {gb:.3f} |")
    L.append(f"\nTriton speedup: vs eager {s['speedup_vs_eager']:.2f}x, vs compile default {s['speedup_vs_compile']:.2f}x, vs compile max-autotune {fmt(s['speedup_vs_compile_maxauto'], 2)}x, vs fp16 {s['speedup_vs_fp16']:.2f}x.\n")
    L.append("\nThese are linear-projection latencies only, not full-model tokens/s (attention, norms, sampling excluded).\n")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    t0 = time.time()
    info = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                triton=__import__("triton").__version__, cuda=torch.version.cuda,
                python=platform.python_version(),
                alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF"))
    print("INFO", info, flush=True)
    corr = correctness()
    npass = sum(r["allclose_fp32ref"] for r in corr)
    print(f"CORRECTNESS {npass}/{len(corr)}", flush=True)
    for r in corr:
        if r["kernel"] not in ("pack_roundtrip", "cpu_fallback"):
            print("CORR", json.dumps({k: r[k] for k in ("dtype", "M", "K", "N", "kernel", "max_abs_err", "mean_abs_err", "eager_max_abs_err", "max_abs_err_vs_eager", "allclose_fp32ref", "allclose_strict_1e2")}), flush=True)
    cands = gemv_candidates()
    for r in cands:
        print("CAND", json.dumps(r), flush=True)

    modes = [("default", "compile_w4a16")]
    note = ""
    try:
        cf = compiled("max-autotune-no-cudagraphs")
        ws = make_weights(4096, 4096, torch.float16, 1)
        x = torch.randn(1, 4096, device=DEV, dtype=torch.float16)
        cf(x, ws[0]["qw"], ws[0]["s"], ws[0]["z"], G)
        torch.cuda.synchronize()
        modes.append(("max-autotune-no-cudagraphs", "compile_maxauto"))
        note = "torch.compile mode=max-autotune-no-cudagraphs ran and is included. reduce-overhead was not used: CUDA graphs are incompatible with PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync on this build."
        del ws
    except Exception as e:
        note = "max-autotune-no-cudagraphs failed, only default reported: " + str(e)[:200]
    print("MODES", [m for _, m in modes], note, flush=True)

    benches = []
    for (K, N) in SHAPES + [(4096, 1024)]:
        for M in MS:
            b = bench_shape(M, K, N, torch.float16, modes)
            benches.append(b)
            print("BENCH", json.dumps({k: b[k] for k in ("M", "K", "N", "ms", "speedup_vs_eager", "speedup_vs_compile", "speedup_vs_compile_maxauto", "speedup_vs_fp16")}), flush=True)
    stack = llama_stack(benches)
    print("STACK", json.dumps({k: stack[k] for k in ("ms", "tok_s", "w4_weight_GB", "fp16_weight_GB", "speedup_vs_eager", "speedup_vs_compile", "speedup_vs_compile_maxauto", "speedup_vs_fp16")}), flush=True)
    data = dict(info=info, correctness=corr, gemv_candidates=cands, gemv_config=dict(square_4096=W.gemv1_config(4096, 4096), otherwise=W.gemv1_config(4096, 14336)),
                benches=benches, llama_stack=stack, compile_maxauto_note=note, total_s=time.time() - t0)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bench_results.json"), "w") as f:
        json.dump(data, f, indent=1)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(summary_md(data))
    print("TOTAL s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
