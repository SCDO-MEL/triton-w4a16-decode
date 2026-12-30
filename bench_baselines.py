#!/usr/bin/env python3
"""Head-to-head: w4a16_triton vs bitsandbytes 4-bit NF4 vs TorchAO int4_weight_only.

Synthetic part: Llama-3-8B projection shapes, cold-L2 weight rotation, median ms
of CUDA-event timings, eager module forwards, all variants back to back.

Environment: bitsandbytes and torchao are imported from a side directory on
PYTHONPATH; nothing is installed into the base environment.
"""
import argparse, gc, json, os, statistics, sys, time, warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W

warnings.filterwarnings("ignore")
DEV = "cuda"
SHAPES = [(4096, 4096), (4096, 1024), (4096, 14336), (14336, 4096)]
MS = (1, 4, 8)
# Llama-3-8B decoder layer projections: q, o: 4096x4096; k, v: 4096x1024;
# gate, up: 4096x14336; down: 14336x4096.
STACK = {(4096, 4096): 2, (4096, 1024): 2, (4096, 14336): 2, (14336, 4096): 1}
LAYERS = 32


def versions():
    import bitsandbytes, torchao, triton
    return dict(torch=torch.__version__, triton=triton.__version__,
                bitsandbytes=bitsandbytes.__version__, torchao=torchao.__version__,
                gpu=torch.cuda.get_device_name(0))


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


def n_copies(K, N, free_mb=None, n_variants=5):
    # Same per-copy budget as bench_fused_synth.py, but every variant keeps its
    # own copies resident at the same time and only ~2.4 GB of GPU memory is
    # free on this shared GPU, so the copy count is also capped by free memory.
    # At least 3 copies are kept; one 4096x14336 fp16 weight is already 112 MB,
    # well above the 24 MB L2 cache.
    per = K * N // 2 + 2 * (K // 128) * N * 2
    c = max(3, min(12, int(220e6 // per)))
    if free_mb is not None:
        per_all = K * N * 2 + (n_variants - 1) * per * 1.1
        c_mem = int(0.62 * free_mb * 2**20 // per_all)
        c = max(3, min(c, c_mem))
    return c


def make_bnb(w_nk, dtype, compress=False):
    import bitsandbytes as bnb
    N, K = w_nk.shape
    lin = bnb.nn.Linear4bit(K, N, bias=False, compute_dtype=dtype, quant_type="nf4",
                            compress_statistics=compress)
    lin.weight = bnb.nn.Params4bit(w_nk.to(dtype).clone(), requires_grad=False, quant_type="nf4",
                                  compress_statistics=compress)
    return lin.to(DEV).eval()


def make_ao(w_nk, dtype):
    from torchao.quantization import quantize_, Int4WeightOnlyConfig
    N, K = w_nk.shape
    lin = nn.Linear(K, N, bias=False).to(DEV, dtype)
    lin.weight.data.copy_(w_nk.to(DEV, dtype))
    quantize_(lin, Int4WeightOnlyConfig(group_size=128, version=1))
    return lin.eval()


def make_ours(w_nk, dtype, G=128, awq=False):
    N, K = w_nk.shape
    # Quantize on CPU: the AWQ search holds several fp32 copies of the weight,
    # which does not fit next to all resident benchmark copies of 4096x14336.
    w = w_nk.to(dtype)
    if awq:
        x_cal = torch.randn(256, K, dtype=dtype)
        qw, s, z, inv_s, _ = W.quantize_int4_awq(w.t().contiguous(), x_cal, G)
    else:
        qw, s, z = W.quantize_int4_groupwise(w.t().contiguous(), G)
        inv_s = None
    qw, s, z = qw.to(DEV), s.to(DEV), z.to(DEV)
    inv_s = None if inv_s is None else inv_s.to(DEV)
    mod = W.W4A16Linear(K, N, bias=False, group_size=G, dtype=dtype, device=DEV, input_scale=inv_s)
    mod.qweight.copy_(qw); mod.scales.copy_(s); mod.zeros.copy_(z)
    return mod.eval()


def make_dense(w_nk, dtype):
    N, K = w_nk.shape
    lin = nn.Linear(K, N, bias=False).to(DEV, dtype)
    lin.weight.data.copy_(w_nk.to(DEV, dtype))
    return lin.eval()


def module_bytes(mod):
    seen, tot = set(), 0
    for t in list(mod.parameters()) + list(mod.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        tot += t.numel() * t.element_size()
    # TorchAO tensor subclasses report the logical [N, K] shape through
    # parameters(); count the packed storage instead.
    for p in mod.parameters():
        inner = getattr(p, "tensor_impl", None)
        if inner is not None and hasattr(inner, "packed_weight"):
            tot -= p.numel() * p.element_size()
            for name in ("packed_weight", "scale_and_zero"):
                t = getattr(inner, name, None)
                if t is not None:
                    tot += t.numel() * t.element_size()
    # bitsandbytes keeps the block absmax scales in quant_state, outside parameters().
    for p in mod.parameters():
        qs = getattr(p, "quant_state", None)
        while qs is not None:
            for name in ("absmax", "code", "offset"):
                t = getattr(qs, name, None)
                if torch.is_tensor(t):
                    tot += t.numel() * t.element_size()
            qs = getattr(qs, "state2", None)
    return tot


def build_variants(K, N, copies, dtype, which):
    torch.manual_seed(1234)
    base = [(torch.randn(N, K) * 0.02) for _ in range(copies)]
    out = {}
    for name in which:
        mods = []
        for w in base:
            if name.startswith("dense"):
                mods.append(make_dense(w, dtype))
            elif name.startswith("ours_rtn"):
                mods.append(make_ours(w, dtype, 128, awq=False))
            elif name.startswith("ours_awq"):
                mods.append(make_ours(w, dtype, 128, awq=True))
            elif name.startswith("bnb_nf4_dq"):
                mods.append(make_bnb(w, dtype, compress=True))
            elif name.startswith("bnb"):
                mods.append(make_bnb(w, dtype, compress=False))
            elif name.startswith("torchao"):
                mods.append(make_ao(w, dtype))
            else:
                raise ValueError(name)
        if name.endswith("_compile"):
            mods = [torch.compile(m, fullgraph=True) for m in mods]
        out[name] = mods
    return out, base


@torch.inference_mode()
def accuracy(K, N, dtype):
    """Relative L2 error of each 4-bit method against the dense matmul, M=8."""
    torch.manual_seed(7)
    w = torch.randn(N, K) * 0.02
    x = torch.randn(8, K, device=DEV, dtype=dtype)
    ref = x.float() @ w.to(DEV).float().t()
    res = {}
    for name, mk in (("ours_rtn_g128", lambda: make_ours(w, dtype, 128)),
                     ("bnb_nf4", lambda: make_bnb(w, dtype)),
                     ("bnb_nf4_dq", lambda: make_bnb(w, dtype, True)),
                     ("torchao_int4_g128", lambda: make_ao(w, dtype))):
        try:
            m = mk()
            y = m(x).float()
            res[name] = dict(rel_l2_err=(y - ref).norm().item() / ref.norm().item(),
                             weight_bytes=module_bytes(m), dense_weight_bytes=K * N * 2)
        except Exception as e:
            res[name] = dict(error=type(e).__name__ + ": " + str(e)[:200])
        torch._dynamo.reset()
    return res


@torch.inference_mode()
def bench_shape(M, K, N, dtype, which, rounds=3):
    gc.collect(); torch.cuda.empty_cache()
    copies = n_copies(K, N, free_mb=torch.cuda.mem_get_info()[0] / 2**20, n_variants=len(which))
    mods, _ = build_variants(K, N, copies, dtype, which)
    xs = [torch.randn(M, K, device=DEV, dtype=dtype) for _ in range(copies)]
    res, errs = {}, {}
    fns = {}
    for name, ms_ in mods.items():
        ctr = {"i": 0}
        def fn(ms_=ms_, ctr=ctr):
            i = ctr["i"] % copies
            ctr["i"] += 1
            return ms_[i](xs[i])
        fns[name] = fn
    for name, fn in fns.items():
        try:
            fn()
            torch.cuda.synchronize()
        except Exception as e:
            errs[name] = type(e).__name__ + ": " + str(e)[:300]
    rounds_d = {k: [] for k in fns if k not in errs}
    for _ in range(rounds):
        for k in rounds_d:
            rounds_d[k].append(median_ms(fns[k]))
    for k, v in rounds_d.items():
        res[k] = statistics.median(v)
    nbytes = {k: module_bytes(v[0]._orig_mod if hasattr(v[0], "_orig_mod") else v[0]) for k, v in mods.items()}
    del mods, xs, fns
    gc.collect(); torch.cuda.empty_cache()
    return dict(M=M, K=K, N=N, dtype=str(dtype).replace("torch.", ""), copies=copies,
                ms=res, rounds=rounds_d, errors=errs, weight_bytes_one_copy=nbytes)


def stack_sums(rows):
    out = {}
    for r in rows:
        for k, v in r["ms"].items():
            key = (r["dtype"], r["M"], k)
            out.setdefault(key, 0.0)
            out[key] += LAYERS * STACK[(r["K"], r["N"])] * v
    return [dict(dtype=d, M=m, variant=k, stack32_ms=v) for (d, m, k), v in sorted(out.items(), key=lambda t: (t[0][0], t[0][1]))]


def synth(args):
    t0 = time.time()
    info = versions()
    info["free_vram_mb_start"] = torch.cuda.mem_get_info()[0] / 2**20
    fp16_variants = ["dense_fp16", "ours_rtn_g128", "ours_awq_fused_g128", "bnb_nf4", "bnb_nf4_dq"]
    bf16_variants = ["dense_bf16", "ours_rtn_g128", "ours_awq_fused_g128", "bnb_nf4", "torchao_int4_g128",
                     "torchao_int4_g128_compile"]
    rows = []
    acc = {}
    for dtype, which in ((torch.float16, fp16_variants), (torch.bfloat16, bf16_variants)):
        dn = str(dtype).replace("torch.", "")
        for (K, N) in SHAPES:
            acc[f"{dn}_{K}x{N}"] = accuracy(K, N, dtype)
            for M in MS:
                r = bench_shape(M, K, N, dtype, which)
                rows.append(r)
                print("SYN", json.dumps({k: r[k] for k in r if k != "rounds"}), flush=True)
    data = dict(info=info, accuracy=acc, results=rows, stack32=stack_sums(rows), total_s=time.time() - t0)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
    print("STACK", json.dumps(data["stack32"]), flush=True)
    print("TOTAL", round(time.time() - t0, 1), flush=True)



# ---------------------------------------------------------------------------
# Real-model end-to-end comparison on Qwen2.5-0.5B-Instruct.
# One variant per process (--variant), so compile steps stay short and each
# measurement starts from a clean CUDA context.
# ---------------------------------------------------------------------------

def model_weight_bytes(model):
    """Whole-model parameter/buffer bytes with tied weights counted once, using
    the packed-storage accounting of module_bytes() for bitsandbytes and TorchAO."""
    seen, tot = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        inner = getattr(t, "tensor_impl", None)
        if inner is not None and hasattr(inner, "packed_weight"):
            for name in ("packed_weight", "scale_and_zero"):
                x = getattr(inner, name, None)
                if torch.is_tensor(x) and id(x) not in seen:
                    seen.add(id(x))
                    tot += x.numel() * x.element_size()
            continue
        tot += t.numel() * t.element_size()
        qs = getattr(t, "quant_state", None)
        while qs is not None:
            for name in ("absmax", "code", "offset"):
                x = getattr(qs, name, None)
                if torch.is_tensor(x) and id(x) not in seen:
                    seen.add(id(x))
                    tot += x.numel() * x.element_size()
            qs = getattr(qs, "state2", None)
    return tot


def replace_linears_bnb(model, dtype, compress, skip=("lm_head",)):
    import bitsandbytes as bnb
    n = 0
    for parent_name, parent in model.named_modules():
        for cname, child in list(parent.named_children()):
            fqn = f"{parent_name}.{cname}" if parent_name else cname
            if isinstance(child, nn.Linear) and fqn not in skip:
                new = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=child.bias is not None,
                                        compute_dtype=dtype, quant_type="nf4", compress_statistics=compress)
                w = child.weight.data.detach().to("cpu", dtype).clone()
                new.weight = bnb.nn.Params4bit(w, requires_grad=False, quant_type="nf4",
                                               compress_statistics=compress)
                if child.bias is not None:
                    new.bias = nn.Parameter(child.bias.data.detach().to("cpu", dtype).clone(), requires_grad=False)
                setattr(parent, cname, new.to(DEV))
                n += 1
    return n


def quantize_torchao(model, skip=("lm_head",)):
    from torchao.quantization import quantize_, Int4WeightOnlyConfig
    names = []
    def flt(mod, fqn):
        ok = isinstance(mod, nn.Linear) and fqn not in skip
        if ok:
            names.append(fqn)
        return ok
    quantize_(model, Int4WeightOnlyConfig(group_size=128, version=1), filter_fn=flt)
    return len(names)


def model_mode(args):
    import bench_real_model as B
    import bench_awq as A
    t0 = time.time()
    v = args.variant
    dtype = torch.bfloat16 if (v.startswith("bf16") or v.startswith("torchao")) else torch.float16
    info = versions()
    info["free_vram_mb_start"] = torch.cuda.mem_get_info()[0] / 2**20
    import transformers
    info["transformers"] = transformers.__version__
    info["model"] = B.MODEL
    info["variant"] = v
    info["dtype"] = str(dtype).replace("torch.", "")
    tok, model = B.load_model(dtype)
    info["tied_lm_head"] = model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    base = v.replace("_compile", "")
    tq = time.time()
    if base in ("fp16", "bf16"):
        pass
    elif base in ("awq_g128", "awq_g64"):
        G = int(base.split("g")[-1])
        n_cal, calib_text = A.token_count(tok, A.CALIB_TEXTS)
        calib_ids = tok(calib_text, return_tensors="pt").input_ids
        info["calibration"] = dict(tokens=n_cal, overlap=A.overlap_report(tok), max_tokens=512)
        model, rep = W.quantize_model_w4a16_awq(model, calib_ids, group_size=G, skip_modules=("lm_head",), max_tokens=512)
        info["n_replaced"] = rep["n_replaced"]
        info["alpha_hist"] = rep.get("alpha_hist")
    elif base in ("bnb_nf4", "bnb_nf4_dq"):
        info["n_replaced"] = replace_linears_bnb(model, dtype, compress=(base == "bnb_nf4_dq"))
    elif base == "torchao_int4_g128":
        info["n_replaced"] = quantize_torchao(model)
    else:
        raise ValueError(v)
    torch.cuda.synchronize()
    info["quantize_s"] = time.time() - tq
    gc.collect(); torch.cuda.empty_cache()
    info["graph_explain"] = B.graph_break_check(model, tok)
    print("GRAPH", json.dumps(info["graph_explain"]), flush=True)
    wmb = model_weight_bytes(model) / 2**20
    res = B.eval_variant(v, model, tok, compile_mode="default" if v.endswith("_compile") else None)
    res["weight_mb"] = wmb
    res["weight_mb_plain_parameters"] = W.module_weight_bytes(model) / 2**20
    res["graph_explain"] = info["graph_explain"]
    data = dict(info=info, result=res, total_s=time.time() - t0)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
    print("TOTAL", round(time.time() - t0, 1), flush=True)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="synth")
    ap.add_argument("--out", default=os.path.join(HERE, "bench_baselines_synth.json"))
    ap.add_argument("--variant", default="fp16")
    args = ap.parse_args()
    if args.mode == "synth":
        synth(args)
    elif args.mode == "model":
        model_mode(args)


if __name__ == "__main__":
    main()
