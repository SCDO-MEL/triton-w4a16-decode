#!/usr/bin/env python3
"""Real Hugging Face causal LM benchmark: fp16 vs W4A16Linear vs W4A16Linear + torch.compile.

Measures weight memory, peak inference memory, decode tok/s at batch 1/4/8
(prompt 64 tokens, 32 greedy decode steps, KV cache), and perplexity on a fixed
built-in English text sample.
"""
import argparse, gc, json, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W

MODEL = os.environ.get("W4A16_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

PARAS = [
"Graphics processing units were originally designed to accelerate image rendering, but their highly parallel architecture made them useful for general numerical workloads.",
"In a modern data center, memory bandwidth often limits inference more than raw arithmetic throughput, especially when each request generates only one token at a time.",
"Quantization reduces the number of bits used to store model weights. Four-bit weights can cut memory traffic by roughly a factor of four compared with sixteen-bit weights.",
"A group-wise scheme stores one scale and one zero point for every block of consecutive weights, which preserves more accuracy than using a single scale for an entire matrix.",
"The compiler in a deep learning framework can fuse several small operations into one kernel, avoiding intermediate tensors that would otherwise be written to and read from memory.",
"When the batch size grows, matrix multiplication libraries become more efficient because the same weights are reused across many rows of activations.",
"Cache hierarchies matter for benchmarks. If the same weight tensor is reused immediately, it may still reside in the last-level cache and appear faster than it would in a real model.",
"Speech recognition models convert audio features into text. Their encoder processes the whole input at once, while the decoder generates tokens sequentially.",
"Vision transformers split an image into patches, embed each patch as a vector, and apply the same attention and feed-forward layers used in language models.",
"Perplexity measures how well a language model predicts a held-out text. Lower perplexity means the model assigns higher probability to the observed tokens.",
"The city library opened a new reading room on Saturday, and residents lined up early to see the restored murals and the collection of historical maps.",
"Farmers in the valley reported a mild winter, with enough rain in early spring to fill the reservoirs before the irrigation season began.",
"Engineers testing the bridge placed sensors along the deck to record vibrations caused by passing trucks and by strong winds from the coast.",
"A small bakery on the corner sells bread baked in a wood-fired oven, and the smell drifts down the street every morning before sunrise.",
"Researchers studying migratory birds attached lightweight trackers to a few dozen birds and followed their routes across two continents.",
"The train from the coast arrives twice a day, carrying commuters, students, and crates of fresh fish for the market near the station.",
"During the experiment, the team kept the room temperature constant so that changes in the sensor readings could be attributed to the sample itself.",
"Many programming languages now include package managers that download dependencies, check versions, and build isolated environments for each project.",
"The museum exhibit explains how early navigators used the stars, ocean currents, and the flight of birds to find islands far from shore.",
"After the storm, volunteers cleared fallen branches from the park paths and checked whether the older trees had suffered damage to their roots.",
"Efficient kernels are only useful if they produce numerically correct results, so every optimized implementation should be compared against a trusted reference.",
"A key-value cache stores the attention keys and values from previous tokens so that each new decoding step does not recompute the entire sequence.",
"Batching several user requests together improves hardware utilization, but it can also increase the latency experienced by any single user.",
"Open-source model weights allow independent developers to reproduce published results and to test new optimization techniques on realistic networks.",
]

def load_model(dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype)
    return tok, model.to("cuda").eval()

def weight_mb(model):
    return W.module_weight_bytes(model) / 2**20

@torch.inference_mode()
def decode_bench(model, tok, batch, prompt_len=64, new_tokens=32, reps=3):
    text = " ".join(PARAS)
    ids = tok(text, return_tensors="pt").input_ids[0]
    if ids.numel() < prompt_len:
        ids = ids.repeat(prompt_len // ids.numel() + 1)
    prompt = ids[:prompt_len].unsqueeze(0).repeat(batch, 1).to("cuda")
    def run():
        out = model(input_ids=prompt, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(new_tokens - 1):
            out = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
        return nxt
    for _ in range(2):
        run()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        run()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    med = statistics.median(ts)
    return dict(batch=batch, prompt_len=prompt_len, new_tokens=new_tokens,
                median_s=med, tok_s=batch * new_tokens / med, ms_per_step=med / new_tokens * 1e3)

@torch.inference_mode()
def perplexity(model, tok, seq_len=512):
    text = "\n\n".join(PARAS)
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    n = ids.numel()
    nll, count = 0.0, 0
    for i in range(0, n - 1, seq_len):
        chunk = ids[:, i:i + seq_len]
        if chunk.numel() < 2:
            break
        logits = model(input_ids=chunk, use_cache=False).logits.float()
        lp = torch.log_softmax(logits[:, :-1], dim=-1)
        tgt = chunk[:, 1:]
        nll += -lp.gather(-1, tgt.unsqueeze(-1)).sum().item()
        count += tgt.numel()
    return dict(tokens=count, nll=nll, ppl=float(torch.exp(torch.tensor(nll / count))))

def peak_reset():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

def peak_mb():
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20

def eval_variant(name, model, tok, compile_mode=None):
    res = dict(name=name, weight_mb=weight_mb(model))
    m = model
    comp_note = None
    if compile_mode is not None:
        torch._dynamo.reset()
        t = time.perf_counter()
        try:
            m = torch.compile(model, fullgraph=True, mode=compile_mode)
            # force compile on a decode-like step
            with torch.inference_mode():
                m(input_ids=torch.ones(1, 8, dtype=torch.long, device="cuda"), use_cache=True)
            comp_note = "whole-model torch.compile(fullgraph=True)"
        except Exception as e:
            comp_note = "whole-model fullgraph failed: " + type(e).__name__ + ": " + str(e)[:300]
            m = model
        res["compile_s"] = time.perf_counter() - t
    res["compile_note"] = comp_note
    peak_reset()
    res["decode"] = []
    for b in (1, 4, 8):
        try:
            res["decode"].append(decode_bench(m, tok, b))
        except Exception as e:
            res["decode"].append(dict(batch=b, error=type(e).__name__ + ": " + str(e)[:300]))
    res["peak_infer_mb"] = peak_mb()
    try:
        res["ppl"] = perplexity(m, tok)
    except Exception as e:
        res["ppl"] = dict(error=type(e).__name__ + ": " + str(e)[:300])
    print("VARIANT", json.dumps(res), flush=True)
    return res

def graph_break_check(model, tok):
    ids = torch.ones(1, 16, dtype=torch.long, device="cuda")
    with torch.inference_mode():
        torch._dynamo.reset()
        try:
            expl = torch._dynamo.explain(model)(input_ids=ids, use_cache=True)
            return dict(graph_break_count=expl.graph_break_count, graph_count=expl.graph_count,
                        reasons=[str(r)[:200] for r in expl.break_reasons][:10])
        except Exception as e:
            return dict(error=type(e).__name__ + ": " + str(e)[:300])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    t0 = time.time()
    info = dict(model=MODEL, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                free_vram_mb_start=torch.cuda.mem_get_info()[0] / 2**20)
    import transformers
    info["transformers"] = transformers.__version__
    results = []

    tok, model = load_model()
    results.append(eval_variant("fp16", model, tok))
    del model
    gc.collect(); torch.cuda.empty_cache()

    tok, model = load_model()
    tq = time.perf_counter()
    model, rep = W.quantize_model_w4a16(model, group_size=128, skip_modules=("lm_head",))
    torch.cuda.synchronize()
    qtime = time.perf_counter() - tq
    gc.collect(); torch.cuda.empty_cache()
    info["quantize_report"] = dict(n_replaced=rep["n_replaced"], skipped=rep["skipped"], quantize_s=qtime)
    gb = graph_break_check(model, tok)
    info["w4_graph_explain"] = gb
    print("GRAPH", json.dumps(gb), flush=True)
    results.append(eval_variant("w4a16", model, tok))
    results.append(eval_variant("w4a16_compile_fullgraph", model, tok, compile_mode="default"))

    # layer-compiled fallback measurement (each W4A16Linear compiled separately)
    torch._dynamo.reset()
    ncomp = 0
    for mod in model.modules():
        if isinstance(mod, W.W4A16Linear):
            mod.forward = torch.compile(mod.forward, fullgraph=True)
            ncomp += 1
    r = eval_variant("w4a16_layer_compiled", model, tok)
    r["compiled_layers"] = ncomp
    results.append(r)

    data = dict(info=info, results=results, total_s=time.time() - t0)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bench_real_model.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("TOTAL", round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
