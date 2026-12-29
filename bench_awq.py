#!/usr/bin/env python3
"""fp16 vs W4A16 round-to-nearest vs AWQ on Qwen2.5-0.5B-Instruct.

Perplexity is measured on the same fixed English sample used by bench_real_model.py.
AWQ calibration uses a separate text collection with no shared sentences.
"""
import argparse, gc, json, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W
import bench_real_model as B

# Disjoint from bench_real_model.PARAS: history, biology, cooking, economics,
# geography, literature. No sentence is copied from the evaluation sample.
CALIB_TEXTS = [
"The Roman Republic expanded across the Mediterranean through alliances, roads, and a citizen army that could be raised quickly in a crisis.",
"Medieval monasteries copied manuscripts by hand, preserving works of philosophy and science that might otherwise have disappeared.",
"In the nineteenth century, railways changed the price of grain by connecting inland farms with distant ports and industrial cities.",
"Historians compare tax records, letters, and ship logs when they reconstruct how ordinary households lived before modern censuses.",
"Photosynthesis converts light, water, and carbon dioxide into sugars, and it releases oxygen as a by-product of splitting water.",
"A cell membrane is a thin lipid bilayer that controls which ions and molecules may enter or leave the interior of the cell.",
"Migratory salmon return to the rivers where they hatched, guided in part by chemical cues dissolved in the water.",
"Fungi break down dead wood and leaves, returning nitrogen and carbon to the soil where plants can use them again.",
"To make a clear broth, simmer bones gently and skim the surface often, rather than boiling the pot so hard that the liquid turns cloudy.",
"Bread dough develops gluten when flour and water are kneaded, and a slow rise gives the crumb a more open texture.",
"Roasting vegetables at high heat browns their surfaces, which concentrates sweetness and adds a deeper flavour than steaming.",
"A vinaigrette stays mixed longer if a little mustard is whisked in before the oil is added in a thin stream.",
"When interest rates rise, borrowing becomes more expensive, and households often postpone large purchases such as cars or houses.",
"Inflation reduces the purchasing power of money, so a wage that stays fixed buys fewer goods from one year to the next.",
"Trade allows a country to specialise in goods it can produce at lower opportunity cost and to import the rest.",
"A central bank may buy or sell bonds in order to influence short-term interest rates and the supply of credit.",
"The Nile flows north through desert and has supported farming communities for thousands of years because of its annual flood.",
"Mountain ranges force moist air upward, so the windward slopes are often wetter than the plains on the far side.",
"Coral reefs grow in warm, shallow, clear water and shelter a large share of the fish species found near tropical coasts.",
"Tectonic plates move a few centimetres each year, and their collisions raise mountains and trigger earthquakes along the boundaries.",
"A novel can follow one narrator closely, or it can shift among several voices so that the reader sees the same events differently.",
"Poets often repeat a sound or a phrase to give a stanza rhythm, even when the lines do not rhyme.",
"In a tragedy, the central character's choices narrow until a loss that once seemed avoidable becomes difficult to escape.",
"Translators decide how much of a dialect, a joke, or a historical reference can be carried into another language without a footnote.",
"The printing press lowered the cost of books, and within a few decades workshops in many European cities were producing pamphlets, calendars, and school texts.",
"Archaeologists date some sites by the style of pottery, and they check those dates against charcoal samples when the layers are clear enough to sample.",
"A lighthouse keeper once recorded the weather several times a day, and those notebooks still help researchers study storms before modern instruments existed.",
"During long voyages, crews stored dried beans, salted meat, and hard biscuit, because fresh food spoiled quickly in a warm hold.",
"Bees communicate the direction of a food source through a dance on the comb, and other workers use that information when they leave the hive.",
"Tree rings are wider in favourable years and narrower in drought, so a long series of rings can reconstruct past climate.",
"Antibodies bind to specific shapes on the surface of a pathogen, which helps other immune cells recognise and remove the invader.",
"Seeds can remain dormant for years until moisture, temperature, and light together signal that conditions are suitable for germination.",
"When simmering a stew, add delicate herbs near the end so their aroma is not lost during the long cooking time.",
"Salt draws water out of sliced vegetables, which is useful before pickling and also helps season them more evenly.",
"A sharp knife crushes less of an onion than a dull one, so the cut pieces release fewer irritating compounds.",
"Resting cooked meat for several minutes lets the juices redistribute, so they do not all run out when the meat is sliced.",
"Supply and demand meet at a price where the quantity buyers want equals the quantity sellers are willing to offer.",
"A monopoly can restrict output and charge more than a competitive market would, which is why many countries regulate dominant firms.",
"Savings give households a buffer against unemployment, illness, and unexpected repairs, even when the interest earned is modest.",
"Public goods such as street lighting are hard to charge for individually, because people can benefit without paying.",
"Deserts can become cold at night because dry air and clear skies allow heat to escape quickly after sunset.",
"River deltas form where a river slows down and drops the sediment it carried from upstream.",
"Ocean currents move heat between the equator and the poles, which moderates the climate of nearby coasts.",
"Glaciers carve U-shaped valleys, while rivers more often cut narrow V-shaped valleys through the same kind of rock.",
"An essay usually states a claim early and then supports it with examples, reasons, or evidence from sources.",
"Dialogue in a play reveals character through what people choose to say, and sometimes through what they avoid saying.",
"A short story often concentrates on one incident, so every detail has to earn its place in a small number of pages.",
"Readers bring their own memories to a book, which is one reason the same passage can feel different at different ages.",
]


def token_count(tok, texts):
    text = "\n\n".join(texts)
    return int(tok(text, return_tensors="pt").input_ids.numel()), text


def overlap_report(tok):
    eval_text = "\n\n".join(B.PARAS)
    calib_text = "\n\n".join(CALIB_TEXTS)
    eval_sents = set(s.strip() for s in B.PARAS)
    calib_sents = set(s.strip() for s in CALIB_TEXTS)
    shared_sents = sorted(eval_sents & calib_sents)
    # word 8-gram overlap, casefolded
    def grams(text, n=8):
        words = [w.strip(".,;:!?\"'" ).lower() for w in text.split()]
        words = [w for w in words if w]
        return set(tuple(words[i:i+n]) for i in range(len(words) - n + 1))
    shared_grams = grams(eval_text) & grams(calib_text)
    return dict(
        shared_sentences=shared_sents,
        shared_word_8grams=len(shared_grams),
        eval_chars=len(eval_text),
        calib_chars=len(calib_text),
    )


def decode_rates(res):
    out = {}
    for d in res.get("decode", []):
        out[str(d.get("batch"))] = d.get("tok_s", d.get("error"))
    return out


def ppl_of(res):
    p = res.get("ppl")
    if isinstance(p, dict):
        return p.get("ppl")
    return None


def run_opcheck():
    torch.manual_seed(0)
    K, N = 1024, 512
    w = torch.randn(K, N, device="cuda", dtype=torch.float16)
    qw, sc, zr = W.quantize_int4_groupwise(w, 128)
    x = torch.randn(4, K, device="cuda", dtype=torch.float16)
    result = torch.library.opcheck(
        torch.ops.w4a16_triton.linear,
        (x, qw, sc, zr, 128),
    )
    return {k: str(v) for k, v in result.items()}


def awq_module_check():
    """Confirm input_scale changes the module output in the expected direction."""
    torch.manual_seed(1)
    lin = torch.nn.Linear(256, 128, bias=True).cuda().half().eval()
    x = torch.randn(3, 256, device="cuda", dtype=torch.float16)
    x_cal = torch.randn(64, 256, device="cuda", dtype=torch.float16)
    w = lin.weight.detach().t().contiguous()
    qw, sc, zr, inv_s, alpha = W.quantize_int4_awq(w, x_cal, 128)
    mod = W.W4A16Linear(256, 128, bias=True, group_size=128, dtype=torch.float16, device="cuda", input_scale=inv_s)
    mod.qweight.copy_(qw)
    mod.scales.copy_(sc)
    mod.zeros.copy_(zr)
    mod.bias.data.copy_(lin.bias.detach().half())
    with torch.inference_mode():
        y = mod(x)
        w_hat = W.dequantize_int4(qw, sc, zr, 128, dtype=torch.float32)
        y_ref = (x.float() * inv_s.float()) @ w_hat + lin.bias.detach().float()
    diff = (y.float() - y_ref).abs().max().item()
    return dict(best_alpha=alpha, max_abs_vs_scaled_dequant=diff, input_scale_shape=list(inv_s.shape),
                compiled_ok=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    t0 = time.time()
    info = dict(model=B.MODEL, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                free_vram_mb_start=torch.cuda.mem_get_info()[0] / 2**20)
    import transformers
    info["transformers"] = transformers.__version__

    op = run_opcheck()
    info["opcheck"] = op
    print("OPCHECK", json.dumps(op), flush=True)
    info["awq_module_check"] = awq_module_check()
    print("AWQ_MODULE", json.dumps(info["awq_module_check"]), flush=True)

    results = []
    tok, model = B.load_model()
    n_eval, _ = token_count(tok, B.PARAS)
    n_calib, calib_text = token_count(tok, CALIB_TEXTS)
    info["eval_tokens_raw"] = n_eval
    info["calib_tokens"] = n_calib
    info["overlap"] = overlap_report(tok)
    print("TOKENS", n_eval, n_calib, json.dumps(info["overlap"]), flush=True)

    results.append(B.eval_variant("fp16", model, tok))
    del model
    gc.collect(); torch.cuda.empty_cache()

    tok, model = B.load_model()
    tq = time.perf_counter()
    model, rep = W.quantize_model_w4a16(model, group_size=128, skip_modules=("lm_head",))
    torch.cuda.synchronize()
    qtime = time.perf_counter() - tq
    gc.collect(); torch.cuda.empty_cache()
    info["rtn_quantize"] = dict(n_replaced=rep["n_replaced"], skipped=rep["skipped"], quantize_s=qtime)
    gb = B.graph_break_check(model, tok)
    info["rtn_graph_explain"] = gb
    print("GRAPH_RTN", json.dumps(gb), flush=True)
    rtn = B.eval_variant("w4a16_rtn", model, tok)
    rtn["quantize_s"] = qtime
    results.append(rtn)
    del model
    gc.collect(); torch.cuda.empty_cache()

    tok, model = B.load_model()
    calib_ids = tok(calib_text, return_tensors="pt").input_ids
    tq = time.perf_counter()
    model, rep = W.quantize_model_w4a16_awq(
        model, calib_ids, group_size=128, skip_modules=("lm_head",), max_tokens=512)
    torch.cuda.synchronize()
    awq_time = time.perf_counter() - tq
    gc.collect(); torch.cuda.empty_cache()
    alphas = rep["alphas"]
    info["awq_quantize"] = dict(
        n_replaced=rep["n_replaced"], skipped=rep["skipped"],
        missing_calibration=rep["missing_calibration"],
        calib_plus_quantize_s=awq_time,
        alpha_mean=rep["alpha_mean"],
        alpha_hist=rep["alpha_hist"],
        calib_rows_min=min(rep["calib_rows"].values()) if rep["calib_rows"] else None,
        calib_rows_max=max(rep["calib_rows"].values()) if rep["calib_rows"] else None,
        n_with_input_scale=sum(1 for m in model.modules() if isinstance(m, W.W4A16Linear) and m.input_scale is not None),
    )
    print("AWQ_QUANT", json.dumps(info["awq_quantize"]), flush=True)
    gb = B.graph_break_check(model, tok)
    info["awq_graph_explain"] = gb
    print("GRAPH_AWQ", json.dumps(gb), flush=True)
    awq = B.eval_variant("w4a16_awq", model, tok)
    awq["calib_plus_quantize_s"] = awq_time
    awq["alpha_mean"] = rep["alpha_mean"]
    awq["alpha_hist"] = rep["alpha_hist"]
    results.append(awq)

    compiled = B.eval_variant("w4a16_awq_compile_fullgraph", model, tok, compile_mode="default")
    results.append(compiled)

    fp16_ppl = ppl_of(results[0])
    rtn_ppl = ppl_of(rtn)
    awq_ppl = ppl_of(awq)
    summary = dict(
        fp16_ppl=fp16_ppl,
        rtn_ppl=rtn_ppl,
        awq_ppl=awq_ppl,
        awq_minus_fp16=(awq_ppl - fp16_ppl) if awq_ppl is not None and fp16_ppl is not None else None,
        awq_minus_rtn=(awq_ppl - rtn_ppl) if awq_ppl is not None and rtn_ppl is not None else None,
        awq_improves_vs_rtn=(awq_ppl < rtn_ppl) if awq_ppl is not None and rtn_ppl is not None else False,
    )
    info["summary"] = summary
    print("SUMMARY", json.dumps(summary), flush=True)

    data = dict(info=info, results=results, total_s=time.time() - t0)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bench_awq_results.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("TOTAL", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
