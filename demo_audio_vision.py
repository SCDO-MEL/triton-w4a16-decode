#!/usr/bin/env python3
"""Non-LLM drop-in demo: W4A16Linear inside openai/whisper-tiny (encoder + decoder).

Reports quantized layer count, weight memory, output agreement with the fp16
model, and batched forward latency.
"""
import copy, json, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w4a16_triton as W

MODEL = os.environ.get("W4A16_AUDIO_MODEL", "openai/whisper-tiny")

def median_ms(fn, warmup=5, iters=20):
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

@torch.inference_mode()
def main():
    from transformers import WhisperForConditionalGeneration
    t0 = time.time()
    try:
        base = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float16)
    except TypeError:
        base = WhisperForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16)
    base = base.to("cuda").eval()
    quant = copy.deepcopy(base)
    quant, rep = W.quantize_model_w4a16(quant, group_size=128, skip_modules=("proj_out",))
    torch.cuda.empty_cache()

    g = torch.Generator(device="cuda").manual_seed(0)
    dec_len = 32
    start = base.config.decoder_start_token_id
    rows = []
    agree = {}
    mel1 = torch.randn(1, base.config.num_mel_bins, 3000, generator=g, device="cuda", dtype=torch.float16)
    h_ref = base.model.encoder(mel1).last_hidden_state.float()
    h_q = quant.model.encoder(mel1).last_hidden_state.float()
    enc_cos = torch.nn.functional.cosine_similarity(h_ref.flatten(), h_q.flatten(), dim=0).item()
    rels = []
    base_mods = dict(base.named_modules())
    for name, m in quant.named_modules():
        if isinstance(m, W.W4A16Linear):
            w = base_mods[name].weight.float()
            rels.append(float((m.dequantized_weight().float() - w).norm() / w.norm()))
    rels.sort()
    for B in (1, 4, 8):
        mel = torch.randn(B, base.config.num_mel_bins, 3000, generator=g, device="cuda", dtype=torch.float16)
        dec = torch.randint(0, base.config.vocab_size, (B, dec_len), generator=g, device="cuda")
        dec[:, 0] = start
        ref = base(input_features=mel, decoder_input_ids=dec).logits.float()
        out = quant(input_features=mel, decoder_input_ids=dec).logits.float()
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0).item()
        agree[str(B)] = dict(cosine=cos, max_abs_diff=float((ref - out).abs().max()),
                             mean_abs_diff=float((ref - out).abs().mean()),
                             argmax_match=float((ref.argmax(-1) == out.argmax(-1)).float().mean()))
        t_fp16 = median_ms(lambda: base(input_features=mel, decoder_input_ids=dec))
        t_w4 = median_ms(lambda: quant(input_features=mel, decoder_input_ids=dec))
        rows.append(dict(batch=B, fp16_ms=t_fp16, w4a16_ms=t_w4, speedup=t_fp16 / t_w4))
        print("BATCH", json.dumps(rows[-1]), json.dumps(agree[str(B)]), flush=True)

    res = dict(model=MODEL, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               n_linear_quantized=rep["n_replaced"], skipped=rep["skipped"],
               weight_mb_fp16=W.module_weight_bytes(base) / 2**20,
               weight_mb_w4a16=W.module_weight_bytes(quant) / 2**20,
               agreement=agree, latency=rows, decoder_len=dec_len,
               encoder_hidden_cosine_b1=enc_cos,
               weight_rel_fro_error=dict(median=rels[len(rels)//2], max=rels[-1]),
               input="random log-mel [B, 80, 3000], teacher-forced decoder length 32",
               total_s=time.time() - t0)
    res["weight_reduction_x"] = res["weight_mb_fp16"] / res["weight_mb_w4a16"]
    with open(os.path.join(HERE, "demo_audio_vision.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("n_linear_quantized", "skipped", "weight_mb_fp16", "weight_mb_w4a16", "weight_reduction_x", "total_s")}))

if __name__ == "__main__":
    main()
