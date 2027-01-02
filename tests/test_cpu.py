import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import w4a16_triton as w4


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    # Tiny tensors do not benefit from multithreaded CPU execution.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seed_cpu():
    torch.manual_seed(0)


@pytest.mark.parametrize("k,n", [(8, 1), (64, 7), (128, 13)])
def test_pack_unpack_round_trip(k, n):
    q = torch.randint(0, 16, (k, n), dtype=torch.int32)
    q[0, 0] = 0
    q[-1, -1] = 15
    q[-8:, :] = torch.full((8, n), 15, dtype=torch.int32)
    packed = w4.pack_int4(q)
    assert packed.dtype == torch.int32
    assert packed.shape == (k // 8, n)
    assert packed[-1].eq(-1).all()
    unpacked = w4.unpack_int4(packed)
    assert unpacked.dtype == torch.int32
    torch.testing.assert_close(unpacked, q, rtol=0, atol=0)


def test_pack_nibble_order():
    q = torch.arange(8, dtype=torch.int32).reshape(8, 1)
    q[-1, 0] = 15
    expected = sum(int(q[i, 0]) << (4 * i) for i in range(8))
    packed = w4.pack_int4(q)
    assert int(packed[0, 0]) & 0xFFFFFFFF == expected


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_groupwise_quantization_accuracy(group_size, dtype):
    k, n = 256, 11
    w = torch.randn(k, n).to(dtype)
    w[:, 0] = 0
    qw, scales, zeros = w4.quantize_int4_groupwise(w, group_size)
    assert qw.shape == (k // 8, n)
    assert scales.shape == zeros.shape == (k // group_size, n)
    assert qw.dtype == torch.int32
    assert scales.dtype == zeros.dtype == dtype

    restored = w4.fast_dequant(qw, scales, zeros, group_size, dtype=dtype)
    assert restored.shape == w.shape
    assert restored.dtype == dtype
    assert torch.isfinite(restored).all()
    assert restored[:, 0].abs().max().item() <= 1e-7
    torch.testing.assert_close(
        restored, w4.dequantize_int4(qw, scales, zeros, group_size, dtype=dtype),
        rtol=0, atol=0,
    )

    q = w4.unpack_int4(qw).reshape(k // group_size, group_size, n).float()
    expected = ((q - zeros.float()[:, None, :]) * scales.float()[:, None, :]).reshape(k, n)
    torch.testing.assert_close(restored, expected.to(dtype), rtol=0, atol=0)

    tolerance = scales.float().repeat_interleave(group_size, dim=0) * 1.5
    rounding = 0.004 if dtype == torch.float16 else 0.02
    assert ((restored.float() - w.float()).abs() <= tolerance + rounding).all()
    relative_error = (restored.float() - w.float()).norm() / w.float().norm()
    assert relative_error.item() < 0.15


@pytest.mark.parametrize("group_size", [64, 128])
def test_awq_quantization_cpu(group_size):
    k, n = 128, 9
    w = (torch.randn(k, n) * 0.1).half()
    x = torch.randn(2, 8, k).half()
    x[..., :4] *= 10
    qw, scales, zeros, inv_s, alpha = w4.quantize_int4_awq(w, x, group_size)
    assert qw.device.type == "cpu"
    assert qw.shape == (k // 8, n)
    assert scales.shape == zeros.shape == (k // group_size, n)
    assert inv_s.shape == (k,)
    assert torch.isfinite(inv_s).all() and (inv_s > 0).all()
    assert alpha in (0.0, 0.25, 0.5, 0.65, 0.8, 1.0)

    layer = w4.W4A16Linear(k, n, bias=False, group_size=group_size, input_scale=inv_s)
    layer.qweight.copy_(qw)
    layer.scales.copy_(scales)
    layer.zeros.copy_(zeros)

    y = layer(x)
    dense = w4.fast_dequant(qw, scales, zeros, group_size, dtype=torch.float32)
    expected = (x.float() * inv_s.float()) @ dense
    assert y.shape == (2, 8, n)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.float(), expected, rtol=5e-3, atol=5e-3)

    reference = x.float() @ w.float()
    rtn = w4.fast_dequant(*w4.quantize_int4_groupwise(w, group_size), group_size, dtype=torch.float32)
    rtn_error = (x.float() @ rtn - reference).pow(2).mean()
    awq_error = (y.float() - reference).pow(2).mean()
    assert awq_error.item() <= rtn_error.item() * 1.1 + 1e-5

    base = w4.quantize_int4_awq(w, x, group_size, alphas=(0.0,))
    torch.testing.assert_close(base[3], torch.ones(k, dtype=torch.float16), rtol=0, atol=0)
    torch.testing.assert_close(base[0], w4.quantize_int4_groupwise(w, group_size)[0], rtol=0, atol=0)


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [True, False])
def test_linear_cpu_forward(group_size, dtype, bias):
    linear = nn.Linear(128, 10, bias=bias).to(dtype)
    layer = w4.W4A16Linear.from_linear(linear, group_size)
    assert isinstance(layer, w4.W4A16Linear)

    dense = w4.fast_dequant(layer.qweight, layer.scales, layer.zeros, group_size, dtype=torch.float32)
    torch.testing.assert_close(layer.dequantized_weight(), dense.to(dtype).t(), rtol=0, atol=0)

    tol = dict(rtol=1e-2, atol=1e-2) if dtype == torch.float16 else dict(rtol=3e-2, atol=6e-2)
    with torch.no_grad():
        for shape in [(128,), (2, 4, 128), (20, 128)]:
            x = torch.randn(*shape).to(dtype)
            expected = x.float() @ dense
            if bias:
                expected = expected + linear.bias.float()
            out = layer(x)
            assert out.device.type == "cpu"
            assert out.shape == (*shape[:-1], 10)
            assert out.dtype == dtype
            torch.testing.assert_close(out.float(), expected, **tol)

            ref = w4.w4a16_linear_ref(x, layer.qweight, layer.scales, layer.zeros, group_size)
            if bias:
                ref = ref + layer.bias
            torch.testing.assert_close(out, ref, **tol)
            fp32 = w4.w4a16_linear_fp32_ref(x, layer.qweight, layer.scales, layer.zeros, group_size)
            torch.testing.assert_close(fp32, x.float() @ dense)
            op = w4.w4a16_linear_op(x, layer.qweight, layer.scales, layer.zeros, group_size)
            if bias:
                op = op + layer.bias
            torch.testing.assert_close(op.float(), expected, **tol)

    with pytest.raises(ValueError):
        layer(torch.zeros(1, 64, dtype=dtype))


def test_unsupported_linear_is_left_unchanged():
    model = nn.Sequential(nn.Linear(65, 8))
    assert w4.W4A16Linear.from_linear(model[0], 64) is None
    quantized, report = w4.quantize_model_w4a16(model, group_size=64)
    assert isinstance(quantized[0], nn.Linear)
    assert report["n_replaced"] == 0


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 128)
        self.block = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 128, bias=False),
        )

    def forward(self, ids):
        return self.block(self.embedding(ids))


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("storage", ["auto", "torch"])
def test_checkpoint_round_trip(tmp_path, monkeypatch, group_size, storage):
    if storage == "torch":
        pytest.importorskip("safetensors.torch")
        import safetensors
        import safetensors.torch
        monkeypatch.setitem(sys.modules, "safetensors.torch", None)
        monkeypatch.delattr(safetensors, "torch", raising=False)

    model = TinyModel().half().eval()
    original = copy.deepcopy(model)
    k = 128
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    first = model.block[0]
    with torch.no_grad():
        calib = model.embedding(ids)
    qw, scales, zeros, inv_s, _ = w4.quantize_int4_awq(
        first.weight.detach().t().contiguous(), calib, group_size
    )
    awq = w4.W4A16Linear(k, k, bias=True, group_size=group_size, input_scale=inv_s)
    awq.qweight.copy_(qw)
    awq.scales.copy_(scales)
    awq.zeros.copy_(zeros)
    with torch.no_grad():
        awq.bias.copy_(first.bias)
    model.block[0] = awq
    model, report = w4.quantize_model_w4a16(model, group_size=group_size)
    assert report["replaced"] == ["block.2"]

    path = tmp_path / "checkpoint"
    manifest = w4.save_w4a16_checkpoint(model, str(path), meta={"source": "synthetic"})
    saved = json.loads((path / "w4a16_config.json").read_text())
    assert saved["meta"] == {"source": "synthetic"}
    assert set(saved["quantized_modules"]) == {"block.0", "block.2"}
    expected_file = "w4a16_weights.pt"
    if storage == "auto":
        import importlib.util
        if importlib.util.find_spec("safetensors") is not None:
            expected_file = "w4a16_weights.safetensors"
    assert manifest["weights_file"] == expected_file
    assert (path / expected_file).is_file()

    loaded = w4.load_w4a16_checkpoint(original, str(path), device="cpu")
    assert not loaded.training
    for name in ("block.0", "block.2"):
        layer = loaded.get_submodule(name)
        assert isinstance(layer, w4.W4A16Linear)
        assert layer.group_size == group_size
    assert loaded.block[0].input_scale is not None
    assert loaded.block[2].input_scale is None

    before, after = model.state_dict(), loaded.state_dict()
    assert before.keys() == after.keys()
    for name in before:
        assert before[name].dtype == after[name].dtype, name
        torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids), model(ids), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# v0.6.0: Int8StaticCache & sampling / streaming helpers (CPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_int8_static_cache_round_trip_and_memory(head_dim, dtype):
    cache = w4.Int8StaticCache(num_hidden_layers=2, max_cache_len=16)
    assert cache.get_seq_length() == 0
    assert cache.get_max_length() == 16
    assert cache.get_mask_sizes(query_length=4, layer_idx=0) == (16, 0)

    B, H = 2, 4
    k_prefill = torch.randn(B, H, 5, head_dim, dtype=dtype)
    v_prefill = torch.randn(B, H, 5, head_dim, dtype=dtype)
    # Include an all-zero token vector to ensure no NaN/Inf on zero rows.
    k_prefill[0, 0, 2, :] = 0
    v_prefill[1, 3, 4, :] = 0

    pos_prefill = torch.arange(5, dtype=torch.long)
    k_out, v_out = cache.update(
        k_prefill, v_prefill, layer_idx=0, cache_kwargs={"cache_position": pos_prefill}
    )
    assert k_out.shape == (B, H, 16, head_dim)
    assert v_out.shape == (B, H, 16, head_dim)
    assert k_out.dtype == dtype and v_out.dtype == dtype
    assert torch.isfinite(k_out).all() and torch.isfinite(v_out).all()
    assert int(cache.get_seq_length(0)) == 5

    # Check quantization accuracy on populated positions and zeros on untouched slots.
    k_err = (k_out[:, :, :5, :].float() - k_prefill.float()).abs().max().item()
    v_err = (v_out[:, :, :5, :].float() - v_prefill.float()).abs().max().item()
    assert k_err < 0.05
    assert v_err < 0.05
    assert k_out[0, 0, 2, :].abs().max().item() == 0.0
    assert k_out[:, :, 5:, :].abs().max().item() == 0.0

    # Single-token sequential update without explicit cache_position.
    k_step = torch.randn(B, H, 1, head_dim, dtype=dtype)
    v_step = torch.randn(B, H, 1, head_dim, dtype=dtype)
    k_out2, v_out2 = cache.update(k_step, v_step, layer_idx=0)
    assert int(cache.get_seq_length(0)) == 6
    assert (k_out2[:, :, 5:6, :].float() - k_step.float()).abs().max().item() < 0.05

    # Also initialize layer 1 so memory accounting covers both layers.
    cache.update(k_prefill, v_prefill, layer_idx=1, cache_kwargs={"cache_position": pos_prefill})
    int8_bytes = cache.memory_bytes()
    fp16_bytes = cache.fp16_equivalent_bytes()
    assert int8_bytes > 0 and fp16_bytes > 0
    # head_dim=64 -> 66/128 = 51.6% of fp16 (~48.4% savings); head_dim=128 -> 130/256 = 50.8% (~49.2% savings)
    assert int8_bytes < fp16_bytes * 0.55

    # Reset clears stored tensors and sequence length without reallocating.
    ptr_before = cache.layers[0].keys_int8.data_ptr()
    cache.reset()
    assert cache.layers[0].keys_int8.data_ptr() == ptr_before
    assert int(cache.get_seq_length(0)) == 0
    assert cache.layers[0].keys_int8.abs().sum().item() == 0


def test_sample_next_token_greedy_topk_topp():
    logits = torch.tensor(
        [
            [0.1, 2.5, 1.0, -3.0, 0.5],
            [4.0, 0.2, 3.8, -1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    # Greedy (do_sample=False or temperature=0.0)
    g1 = w4.sample_next_token(logits, do_sample=False)
    g2 = w4.sample_next_token(logits.unsqueeze(1), do_sample=True, temperature=0.0)
    assert g1.shape == (2, 1)
    torch.testing.assert_close(g1, torch.tensor([[1], [0]]))
    torch.testing.assert_close(g2, g1)

    # Top-k = 1 is deterministic and equals greedy
    gen = torch.Generator().manual_seed(42)
    tk1 = w4.sample_next_token(logits, do_sample=True, temperature=1.0, top_k=1, generator=gen)
    torch.testing.assert_close(tk1, g1)

    # Top-k = 2 only ever samples from top-2 indices per row
    allowed = [{1, 2}, {0, 2}]
    gen = torch.Generator().manual_seed(7)
    for _ in range(30):
        tok = w4.sample_next_token(logits, do_sample=True, temperature=1.2, top_k=2, generator=gen)
        assert int(tok[0, 0]) in allowed[0]
        assert int(tok[1, 0]) in allowed[1]

    # Top-p = 0.01 keeps at least the top-1 token
    tp_tiny = w4.sample_next_token(logits, do_sample=True, temperature=1.0, top_p=0.01, generator=gen)
    torch.testing.assert_close(tp_tiny, g1)

    # Top-p with peaked distribution restricts to top-2 tokens
    peaked = torch.tensor([[10.0, 9.5, -5.0, -5.0, -5.0]])
    for _ in range(25):
        tok = w4.sample_next_token(peaked, do_sample=True, temperature=1.0, top_p=0.9, generator=gen)
        assert int(tok[0, 0]) in {0, 1}

    # Validation errors
    with pytest.raises(ValueError):
        w4.sample_next_token(logits, do_sample=True, temperature=-0.1)
    with pytest.raises(ValueError):
        w4.sample_next_token(logits, do_sample=True, top_k=-1)
    with pytest.raises(ValueError):
        w4.sample_next_token(logits, do_sample=True, top_p=0.0)
    with pytest.raises(ValueError):
        w4.sample_next_token(logits, do_sample=True, top_p=1.5)


def test_normalize_eos_token_ids():
    assert w4._normalize_eos_token_ids(None) == ()
    assert w4._normalize_eos_token_ids(2) == (2,)
    assert w4._normalize_eos_token_ids([2, 151645]) == (2, 151645)
    assert w4._normalize_eos_token_ids(torch.tensor([2, 3])) == (2, 3)


# ---------------------------------------------------------------------------
# v0.7.0: Asymmetric & groupwise Int8StaticCache + w4a16_serve HTTP/SSE (CPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("quant_mode", ["symmetric", "asymmetric"])
@pytest.mark.parametrize("group_size", [None, 32, 16])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_int8_static_cache_modes_and_groups(quant_mode, group_size, head_dim):
    cache = w4.Int8StaticCache(
        num_hidden_layers=2,
        max_cache_len=16,
        quant_mode=quant_mode,
        group_size=group_size,
    )
    B, H = 2, 4
    torch.manual_seed(123)
    # Skewed distribution (positive offset) exercises asymmetric zero-point path.
    k = torch.randn(B, H, 6, head_dim, dtype=torch.float16) * 0.5 + 3.0
    v = torch.randn(B, H, 6, head_dim, dtype=torch.float16) * 0.5 - 2.0
    k[0, 0, 1, :] = 0
    v[1, 2, 3, :] = 0

    pos = torch.arange(6, dtype=torch.long)
    k_out, v_out = cache.update(k, v, layer_idx=0, cache_kwargs={"cache_position": pos})
    assert k_out.shape == (B, H, 16, head_dim)
    assert v_out.shape == (B, H, 16, head_dim)
    assert torch.isfinite(k_out).all() and torch.isfinite(v_out).all()
    assert k_out[0, 0, 1, :].abs().max().item() == 0.0
    assert v_out[1, 2, 3, :].abs().max().item() == 0.0
    assert k_out[:, :, 6:, :].abs().max().item() == 0.0

    k_err = (k_out[:, :, :6, :].float() - k.float()).abs().max().item()
    v_err = (v_out[:, :, :6, :].float() - v.float()).abs().max().item()
    assert k_err < 0.06
    assert v_err < 0.06

    # Memory reduction vs FP16 is always substantial (~37-49%).
    cache.update(k, v, layer_idx=1, cache_kwargs={"cache_position": pos})
    assert cache.memory_bytes() < cache.fp16_equivalent_bytes() * 0.65

    # Reset preserves static storage pointers and clears all buffers.
    ptr_q = cache.layers[0].keys_int8.data_ptr()
    cache.reset()
    assert cache.layers[0].keys_int8.data_ptr() == ptr_q
    assert cache.layers[0].keys_int8.sum().item() == 0
    if quant_mode == "asymmetric":
        assert cache.layers[0].key_zeros is not None
        assert cache.layers[0].key_zeros.abs().sum().item() == 0
    else:
        assert cache.layers[0].key_zeros is None


def test_int8_static_cache_asymmetric_beats_symmetric_on_skewed_tensor():
    torch.manual_seed(0)
    k = torch.rand(1, 2, 8, 64, dtype=torch.float16) * 2.0 + 10.0  # strictly in [10, 12]
    v = k.clone()
    pos = torch.arange(8, dtype=torch.long)

    c_sym = w4.Int8StaticCache(num_hidden_layers=1, max_cache_len=16, quant_mode="symmetric")
    c_asym = w4.Int8StaticCache(num_hidden_layers=1, max_cache_len=16, quant_mode="asymmetric")
    ks, _ = c_sym.update(k, v, layer_idx=0, cache_kwargs={"cache_position": pos})
    ka, _ = c_asym.update(k, v, layer_idx=0, cache_kwargs={"cache_position": pos})

    err_sym = (ks[:, :, :8, :].float() - k.float()).abs().mean().item()
    err_asym = (ka[:, :, :8, :].float() - k.float()).abs().mean().item()
    assert err_asym < err_sym * 0.25


def test_int8_static_cache_validation():
    with pytest.raises(ValueError):
        w4.Int8StaticLayer(max_cache_len=16, quant_mode="invalid")
    with pytest.raises(ValueError):
        w4.Int8StaticLayer(max_cache_len=16, group_size=0)
    layer = w4.Int8StaticLayer(max_cache_len=16, group_size=24)
    k = torch.zeros(1, 1, 2, 64, dtype=torch.float16)
    with pytest.raises(ValueError):
        layer.update(k, k)


def test_w4a16_serve_helpers_and_http_sse():
    import threading
    import urllib.error
    import urllib.request
    import w4a16_serve as srv

    # Request parsing & validation
    req = srv.parse_chat_completion_request(
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "temperature": 0.0, "stream": True},
        default_model="demo-model",
    )
    assert req["model"] == "demo-model"
    assert req["max_tokens"] == 16 and req["temperature"] == 0.0 and req["stream"] is True

    for bad in (
        {},
        {"messages": []},
        {"messages": [{"role": "user"}]},
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        {"messages": [{"role": "user", "content": "hi"}], "temperature": -1},
        {"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0},
    ):
        with pytest.raises(ValueError):
            srv.parse_chat_completion_request(bad, default_model="demo-model")

    # Prompt formatting fallback
    prompt = srv.format_chat_prompt([{"role": "user", "content": "hello"}])
    assert "user: hello" in prompt and prompt.endswith("assistant: ")

    # SSE chunk formatting
    frame = srv.format_sse_chunk(
        completion_id="chatcmpl-1",
        created=12345,
        model="demo-model",
        delta={"content": "world"},
    )
    assert frame.startswith("data: ") and frame.endswith("\n\n")
    parsed_frame = json.loads(frame[6:])
    assert parsed_frame["object"] == "chat.completion.chunk"
    assert parsed_frame["choices"][0]["delta"]["content"] == "world"

    # End-to-end HTTP + SSE test with a tiny CPU mock engine
    class _MockTokenizer:
        eos_token_id = 99
        chat_template = None
        vocab = {1: "Hello", 2: ", ", 3: "world", 4: "!"}

        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return "".join(self.vocab.get(i, "") for i in ids)

    class _MockDecoder:
        max_cache_len = 64
        kv_cache_dtype = "int8"
        kv_quant_mode = "asymmetric"
        kv_group_size = None
        device = torch.device("cpu")

        def stream_generate(self, input_ids, max_new_tokens, **kwargs):
            for tid in (1, 2, 3, 4, 99)[:max_new_tokens]:
                yield torch.tensor([[tid]], dtype=torch.long)

    engine = srv.W4A16ServerEngine(
        decoder=_MockDecoder(),
        tokenizer=_MockTokenizer(),
        model_name="mock-qwen",
        group_size=128,
    )
    server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["status"] == "ok" and health["model"] == "mock-qwen"

        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["data"][0]["id"] == "mock-qwen"

        # Non-streaming completion
        req_ns = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "greet"}],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ns, timeout=5) as r:
            ns = json.loads(r.read().decode("utf-8"))
        assert ns["choices"][0]["message"]["content"] == "Hello, world!"
        assert ns["choices"][0]["finish_reason"] == "stop"
        assert ns["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7, "prompt_tokens_details": {"cached_tokens": 0}}

        # Streaming SSE completion
        req_s = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "greet"}],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        pieces = []
        saw_done = False
        with urllib.request.urlopen(req_s, timeout=5) as r:
            assert "text/event-stream" in r.headers.get("Content-Type", "")
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    saw_done = True
                    break
                ev = json.loads(line[6:])
                c = ev["choices"][0]["delta"].get("content", "")
                if c:
                    pieces.append(c)
        assert saw_done and "".join(pieces) == "Hello, world!"

        # 404 on unknown route
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/v1/unknown", timeout=5)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)



# ---------------------------------------------------------------------------
# v0.8.0: prefix KV-cache reuse, stop sequences, /v1/completions
# ---------------------------------------------------------------------------
def test_prefix_lcp_and_reuse_length():
    assert w4.longest_common_prefix([], [1, 2]) == 0
    assert w4.longest_common_prefix([1, 2, 3], [1, 2, 4]) == 2
    assert w4.longest_common_prefix([1, 2], [1, 2]) == 2
    # identical prompt: clamp to len - 1 so one token is always recomputed
    assert w4.prefix_reuse_length([1, 2, 3], [1, 2, 3]) == 2
    # cached longer than new prompt (longer previous turn)
    assert w4.prefix_reuse_length(list(range(300)), list(range(272))) == 271
    # cached shorter prefix
    assert w4.prefix_reuse_length([5, 6], [5, 6, 7, 8]) == 2
    # divergence
    assert w4.prefix_reuse_length([1, 2, 9], [1, 3, 9]) == 1
    assert w4.prefix_reuse_length([1, 2, 9], [7, 3, 9]) == 0
    assert w4.prefix_reuse_length([1, 2], []) == 0


class _FakeLayer:
    def __init__(self, int8=False, asym=False):
        self.is_initialized = True
        self.cumulative_length = torch.tensor(0, dtype=torch.long)
        if int8:
            self.keys_int8 = torch.ones(1, 2, 16, 4, dtype=torch.uint8 if asym else torch.int8)
            self.values_int8 = torch.ones(1, 2, 16, 4, dtype=torch.uint8 if asym else torch.int8)
            self.key_scales = torch.ones(1, 2, 16, 1)
            self.value_scales = torch.ones(1, 2, 16, 1)
            self.key_zeros = torch.ones(1, 2, 16, 1) if asym else None
            self.value_zeros = torch.ones(1, 2, 16, 1) if asym else None
        else:
            self.keys = torch.ones(1, 2, 16, 4)
            self.values = torch.ones(1, 2, 16, 4)


class _FakeCache:
    def __init__(self, layers):
        self.layers = layers


@pytest.mark.parametrize("int8,asym", [(False, False), (True, False), (True, True)])
def test_rewind_static_cache_truncates_and_zeroes_tail(int8, asym):
    layer = _FakeLayer(int8=int8, asym=asym)
    layer.cumulative_length.fill_(12)
    cache = _FakeCache([layer])
    w4.rewind_static_cache(cache, 5, zero_from=5)
    assert int(layer.cumulative_length.item()) == 5
    for attr in w4._CACHE_BUFFER_ATTRS:
        t = getattr(layer, attr, None)
        if isinstance(t, torch.Tensor):
            assert t[:, :, :5].ne(0).all(), attr
            assert t[:, :, 5:].eq(0).all(), attr


def test_stop_sequence_filter_non_streaming():
    import w4a16_serve as srv

    assert srv.StopSequenceFilter.trim("Hello world\nUser: next", "\nUser:") == ("Hello world", True)
    assert srv.StopSequenceFilter.trim("abc END xyz STOP", ["STOP", "END"]) == ("abc ", True)
    assert srv.StopSequenceFilter.trim("no stop here", ["zzz"]) == ("no stop here", False)
    assert srv.StopSequenceFilter.trim("unchanged", None) == ("unchanged", False)
    assert srv.normalize_stop_sequences("a") == ["a"]
    assert srv.normalize_stop_sequences(["a", ""]) == ["a"]
    for bad in (5, [1], ["a", "b", "c", "d", "e"]):
        with pytest.raises(ValueError):
            srv.normalize_stop_sequences(bad)
    req = srv.parse_chat_completion_request(
        {"messages": [{"role": "user", "content": "hi"}], "stop": "END"}, default_model="m"
    )
    assert req["stop"] == ["END"]


def test_stop_sequence_filter_streaming_never_leaks():
    import w4a16_serve as srv

    f = srv.StopSequenceFilter(["<END>"])
    emitted = []
    for chunk in ["Hello ", "wor", "ld <", "EN", "D> trailing"]:
        emitted.append(f.push(chunk))
        if f.stopped:
            break
    emitted.append(f.flush())
    assert "".join(emitted) == "Hello world "
    assert f.stopped and f.matched == "<END>"
    assert all("<" not in e for e in emitted)

    # No match: held-back tail is flushed at the end, full text preserved.
    f2 = srv.StopSequenceFilter("STOP")
    out = "".join(f2.push(c) for c in ["ab", "cS", "TO", "x"]) + f2.flush()
    assert out == "abcSTOx" and not f2.stopped

    # Partial stop prefix at the very end is emitted by flush.
    f3 = srv.StopSequenceFilter("STOP")
    parts = [f3.push("hello ST")]
    parts.append(f3.flush())
    assert "".join(parts) == "hello ST"

    # Single-character stop holds nothing back.
    f4 = srv.StopSequenceFilter("\n")
    assert f4.push("abc") == "abc"
    assert f4.push("\ndef") == "" and f4.stopped


def _serve_mock_engine(srv, prefix=True):
    class _MockTokenizer:
        eos_token_id = 99
        chat_template = None
        vocab = {1: "Hello", 2: ", ", 3: "world", 4: "!", 5: "\nUser:", 6: " more"}

        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return "".join(self.vocab.get(i, "") for i in ids)

    class _MockDecoder:
        max_cache_len = 64
        kv_cache_dtype = "int8"
        kv_quant_mode = "asymmetric"
        kv_group_size = None
        device = torch.device("cpu")

        def __init__(self):
            self.cached = []
            self.last_cached_tokens = 0
            self.calls = []

        def stream_generate(self, input_ids, max_new_tokens, reuse_prefix=False, **kwargs):
            ids = [int(x) for x in input_ids[0].tolist()]
            self.calls.append(reuse_prefix)
            lcp = w4.prefix_reuse_length(self.cached, ids) if reuse_prefix and self.cached else 0
            self.last_cached_tokens = lcp
            self.cached = ids
            for tid in (1, 2, 3, 4, 5, 6, 99)[:max_new_tokens]:
                yield torch.tensor([[tid]], dtype=torch.long)

    dec = _MockDecoder()
    engine = srv.W4A16ServerEngine(
        decoder=dec, tokenizer=_MockTokenizer(), model_name="mock-qwen", group_size=128, prefix_cache=prefix
    )
    return engine, dec


def _post(url, body):
    import urllib.request

    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def _post_sse(url, body):
    import urllib.request

    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    pieces, finish, usage = [], None, None
    with urllib.request.urlopen(req, timeout=5) as r:
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            ev = json.loads(line[6:])
            ch = ev["choices"][0]
            text = ch.get("text") if "text" in ch else ch["delta"].get("content", "")
            if text:
                pieces.append(text)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            if ev.get("usage"):
                usage = ev["usage"]
    return "".join(pieces), finish, usage


def test_serve_stop_completions_and_cached_tokens():
    import threading
    import w4a16_serve as srv

    engine, dec = _serve_mock_engine(srv)
    server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    msgs = {"messages": [{"role": "user", "content": "greet"}], "max_tokens": 16, "temperature": 0.0}
    try:
        # Full output without stop: "Hello, world!\nUser: more"
        full = _post(f"{base}/v1/chat/completions", msgs)
        assert full["choices"][0]["message"]["content"] == "Hello, world!\nUser: more"
        assert full["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}

        # Second identical request reuses the prefix (mock reports clamped lcp = 2 of 3 prompt tokens).
        again = _post(f"{base}/v1/chat/completions", msgs)
        assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == 2
        assert dec.calls[-1] is True

        # stop, non-streaming
        st = _post(f"{base}/v1/chat/completions", {**msgs, "stop": "\nUser:"})
        assert st["choices"][0]["message"]["content"] == "Hello, world!"
        assert st["choices"][0]["finish_reason"] == "stop"

        # stop, streaming
        text, finish, usage = _post_sse(f"{base}/v1/chat/completions", {**msgs, "stream": True, "stop": ["world"]})
        assert text == "Hello, " and finish == "stop"
        assert usage["prompt_tokens_details"]["cached_tokens"] == 2

        # /v1/completions non-streaming
        c = _post(f"{base}/v1/completions", {"prompt": "once upon", "max_tokens": 16, "temperature": 0.0})
        assert c["object"] == "text_completion"
        assert c["choices"][0]["text"] == "Hello, world!\nUser: more"
        assert "prompt_tokens_details" in c["usage"]

        # /v1/completions streaming + stop
        text, finish, usage = _post_sse(
            f"{base}/v1/completions", {"prompt": "once upon", "max_tokens": 16, "temperature": 0.0, "stream": True, "stop": "!"}
        )
        assert text == "Hello, world" and finish == "stop"

        with pytest.raises(ValueError):
            srv.parse_completion_request({}, default_model="m")
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_serve_prefix_cache_disabled():
    import threading
    import w4a16_serve as srv

    engine, dec = _serve_mock_engine(srv, prefix=False)
    server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        body = {"messages": [{"role": "user", "content": "greet"}], "max_tokens": 4, "temperature": 0.0}
        _post(f"{base}/v1/chat/completions", body)
        r = _post(f"{base}/v1/chat/completions", body)
        assert dec.calls == [False, False]
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert engine.health_info()["prefix_cache"] is False
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)




def test_resolve_prefill_chunk_sizes_and_plan():
    assert w4.resolve_prefill_chunk_sizes(None, 1, 2048) == ()
    assert w4.resolve_prefill_chunk_sizes(0, 1, 2048) == ()
    assert w4.resolve_prefill_chunk_sizes(32, 1, 2048) == (32, 16, 8, 4, 2)
    assert w4.resolve_prefill_chunk_sizes(32, 4, 2048) == ()
    assert w4.resolve_prefill_chunk_sizes([8, 32, 8], 1, 2048) == (32, 8)
    with pytest.raises(ValueError):
        w4.resolve_prefill_chunk_sizes(-1, 1, 2048)
    with pytest.raises(ValueError):
        w4.resolve_prefill_chunk_sizes(4096, 1, 2048)
    sizes = (32, 16, 8, 4, 2, 1)
    assert w4.plan_prefill_steps(1, sizes) == [1]
    assert w4.plan_prefill_steps(3, sizes) == [2, 1]
    assert w4.plan_prefill_steps(18, sizes) == [16, 2]
    assert w4.plan_prefill_steps(32, sizes) == [32]
    assert w4.plan_prefill_steps(36, sizes) == [32, 4]
    assert w4.plan_prefill_steps(64, sizes) == [32, 32]
    assert w4.plan_prefill_steps(14, sizes) is None
    assert w4.plan_prefill_steps(65, sizes) is None
    assert w4.plan_prefill_steps(288, sizes) is None
    assert w4.plan_prefill_steps(5, ()) is None


def test_parse_tool_calls_single_multiple_and_malformed():
    import w4a16_serve as srv

    calls, content = srv.parse_tool_calls('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Sydney"}}\n</tool_call>')
    assert content is None and len(calls) == 1
    assert calls[0]["id"].startswith("call_") and calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Sydney"}

    text = (
        'Let me check.\n<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>\n'
        '<tool_call>{"name": "b", "arguments": "{\\"y\\": 2}"}</tool_call>'
    )
    calls, content = srv.parse_tool_calls(text)
    assert [c["function"]["name"] for c in calls] == ["a", "b"]
    assert json.loads(calls[1]["function"]["arguments"]) == {"y": 2}
    assert content == "Let me check."

    bad = '<tool_call>\n{"name": "get_weather", "arguments": {"city": }\n</tool_call>'
    assert srv.parse_tool_calls(bad) == ([], bad)
    assert srv.parse_tool_calls("plain answer") == ([], "plain answer")

    calls, content = srv.parse_tool_calls('<tool_call>\n{"name": "a", "arguments": {}}')
    assert len(calls) == 1 and calls[0]["function"]["name"] == "a" and content is None


def test_response_format_and_tool_request_parsing():
    import w4a16_serve as srv

    base = {"messages": [{"role": "user", "content": "hi"}]}
    assert srv.parse_chat_completion_request(base, "m")["response_format"] == "text"
    assert srv.parse_chat_completion_request({**base, "response_format": {"type": "json_object"}}, "m")["response_format"] == "json_object"
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request({**base, "response_format": {"type": "xml"}}, "m")
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    req = srv.parse_chat_completion_request({**base, "tools": tools, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}, "m")
    assert req["tools"][0]["function"]["name"] == "get_weather" and req["tool_choice"] == "get_weather"
    assert srv.parse_chat_completion_request({**base, "tools": tools, "tool_choice": "none"}, "m")["tool_choice"] == "none"
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request({**base, "tools": tools, "tool_choice": {"type": "function", "function": {"name": "missing"}}}, "m")
    hist = {"messages": [{"role": "user", "content": "w?"}, {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "{}"}]}
    assert len(srv.parse_chat_completion_request(hist, "m")["messages"]) == 3
    fence = "\x60\x60\x60"
    assert srv.extract_json_object(fence + 'json\n{"a": 1}\n' + fence) == ('{"a": 1}', True)
    assert srv.extract_json_object('Sure: {"a": {"b": "}"}} done') == ('{"a": {"b": "}"}}', True)
    assert srv.extract_json_object("not json")[1] is False
    assert srv.build_arg_parser().parse_args(["--model", "m"]).prefill_chunk_size == 32


def test_serve_tool_calls_streaming_and_json_object():
    import threading
    import urllib.request
    import w4a16_serve as srv

    engine, dec = _serve_mock_engine(srv)
    fence = "\x60\x60\x60"
    outputs = {
        "tool": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Sydney"}}\n</tool_call>',
        "json": fence + 'json\n{"name": "Sydney"}\n' + fence,
    }
    state = {"mode": "tool"}

    class Tok:
        eos_token_id = 99
        chat_template = None

        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return outputs[state["mode"]]

    engine.tokenizer = Tok()

    def fake_stream(input_ids, max_new_tokens, reuse_prefix=False, **kwargs):
        for tid in (1, 99)[:max_new_tokens]:
            yield torch.tensor([[tid]], dtype=torch.long)

    dec.stream_generate = fake_stream
    server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
    base = "http://127.0.0.1:%d" % server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    try:
        body = {"messages": [{"role": "user", "content": "weather?"}], "tools": tools, "max_tokens": 8, "temperature": 0.0}
        r = _post(base + "/v1/chat/completions", body)
        msg = r["choices"][0]["message"]
        assert r["choices"][0]["finish_reason"] == "tool_calls"
        assert msg["content"] is None
        assert msg["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"city": "Sydney"}

        req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps({**body, "stream": True}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        deltas, finish = [], None
        with urllib.request.urlopen(req, timeout=5) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if line == "data: [DONE]":
                    break
                if line.startswith("data: "):
                    ch = json.loads(line[6:])["choices"][0]
                    deltas.append(ch["delta"])
                    finish = ch.get("finish_reason") or finish
        tc = [d for d in deltas if d.get("tool_calls")]
        assert finish == "tool_calls" and len(tc) == 1
        assert tc[0]["tool_calls"][0]["index"] == 0
        assert tc[0]["tool_calls"][0]["function"]["name"] == "get_weather"

        state["mode"] = "json"
        jb = {"messages": [{"role": "user", "content": "json please"}], "response_format": {"type": "json_object"}, "max_tokens": 8, "temperature": 0.0}
        j = _post(base + "/v1/chat/completions", jb)
        assert json.loads(j["choices"][0]["message"]["content"]) == {"name": "Sydney"}
        text, finish, _ = _post_sse(base + "/v1/chat/completions", {**jb, "stream": True})
        assert json.loads(text) == {"name": "Sydney"}
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_repetition_penalty_hf_formula():
    scores = torch.tensor([[2.0, -4.0, 1.5, -0.5, 3.0]], dtype=torch.float32)
    seen = torch.tensor([[0, 1, 1]])  # duplicate id must be penalized once
    out = w4.apply_repetition_penalty(scores, seen, 2.0)
    expected = scores.clone()
    expected[0, 0] = 2.0 / 2.0
    expected[0, 1] = -4.0 * 2.0
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(scores, torch.tensor([[2.0, -4.0, 1.5, -0.5, 3.0]]))
    # penalty 1.0 is identity
    torch.testing.assert_close(w4.apply_repetition_penalty(scores, seen, 1.0), scores)
    # penalty < 1 boosts seen tokens
    boosted = w4.apply_repetition_penalty(scores, [0], 0.5)
    assert boosted[0, 0].item() == pytest.approx(4.0)
    with pytest.raises(ValueError):
        w4.apply_repetition_penalty(scores, seen, 0.0)
    with pytest.raises(ValueError):
        w4.apply_repetition_penalty(scores, seen, -1.2)

    # Greedy selection changes when the top token is penalized.
    logits = torch.tensor([[3.0, 2.6, 0.1]])
    assert int(w4.sample_next_token(logits, do_sample=False)[0, 0]) == 0
    penalized = w4.sample_next_token(logits, do_sample=False, repetition_penalty=2.0, seen_token_ids=[0])
    assert int(penalized[0, 0]) == 1


def test_seed_sampling_is_deterministic_and_local():
    logits = torch.randn(1, 64)
    a = w4.sample_next_token(logits, do_sample=True, temperature=0.8, top_p=0.9, seed=42)
    b = w4.sample_next_token(logits, do_sample=True, temperature=0.8, top_p=0.9, seed=42)
    torch.testing.assert_close(a, b)

    before = torch.random.get_rng_state().clone()
    w4.sample_next_token(logits, do_sample=True, temperature=1.0, seed=123)
    after = torch.random.get_rng_state()
    assert torch.equal(before, after)

    # Different seeds are allowed to differ; over many vocab entries a flat
    # distribution should not always collide. Check the generator stream instead.
    g1 = w4.make_sampling_generator(42, "cpu")
    g2 = w4.make_sampling_generator(42, "cpu")
    seq1 = [int(w4.sample_next_token(logits, do_sample=True, temperature=1.5, generator=g1)[0, 0]) for _ in range(8)]
    seq2 = [int(w4.sample_next_token(logits, do_sample=True, temperature=1.5, generator=g2)[0, 0]) for _ in range(8)]
    assert seq1 == seq2
    g3 = w4.make_sampling_generator(43, "cpu")
    seq3 = [int(w4.sample_next_token(logits, do_sample=True, temperature=1.5, generator=g3)[0, 0]) for _ in range(8)]
    assert seq1 != seq3


def test_serve_metrics_and_sampling_params():
    import threading
    import urllib.request
    import w4a16_serve as srv

    req = srv.parse_chat_completion_request(
        {"messages": [{"role": "user", "content": "hi"}], "seed": 42, "repetition_penalty": 1.3},
        default_model="m",
    )
    assert req["seed"] == 42
    assert req["repetition_penalty"] == pytest.approx(1.3)
    comp = srv.parse_completion_request({"prompt": "hi", "seed": 7, "repetition_penalty": 1.1}, default_model="m")
    assert comp["seed"] == 7 and comp["repetition_penalty"] == pytest.approx(1.1)
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request(
            {"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 0},
            default_model="m",
        )

    engine, dec = _serve_mock_engine(srv)
    server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
            m0 = json.loads(r.read().decode("utf-8"))
        assert m0["requests_total"] == 0
        assert m0["prefix_cache_hit_rate"] == 0.0

        body = {"messages": [{"role": "user", "content": "greet"}], "max_tokens": 4, "temperature": 0.0}
        _post(f"{base}/v1/chat/completions", body)
        _post(f"{base}/v1/chat/completions", body)
        _post_sse(f"{base}/v1/completions", {"prompt": "once upon", "max_tokens": 4, "temperature": 0.0, "stream": True})

        with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
            m = json.loads(r.read().decode("utf-8"))
        assert m["requests_total"] == 3
        assert m["requests_streaming"] == 1
        assert m["prompt_tokens_total"] > 0
        assert m["cached_tokens_total"] > 0
        assert m["prefix_cache_hit_rate"] > 0.0
        assert m["completion_tokens_total"] > 0
        assert m["avg_ttft_ms"] > 0.0
        assert m["avg_decode_tok_s"] >= 0.0
        assert m["uptime_s"] > 0.0
        assert "kv_cache_dtype" in m and "prefill_chunk_size" in m
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_from_checkpoint_loads_tiny_synthetic_module(tmp_path):
    import w4a16_serve as srv

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 8)
            self.proj = nn.Linear(8, 8)
            self.lm_head = nn.Linear(8, 16, bias=False)

        def forward(self, input_ids):
            return self.lm_head(self.proj(self.embed(input_ids)))

    torch.manual_seed(0)
    model = TinyLM().eval()
    model, _ = w4.quantize_model_w4a16(model, group_size=4, skip_modules=("lm_head",))
    ckpt = tmp_path / "tiny_ckpt"
    w4.save_w4a16_checkpoint(model, str(ckpt), meta={"base_model": "tiny-local"})
    assert (ckpt / "w4a16_config.json").is_file()

    # Request parsing accepts the checkpoint path; loading rebuilds quantized modules
    # on CPU without requiring the original dense weights to stay attached.
    fresh = TinyLM().eval()
    loaded = w4.load_w4a16_checkpoint(fresh, str(ckpt), device="cpu")
    assert any(isinstance(m, w4.W4A16Linear) for m in loaded.modules())
    assert srv._checkpoint_base_model(str(ckpt), None) == "tiny-local"

    args = srv.build_arg_parser().parse_args(["--checkpoint", str(ckpt)])
    assert args.checkpoint == str(ckpt)
    assert args.model is None
    args2 = srv.build_arg_parser().parse_args(["--model", "tiny-local", "--save-checkpoint", str(tmp_path / "out")])
    assert args2.save_checkpoint == str(tmp_path / "out")


# ---------------------------------------------------------------------------
# v1.1.0: Native AutoAWQ & GPTQ checkpoint loaders + unified from_checkpoint
# ---------------------------------------------------------------------------


def _build_tiny_lm_for_quant():
    class _TinyBlock(torch.nn.Module):
        def __init__(self, hidden: int = 32, inter: int = 64):
            super().__init__()
            self.norm = torch.nn.LayerNorm(hidden)
            self.q_proj = torch.nn.Linear(hidden, hidden, bias=True)
            self.up_proj = torch.nn.Linear(hidden, inter, bias=False)
            self.down_proj = torch.nn.Linear(inter, hidden, bias=False)

        def forward(self, x):
            h = self.norm(x)
            return x + self.down_proj(torch.nn.functional.silu(self.up_proj(self.q_proj(h))))

    class _TinyLM(torch.nn.Module):
        def __init__(self, vocab: int = 48, hidden: int = 32, inter: int = 64):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, hidden)
            self.layers = torch.nn.ModuleList([_TinyBlock(hidden, inter), _TinyBlock(hidden, inter)])
            self.final_norm = torch.nn.LayerNorm(hidden)
            self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids):
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            return self.lm_head(self.final_norm(h))

    return _TinyLM


def _export_synthetic_awq_dir(
    out_dir,
    ref_model,
    *,
    group_size: int = 16,
    zero_point: bool = True,
    sharded: bool = False,
):
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    ref_dequant_weights = {}

    for name, mod in ref_model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name != "lm_head":
            w_t = mod.weight.detach().to(torch.float16).t().contiguous()  # [K, N]
            K, N = w_t.shape
            n_groups = K // group_size
            g = torch.Generator().manual_seed(abs(hash(name)) % (2**31))
            q = torch.randint(0, 16, (K, N), generator=g, dtype=torch.int32)
            scales = (torch.rand((n_groups, N), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(torch.float16)
            if zero_point:
                z_int = torch.randint(0, 16, (n_groups, N), generator=g, dtype=torch.int32)
                tensors[f"{name}.qzeros"] = w4.pack_awq_int4(z_int)
                z_fp = z_int.to(torch.float16)
            else:
                z_fp = torch.full((n_groups, N), 8.0, dtype=torch.float16)
            tensors[f"{name}.qweight"] = w4.pack_awq_int4(q)
            tensors[f"{name}.scales"] = scales
            if mod.bias is not None:
                tensors[f"{name}.bias"] = mod.bias.detach().to(torch.float16).contiguous()
            # Reference dequantized weight in nn.Linear [N, K] layout
            w_deq = ((q.to(torch.float16) - z_fp.repeat_interleave(group_size, dim=0)) * scales.repeat_interleave(group_size, dim=0)).t().contiguous()
            ref_dequant_weights[name] = w_deq
        elif isinstance(mod, (torch.nn.Embedding, torch.nn.LayerNorm)) or name == "lm_head":
            for pname, p in mod.named_parameters(recurse=False):
                tensors[f"{name}.{pname}"] = p.detach().to(torch.float16).contiguous()

    cfg = {
        "model_type": "tiny_test",
        "quantization_config": {
            "quant_method": "awq",
            "bits": 4,
            "group_size": group_size,
            "zero_point": zero_point,
            "version": "gemm",
            "modules_to_not_convert": ["lm_head"],
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    if not sharded:
        save_file(tensors, str(out_dir / "model.safetensors"))
    else:
        keys = sorted(tensors.keys())
        mid = len(keys) // 2
        s1 = {k: tensors[k] for k in keys[:mid]}
        s2 = {k: tensors[k] for k in keys[mid:]}
        save_file(s1, str(out_dir / "model-00001-of-00002.safetensors"))
        save_file(s2, str(out_dir / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
        )
    return ref_dequant_weights


def _export_synthetic_gptq_dir(
    out_dir,
    ref_model,
    *,
    group_size: int = 16,
    sym: bool = False,
    sharded: bool = False,
    include_g_idx: bool = True,
):
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    ref_dequant_weights = {}

    for name, mod in ref_model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name != "lm_head":
            w_t = mod.weight.detach().to(torch.float16).t().contiguous()
            K, N = w_t.shape
            n_groups = K // group_size
            g = torch.Generator().manual_seed((abs(hash(name)) + 17) % (2**31))
            q = torch.randint(0, 16, (K, N), generator=g, dtype=torch.int32)
            scales = (torch.rand((n_groups, N), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(torch.float16)
            if sym:
                z_int = torch.full((n_groups, N), 8, dtype=torch.int32)
            else:
                z_int = torch.randint(0, 16, (n_groups, N), generator=g, dtype=torch.int32)
                # Force boundary values 0, 1, 8, 15 into the first row to test GPTQ +1 wrap
                z_int[0, 0] = 0
                z_int[0, 1] = 1
                z_int[0, 2] = 8
                z_int[0, 3] = 15
            tensors[f"{name}.qweight"] = w4.pack_int4(q)
            tensors[f"{name}.scales"] = scales
            tensors[f"{name}.qzeros"] = w4.pack_gptq_qzeros(z_int)
            if include_g_idx:
                tensors[f"{name}.g_idx"] = (torch.arange(K, dtype=torch.int32) // group_size)
            if mod.bias is not None:
                tensors[f"{name}.bias"] = mod.bias.detach().to(torch.float16).contiguous()
            z_fp = z_int.to(torch.float16)
            w_deq = ((q.to(torch.float16) - z_fp.repeat_interleave(group_size, dim=0)) * scales.repeat_interleave(group_size, dim=0)).t().contiguous()
            ref_dequant_weights[name] = w_deq
        elif isinstance(mod, (torch.nn.Embedding, torch.nn.LayerNorm)) or name == "lm_head":
            for pname, p in mod.named_parameters(recurse=False):
                tensors[f"{name}.{pname}"] = p.detach().to(torch.float16).contiguous()

    cfg = {
        "model_type": "tiny_test",
        "quantization_config": {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": group_size,
            "desc_act": False,
            "sym": sym,
            "modules_to_not_convert": ["lm_head"],
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    if not sharded:
        save_file(tensors, str(out_dir / "model.safetensors"))
    else:
        keys = sorted(tensors.keys())
        mid = len(keys) // 2
        s1 = {k: tensors[k] for k in keys[:mid]}
        s2 = {k: tensors[k] for k in keys[mid:]}
        save_file(s1, str(out_dir / "model-00001-of-00002.safetensors"))
        save_file(s2, str(out_dir / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
        )
    return ref_dequant_weights


@pytest.mark.parametrize("zero_point", [True, False])
def test_awq_pack_unpack_repack_exact(zero_point):
    g = torch.Generator().manual_seed(1234)
    K, N, G = 64, 48, 16
    q = torch.randint(0, 16, (K, N), generator=g, dtype=torch.int32)
    packed_qw = w4.pack_awq_int4(q)
    assert packed_qw.shape == (K, N // 8)
    assert torch.equal(w4.unpack_awq_qweight(packed_qw), q)

    scales = (torch.rand((K // G, N), generator=g, dtype=torch.float32) * 0.1 + 0.01).to(torch.float16)
    if zero_point:
        z_int = torch.randint(0, 16, (K // G, N), generator=g, dtype=torch.int32)
        packed_qz = w4.pack_awq_int4(z_int)
        z_expected = z_int.to(torch.float16)
    else:
        packed_qz = None
        z_expected = torch.full((K // G, N), 8.0, dtype=torch.float16)

    w4_qw, w4_s, w4_z = w4.repack_awq_to_w4a16(
        packed_qw, scales, packed_qz, group_size=G, zero_point=zero_point, dtype=torch.float16
    )
    assert w4_qw.shape == (K // 8, N)
    assert torch.equal(w4_z, z_expected)

    w_ref = (q.to(torch.float16) - z_expected.repeat_interleave(G, dim=0)) * scales.repeat_interleave(G, dim=0)
    w_got = w4.dequantize_int4(w4_qw, w4_s, w4_z, group_size=G, dtype=torch.float16)
    assert float((w_ref - w_got).abs().max().item()) == 0.0

    # Verify W4A16Linear forward matches F.linear on CPU
    lin = w4.W4A16Linear(K, N, bias=False, group_size=G, dtype=torch.float16)
    lin.qweight.copy_(w4_qw)
    lin.scales.copy_(w4_s)
    lin.zeros.copy_(w4_z)
    x = torch.randn((3, K), generator=g, dtype=torch.float16)
    y_got = lin(x)
    y_ref = torch.nn.functional.linear(x, w_ref.t())
    assert float((y_got - y_ref).abs().max().item()) == 0.0


@pytest.mark.parametrize("sym", [False, True])
def test_gptq_pack_unpack_repack_exact(sym):
    # Boundary check for GPTQ qzeros +1 offset wrap:
    # nibble 0 -> 1, nibble 7 -> 8, nibble 14 -> 15, nibble 15 -> 0
    raw_nibbles = torch.tensor([[0, 1, 6, 7, 8, 13, 14, 15]], dtype=torch.int32)
    packed_boundary = torch.zeros((1, 1), dtype=torch.int32)
    for i in range(8):
        packed_boundary |= raw_nibbles[:, i : i + 1] << (4 * i)
    unpacked_boundary = w4.unpack_gptq_qzeros(packed_boundary)
    expected_boundary = torch.tensor([[1, 2, 7, 8, 9, 14, 15, 0]], dtype=torch.int32)
    assert torch.equal(unpacked_boundary, expected_boundary)
    assert torch.equal(w4.pack_gptq_qzeros(expected_boundary), packed_boundary)

    g = torch.Generator().manual_seed(5678)
    K, N, G = 64, 48, 16
    q = torch.randint(0, 16, (K, N), generator=g, dtype=torch.int32)
    gptq_qw = w4.pack_int4(q)
    assert torch.equal(w4.unpack_gptq_qweight(gptq_qw), q)

    scales = (torch.rand((K // G, N), generator=g, dtype=torch.float32) * 0.1 + 0.01).to(torch.float16)
    if sym:
        gptq_qz = None
        z_expected = torch.full((K // G, N), 8.0, dtype=torch.float16)
    else:
        z_int = torch.randint(0, 16, (K // G, N), generator=g, dtype=torch.int32)
        z_int[0, 0] = 0
        z_int[0, 1] = 8
        z_int[0, 2] = 15
        gptq_qz = w4.pack_gptq_qzeros(z_int)
        z_expected = z_int.to(torch.float16)

    w4_qw, w4_s, w4_z = w4.repack_gptq_to_w4a16(
        gptq_qw, scales, gptq_qz, group_size=G, sym=sym, dtype=torch.float16
    )
    assert torch.equal(w4_z, z_expected)
    w_ref = (q.to(torch.float16) - z_expected.repeat_interleave(G, dim=0)) * scales.repeat_interleave(G, dim=0)
    w_got = w4.dequantize_int4(w4_qw, w4_s, w4_z, group_size=G, dtype=torch.float16)
    assert float((w_ref - w_got).abs().max().item()) == 0.0


def _match_w4a16_bias_addition(ref_model, names):
    """W4A16Linear adds bias after the matmul (y = x @ W.T + b); nn.Linear fuses it
    inside the GEMM, which can round differently in fp16. Mirror the unfused order so
    the comparison checks checkpoint dequantization exactly."""
    import types

    def _forward(self, x):
        y = torch.nn.functional.linear(x, self.weight)
        if self.bias is not None:
            y = y + self.bias
        return y

    for name in names:
        mod = ref_model.get_submodule(name)
        mod.forward = types.MethodType(_forward, mod)
        # W4A16Linear feeds F.linear a transposed (non-contiguous) dequantized weight;
        # fp16 GEMM can round differently for contiguous vs transposed layouts, so give
        # the reference weight the same [N, K] transposed layout.
        with torch.no_grad():
            mod.weight = torch.nn.Parameter(mod.weight.data.t().contiguous().t(), requires_grad=False)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("zero_point", [True, False])
def test_from_awq_checkpoint_single_and_sharded(tmp_path, sharded, zero_point):
    TinyLM = _build_tiny_lm_for_quant()
    torch.manual_seed(7)
    ref_model = TinyLM().to(torch.float16).eval()
    ckpt_dir = tmp_path / f"awq_{sharded}_{zero_point}"
    ref_deq = _export_synthetic_awq_dir(
        ckpt_dir, ref_model, group_size=16, zero_point=zero_point, sharded=sharded
    )
    # Apply reference dequantized weights to ref_model
    for name, w_deq in ref_deq.items():
        ref_model.get_submodule(name).weight.data.copy_(w_deq)
    _match_w4a16_bias_addition(ref_model, ref_deq)

    with torch.device("meta"):
        skel = TinyLM()
    loaded = w4.from_checkpoint(str(ckpt_dir), model=skel, device="cpu", dtype=torch.float16)

    assert w4.detect_checkpoint_format(str(ckpt_dir)) == "awq"
    assert not any(t.is_meta for _, t, _ in w4._named_tensors_with_aliases(loaded))
    assert isinstance(loaded.layers[0].q_proj, w4.W4A16Linear)
    assert isinstance(loaded.lm_head, torch.nn.Linear)

    ids = torch.tensor([[1, 5, 12, 3, 9]], dtype=torch.long)
    with torch.inference_mode():
        out_ref = ref_model(ids)
        out_loaded = loaded(ids)
    assert float((out_ref - out_loaded).abs().max().item()) == 0.0


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("sym", [False, True])
def test_from_gptq_checkpoint_single_and_sharded(tmp_path, sharded, sym):
    TinyLM = _build_tiny_lm_for_quant()
    torch.manual_seed(11)
    ref_model = TinyLM().to(torch.float16).eval()
    ckpt_dir = tmp_path / f"gptq_{sharded}_{sym}"
    ref_deq = _export_synthetic_gptq_dir(
        ckpt_dir, ref_model, group_size=16, sym=sym, sharded=sharded
    )
    for name, w_deq in ref_deq.items():
        ref_model.get_submodule(name).weight.data.copy_(w_deq)
    _match_w4a16_bias_addition(ref_model, ref_deq)

    with torch.device("meta"):
        skel = TinyLM()
    loaded = w4.from_checkpoint(str(ckpt_dir), model=skel, device="cpu", dtype=torch.float16)

    assert w4.detect_checkpoint_format(str(ckpt_dir)) == "gptq"
    assert not any(t.is_meta for _, t, _ in w4._named_tensors_with_aliases(loaded))
    assert isinstance(loaded.layers[0].q_proj, w4.W4A16Linear)
    assert isinstance(loaded.lm_head, torch.nn.Linear)

    ids = torch.tensor([[2, 7, 19, 4, 0]], dtype=torch.long)
    with torch.inference_mode():
        out_ref = ref_model(ids)
        out_loaded = loaded(ids)
    assert float((out_ref - out_loaded).abs().max().item()) == 0.0


def test_checkpoint_autodetect_and_validation_errors(tmp_path):
    # Native w4a16 detection via w4a16_meta.json and quantization_config
    d_meta = tmp_path / "native_meta"
    d_meta.mkdir()
    (d_meta / "w4a16_meta.json").write_text("{}", encoding="utf-8")
    assert w4.detect_checkpoint_format(str(d_meta)) == "w4a16"

    d_qcfg = tmp_path / "native_qcfg"
    d_qcfg.mkdir()
    (d_qcfg / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "w4a16-triton"}}), encoding="utf-8"
    )
    assert w4.detect_checkpoint_format(str(d_qcfg)) == "w4a16"

    d_unknown = tmp_path / "unknown"
    d_unknown.mkdir()
    (d_unknown / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unable to detect checkpoint format"):
        w4.detect_checkpoint_format(str(d_unknown))

    # Unsupported AWQ configs
    for bad_qcfg, match in [
        ({"quant_method": "awq", "bits": 8, "version": "gemm", "group_size": 128}, "bits=8"),
        ({"quant_method": "awq", "bits": 4, "version": "marlin", "group_size": 128}, "marlin"),
    ]:
        d = tmp_path / f"bad_awq_{match}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"quantization_config": bad_qcfg}), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            w4.from_awq_checkpoint(str(d), model=torch.nn.Linear(16, 16), device="cpu")

    # Unsupported GPTQ configs
    for bad_qcfg, match in [
        ({"quant_method": "gptq", "bits": 8, "desc_act": False, "group_size": 128}, "bits=8"),
        ({"quant_method": "gptq", "bits": 4, "desc_act": False, "group_size": 12}, "group_size=12"),
    ]:
        d = tmp_path / f"bad_gptq_{match}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"quantization_config": bad_qcfg}), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            w4.from_gptq_checkpoint(str(d), model=torch.nn.Linear(16, 16), device="cpu")


def test_serve_health_and_metrics_expose_checkpoint_format():
    import w4a16_serve as srv

    class _StubDecoder:
        kv_cache_dtype = "fp16"
        kv_quant_mode = "asymmetric"
        kv_group_size = None
        max_cache_len = 256
        prefill_chunk_size = 32

    class _StubTok:
        eos_token_id = 2

    eng = srv.W4A16ServerEngine(decoder=_StubDecoder(), tokenizer=_StubTok(), model_name="demo")
    assert eng.health_info()["checkpoint_format"] is None
    assert eng.metrics_info()["checkpoint_format"] is None
    eng.loaded_from_checkpoint = True
    eng.checkpoint_format = "awq"
    assert eng.health_info()["checkpoint_format"] == "awq"
    assert eng.metrics_info()["checkpoint_format"] == "awq"
@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_gptq_desc_act_checkpoint_loader_and_roundtrip(tmp_path, sym, sharded):
    from safetensors.torch import save_file

    torch.manual_seed(120 + int(sym) * 10 + int(sharded))
    K, N, gs = 64, 32, 16
    n_groups = K // gs

    base_g_idx = torch.arange(K, dtype=torch.int32) // gs
    perm_shuffle = torch.randperm(K)
    g_idx = base_g_idx[perm_shuffle].contiguous()
    assert not torch.equal(g_idx, base_g_idx)

    q_orig = torch.randint(0, 16, (K, N), dtype=torch.int32)
    scales = (torch.rand(n_groups, N, dtype=torch.float16) * 0.08 + 0.01).contiguous()
    if sym:
        zeros = torch.full((n_groups, N), 8, dtype=torch.int32)
        qzeros = None
    else:
        zeros = torch.randint(0, 16, (n_groups, N), dtype=torch.int32)
        qzeros = w4.pack_gptq_qzeros(zeros)

    g_long = g_idx.to(torch.long)
    w_ref_kn = (q_orig.to(torch.float16) - zeros[g_long].to(torch.float16)) * scales[g_long]
    w_ref_nk = w_ref_kn.t().contiguous()
    qweight = w4.pack_int4(q_orig)
    bias = torch.randn(N, dtype=torch.float16) * 0.1

    w4_qw, w4_sc, w4_z, in_perm = w4.repack_gptq_to_w4a16(
        qweight, scales, qzeros, group_size=gs, sym=sym, dtype=torch.float16, g_idx=g_idx, return_perm=True
    )
    assert in_perm is not None and in_perm.shape == (K,)
    mod = w4.W4A16Linear(K, N, bias=True, group_size=gs, dtype=torch.float16, in_perm=in_perm)
    mod.qweight.copy_(w4_qw)
    mod.scales.copy_(w4_sc)
    mod.zeros.copy_(w4_z)
    mod.bias.data.copy_(bias)
    assert float((mod.dequantized_weight() - w_ref_nk).abs().max().item()) == 0.0

    x = torch.randn(3, K, dtype=torch.float16)
    with torch.inference_mode():
        y_mod = mod(x)
        y_ref_orig = torch.nn.functional.linear(x, w_ref_nk) + bias
    assert float((y_mod - y_ref_orig).abs().max().item()) <= 1e-2

    _, _, _, mono_perm = w4.repack_gptq_to_w4a16(
        qweight, scales, qzeros, group_size=gs, sym=sym, dtype=torch.float16, g_idx=base_g_idx, return_perm=True
    )
    assert mono_perm is None

    class TinyDescAct(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(K, N, bias=True)

        def forward(self, inp):
            return self.proj(inp)

    ckpt_dir = tmp_path / f"gptq_desc_act_sym{int(sym)}_sh{int(sharded)}"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": gs,
                    "desc_act": True,
                    "sym": sym,
                }
            }
        ),
        encoding="utf-8",
    )
    tensors = {
        "proj.qweight": qweight,
        "proj.scales": scales,
        "proj.bias": bias,
        "proj.g_idx": g_idx,
    }
    if qzeros is not None:
        tensors["proj.qzeros"] = qzeros

    if sharded:
        s1_keys = ["proj.qweight", "proj.g_idx"]
        s2_keys = [k for k in tensors if k not in s1_keys]
        save_file({k: tensors[k] for k in s1_keys}, str(ckpt_dir / "model-00001-of-00002.safetensors"))
        save_file({k: tensors[k] for k in s2_keys}, str(ckpt_dir / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1_keys}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2_keys})
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
        )
    else:
        save_file(tensors, str(ckpt_dir / "model.safetensors"))

    with torch.device("meta"):
        skel = TinyDescAct()
    loaded = w4.from_checkpoint(str(ckpt_dir), model=skel, device="cpu", dtype=torch.float16)
    assert isinstance(loaded.proj, w4.W4A16Linear)
    assert loaded.proj.in_perm is not None
    assert float((loaded.proj.dequantized_weight() - w_ref_nk).abs().max().item()) == 0.0

    native_dir = tmp_path / f"native_rt_sym{int(sym)}_sh{int(sharded)}"
    w4.save_w4a16_checkpoint(loaded, str(native_dir))
    with torch.device("meta"):
        skel2 = TinyDescAct()
    reloaded = w4.load_w4a16_checkpoint(skel2, str(native_dir), device="cpu")
    assert reloaded.proj.in_perm is not None
    assert torch.equal(reloaded.proj.in_perm, loaded.proj.in_perm)
    assert float((reloaded.proj.dequantized_weight() - w_ref_nk).abs().max().item()) == 0.0


def test_gptq_desc_act_validation_errors(tmp_path):
    from safetensors.torch import save_file

    K, N, gs = 32, 16, 16
    q = torch.zeros((K, N), dtype=torch.int32)
    qw = w4.pack_int4(q)
    sc = torch.ones((K // gs, N), dtype=torch.float16)
    qz = w4.pack_gptq_qzeros(torch.full((K // gs, N), 8, dtype=torch.int32))

    bad_g_idx = torch.zeros(K, dtype=torch.int32)
    with pytest.raises(ValueError, match="equal groups"):
        w4.repack_gptq_to_w4a16(qw, sc, qz, group_size=gs, g_idx=bad_g_idx, return_perm=True)

    with pytest.raises(ValueError, match="1D of length"):
        w4.repack_gptq_to_w4a16(qw, sc, qz, group_size=gs, g_idx=torch.zeros(K - 1, dtype=torch.int32), return_perm=True)

    d = tmp_path / "missing_g_idx"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": gs, "desc_act": True}}),
        encoding="utf-8",
    )
    save_file({"proj.qweight": qw, "proj.scales": sc, "proj.qzeros": qz}, str(d / "model.safetensors"))

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(K, N, bias=False)

    with pytest.raises(ValueError, match="missing proj.g_idx"):
        w4.from_gptq_checkpoint(str(d), model=Tiny(), device="cpu")


def test_serve_dynamic_micro_batching_concurrent_http():
    import concurrent.futures
    import threading
    import time
    import urllib.request
    import w4a16_serve as srv

    vocab = {
        0: "",
        1: "<eos>",
        2: "alpha ",
        3: "beta ",
        4: "gamma ",
        5: "delta ",
        6: "END",
        7: "one ",
        8: "two ",
        9: "three ",
        10: "four ",
        11: "hello ",
        12: "world ",
    }

    class _BatchStubTokenizer:
        eos_token_id = 1
        pad_token_id = 0

        def __call__(self, text, return_tensors="pt"):
            ids = [2 + (ord(c) % 8) for c in str(text)]
            if not ids:
                ids = [2]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            out = []
            for tid in ids:
                t = int(tid)
                if skip_special_tokens and t in (0, 1):
                    continue
                out.append(vocab.get(t, f"t{t} "))
            return "".join(out)

    class _BatchStubDecoder:
        def __init__(self, batch_size=4):
            self.batch_size = batch_size
            self.max_cache_len = 256
            self.device = torch.device("cpu")
            self.kv_cache_dtype = "fp16"
            self.kv_quant_mode = "asymmetric"
            self.kv_group_size = None
            self.prefill_chunk_size = None
            self._pos = 0
            self.prefill_calls = []
            self._slot_seqs = []
            self._step = 0

        def _make_logits(self):
            B, V = self.batch_size, 20
            logits = torch.full((B, 1, V), -10.0, dtype=torch.float32)
            for b in range(B):
                seq = self._slot_seqs[b]
                tok = seq[min(self._step, len(seq) - 1)]
                logits[b, 0, tok] = 10.0
            self._step += 1
            return logits

        def prefill(self, input_ids, reuse_prefix=False, *, pad_lens=None, active_slots=None):
            B, P = input_ids.shape
            self.prefill_calls.append((B, P, list(pad_lens) if pad_lens is not None else None, active_slots))
            self._pos = P
            self._step = 0
            self._slot_seqs = []
            n_act = B if active_slots is None else active_slots
            for b in range(B):
                if b < n_act:
                    pl = pad_lens[b] if pad_lens is not None else 0
                    real_len = P - pl
                    if real_len % 4 == 1:
                        self._slot_seqs.append([2, 3, 6, 4, 1])
                    elif real_len % 4 == 2:
                        self._slot_seqs.append([7, 8, 9, 10, 1])
                    elif real_len % 4 == 3:
                        self._slot_seqs.append([11, 12, 1])
                    else:
                        self._slot_seqs.append([4, 5, 4, 5, 1])
                else:
                    self._slot_seqs.append([1])
            time.sleep(0.01)
            return self._make_logits()

        def decode_one(self, token_ids, position=None):
            self._pos += 1
            return self._make_logits()

        def _decode_one_eager(self, token_ids, position=None):
            return self.decode_one(token_ids, position=position)

        def close(self):
            pass

    dec = _BatchStubDecoder(batch_size=4)
    eng = srv.W4A16ServerEngine(
        decoder=dec,
        tokenizer=_BatchStubTokenizer(),
        model_name="batch-demo",
        max_batch_size=4,
        batch_wait_ms=80.0,
    )
    server = srv.create_server(eng, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    t_srv = threading.Thread(target=server.serve_forever, daemon=True)
    t_srv.start()

    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health") as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["max_batch_size"] == 4
        assert health["batch_wait_ms"] == 80.0

        def post_json(path, payload):
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read().decode("utf-8")
            if payload.get("stream"):
                text = ""
                finish = None
                for line in raw.splitlines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        obj = json.loads(line[6:])
                        ch = obj["choices"][0]
                        if "delta" in ch and ch["delta"].get("content"):
                            text += ch["delta"]["content"]
                        elif ch.get("text"):
                            text += ch["text"]
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                return text, finish
            obj = json.loads(raw)
            ch = obj["choices"][0]
            txt = ch["message"]["content"] if "message" in ch else ch["text"]
            return txt, ch["finish_reason"]

        tasks = [
            ("/v1/completions", {"model": "batch-demo", "prompt": "a", "max_tokens": 10, "temperature": 0.0, "stop": "END", "stream": False}),
            ("/v1/completions", {"model": "batch-demo", "prompt": "ab", "max_tokens": 3, "temperature": 0.0, "stream": True}),
            ("/v1/completions", {"model": "batch-demo", "prompt": "abc", "max_tokens": 10, "temperature": 0.0, "stream": False}),
            ("/v1/completions", {"model": "batch-demo", "prompt": "abcd", "max_tokens": 10, "temperature": 0.0, "stream": True}),
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(post_json, path, payload) for path, payload in tasks]
            results = [f.result(timeout=10) for f in futs]

        assert results[0] == ("alpha beta ", "stop")
        assert results[1] == ("one two three ", "length")
        assert results[2] == ("hello world ", "stop")
        assert results[3] == ("gamma delta gamma delta ", "stop")

        seeded_txt, seeded_fin = post_json(
            "/v1/completions",
            {"model": "batch-demo", "prompt": "abc", "max_tokens": 10, "temperature": 0.8, "seed": 42, "stream": False},
        )
        assert seeded_txt == "hello world "
        assert seeded_fin == "stop"

        with urllib.request.urlopen(f"{base}/metrics") as r:
            metrics = json.loads(r.read().decode("utf-8"))
        assert metrics["max_batch_size"] == 4
        assert metrics["requests_total"] == 5
        assert metrics["batches_total"] >= 2
        assert metrics["avg_batch_size"] > 1.0
        assert metrics["active_requests"] == 0
    finally:
        server.shutdown()
        server.server_close()
        eng.close()


def test_serve_cli_batch_flags():
    import w4a16_serve as srv

    p = srv.build_arg_parser()
    defaults = p.parse_args(["--model", "demo"])
    assert defaults.max_batch_size == 1
    assert defaults.batch_wait_ms == 10.0

    custom = p.parse_args(["--model", "demo", "--max-batch-size", "4", "--batch-wait-ms", "15.5"])
    assert custom.max_batch_size == 4
    assert custom.batch_wait_ms == 15.5


# ---------------------------------------------------------------------------
# v1.3.0 tests: w4a16-bench CLI, end-to-end bfloat16 on CPU, serve --dtype bf16
# ---------------------------------------------------------------------------


def test_bench_cli_parser_and_presets():
    import w4a16_bench as bench

    p = bench.build_arg_parser()
    defaults = p.parse_args([])
    assert defaults.preset == "qwen0.5b"
    assert defaults.shapes is None
    assert defaults.batch == "1,4,8"
    assert defaults.dtype == "fp16"
    assert defaults.group_size == 128
    assert defaults.warmup == 10
    assert defaults.iters == 50
    assert defaults.compare_compile is False
    assert defaults.json is None

    custom = p.parse_args([
        "--preset", "custom",
        "--shapes", "proj1:512x256,1024x512",
        "--batch", "1,4,16",
        "--dtype", "bf16",
        "--group-size", "64",
        "--warmup", "3",
        "--iters", "10",
        "--compare-compile",
        "--json", "/tmp/out.json",
    ])
    assert custom.preset == "custom"
    assert custom.dtype == "bf16"
    assert custom.group_size == 64
    assert custom.compare_compile is True
    assert custom.json == "/tmp/out.json"
    assert bench.resolve_shapes(custom.preset, custom.shapes) == [
        ("proj1", 512, 256),
        ("1024x512", 1024, 512),
    ]
    assert bench.parse_batches(custom.batch) == [1, 4, 16]

    for preset_name in ("qwen0.5b", "qwen7b", "llama8b"):
        shapes = bench.resolve_shapes(preset_name, None)
        assert len(shapes) == 4
        for label, k, n in shapes:
            assert label and k % 128 == 0 and n > 0

    with pytest.raises(ValueError):
        bench.resolve_shapes("custom", None)
    with pytest.raises(ValueError):
        bench.parse_shapes("bad_shape")
    with pytest.raises(ValueError):
        bench.parse_batches("0,1")


def test_bench_formatting_and_cpu_graceful_exit(monkeypatch, capsys):
    import w4a16_bench as bench

    n_bytes = bench.effective_bytes(m=4, k=896, n=896, group_size=128, elem_bytes=2)
    assert n_bytes == (896 // 8) * 896 * 4 + 2 * (896 // 128) * 896 * 2 + (4 * 896 + 4 * 896) * 2

    rows = [
        {
            "gpu": "Test GPU",
            "dtype": "bf16",
            "name": "q_proj",
            "K": 896,
            "N": 896,
            "M": 1,
            "group_size": 128,
            "w4a16_us": 42.5,
            "effective_gb_s": 120.4,
            "eager_us": 65.0,
            "speedup_vs_eager": 1.53,
            "compile_us": 51.2,
            "speedup_vs_compile": 1.20,
        }
    ]
    md = bench.format_markdown_table(rows, include_compile=False)
    assert "| GPU | Dtype | Shape (KxN) | M | W4A16 (us) | Eff. GB/s | Eager (us) | vs Eager |" in md
    assert "q_proj (896x896)" in md
    assert "Compile (us)" not in md

    md_comp = bench.format_markdown_table(rows, include_compile=True)
    assert "Compile (us)" in md_comp
    assert "51.2" in md_comp
    assert "1.20x" in md_comp

    rep = bench.build_json_report({"gpu": "Test GPU", "dtype": "bf16"}, rows)
    assert rep["meta"]["dtype"] == "bf16"
    assert len(rep["results"]) == 1

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rc = bench.main(["--preset", "qwen0.5b", "--batch", "1"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "requires a CUDA GPU" in err


def test_bf16_w4a16_linear_and_int8_cache_cpu():
    torch.manual_seed(130)
    lin = nn.Linear(128, 64, bias=True, dtype=torch.bfloat16)
    q = w4.W4A16Linear.from_linear(lin, group_size=64)
    assert q.scales.dtype == torch.bfloat16
    assert q.zeros.dtype == torch.bfloat16
    assert q.bias.dtype == torch.bfloat16

    x = torch.randn(3, 128, dtype=torch.bfloat16)
    y = q(x)
    assert y.dtype == torch.bfloat16
    assert not torch.isnan(y).any()
    ref = torch.nn.functional.linear(x, q.dequantized_weight().to(torch.bfloat16), q.bias)
    assert (y - ref).abs().max().item() <= 1e-2

    for batch_size in (1, 4):
        for mode in ("symmetric", "asymmetric"):
            for gs in (None, 16):
                cache = w4.Int8StaticCache(
                    num_hidden_layers=2,
                    max_cache_len=32,
                    quant_mode=mode,
                    group_size=gs,
                )
                k = torch.randn(batch_size, 2, 6, 32, dtype=torch.bfloat16)
                v = torch.randn(batch_size, 2, 6, 32, dtype=torch.bfloat16)
                pos = torch.arange(6, dtype=torch.long)
                ko, vo = cache.update(k, v, 0, {"cache_position": pos})
                assert ko.dtype == torch.bfloat16
                assert vo.dtype == torch.bfloat16
                assert ko.shape == (batch_size, 2, 32, 32)
                assert not torch.isnan(ko).any()
                assert not torch.isnan(vo).any()


def test_bf16_checkpoints_native_awq_gptq_cpu(tmp_path):
    from safetensors.torch import save_file

    class TinyBF16Model(nn.Module):
        def __init__(self, dtype=torch.bfloat16):
            super().__init__()
            self.proj = nn.Linear(128, 64, bias=True, dtype=dtype)
            self.norm = nn.LayerNorm(64, dtype=dtype)

        def forward(self, x):
            return self.norm(self.proj(x))

    # 1. Native w4a16 checkpoint saved in fp16, loaded as bf16 via from_checkpoint(dtype=torch.bfloat16)
    torch.manual_seed(131)
    m_fp16 = TinyBF16Model(dtype=torch.float16).eval()
    m_fp16, _ = w4.quantize_model_w4a16(m_fp16, group_size=64)
    native_dir = tmp_path / "native_fp16"
    w4.save_w4a16_checkpoint(m_fp16, str(native_dir))

    skel = TinyBF16Model(dtype=torch.bfloat16).eval()
    loaded_native = w4.from_checkpoint(str(native_dir), model=skel, device="cpu", dtype=torch.bfloat16)
    assert isinstance(loaded_native.proj, w4.W4A16Linear)
    assert loaded_native.proj.scales.dtype == torch.bfloat16
    assert loaded_native.proj.zeros.dtype == torch.bfloat16
    assert loaded_native.proj.bias.dtype == torch.bfloat16
    assert loaded_native.norm.weight.dtype == torch.bfloat16
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    out = loaded_native(x)
    assert out.dtype == torch.bfloat16 and not torch.isnan(out).any()

    # 2. AutoAWQ checkpoint loaded in bf16
    awq_dir = tmp_path / "awq_bf16"
    awq_dir.mkdir()
    q_int = torch.randint(0, 16, (128, 64), dtype=torch.int32)
    z_int = torch.randint(0, 16, (2, 64), dtype=torch.int32)
    scales_fp16 = (torch.rand(2, 64, dtype=torch.float16) * 0.05 + 0.01).contiguous()
    bias_fp16 = torch.randn(64, dtype=torch.float16)
    save_file(
        {
            "proj.qweight": w4.pack_awq_int4(q_int),
            "proj.qzeros": w4.pack_awq_int4(z_int),
            "proj.scales": scales_fp16,
            "proj.bias": bias_fp16,
            "norm.weight": torch.ones(64, dtype=torch.float16),
            "norm.bias": torch.zeros(64, dtype=torch.float16),
        },
        str(awq_dir / "model.safetensors"),
    )
    (awq_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64, "zero_point": True, "version": "gemm"}}),
        encoding="utf-8",
    )
    loaded_awq = w4.from_checkpoint(str(awq_dir), model=TinyBF16Model(dtype=torch.bfloat16), device="cpu", dtype=torch.bfloat16)
    assert loaded_awq.proj.scales.dtype == torch.bfloat16
    assert loaded_awq.proj.zeros.dtype == torch.bfloat16
    assert loaded_awq.proj.bias.dtype == torch.bfloat16
    assert loaded_awq(x).dtype == torch.bfloat16

    # 3. GPTQ checkpoint (desc_act=False and desc_act=True) loaded in bf16
    for desc_act in (False, True):
        gptq_dir = tmp_path / f"gptq_bf16_{int(desc_act)}"
        gptq_dir.mkdir()
        g_idx = torch.arange(128, dtype=torch.int32) // 64
        if desc_act:
            g_idx = g_idx[torch.randperm(128)]
        save_file(
            {
                "proj.qweight": w4.pack_int4(q_int),
                "proj.qzeros": w4.pack_int4((z_int - 1).clamp(min=0).t()).t().contiguous(),
                "proj.scales": scales_fp16,
                "proj.g_idx": g_idx,
                "proj.bias": bias_fp16,
                "norm.weight": torch.ones(64, dtype=torch.float16),
                "norm.bias": torch.zeros(64, dtype=torch.float16),
            },
            str(gptq_dir / "model.safetensors"),
        )
        (gptq_dir / "config.json").write_text(
            json.dumps({"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 64, "desc_act": desc_act, "sym": False}}),
            encoding="utf-8",
        )
        loaded_gptq = w4.from_checkpoint(str(gptq_dir), model=TinyBF16Model(dtype=torch.bfloat16), device="cpu", dtype=torch.bfloat16)
        assert loaded_gptq.proj.scales.dtype == torch.bfloat16
        assert loaded_gptq.proj.zeros.dtype == torch.bfloat16
        assert (loaded_gptq.proj.in_perm is not None) == desc_act
        assert loaded_gptq(x).dtype == torch.bfloat16


def test_serve_dtype_bf16_health_metrics_and_cli():
    import w4a16_serve as srv

    p = srv.build_arg_parser()
    args = p.parse_args(["--model", "demo", "--dtype", "bf16"])
    assert args.dtype == "bf16"

    class DummyDec:
        kv_cache_dtype = "int8"
        kv_quant_mode = "asymmetric"
        kv_group_size = None
        max_cache_len = 256
        prefill_chunk_size = None

    class DummyTok:
        eos_token_id = 2

    eng = srv.W4A16ServerEngine(
        decoder=DummyDec(),
        tokenizer=DummyTok(),
        model_name="demo-bf16",
        dtype="bf16",
    )
    try:
        h = eng.health_info()
        m = eng.metrics_info()
        assert h["dtype"] == "bf16"
        assert m["dtype"] == "bf16"
        assert h["kv_cache_dtype"] == "int8"
        assert m["kv_cache_dtype"] == "int8"
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# v1.4.0: OpenAI parity (stream_options, logprobs, presence/frequency penalty,
#         Prometheus /metrics/prometheus) & HF Hub repo-ID checkpoint loading
# ---------------------------------------------------------------------------


def test_presence_and_frequency_penalty_exact_openai_formula():
    logits = torch.tensor([[2.0, 1.5, 1.0, 0.5], [1.0, 2.0, 3.0, 0.0]], dtype=torch.float32)
    # Row 0: token 0 appeared twice, token 1 once; Row 1: token 2 appeared three times.
    gen = torch.tensor([[0, 0, 1], [2, 2, 2]], dtype=torch.long)

    # Zero penalties -> exact no-op
    same = w4.apply_presence_frequency_penalty(logits, gen, presence_penalty=0.0, frequency_penalty=0.0)
    assert same is logits

    out = w4.apply_presence_frequency_penalty(logits, gen, presence_penalty=0.5, frequency_penalty=0.25)
    # Row 0: t0 -= 0.25*2 + 0.5 = 1.0 -> 1.0; t1 -= 0.25*1 + 0.5 = 0.75 -> 0.75; t2,t3 unchanged
    assert torch.allclose(out[0], torch.tensor([1.0, 0.75, 1.0, 0.5]))
    # Row 1: t2 -= 0.25*3 + 0.5 = 1.25 -> 1.75; others unchanged
    assert torch.allclose(out[1], torch.tensor([1.0, 2.0, 1.75, 0.0]))

    # Negative penalty encourages repetition
    enc = w4.apply_presence_frequency_penalty(logits[:1], [3, 3], presence_penalty=-0.5, frequency_penalty=-0.5)
    assert torch.allclose(enc[0, 3], torch.tensor(0.5 - (-0.5 * 2 - 0.5)))

    # Validation errors
    for bad_pp, bad_fp in ((2.5, 0.0), (-2.1, 0.0), (0.0, 2.5), (0.0, float("nan"))):
        with pytest.raises(ValueError):
            w4.apply_presence_frequency_penalty(logits, gen, presence_penalty=bad_pp, frequency_penalty=bad_fp)

    # sample_next_token respects presence & frequency penalty and switches argmax
    tok_no_pen = w4.sample_next_token(logits[:1], do_sample=False)
    assert int(tok_no_pen.item()) == 0
    tok_pen = w4.sample_next_token(
        logits[:1],
        do_sample=False,
        presence_penalty=1.0,
        frequency_penalty=0.5,
        generated_token_ids=[0, 0],
    )
    # token 0 penalized by 2.0 -> 0.0, so token 1 (1.5) wins
    assert int(tok_pen.item()) == 1


def test_sample_next_token_logprobs_and_zero_overhead():
    logits = torch.tensor([[3.0, 1.0, 0.0, -2.0]], dtype=torch.float32)

    # Default return_logprobs=False returns a plain tensor
    tok_only = w4.sample_next_token(logits, do_sample=False)
    assert isinstance(tok_only, torch.Tensor) and int(tok_only.item()) == 0

    # return_logprobs=True returns (tok, lp_info) with exact log_softmax
    tok, lp_info = w4.sample_next_token(logits, do_sample=False, return_logprobs=True, top_logprobs=3)
    assert int(tok.item()) == 0
    expected_lp = torch.log_softmax(logits, dim=-1)[0]
    assert abs(lp_info["token_logprobs"][0] - float(expected_lp[0].item())) < 1e-5
    assert lp_info["token_logprobs"][0] <= 0.0 and math.exp(lp_info["token_logprobs"][0]) <= 1.0 + 1e-6

    top3 = lp_info["top_logprobs"][0]
    assert len(top3) == 3
    assert [tid for tid, _ in top3] == [0, 1, 2]
    assert top3[0][0] == int(tok.item())
    assert top3[0][1] >= top3[1][1] >= top3[2][1]

    with pytest.raises(ValueError):
        w4.sample_next_token(logits, return_logprobs=True, top_logprobs=21)


@pytest.mark.parametrize("max_batch_size", [1, 2])
def test_serve_openai_parity_stream_options_logprobs_penalties(max_batch_size):
    import concurrent.futures
    import threading
    import urllib.request
    import w4a16_serve as srv

    # Request parser validation
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request(
            {"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 2.5}, "m"
        )
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request(
            {"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": -2.5}, "m"
        )
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request(
            {"messages": [{"role": "user", "content": "hi"}], "logprobs": False, "top_logprobs": 2}, "m"
        )
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request(
            {"messages": [{"role": "user", "content": "hi"}], "stream_options": "bad"}, "m"
        )
    with pytest.raises(ValueError):
        srv.parse_completion_request({"prompt": "hi", "logprobs": 25}, "m")

    class _LogitTokenizer:
        eos_token_id = 5
        pad_token_id = 0
        chat_template = None
        vocab = {0: "<pad>", 1: "A", 2: "B", 3: "C", 4: "D", 5: "<eos>"}

        def __call__(self, text, return_tensors="pt"):
            # Distinct prompt lengths/ids so slots are distinguishable
            toks = [1, 2, 3] if "slot0" in text else [1, 2]
            return {"input_ids": torch.tensor([toks], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return "".join(self.vocab.get(int(i), "") for i in ids if not (skip_special_tokens and int(i) in (0, 5)))

    class _LogitDecoder:
        max_cache_len = 64
        kv_cache_dtype = "int8"
        kv_quant_mode = "asymmetric"
        kv_group_size = None
        device = torch.device("cpu")

        def __init__(self, batch_size):
            self.batch_size = batch_size
            self._pos = 0
            # Constant logits strongly preferring token 1 ("A"), then 2 ("B"), then 3 ("C"), then 4 ("D")
            self._base_logits = torch.tensor([0.0, 3.0, 2.2, 1.4, 0.6, -5.0], dtype=torch.float32)

        def prefill(self, input_ids, reuse_prefix=False, pad_lens=None, active_slots=None):
            B = int(input_ids.shape[0])
            self._pos = int(input_ids.shape[1])
            return self._base_logits.view(1, 1, -1).expand(B, 1, -1).clone()

        def decode_one(self, next_tok):
            B = int(next_tok.shape[0])
            self._pos += 1
            return self._base_logits.view(1, 1, -1).expand(B, 1, -1).clone()

        def stream_generate(
            self,
            input_ids,
            max_new_tokens,
            *,
            do_sample=False,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            eos_token_id=None,
            generator=None,
            repetition_penalty=1.0,
            seed=None,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            return_logprobs=False,
            top_logprobs=0,
            **kwargs,
        ):
            logits = self.prefill(input_ids)
            gen_ids = []
            for step in range(max_new_tokens):
                if step > 0:
                    logits = self.decode_one(nxt)
                sampled = w4.sample_next_token(
                    logits,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    generated_token_ids=gen_ids if (presence_penalty != 0.0 or frequency_penalty != 0.0) else None,
                    return_logprobs=return_logprobs,
                    top_logprobs=top_logprobs,
                )
                if return_logprobs:
                    nxt, lp_info = sampled
                    gen_ids.append(int(nxt[0, 0].item()))
                    yield nxt.clone(), lp_info
                else:
                    nxt = sampled
                    gen_ids.append(int(nxt[0, 0].item()))
                    yield nxt.clone()

    engine = srv.W4A16ServerEngine(
        decoder=_LogitDecoder(max_batch_size),
        tokenizer=_LogitTokenizer(),
        model_name="parity-mock",
        eos_token_ids=(5,),
        max_batch_size=max_batch_size,
        batch_wait_ms=15.0 if max_batch_size > 1 else 0.0,
    )
    server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    def _post_json(path, body):
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post_sse_frames(path, body):
        req = urllib.request.Request(
            f"{base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        frames = []
        saw_done = False
        with urllib.request.urlopen(req, timeout=10) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    saw_done = True
                    break
                frames.append(json.loads(line[6:]))
        return frames, saw_done

    try:
        # 1. Chat non-streaming with logprobs=True, top_logprobs=3
        chat_lp = _post_json(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "slot0"}],
                "max_tokens": 3,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": 3,
            },
        )
        assert chat_lp["choices"][0]["message"]["content"] == "AAA"
        lp_content = chat_lp["choices"][0]["logprobs"]["content"]
        assert len(lp_content) == 3
        for item in lp_content:
            assert item["token"] == "A"
            assert item["bytes"] == [ord("A")]
            assert math.isfinite(item["logprob"]) and item["logprob"] <= 0.0
            assert math.exp(item["logprob"]) <= 1.0 + 1e-6
            assert len(item["top_logprobs"]) == 3
            assert item["top_logprobs"][0]["token"] == "A"
            lps = [x["logprob"] for x in item["top_logprobs"]]
            assert lps[0] >= lps[1] >= lps[2]

        # 2. Chat SSE with stream_options.include_usage + logprobs
        frames, saw_done = _post_sse_frames(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "slot0"}],
                "max_tokens": 3,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "logprobs": True,
                "top_logprobs": 2,
            },
        )
        assert saw_done
        assert frames[-1]["choices"] == []
        assert frames[-1]["usage"]["completion_tokens"] == 3
        assert frames[-1]["usage"]["total_tokens"] == frames[-1]["usage"]["prompt_tokens"] + 3
        assert frames[-2]["choices"][0]["finish_reason"] == "length"
        assert "usage" not in frames[-2]
        delta_frames = [f for f in frames if f["choices"] and f["choices"][0]["delta"].get("content")]
        assert len(delta_frames) == 3
        assert all(len(f["choices"][0]["logprobs"]["content"]) == 1 for f in delta_frames)

        # 3. /v1/completions non-streaming + SSE with logprobs=2 and stream_options.include_usage
        comp_lp = _post_json(
            "/v1/completions",
            {"prompt": "slot0", "max_tokens": 3, "temperature": 0.0, "logprobs": 2},
        )
        clp = comp_lp["choices"][0]["logprobs"]
        assert clp["tokens"] == ["A", "A", "A"]
        assert len(clp["token_logprobs"]) == 3 and all(v <= 0.0 for v in clp["token_logprobs"])
        assert len(clp["top_logprobs"]) == 3 and all("A" in d and "B" in d for d in clp["top_logprobs"])

        cframes, csaw = _post_sse_frames(
            "/v1/completions",
            {
                "prompt": "slot0",
                "max_tokens": 2,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "logprobs": 2,
            },
        )
        assert csaw and cframes[-1]["choices"] == [] and cframes[-1]["usage"]["completion_tokens"] == 2
        cdeltas = [f for f in cframes if f["choices"] and f["choices"][0].get("text")]
        assert len(cdeltas) == 2 and all(f["choices"][0]["logprobs"]["tokens"] == ["A"] for f in cdeltas)

        # 4. Presence & frequency penalty + per-slot isolation in batched mode
        def _req_pen():
            return _post_json(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "slot0"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "presence_penalty": 1.5,
                    "frequency_penalty": 1.0,
                },
            )

        def _req_nopen():
            return _post_json(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "slot1"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                },
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_pen = pool.submit(_req_pen)
            f_nopen = pool.submit(_req_nopen)
            r_pen = f_pen.result()
            r_nopen = f_nopen.result()

        # Without penalty: "AAAA"; with presence=1.5, frequency=1.0: "ABCD" (each token penalized after 1st use)
        assert r_nopen["choices"][0]["message"]["content"] == "AAAA"
        assert r_pen["choices"][0]["message"]["content"] == "ABCD"
    finally:
        server.shutdown()
        server.server_close()
        engine.close()
        th.join(timeout=5)


def test_serve_prometheus_metrics_endpoint():
    import threading
    import urllib.request
    import w4a16_serve as srv

    engine, _dec = _serve_mock_engine(srv)
    server = srv.create_server(engine, host="127.0.0.1", port=0, quiet=True)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # Run 2 requests: 1st is prefix-cache miss, 2nd is prefix-cache hit
        msgs = {"messages": [{"role": "user", "content": "greet"}], "max_tokens": 8, "temperature": 0.0}
        _post(f"{base}/v1/chat/completions", msgs)
        _post(f"{base}/v1/chat/completions", msgs)

        with urllib.request.urlopen(f"{base}/metrics/prometheus", timeout=5) as r:
            assert r.status == 200
            ct = r.headers.get("Content-Type", "")
            assert "text/plain" in ct and "version=0.0.4" in ct
            body = r.read().decode("utf-8")

        for metric in (
            "w4a16_requests_total 2",
            "w4a16_prompt_tokens_total 6",
            "w4a16_completion_tokens_total ",
            "w4a16_active_requests 0",
            "w4a16_batches_total 2",
            "w4a16_batch_size_avg 1.000000",
            "w4a16_prefix_cache_hits_total 1",
            "w4a16_prefix_cache_misses_total 1",
            "w4a16_gpu_memory_allocated_bytes 0",
            f'w4a16_model_info{{model="mock-qwen",dtype="fp16",kv_cache_dtype="int8",version="{w4.__version__}"}} 1',
        ):
            assert metric in body, f"Missing {metric!r} in Prometheus output:\n{body}"
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=5)


def test_from_checkpoint_hf_hub_repo_id_dispatch_and_offline_error(tmp_path, monkeypatch):
    import sys
    import types
    import w4a16_serve as srv

    assert w4._looks_like_hf_repo_id("org/my-model-awq")
    assert not w4._looks_like_hf_repo_id("/abs/local/path")
    assert not w4._looks_like_hf_repo_id("./rel/path")
    assert not w4._looks_like_hf_repo_id("C:\\win\\path")

    # Prepare 3 tiny local directories for native, AWQ, and GPTQ formats
    native_dir = tmp_path / "native_ckpt"
    native_dir.mkdir()
    torch.manual_seed(0)
    tiny = nn.Sequential(nn.Linear(128, 64, bias=False))
    w4.quantize_model_w4a16(tiny, group_size=128)
    w4.save_w4a16_checkpoint(tiny, str(native_dir))

    awq_dir = tmp_path / "awq_ckpt"
    awq_dir.mkdir()
    (awq_dir / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "awq"}}))

    gptq_dir = tmp_path / "gptq_ckpt"
    gptq_dir.mkdir()
    (gptq_dir / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "gptq"}}))

    calls = []
    repo_map = {
        "acme/tiny-w4a16": str(native_dir),
        "acme/tiny-awq": str(awq_dir),
        "acme/tiny-gptq": str(gptq_dir),
    }

    fake_hub = types.ModuleType("huggingface_hub")

    def _fake_snapshot(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        if repo_id not in repo_map:
            raise OSError("not found in cache")
        return repo_map[repo_id]

    fake_hub.snapshot_download = _fake_snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    # 1. Native W4A16 repo ID + revision
    skeleton = nn.Sequential(nn.Linear(128, 64, bias=False))
    loaded = w4.from_checkpoint("acme/tiny-w4a16", model=skeleton, revision="v1.4")
    assert isinstance(loaded[0], w4.W4A16Linear)
    assert calls[-1][0] == "acme/tiny-w4a16"
    assert calls[-1][1]["revision"] == "v1.4"
    assert "*.safetensors" in calls[-1][1]["allow_patterns"]

    # 2. AWQ and GPTQ repo ID dispatch
    dispatched = []
    monkeypatch.setattr(w4, "from_awq_checkpoint", lambda p, **kw: dispatched.append(("awq", p)) or "awq_ok")
    monkeypatch.setattr(w4, "from_gptq_checkpoint", lambda p, **kw: dispatched.append(("gptq", p)) or "gptq_ok")
    assert w4.from_checkpoint("acme/tiny-awq") == "awq_ok"
    assert w4.from_checkpoint("acme/tiny-gptq") == "gptq_ok"
    assert dispatched == [("awq", str(awq_dir)), ("gptq", str(gptq_dir))]

    # 3. Offline error handling gives actionable FileNotFoundError
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(FileNotFoundError) as exc_info:
        w4.from_checkpoint("acme/uncached-model")
    assert "HF_HUB_OFFLINE" in str(exc_info.value) and "acme/uncached-model" in str(exc_info.value)
    assert calls[-1][1].get("local_files_only") is True

    # 4. CLI --revision flag
    args = srv.build_arg_parser().parse_args(["--checkpoint", "acme/tiny-awq", "--revision", "main"])
    assert args.checkpoint == "acme/tiny-awq" and args.revision == "main"


# ---------------------------------------------------------------------------
# v1.5.0: Continuous batching (slot refill), json_schema, n>1, --api-key, cancel, timeout
# ---------------------------------------------------------------------------


import threading
import time


class _FakeContinuousTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    chat_template = None

    def __init__(self, vocab=None):
        self.vocab = vocab or {
            0: "",
            1: "A",
            2: "B",
            3: "C",
            4: "D",
            5: "E",
            6: "F",
            7: "G",
            8: "H",
            9: "{",
            10: '"city":"Tokyo"',
            11: "}",
            12: " trailing",
        }

    def __call__(self, text, return_tensors=None):
        # Encode prompt deterministically based on length / content tag
        ids = [1 + (ord(ch) % 7) for ch in text[:12]] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab.get(int(i), f"[{i}]") for i in ids if not (skip_special_tokens and int(i) == 0))


class _FakeContinuousBatchedDecoder:
    """Deterministic per-slot stateful fake decoder supporting prefill_slot & deactivate_slot."""

    def __init__(self, batch_size=2, max_cache_len=64, vocab_size=16, step_delay_s=0.0, fixed_seq=None):
        self.batch_size = batch_size
        self.max_cache_len = max_cache_len
        self.vocab_size = vocab_size
        self.kv_cache_dtype = "int8"
        self.device = torch.device("cpu")
        self._pos = 0
        self.step_delay_s = float(step_delay_s)
        self.fixed_seq = list(fixed_seq) if fixed_seq is not None else None
        self.slot_state = [None] * batch_size
        self.prefill_slot_calls = 0
        self.deactivate_calls = 0

    def _next_logits_for_slot(self, b):
        st = self.slot_state[b]
        logits = torch.full((1, 1, self.vocab_size), -10.0)
        if st is None:
            logits[0, 0, 1] = 10.0
            return logits
        step = st["step"]
        st["step"] += 1
        if self.fixed_seq is not None:
            tok = self.fixed_seq[step] if step < len(self.fixed_seq) else 0
        else:
            tok = 1 + ((st["seed"] + step) % 8)
        logits[0, 0, tok] = 10.0
        return logits

    def prefill(self, input_ids, reuse_prefix=False, pad_lens=None, active_slots=None):
        B, P = input_ids.shape
        n_act = B if active_slots is None else int(active_slots)
        self._pos = int(P)
        out = torch.full((B, 1, self.vocab_size), -10.0)
        for b in range(B):
            if b < n_act:
                pl = int(pad_lens[b]) if pad_lens is not None else 0
                real_ids = input_ids[b, pl:].tolist()
                self.slot_state[b] = {"seed": sum(real_ids) % 8, "step": 0}
                out[b : b + 1] = self._next_logits_for_slot(b)
            else:
                self.slot_state[b] = None
        return out

    def prefill_slot(self, slot_idx, input_ids):
        self.prefill_slot_calls += 1
        real_ids = input_ids[0].tolist()
        self.slot_state[slot_idx] = {"seed": sum(real_ids) % 8, "step": 0}
        if input_ids.shape[1] > self._pos:
            self._pos = int(input_ids.shape[1])
        return self._next_logits_for_slot(slot_idx)

    def deactivate_slot(self, slot_idx):
        self.deactivate_calls += 1
        self.slot_state[slot_idx] = None

    def decode_one(self, next_tok):
        if self.step_delay_s > 0.0:
            time.sleep(self.step_delay_s)
        self._pos += 1
        out = torch.full((self.batch_size, 1, self.vocab_size), -10.0)
        for b in range(self.batch_size):
            out[b : b + 1] = self._next_logits_for_slot(b)
        return out

    def stream_generate(self, input_ids, max_new_tokens=16, **kwargs):
        real_ids = input_ids[0].tolist()
        seed = sum(real_ids) % 8
        for step in range(max_new_tokens):
            if self.step_delay_s > 0.0:
                time.sleep(self.step_delay_s)
            if self.fixed_seq is not None:
                tok = self.fixed_seq[step] if step < len(self.fixed_seq) else 0
            else:
                tok = 1 + ((seed + step) % 8)
            yield torch.tensor([[tok]], dtype=torch.long)


def test_continuous_batching_slot_refill_and_exact_serial_match():
    import concurrent.futures
    import w4a16_serve as srv

    tok = _FakeContinuousTokenizer()
    prompts = [
        ("short-1", 2),
        ("long-1-longer-prompt", 8),
        ("short-2-refill", 2),
        ("long-2-refill", 6),
    ]

    # Serial B=1 reference outputs
    ref_dec = _FakeContinuousBatchedDecoder(batch_size=1, max_cache_len=64)
    ref_eng = srv.W4A16ServerEngine(
        decoder=ref_dec, tokenizer=tok, model_name="fake-cb", max_batch_size=1, prefix_cache=False
    )
    serial_out = {}
    for p, mtok in prompts:
        req = srv.parse_chat_completion_request(
            {"messages": [{"role": "user", "content": p}], "max_tokens": mtok, "temperature": 0.0},
            default_model="fake-cb",
        )
        serial_out[p] = "".join(ev["text"] for ev in ref_eng.stream_chat(req) if ev["type"] == "delta")
    ref_eng.close()

    # Batched B=2 with continuous_batching=True
    cb_dec = _FakeContinuousBatchedDecoder(batch_size=2, max_cache_len=64, step_delay_s=0.005)
    cb_eng = srv.W4A16ServerEngine(
        decoder=cb_dec,
        tokenizer=tok,
        model_name="fake-cb",
        max_batch_size=2,
        batch_wait_ms=25.0,
        continuous_batching=True,
    )
    try:
        def _call(p, mtok):
            req = srv.parse_chat_completion_request(
                {"messages": [{"role": "user", "content": p}], "max_tokens": mtok, "temperature": 0.0},
                default_model="fake-cb",
            )
            return p, "".join(ev["text"] for ev in cb_eng.stream_chat(req) if ev["type"] == "delta")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_call, p, mtok) for p, mtok in prompts]
            batched_out = dict(f.result() for f in futs)

        assert batched_out == serial_out
        m = cb_eng.metrics_info()
        assert m["continuous_batching"] is True
        assert m["slot_refills_total"] >= 2, f"Expected >=2 slot refills, got {m}"
        assert cb_dec.prefill_slot_calls == m["slot_refills_total"]
        prom = cb_eng.prometheus_metrics()
        assert f"w4a16_slot_refills_total {m['slot_refills_total']}" in prom
        assert "w4a16_cancelled_requests_total 0" in prom
    finally:
        cb_eng.close()

    # Batched B=2 with continuous_batching=False => 0 slot refills
    static_dec = _FakeContinuousBatchedDecoder(batch_size=2, max_cache_len=64, step_delay_s=0.002)
    static_eng = srv.W4A16ServerEngine(
        decoder=static_dec,
        tokenizer=tok,
        model_name="fake-cb",
        max_batch_size=2,
        batch_wait_ms=20.0,
        continuous_batching=False,
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    lambda p, mtok: "".join(
                        ev["text"]
                        for ev in static_eng.stream_chat(
                            srv.parse_chat_completion_request(
                                {"messages": [{"role": "user", "content": p}], "max_tokens": mtok, "temperature": 0.0},
                                default_model="fake-cb",
                            )
                        )
                        if ev["type"] == "delta"
                    ),
                    p,
                    mtok,
                )
                for p, mtok in prompts
            ]
            for f in futs:
                f.result()
        assert static_eng.metrics_info()["slot_refills_total"] == 0
        assert static_dec.prefill_slot_calls == 0
    finally:
        static_eng.close()


def test_json_schema_parsing_validation_and_balanced_stop():
    import w4a16_serve as srv

    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string", "minLength": 1},
            "population_m": {"type": "number", "minimum": 0},
            "rank": {"type": "integer"},
            "capital": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "tier": {"type": "string", "enum": ["A", "B"]},
        },
        "required": ["city", "rank"],
        "additionalProperties": False,
    }
    req = srv.parse_chat_completion_request(
        {
            "messages": [{"role": "user", "content": "Give Tokyo info"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "city_info", "schema": schema, "strict": True},
            },
        },
        default_model="m",
    )
    assert req["response_format"] == "json_schema"
    assert req["json_schema"]["name"] == "city_info"
    assert req["json_schema"]["strict"] is True

    prompt = srv.format_chat_prompt(
        req["messages"],
        response_format=req["response_format"],
        json_schema=req["json_schema"],
    )
    assert "city_info" in prompt and '"required":["city","rank"]' in prompt

    # Valid data
    assert srv.validate_json_schema(
        {"city": "Tokyo", "population_m": 14.0, "rank": 1, "capital": True, "tags": ["asia"], "tier": "A"},
        schema,
    ) == []
    # Rejects bool as integer, missing required, additionalProperties, enum mismatch
    errs = srv.validate_json_schema({"city": "Tokyo", "rank": True, "extra": 1, "tier": "Z"}, schema)
    assert len(errs) >= 3
    # Rejects malformed response_format
    with pytest.raises(ValueError):
        srv.normalize_response_format({"type": "json_schema", "json_schema": {"name": "bad"}})

    # Balanced JSON detector handles nested & quoted braces
    assert not srv._has_balanced_json_object('{"a": "}"')
    assert srv._has_balanced_json_object('{"a": "}"}')
    assert srv._has_balanced_json_object('{"a": {"b": 1}}')

    # End-to-end balanced JSON early stop avoids emitting trailing token 12 (" trailing")
    tok = _FakeContinuousTokenizer()
    dec = _FakeContinuousBatchedDecoder(batch_size=1, fixed_seq=[9, 10, 11, 12, 12, 12])
    eng = srv.W4A16ServerEngine(decoder=dec, tokenizer=tok, model_name="fake-json", max_batch_size=1)
    try:
        req2 = srv.parse_chat_completion_request(
            {
                "messages": [{"role": "user", "content": "city"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "city_only",
                        "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                    },
                },
            },
            default_model="fake-json",
        )
        events = list(eng.stream_chat(req2))
        text = "".join(ev["text"] for ev in events if ev["type"] == "delta")
        done = [ev for ev in events if ev["type"] == "done"][0]
        assert json.loads(text) == {"city": "Tokyo"}
        assert done["finish_reason"] == "stop"
        assert done["completion_tokens"] == 3  # stopped immediately after '}'
    finally:
        eng.close()


def test_multi_choice_n_json_and_sse():
    import urllib.request
    import w4a16_serve as srv

    with pytest.raises(ValueError):
        srv.parse_chat_completion_request({"messages": [{"role": "user", "content": "hi"}], "n": 0}, "m")
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request({"messages": [{"role": "user", "content": "hi"}], "n": 9}, "m")
    with pytest.raises(ValueError):
        srv.parse_chat_completion_request({"messages": [{"role": "user", "content": "hi"}], "n": True}, "m")

    tok = _FakeContinuousTokenizer()
    dec = _FakeContinuousBatchedDecoder(batch_size=4, max_cache_len=64)
    eng = srv.W4A16ServerEngine(decoder=dec, tokenizer=tok, model_name="fake-n", max_batch_size=4, batch_wait_ms=15.0)
    server = srv.create_server(eng, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Chat completions JSON n=3
        body = json.dumps({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 3,
        }).encode("utf-8")
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        assert len(data["choices"]) == 3
        assert [c["index"] for c in data["choices"]] == [0, 1, 2]
        assert data["usage"]["completion_tokens"] == 12
        assert data["usage"]["total_tokens"] == data["usage"]["prompt_tokens"] + 12

        # 2. Chat completions SSE n=3 with stream_options.include_usage
        body_s = json.dumps({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 3,
            "temperature": 0.0,
            "n": 3,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode("utf-8")
        req_s = urllib.request.Request(f"{base}/v1/chat/completions", data=body_s, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_s, timeout=5) as r:
            raw_sse = r.read().decode("utf-8")
        frames = [
            json.loads(line[6:])
            for line in raw_sse.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        seen_indices = {c["index"] for f in frames for c in f["choices"]}
        assert seen_indices == {0, 1, 2}
        usage_frames = [f for f in frames if f.get("choices") == [] and "usage" in f]
        assert len(usage_frames) == 1
        assert usage_frames[0]["usage"]["completion_tokens"] == 9
        assert "data: [DONE]" in raw_sse

        # 3. Text completions JSON n=2
        body_c = json.dumps({"prompt": "hi", "max_tokens": 3, "temperature": 0.0, "n": 2}).encode("utf-8")
        req_c = urllib.request.Request(f"{base}/v1/completions", data=body_c, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_c, timeout=5) as r:
            dc = json.loads(r.read().decode("utf-8"))
        assert len(dc["choices"]) == 2
        assert dc["usage"]["completion_tokens"] == 6
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
        th.join(timeout=5)


def test_api_key_auth_client_disconnect_cancel_and_timeout():
    import http.client
    import urllib.error
    import urllib.request
    import w4a16_serve as srv

    tok = _FakeContinuousTokenizer()
    dec = _FakeContinuousBatchedDecoder(batch_size=2, max_cache_len=64, step_delay_s=0.02)
    eng = srv.W4A16ServerEngine(decoder=dec, tokenizer=tok, model_name="fake-sec", max_batch_size=2, batch_wait_ms=5.0)
    server = srv.create_server(eng, host="127.0.0.1", port=0, quiet=True, api_key="top-secret-key")
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /health is exempt from auth
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert r.status == 200

        # 2. /v1/models and /metrics require Bearer token
        for ep in ("/v1/models", "/metrics", "/metrics/prometheus"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{base}{ep}", timeout=5)
            assert exc_info.value.code == 401
            err_body = json.loads(exc_info.value.read().decode("utf-8"))
            assert err_body["error"]["type"] == "authentication_error"

        # Wrong key => 401
        bad_req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": "Bearer wrong"})
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 401

        # Correct key => 200
        ok_req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": "Bearer top-secret-key"})
        with urllib.request.urlopen(ok_req, timeout=5) as r:
            assert r.status == 200

        # 3. Mid-stream SSE client disconnect cancels slot cleanly
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload = json.dumps({
            "messages": [{"role": "user", "content": "long stream"}],
            "max_tokens": 40,
            "temperature": 0.0,
            "stream": True,
        })
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload,
            headers={"Content-Type": "application/json", "Authorization": "Bearer top-secret-key"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        # Read first line then abruptly drop connection
        _ = resp.readline()
        resp.close()
        conn.close()

        # Wait briefly for decode loop to observe disconnect and free slot
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            m = eng.metrics_info()
            if m["cancelled_requests_total"] >= 1 and m["active_requests"] == 0:
                break
            time.sleep(0.02)
        m = eng.metrics_info()
        assert m["cancelled_requests_total"] >= 1, f"Expected cancellation, got {m}"
        assert m["active_requests"] == 0
        assert f"w4a16_cancelled_requests_total {m['cancelled_requests_total']}" in eng.prometheus_metrics()
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
        th.join(timeout=5)

    # 4. request_timeout_s cancels stalled requests with 504
    slow_dec = _FakeContinuousBatchedDecoder(batch_size=1, max_cache_len=64, step_delay_s=0.05)
    slow_eng = srv.W4A16ServerEngine(
        decoder=slow_dec, tokenizer=tok, model_name="fake-to", max_batch_size=1, request_timeout_s=0.04
    )
    to_server = srv.create_server(slow_eng, host="127.0.0.1", port=0, quiet=True)
    to_port = to_server.server_address[1]
    to_th = threading.Thread(target=to_server.serve_forever, daemon=True)
    to_th.start()
    try:
        body = json.dumps({"messages": [{"role": "user", "content": "slow"}], "max_tokens": 10, "temperature": 0.0}).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{to_port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 504
        assert slow_eng.metrics_info()["cancelled_requests_total"] >= 1
    finally:
        to_server.shutdown()
        to_server.server_close()
        slow_eng.close()
        to_th.join(timeout=5)

    # 5. CLI flags parse cleanly
    args = srv.build_arg_parser().parse_args([
        "--model", "m", "--api-key", "k1", "--request-timeout-s", "12.5", "--no-continuous-batching"
    ])
    assert args.api_key == "k1"
    assert args.request_timeout_s == 12.5
    assert args.no_continuous_batching is True


# ---------------------------------------------------------------------------
# v1.6.0: High-SM deterministic Split-K heuristic, autotune configs & CLI
# ---------------------------------------------------------------------------


def test_v160_version():
    assert w4.__version__ == "2.10.0"


def test_v160_parse_split_k():
    assert w4.parse_split_k("auto") == "auto"
    assert w4.parse_split_k("AUTO") == "auto"
    assert w4.parse_split_k(None) == "auto"
    assert w4.parse_split_k(1) == 1
    assert w4.parse_split_k(4) == 4
    assert w4.parse_split_k("8") == 8
    for bad in (0, -2, True, False, "0", "-1", "invalid", 1.5):
        with pytest.raises(ValueError):
            w4.parse_split_k(bad)


def test_v160_choose_split_k_multi_gpu_profiles():
    # v1.6.1 data-driven heuristic across all 6 GPUs:
    # High-SM GPUs (sm_count >= 64): H100 (132), A100 (108), L40S (142), RTX 4090 (128)
    high_sm_gpus = (132, 108, 142, 128)
    low_sm_gpus = (24, 28)  # RTX 4060 (24 SMs), RTX 3060 (28 SMs)

    for sm in high_sm_gpus:
        # Tall-K / 70B shapes (K >= 8192) -> split_k=8
        assert w4.choose_split_k(1, 14336, 4096, 128, block_n=64, sm_count=sm, split_k="auto") == 8   # llama8b down
        assert w4.choose_split_k(4, 18944, 3584, 128, block_n=64, sm_count=sm, split_k="auto") == 8   # qwen7b down
        assert w4.choose_split_k(1, 8192, 8192, 128, block_n=64, sm_count=sm, split_k="auto") == 8    # llama70b q_proj
        assert w4.choose_split_k(1, 8192, 28672, 128, block_n=64, sm_count=sm, split_k="auto") == 8   # llama70b gate_up
        assert w4.choose_split_k(1, 28672, 8192, 128, block_n=64, sm_count=sm, split_k="auto") == 8   # llama70b down_proj
        assert w4.choose_split_k(8, 28672, 8192, 128, block_n=64, sm_count=sm, split_k="auto") == 8   # llama70b down M=8

        # Wide-N batched MLP (K < 8192, M >= 2, N >= 14336, K >= 3584) -> split_k=4
        assert w4.choose_split_k(4, 4096, 14336, 128, block_n=64, sm_count=sm, split_k="auto") == 4   # llama8b gate_up M=4
        assert w4.choose_split_k(8, 3584, 18944, 128, block_n=64, sm_count=sm, split_k="auto") == 4   # qwen7b gate_up M=8

        # Small projections & M=1 gate_up (K < 8192) -> split_k=1 (no two-stage overhead regression)
        assert w4.choose_split_k(1, 4096, 4096, 128, block_n=64, sm_count=sm, split_k="auto") == 1    # llama8b q_proj M=1
        assert w4.choose_split_k(4, 4096, 4096, 128, block_n=64, sm_count=sm, split_k="auto") == 1    # llama8b q_proj M=4
        assert w4.choose_split_k(1, 3584, 3584, 128, block_n=64, sm_count=sm, split_k="auto") == 1    # qwen7b q_proj M=1
        assert w4.choose_split_k(1, 4096, 1024, 128, block_n=64, sm_count=sm, split_k="auto") == 1    # llama8b k_proj M=1
        assert w4.choose_split_k(1, 3584, 512, 128, block_n=64, sm_count=sm, split_k="auto") == 1     # qwen7b k_proj M=1
        assert w4.choose_split_k(1, 4096, 14336, 128, block_n=64, sm_count=sm, split_k="auto") == 1   # llama8b gate_up M=1
        assert w4.choose_split_k(1, 3584, 18944, 128, block_n=64, sm_count=sm, split_k="auto") == 1   # qwen7b gate_up M=1
        assert w4.choose_split_k(1, 896, 4864, 128, block_n=64, sm_count=sm, split_k="auto") == 1     # qwen0.5b gate_up

    # Consumer / low-SM GPUs (sm_count < 64): always split_k=1 in auto mode -> zero regression
    for sm in low_sm_gpus:
        for m, k, n in [
            (1, 4096, 4096), (1, 4096, 14336), (1, 14336, 4096),
            (4, 4096, 14336), (4, 4864, 896), (1, 8192, 28672), (1, 28672, 8192),
        ]:
            assert w4.choose_split_k(m, k, n, 128, block_n=64, sm_count=sm, split_k="auto") == 1


def test_v160_choose_split_k_prefill_alignment_and_explicit():
    # Prefill (M > 16) always returns 1 in auto mode
    assert w4.choose_split_k(32, 14336, 4096, 128, block_n=64, sm_count=132, split_k="auto") == 1
    assert w4.choose_split_k(32, 28672, 8192, 128, block_n=64, sm_count=132, split_k="auto") == 1
    # Group-size alignment clamping: K=8192 with large group_size=1024 -> 8 groups -> max auto split_k is 4 (2*4 <= 8)
    assert w4.choose_split_k(1, 8192, 8192, 1024, block_n=64, sm_count=132, split_k="auto") == 4
    # Group-size alignment clamping: K=8192 with group_size=2048 -> 4 groups -> max auto split_k is 2
    assert w4.choose_split_k(1, 8192, 8192, 2048, block_n=64, sm_count=132, split_k="auto") == 2
    # Group-size alignment clamping on wide-N batched MLP: K=4096, group_size=1024 -> 4 groups -> clamped to 2
    assert w4.choose_split_k(4, 4096, 14336, 1024, block_n=64, sm_count=132, split_k="auto") == 2
    # Explicit split_k is respected and clamped to n_groups
    assert w4.choose_split_k(1, 4096, 4096, 128, block_n=64, sm_count=24, split_k=4) == 4
    assert w4.choose_split_k(1, 4096, 4096, 128, block_n=64, sm_count=132, split_k=1) == 1
    assert w4.choose_split_k(1, 256, 256, 128, block_n=64, sm_count=132, split_k=8) == 2
    # _FORCE_GEMV_SPLIT_K1 forces 1 for M=1 in auto mode
    prev = w4._FORCE_GEMV_SPLIT_K1
    try:
        w4._FORCE_GEMV_SPLIT_K1 = True
        assert w4.choose_split_k(1, 14336, 4096, 128, block_n=64, sm_count=132, split_k="auto") == 1
    finally:
        w4._FORCE_GEMV_SPLIT_K1 = prev


def test_v160_autotune_configs_and_tile_selection():
    cfgs_90 = w4.get_autotune_configs((9, 0))
    cfgs_80 = w4.get_autotune_configs((8, 0))
    cfgs_89 = w4.get_autotune_configs((8, 9))
    assert len(cfgs_90) == 18 and len(cfgs_80) == 18 and len(cfgs_89) == 18
    assert {c["BLOCK_N"] for c in cfgs_90} == {32, 64, 128}
    assert {c["num_warps"] for c in cfgs_90} == {4, 8}
    assert {c["num_stages"] for c in cfgs_90} == {2, 3, 4}
    cfgs_75 = w4.get_autotune_configs((7, 5))
    assert all(c["BLOCK_N"] <= 64 and c["num_stages"] <= 3 for c in cfgs_75)

    h100_m1 = w4.select_decode_tile_config(1, 4096, 14336, 128, sm_count=132, arch=(9, 0))
    assert h100_m1["BLOCK_N"] == 64 and h100_m1["num_stages"] == 4
    h100_m8 = w4.select_decode_tile_config(8, 4096, 14336, 128, sm_count=132, arch=(9, 0))
    assert h100_m8["BLOCK_N"] == 128 and h100_m8["num_warps"] == 8 and h100_m8["num_stages"] == 4
    rtx4060_m1 = w4.select_decode_tile_config(1, 4096, 14336, 128, sm_count=24, arch=(8, 9))
    assert rtx4060_m1["BLOCK_N"] == 32 and rtx4060_m1["num_stages"] == 2


def test_v160_w4a16linear_split_k_api_cpu():
    lin = torch.nn.Linear(256, 128, bias=True).half()
    q_auto = w4.W4A16Linear.from_linear(lin, group_size=128)
    q_sk4 = w4.W4A16Linear.from_linear(lin, group_size=128, split_k=4)
    assert q_auto.split_k == "auto"
    assert q_sk4.split_k == 4
    x = torch.randn(2, 256, dtype=torch.float16)
    y_auto = q_auto(x)
    y_sk4 = q_sk4(x)
    assert torch.equal(y_auto, y_sk4)
    with pytest.raises(ValueError):
        w4.W4A16Linear(256, 128, group_size=128, split_k=0)


def test_v160_bench_cli_split_k_and_markdown():
    import w4a16_bench as bench

    p = bench.build_arg_parser()
    assert p.parse_args([]).split_k == "auto"
    assert p.parse_args(["--split-k", "4"]).split_k == "4"
    assert bench.parse_split_k_arg("auto") == "auto"
    assert bench.parse_split_k_arg("8") == 8
    with pytest.raises(ValueError):
        bench.parse_split_k_arg("0")

    rows = [
        {
            "gpu": "NVIDIA H100 80GB HBM3",
            "dtype": "bf16",
            "name": "down_proj",
            "K": 14336,
            "N": 4096,
            "M": 1,
            "split_k": 8,
            "w4a16_us": 62.0,
            "effective_gb_s": 500.0,
            "eager_us": 54.7,
            "speedup_vs_eager": 0.88,
        }
    ]
    md = bench.format_markdown_table(rows, include_compile=False)
    assert "| Split-K |" in md
    assert "| 8 |" in md


def test_v161_reduce_splitk_cpu_fallback_parity():
    torch.manual_seed(42)
    for dtype in (torch.float16, torch.bfloat16):
        for sk in (2, 4, 8):
            partial = torch.randn(sk, 3, 128, dtype=torch.float32)
            ref = partial.sum(dim=0).to(dtype)
            y1 = w4._reduce_splitk_triton(partial, dtype=dtype)
            out = torch.empty((3, 128), dtype=dtype)
            y2 = w4._reduce_splitk_triton(partial, out=out, dtype=dtype)
            assert y2 is out
            assert torch.equal(y1, ref)
            assert torch.equal(y2, ref)

# ---------------------------------------------------------------------------
# v1.7.0: Tensor-Core Tiled W4A16 GEMM (M > 16), W4A16SwiGLU & CLI --swiglu
# ---------------------------------------------------------------------------


def test_v170_exports_and_tiled_gemm_config():
    assert "W4A16SwiGLU" in w4.__all__
    assert "w4a16_gemm_tiled_triton" in w4.__all__
    assert "TILED_GEMM_MAX_M" in w4.__all__
    assert w4.TILED_GEMM_MAX_M >= 512

    c17 = w4.select_tiled_gemm_config(17, 4096, 4096, group_size=128)
    assert c17["BLOCK_M"] == 16 and c17["BLOCK_K"] == 64
    c32 = w4.select_tiled_gemm_config(32, 4096, 14336, group_size=128)
    assert c32["BLOCK_M"] == 32 and c32["BLOCK_N"] == 128 and c32["BLOCK_K"] == 64
    c64 = w4.select_tiled_gemm_config(64, 896, 4864, group_size=64)
    assert c64["BLOCK_M"] == 64 and c64["BLOCK_K"] == 64
    c32_g32 = w4.select_tiled_gemm_config(32, 512, 512, group_size=32)
    assert c32_g32["BLOCK_K"] == 32 and c32_g32["BLOCK_N"] == 64


def test_v170_w4a16_swiglu_from_gate_up_and_bias_cpu():
    torch.manual_seed(7)
    for dtype in (torch.float16, torch.bfloat16):
        for gate_bias, up_bias in ((False, False), (True, True), (True, False), (False, True)):
            g = torch.nn.Linear(256, 128, bias=gate_bias).to(dtype)
            u = torch.nn.Linear(256, 128, bias=up_bias).to(dtype)
            q_g = w4.W4A16Linear.from_linear(g, group_size=128)
            q_u = w4.W4A16Linear.from_linear(u, group_size=128)
            fused = w4.W4A16SwiGLU.from_gate_up(g, u, group_size=128)
            fused_from_q = w4.W4A16SwiGLU.from_gate_up(q_g, q_u, group_size=128)

            assert fused.qweight.shape == (256 // 8, 256)
            assert fused.scales.shape == (2, 256)
            assert fused.zeros.shape == (2, 256)
            assert (fused.bias is not None) == (gate_bias or up_bias)
            assert torch.equal(fused.qweight, fused_from_q.qweight)
            assert torch.equal(fused.scales, fused_from_q.scales)
            assert torch.equal(fused.zeros, fused_from_q.zeros)

            x = torch.randn(3, 4, 256, dtype=dtype)
            y_fused = fused(x)
            y_sep = torch.nn.functional.silu(q_g(x)) * q_u(x)
            assert y_fused.shape == (3, 4, 128)
            assert y_fused.dtype == dtype
            assert torch.allclose(y_fused.float(), y_sep.float(), atol=1e-2, rtol=1e-2)

    # Validation errors
    with pytest.raises(ValueError):
        w4.W4A16SwiGLU.from_gate_up(torch.nn.Linear(256, 128), torch.nn.Linear(256, 64), group_size=128)
    with pytest.raises(ValueError):
        w4.W4A16SwiGLU.from_gate_up(torch.nn.Linear(100, 64), torch.nn.Linear(100, 64), group_size=128)


def test_v170_quantize_model_fuse_swiglu_mock_mlp():
    class MockMLP(torch.nn.Module):
        def __init__(self, hidden=256, inter=512):
            super().__init__()
            self.gate_proj = torch.nn.Linear(hidden, inter, bias=False)
            self.up_proj = torch.nn.Linear(hidden, inter, bias=False)
            self.down_proj = torch.nn.Linear(inter, hidden, bias=False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MockMLP()
            self.lm_head = torch.nn.Linear(256, 128, bias=False)

        def forward(self, x):
            return self.lm_head(self.mlp(x))

    torch.manual_seed(11)
    m_base = MockModel().half()
    import copy
    m_unfused = copy.deepcopy(m_base)
    m_fused = copy.deepcopy(m_base)

    m_unfused, rep_u = w4.quantize_model_w4a16(m_unfused, group_size=128, fuse_swiglu=False)
    m_fused, rep_f = w4.quantize_model_w4a16(m_fused, group_size=128, fuse_swiglu=True)

    assert "n_fused_swiglu" not in rep_u
    assert rep_f["n_fused_swiglu"] == 1
    assert rep_f["fused_swiglu"] == ["mlp"]
    assert isinstance(m_fused.mlp.swiglu, w4.W4A16SwiGLU)
    assert isinstance(m_fused.mlp.down_proj, w4.W4A16Linear)
    assert isinstance(m_fused.lm_head, torch.nn.Linear)

    x = torch.randn(2, 5, 256, dtype=torch.float16)
    with torch.inference_mode():
        y_u = m_unfused(x)
        y_f = m_fused(x)
    assert torch.allclose(y_u.float(), y_f.float(), atol=2e-2, rtol=2e-2)


def test_v170_bench_cli_mode_and_swiglu():
    import w4a16_bench as bench

    p = bench.build_arg_parser()
    assert p.parse_args([]).swiglu is False
    assert p.parse_args(["--swiglu", "--batch", "1,4,8,16,32,64"]).swiglu is True
    assert bench.resolve_kernel_mode(1) == "gemv1"
    assert bench.resolve_kernel_mode(8) == "dot"
    assert bench.resolve_kernel_mode(16) == "dot"
    assert bench.resolve_kernel_mode(32) == "tiled_gemm"
    assert bench.resolve_kernel_mode(128) == "tiled_gemm"
    assert bench.resolve_kernel_mode(1024) == "dequant_cublas"

    md = bench.format_markdown_table([{
        "gpu": "RTX 4060", "dtype": "fp16", "name": "gate_up", "K": 4096, "N": 14336,
        "M": 64, "mode": "tiled_gemm", "split_k": 1,
        "w4a16_us": 420.0, "effective_gb_s": 80.0, "eager_us": 500.0, "speedup_vs_eager": 1.19,
    }])
    assert "| Mode |" in md and "| tiled_gemm |" in md

    sw_md = bench.format_swiglu_markdown_table([{
        "gpu": "RTX 4060", "dtype": "fp16", "preset": "llama8b", "K": 4096, "N_inter": 14336,
        "M": 1, "mode": "gemv1", "fused_us": 260.0, "separate_us": 310.0,
        "speedup_vs_separate": 1.19, "eager_us": 850.0, "speedup_vs_eager": 3.27,
    }])
    assert "| Fused SwiGLU (us) |" in sw_md and "| 1.19x |" in sw_md




# ---------------------------------------------------------------------------
# v1.8.0: W4A16QKV, triton_rms_norm, W4A16RMSNorm, fuse_qkv, fuse_rmsnorm, CLI
# ---------------------------------------------------------------------------


def test_v180_version():
    assert w4.__version__ == "2.10.0"
    assert "W4A16QKV" in w4.__all__
    assert "W4A16RMSNorm" in w4.__all__
    assert "triton_rms_norm" in w4.__all__


def test_w4a16_qkv_gqa_and_bias_parity():
    torch.manual_seed(1801)
    K, q_dim, k_dim, v_dim = 256, 256, 64, 64
    q_lin = nn.Linear(K, q_dim, bias=True).half()
    k_lin = nn.Linear(K, k_dim, bias=True).half()
    v_lin = nn.Linear(K, v_dim, bias=True).half()
    q_sep = w4.W4A16Linear.from_linear(q_lin, group_size=64)
    k_sep = w4.W4A16Linear.from_linear(k_lin, group_size=64)
    v_sep = w4.W4A16Linear.from_linear(v_lin, group_size=64)
    qkv_from_dense = w4.W4A16QKV.from_linears(q_lin, k_lin, v_lin, group_size=64)
    qkv_from_w4 = w4.W4A16QKV.from_linears(q_sep, k_sep, v_sep, group_size=64)
    assert torch.equal(qkv_from_dense.qweight, qkv_from_w4.qweight)
    assert torch.equal(qkv_from_dense.bias, qkv_from_w4.bias)
    x = torch.randn(2, 3, K, dtype=torch.float16)
    qf, kf, vf = qkv_from_dense(x)
    assert qf.shape == (2, 3, q_dim) and kf.shape == (2, 3, k_dim) and vf.shape == (2, 3, v_dim)
    assert torch.allclose(qf.float(), q_sep(x).float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(kf.float(), k_sep(x).float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(vf.float(), v_sep(x).float(), atol=1e-3, rtol=1e-3)
    assert "q_dim=256" in repr(qkv_from_dense)


def test_w4a16_qkv_partial_bias_and_validation():
    torch.manual_seed(1802)
    q_lin = nn.Linear(128, 128, bias=True).half()
    k_lin = nn.Linear(128, 64, bias=False).half()
    v_lin = nn.Linear(128, 64, bias=True).half()
    qkv = w4.W4A16QKV.from_linears(q_lin, k_lin, v_lin, group_size=64)
    assert qkv.bias is not None and qkv.bias.shape == (256,)
    assert torch.all(qkv.bias[128:192] == 0)
    with pytest.raises(ValueError):
        w4.W4A16QKV.from_linears(nn.Linear(128, 64), nn.Linear(64, 64), nn.Linear(128, 64), group_size=64)
    with pytest.raises(TypeError):
        w4.W4A16QKV.from_linears(q_lin, w4.W4A16Linear.from_linear(k_lin, 64), v_lin, group_size=64)


def test_quantize_model_fuse_qkv_and_rmsnorm_and_checkpoint(tmp_path):
    class FakeQwen2RMSNorm(nn.Module):
        def __init__(self, h, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(h, dtype=torch.float16))
            self.variance_epsilon = eps
        def forward(self, x):
            return w4._rms_norm_ref(x, self.weight, self.variance_epsilon)

    class FakeGemmaRMSNorm(nn.Module):
        def __init__(self, h, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(h, dtype=torch.float16))
            self.eps = eps
        def forward(self, x):
            return x * (1 + self.weight)

    class FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(128, 128, bias=True).half()
            self.k_proj = nn.Linear(128, 64, bias=True).half()
            self.v_proj = nn.Linear(128, 64, bias=True).half()
            self.o_proj = nn.Linear(128, 128, bias=False).half()
        def forward(self, x):
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            return self.o_proj(q) + k.sum(dim=-1, keepdim=True) * 0.0 + v.sum(dim=-1, keepdim=True) * 0.0

    class ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = FakeQwen2RMSNorm(128, eps=1e-5)
            self.gemma_norm = FakeGemmaRMSNorm(128)
            self.self_attn = FakeAttn()
        def forward(self, x):
            return self.self_attn(self.input_layernorm(x))

    torch.manual_seed(1803)
    m_base = ToyBlock()
    import copy
    m_fused = copy.deepcopy(m_base)
    m_reload = copy.deepcopy(m_base)
    w4.quantize_model_w4a16(m_base, group_size=64)
    _, rep = w4.quantize_model_w4a16(m_fused, group_size=64, fuse_qkv=True, fuse_rmsnorm=True)
    assert rep["n_fused_qkv"] == 1 and rep["n_fused_rmsnorm"] == 1
    assert isinstance(m_fused.self_attn.qkv_proj, w4.W4A16QKV)
    assert isinstance(m_fused.input_layernorm, w4.W4A16RMSNorm)
    assert isinstance(m_fused.gemma_norm, FakeGemmaRMSNorm)
    assert w4.module_weight_bytes(m_fused) == w4.module_weight_bytes(m_base)

    x = torch.randn(2, 4, 128, dtype=torch.float16)
    y_base = m_base(x)
    y_fused = m_fused(x)
    assert torch.allclose(y_fused.float(), y_base.float(), atol=1e-3, rtol=1e-3)
    # Standalone proxy fallback when k_proj or v_proj is called without q_proj first
    k_standalone = m_fused.self_attn.k_proj(x)
    assert torch.allclose(k_standalone.float(), m_base.self_attn.k_proj(x).float(), atol=1e-3, rtol=1e-3)

    # Checkpoint save & reload with W4A16QKV
    ckpt_dir = tmp_path / "qkv_ckpt"
    manifest = w4.save_w4a16_checkpoint(m_fused, str(ckpt_dir))
    assert "self_attn.qkv_proj" in manifest["fused_qkv_modules"]
    w4.load_w4a16_checkpoint(m_reload, str(ckpt_dir))
    assert isinstance(m_reload.self_attn.qkv_proj, w4.W4A16QKV)
    assert torch.allclose(m_reload(x).float(), y_fused.float(), atol=1e-4, rtol=1e-4)


def test_triton_rms_norm_cpu_dtypes_and_empty():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        x = torch.randn(3, 5, 192, dtype=dtype)
        w = torch.randn(192, dtype=dtype)
        y = w4.triton_rms_norm(x, w, eps=1e-6)
        ref = w4._rms_norm_ref(x, w, eps=1e-6)
        assert y.dtype == dtype and y.shape == x.shape
        assert torch.allclose(y.float(), ref.float(), atol=1e-5, rtol=1e-5)
    empty = torch.empty(0, 192, dtype=torch.float16)
    assert w4.triton_rms_norm(empty, torch.ones(192, dtype=torch.float16)).shape == (0, 192)


def test_bench_v180_qkv_and_rmsnorm_cli():
    import w4a16_bench as B
    args = B.build_arg_parser().parse_args(["--preset", "qwen0.5b", "--qkv", "--rmsnorm"])
    assert args.qkv is True and args.rmsnorm is True
    qkv_md = B.format_qkv_markdown_table([{
        "gpu": "RTX 4060", "dtype": "fp16", "preset": "qwen0.5b",
        "K": 896, "q_dim": 896, "k_dim": 128, "v_dim": 128, "bias": True,
        "M": 1, "mode": "gemv1", "fused_us": 25.0, "separate_us": 50.0,
        "speedup_vs_separate": 2.0, "eager_us": 60.0, "speedup_vs_eager": 2.4,
    }])
    assert "| Fused QKV (us) |" in qkv_md and "| 2.00x |" in qkv_md
    rms_md = B.format_rmsnorm_markdown_table([{
        "gpu": "RTX 4060", "dtype": "fp16", "preset": "qwen0.5b",
        "H": 896, "M": 1, "triton_us": 8.0, "pytorch_us": 24.0, "speedup_vs_pytorch": 3.0,
    }])
    assert "| Triton RMSNorm (us) |" in rms_md and "| 3.00x |" in rms_md
    rep = B.build_json_report({"gpu": "RTX 4060"}, [], qkv_rows=[{"M": 1}], rmsnorm_rows=[{"M": 1}])
    assert "qkv_results" in rep and "rmsnorm_results" in rep


def test_triton_rotary_emb_cpu_dtypes_gqa_and_empty():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for b, hq, hkv, s, d in [(1, 14, 2, 1, 64), (2, 8, 2, 5, 128)]:
            q = torch.randn(b, hq, s, d, dtype=dtype)
            k = torch.randn(b, hkv, s, d, dtype=dtype)
            for cos_shape in [(b, s, d), (1, s, d), (s, d)]:
                cos = torch.randn(*cos_shape, dtype=dtype)
                sin = torch.randn(*cos_shape, dtype=dtype)
                q_out, k_out = w4.triton_rotary_emb(q, k, cos, sin)
                q_ref, k_ref = w4._rotary_emb_ref(q, k, cos, sin)
                assert q_out.shape == q.shape and k_out.shape == k.shape
                assert q_out.dtype == dtype and k_out.dtype == dtype
                assert torch.allclose(q_out.float(), q_ref.float(), atol=1e-4, rtol=1e-4)
                assert torch.allclose(k_out.float(), k_ref.float(), atol=1e-4, rtol=1e-4)
    q_empty = torch.empty(1, 4, 0, 64, dtype=torch.float16)
    k_empty = torch.empty(1, 2, 0, 64, dtype=torch.float16)
    c_empty = torch.empty(1, 0, 64, dtype=torch.float16)
    qo, ko = w4.triton_rotary_emb(q_empty, k_empty, c_empty, c_empty)
    assert qo.shape == q_empty.shape and ko.shape == k_empty.shape


def test_triton_add_rms_norm_cpu_dtypes_and_empty():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        x = torch.randn(2, 5, 192, dtype=dtype)
        res = torch.randn(2, 5, 192, dtype=dtype)
        w = torch.randn(192, dtype=dtype)
        normed, updated = w4.triton_add_rms_norm(x, res, w, eps=1e-6)
        n_ref, u_ref = w4._add_rms_norm_ref(x, res, w, eps=1e-6)
        assert normed.shape == x.shape and updated.shape == x.shape
        assert normed.dtype == dtype and updated.dtype == dtype
        assert torch.allclose(updated.float(), u_ref.float(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(normed.float(), n_ref.float(), atol=1e-5, rtol=1e-5)
    empty = torch.empty(0, 192, dtype=torch.float16)
    ne, ue = w4.triton_add_rms_norm(empty, empty, torch.ones(192, dtype=torch.float16))
    assert ne.shape == (0, 192) and ue.shape == (0, 192)


def test_quantize_model_fuse_rope_residual_rmsnorm_and_fuse_all(tmp_path):
    import copy

    def _ref_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        return w4._rotary_emb_ref(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    globals()["apply_rotary_pos_emb"] = _ref_rope
    try:
        class FakeQwen2RMSNorm(torch.nn.Module):
            def __init__(self, dim, eps=1e-6):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(dim, dtype=torch.float16))
                self.variance_epsilon = eps

            def forward(self, x):
                return w4._rms_norm_ref(x, self.weight, self.variance_epsilon)

        class FakeQwen2Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head_dim = 32
                self.q_proj = torch.nn.Linear(128, 128, bias=True, dtype=torch.float16)
                self.k_proj = torch.nn.Linear(128, 64, bias=True, dtype=torch.float16)
                self.v_proj = torch.nn.Linear(128, 64, bias=True, dtype=torch.float16)
                self.o_proj = torch.nn.Linear(128, 128, bias=False, dtype=torch.float16)

            def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                b, s, _ = hidden_states.shape
                q = self.q_proj(hidden_states).view(b, s, 4, self.head_dim).transpose(1, 2)
                k = self.k_proj(hidden_states).view(b, s, 2, self.head_dim).transpose(1, 2)
                v = self.v_proj(hidden_states).view(b, s, 2, self.head_dim).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k_rep = k.repeat_interleave(2, dim=1)
                v_rep = v.repeat_interleave(2, dim=1)
                out = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep)
                out = out.transpose(1, 2).contiguous().view(b, s, 128)
                return self.o_proj(out), None

        class FakeQwen2MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = torch.nn.Linear(128, 256, bias=False, dtype=torch.float16)
                self.up_proj = torch.nn.Linear(128, 256, bias=False, dtype=torch.float16)
                self.down_proj = torch.nn.Linear(256, 128, bias=False, dtype=torch.float16)
                self.act_fn = torch.nn.SiLU()

            def forward(self, x):
                return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        class FakeQwen2DecoderLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = FakeQwen2RMSNorm(128)
                self.self_attn = FakeQwen2Attention()
                self.post_attention_layernorm = FakeQwen2RMSNorm(128)
                self.mlp = FakeQwen2MLP()

            def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None,
                        use_cache=False, position_embeddings=None, **kwargs):
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
                hidden_states, _ = self.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
                hidden_states = residual + hidden_states
                residual = hidden_states
                hidden_states = self.post_attention_layernorm(hidden_states)
                hidden_states = self.mlp(hidden_states)
                hidden_states = residual + hidden_states
                return hidden_states

        torch.manual_seed(1901)
        m_base = FakeQwen2DecoderLayer()
        m_all = copy.deepcopy(m_base)
        w4.quantize_model_w4a16(m_base, group_size=64)
        _, rep = w4.quantize_model_w4a16(m_all, group_size=64, fuse_all=True)

        assert rep["n_fused_swiglu"] == 1
        assert rep["n_fused_qkv"] == 1
        assert rep["n_fused_rmsnorm"] == 2
        assert rep["n_fused_rope"] == 1
        assert rep["n_fused_residual_rmsnorm"] == 1
        assert getattr(m_all.self_attn, "_w4a16_fused_rope", False) is True
        assert getattr(m_all, "_w4a16_fused_residual_rmsnorm", False) is True
        assert getattr(m_base.self_attn, "_w4a16_fused_rope", False) is False
        assert w4.module_weight_bytes(m_all) == w4.module_weight_bytes(m_base)

        x = torch.randn(2, 4, 128, dtype=torch.float16)
        cos = torch.randn(1, 4, 32, dtype=torch.float16)
        sin = torch.randn(1, 4, 32, dtype=torch.float16)
        y_base = m_base(x, position_embeddings=(cos, sin))
        y_all = m_all(x, position_embeddings=(cos, sin))
        assert torch.allclose(y_all.float(), y_base.float(), atol=2e-3, rtol=2e-3)
    finally:
        globals().pop("apply_rotary_pos_emb", None)


def test_bench_v190_rope_and_add_rmsnorm_cli():
    import w4a16_bench as B
    args = B.build_arg_parser().parse_args(["--preset", "qwen0.5b", "--rope", "--add-rmsnorm"])
    assert args.rope is True and args.add_rmsnorm is True
    rope_md = B.format_rope_markdown_table([{
        "gpu": "RTX 4060", "dtype": "fp16", "preset": "qwen0.5b",
        "H_q": 14, "H_kv": 2, "D": 64, "S": 1,
        "triton_us": 9.0, "pytorch_us": 45.0, "speedup_vs_pytorch": 5.0,
    }])
    assert "| Triton RoPE (us) |" in rope_md and "| 5.00x |" in rope_md
    add_md = B.format_add_rmsnorm_markdown_table([{
        "gpu": "RTX 4060", "dtype": "fp16", "preset": "qwen0.5b",
        "H": 896, "M": 1, "triton_us": 8.5, "pytorch_us": 34.0, "speedup_vs_pytorch": 4.0,
    }])
    assert "| Triton Add+RMSNorm (us) |" in add_md and "| 4.00x |" in add_md
    rep = B.build_json_report(
        {"gpu": "RTX 4060"}, [], rope_rows=[{"S": 1}], add_rmsnorm_rows=[{"M": 1}],
    )
    assert "rope_results" in rep and "add_rmsnorm_results" in rep


def test_triton_flash_decode_attn_cpu_gqa_and_variable_lens():
    torch.manual_seed(2001)
    for (B, H_q, H_kv, max_len, D) in [(1, 14, 2, 64, 64), (3, 32, 8, 96, 128)]:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            q4 = torch.randn(B, H_q, 1, D, dtype=dtype)
            k_cache = torch.randn(B, H_kv, max_len, D, dtype=dtype)
            v_cache = torch.randn(B, H_kv, max_len, D, dtype=dtype)
            lens = torch.tensor([min(max_len, 1 + 17 * (i + 1)) for i in range(B)], dtype=torch.int32)
            out4 = w4.triton_flash_decode_attn(q4, k_cache, v_cache, lens)
            ref4 = w4._flash_decode_attn_ref(q4, k_cache, v_cache, lens)
            assert out4.shape == q4.shape and out4.dtype == dtype
            assert torch.allclose(out4.float(), ref4.float(), atol=1e-4, rtol=1e-4)

            q3 = q4.squeeze(2)
            out3 = w4.triton_flash_decode_attn(q3, k_cache, v_cache, lens)
            assert out3.shape == q3.shape and out3.dtype == dtype
            assert torch.allclose(out3.float(), out4.squeeze(2).float(), atol=1e-5, rtol=1e-5)

            out_s = w4.triton_flash_decode_attn(q4, k_cache, v_cache, lens, sm_scale=0.25)
            ref_s = w4._flash_decode_attn_ref(q4, k_cache, v_cache, lens, sm_scale=0.25)
            assert torch.allclose(out_s.float(), ref_s.float(), atol=1e-4, rtol=1e-4)


def test_triton_flash_decode_attn_edge_cases_and_validation():
    torch.manual_seed(2002)
    q = torch.randn(2, 8, 1, 64, dtype=torch.float32)
    k = torch.randn(2, 2, 32, 64, dtype=torch.float32)
    v = torch.randn(2, 2, 32, 64, dtype=torch.float32)
    lens = torch.tensor([1, 1], dtype=torch.int32)
    out = w4.triton_flash_decode_attn(q, k, v, lens)
    v_expected = v[:, :, 0:1, :].repeat_interleave(4, dim=1)
    assert torch.allclose(out, v_expected, atol=1e-5, rtol=1e-5)

    lens_full = torch.tensor([32, 32], dtype=torch.int64)
    out_full = w4.triton_flash_decode_attn(q, k, v, lens_full)
    ref_full = w4._flash_decode_attn_ref(q, k, v, lens_full)
    assert torch.allclose(out_full, ref_full, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):
        w4.triton_flash_decode_attn(torch.randn(2, 8, 2, 64), k, v, lens)
    with pytest.raises(ValueError):
        w4.triton_flash_decode_attn(torch.randn(2, 7, 1, 64), k, v, lens)


def test_bench_v200_flash_decode_cli():
    import w4a16_bench as B
    args = B.build_arg_parser().parse_args(
        ["--preset", "llama8b", "--flash-decode", "--seq-lens", "128,512,2048"]
    )
    assert args.flash_decode is True
    assert B.parse_seq_lens(args.seq_lens) == [128, 512, 2048]
    with pytest.raises(ValueError):
        B.parse_seq_lens("0,128")
    md = B.format_flash_decode_markdown_table([{
        "gpu": "RTX 4060", "dtype": "fp16", "preset": "llama8b",
        "H_q": 32, "H_kv": 8, "D": 128, "B": 1, "L": 1024,
        "triton_us": 25.0, "pytorch_us": 125.0, "speedup_vs_pytorch": 5.0,
    }])
    assert "| Triton Flash-Decode (us) |" in md and "| 32/8/128 |" in md and "| 5.00x |" in md
    rep = B.build_json_report({"gpu": "RTX 4060"}, [], flash_decode_rows=[{"L": 1024}])
    assert "flash_decode_results" in rep


def test_serve_v200_fuse_all_cli():
    import w4a16_serve as S
    args_off = S.build_arg_parser().parse_args(["--model", "Qwen/Qwen2.5-0.5B-Instruct"])
    assert args_off.fuse_all is False
    args_on = S.build_arg_parser().parse_args(["--model", "Qwen/Qwen2.5-0.5B-Instruct", "--fuse-all"])
    assert args_on.fuse_all is True


def test_quantize_model_v200_fuse_flash_decode_flag():
    class TinyCfg:
        _attn_implementation = "sdpa"

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = TinyCfg()
            self.fc = torch.nn.Linear(64, 64, bias=False)

    m = TinyModel()
    _, rep = w4.quantize_model_w4a16(m, group_size=64, fuse_flash_decode=True)
    assert "fused_flash_decode" in rep
    if rep["fused_flash_decode"]:
        assert m.config._attn_implementation == "w4a16_flash_decode"


# ---------------------------------------------------------------------------
# v2.1.0: Native on-the-fly INT8 KV Flash-Decode, batched B>1 masked Flash-Decode,
# and w4a16-bench --int8-flash-decode
# ---------------------------------------------------------------------------


def test_v210_int8_flash_decode_cpu_symmetric_and_asymmetric():
    torch.manual_seed(210)
    B, H_q, H_kv, max_len, D = 2, 8, 2, 32, 64
    q = torch.randn((B, H_q, 1, D), dtype=torch.float32)
    k_fp = torch.randn((B, H_kv, max_len, D), dtype=torch.float32)
    v_fp = torch.randn((B, H_kv, max_len, D), dtype=torch.float32)
    lens = torch.tensor([11, 25], dtype=torch.int32)

    # Symmetric int8 (G=1)
    ks = (k_fp.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    vs = (v_fp.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    kq = torch.round(k_fp / ks).clamp(-127, 127).to(torch.int8)
    vq = torch.round(v_fp / vs).clamp(-127, 127).to(torch.int8)

    out_sym = w4.triton_int8_flash_decode_attn(q, kq, vq, ks, vs, lens)
    ref_sym = w4._flash_decode_attn_ref(q, kq.float() * ks, vq.float() * vs, lens)
    assert out_sym.shape == q.shape
    assert torch.allclose(out_sym, ref_sym, atol=1e-5, rtol=1e-5)

    # 3D query [B, H_q, D]
    out_3d = w4.triton_int8_flash_decode_attn(q.squeeze(2), kq, vq, ks, vs, lens)
    assert out_3d.shape == (B, H_q, D)
    assert torch.allclose(out_3d, ref_sym.squeeze(2), atol=1e-5, rtol=1e-5)

    # Asymmetric uint8 with grouped head-dim (G=2, group_size=32)
    G = 2
    GD = D // G
    kg = k_fp.view(B, H_kv, max_len, G, GD)
    vg = v_fp.view(B, H_kv, max_len, G, GD)
    kmin, kmax = kg.amin(dim=-1), kg.amax(dim=-1)
    vmin, vmax = vg.amin(dim=-1), vg.amax(dim=-1)
    ks_g = ((kmax - kmin) / 255.0).clamp_min(1e-6)
    vs_g = ((vmax - vmin) / 255.0).clamp_min(1e-6)
    kz_g, vz_g = kmin, vmin
    ku8 = torch.round((kg - kz_g.unsqueeze(-1)) / ks_g.unsqueeze(-1)).clamp(0, 255).to(torch.uint8).view(B, H_kv, max_len, D)
    vu8 = torch.round((vg - vz_g.unsqueeze(-1)) / vs_g.unsqueeze(-1)).clamp(0, 255).to(torch.uint8).view(B, H_kv, max_len, D)

    out_asym = w4.triton_int8_flash_decode_attn(q, ku8, vu8, ks_g, vs_g, lens, k_zero=kz_g, v_zero=vz_g)
    ref_asym = w4._int8_flash_decode_attn_ref(q, ku8, vu8, ks_g, vs_g, lens, k_zero=kz_g, v_zero=vz_g)
    assert torch.allclose(out_asym, ref_asym, atol=1e-5, rtol=1e-5)


def test_v210_flash_decode_batched_additive_mask_cpu():
    torch.manual_seed(211)
    B, H_q, H_kv, max_len, D = 3, 6, 2, 24, 32
    q = torch.randn((B, H_q, 1, D), dtype=torch.float32)
    k = torch.randn((B, H_kv, max_len, D), dtype=torch.float32)
    v = torch.randn((B, H_kv, max_len, D), dtype=torch.float32)
    lens = torch.tensor([16, 16, 16], dtype=torch.int32)
    # Slot 0: left-padded [0, 4) masked; Slot 1: hole [6, 12) masked; Slot 2: all [0, 16) valid
    mask = torch.full((B, 1, 1, max_len), -65504.0, dtype=torch.float32)
    mask[0, 0, 0, 4:16] = 0.0
    mask[1, 0, 0, :6] = 0.0
    mask[1, 0, 0, 12:16] = 0.0
    mask[2, 0, 0, :16] = 0.0

    out = w4.triton_flash_decode_attn(q, k, v, lens, attn_mask=mask)
    # Compare against explicit SDPA with repeat_kv
    k_rep = k.repeat_interleave(H_q // H_kv, dim=1)
    v_rep = v.repeat_interleave(H_q // H_kv, dim=1)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Same with symmetric int8 KV + additive mask
    ks = (k.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    vs = (v.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-6)
    kq = torch.round(k / ks).clamp(-127, 127).to(torch.int8)
    vq = torch.round(v / vs).clamp(-127, 127).to(torch.int8)
    out_i8 = w4.triton_int8_flash_decode_attn(q, kq, vq, ks, vs, lens, attn_mask=mask)
    ref_i8 = torch.nn.functional.scaled_dot_product_attention(
        q,
        (kq.float() * ks).repeat_interleave(H_q // H_kv, dim=1),
        (vq.float() * vs).repeat_interleave(H_q // H_kv, dim=1),
        attn_mask=mask,
    )
    assert torch.allclose(out_i8, ref_i8, atol=1e-5, rtol=1e-5)


def test_v210_int8_static_cache_native_decode_flag():
    cache = w4.Int8StaticCache(num_hidden_layers=2, max_cache_len=16, quant_mode="asymmetric")
    k0 = torch.randn((1, 2, 4, 32), dtype=torch.float16)
    v0 = torch.randn((1, 2, 4, 32), dtype=torch.float16)
    # Prefill returns fp16 dequantized tensors even if native decode is disabled
    ko, vo = cache.update(k0, v0, 0, {"cache_position": torch.arange(4)})
    assert ko.dtype == torch.float16 and vo.dtype == torch.float16

    # Native decode enabled + kv_length == 1 returns raw uint8 tensors without dequant
    cache.set_native_int8_decode(True)
    k1 = torch.randn((1, 2, 1, 32), dtype=torch.float16)
    v1 = torch.randn((1, 2, 1, 32), dtype=torch.float16)
    ko1, vo1 = cache.update(k1, v1, 0, {"cache_position": torch.tensor([4])})
    assert ko1.dtype == torch.uint8 and vo1.dtype == torch.uint8
    assert ko1.data_ptr() == cache.layers[0].keys_int8.data_ptr()
    assert vo1.data_ptr() == cache.layers[0].values_int8.data_ptr()

    # Disabling restores fp16 dequant output
    cache.set_native_int8_decode(False)
    ko2, vo2 = cache.update(k1, v1, 0, {"cache_position": torch.tensor([5])})
    assert ko2.dtype == torch.float16 and vo2.dtype == torch.float16


def test_v210_int8_flash_decode_validation_and_bench_cli():
    q = torch.randn((1, 4, 1, 32), dtype=torch.float32)
    k_i8 = torch.zeros((1, 2, 16, 32), dtype=torch.int8)
    v_i8 = torch.zeros((1, 2, 16, 32), dtype=torch.int8)
    ks = torch.ones((1, 2, 16, 1), dtype=torch.float32)
    vs = torch.ones((1, 2, 16, 1), dtype=torch.float32)
    lens = torch.tensor([4], dtype=torch.int32)
    with pytest.raises(ValueError):
        w4.triton_int8_flash_decode_attn(q, k_i8, v_i8, ks, vs, lens, k_zero=ks, v_zero=None)
    with pytest.raises(ValueError):
        w4.triton_int8_flash_decode_attn(q, k_i8.float(), v_i8.float(), ks, vs, lens)

    import w4a16_bench as bench
    args = bench.build_arg_parser().parse_args(["--int8-flash-decode", "--seq-lens", "128,512"])
    assert args.int8_flash_decode is True
    rows = [{
        "preset": "qwen0.5b", "H_q": 14, "H_kv": 2, "D": 64, "B": 1, "L": 512,
        "triton_us": 18.2, "pytorch_us": 195.4, "speedup_vs_pytorch": 10.74, "kv_vram_savings_pct": 46.88,
    }]
    md = bench.format_int8_flash_decode_markdown_table(rows)
    assert "INT8 Flash-Decode (us)" in md and "46.9%" in md and "10.74x" in md
    rep = bench.build_json_report({"gpu": "test"}, [], int8_flash_decode_rows=rows)
    assert "int8_flash_decode_results" in rep and len(rep["int8_flash_decode_results"]) == 1


# ---------------------------------------------------------------------------
# v2.2.0: Packed INT4 StaticCache, Native INT4 Flash-Decode, CLI integration
# ---------------------------------------------------------------------------


def test_v220_version_and_exports():
    assert w4.__version__ == "2.10.0"
    assert hasattr(w4, "Int4StaticLayer")
    assert hasattr(w4, "Int4StaticCache")
    assert hasattr(w4, "Int4StaticKVCache")
    assert hasattr(w4, "triton_int4_flash_decode_attn")
    for name in ("Int4StaticLayer", "Int4StaticCache", "triton_int4_flash_decode_attn"):
        assert name in w4.__all__


def test_v220_int4_static_cache_cpu_api_and_vram_savings():
    for quant_mode in ("asymmetric", "symmetric"):
        for group_size in (None, 32):
            cache = w4.Int4StaticCache(
                num_hidden_layers=2,
                max_cache_len=16,
                quant_mode=quant_mode,
                group_size=group_size,
            )
            k0 = torch.randn((2, 2, 4, 64), dtype=torch.float16)
            v0 = torch.randn((2, 2, 4, 64), dtype=torch.float16)
            pos0 = torch.arange(4, dtype=torch.long)
            k_out, v_out = cache.update(k0, v0, layer_idx=0, cache_kwargs={"cache_position": pos0})
            assert k_out.shape == (2, 2, 16, 64)
            assert v_out.shape == (2, 2, 16, 64)
            assert int(cache.get_seq_length(0)) == 4

            # Check packed shape & VRAM savings (68.75% - 75.0% vs FP16)
            layer0 = cache.layers[0]
            assert layer0.keys_int4.shape == (2, 2, 16, 32)
            assert layer0.keys_int4.dtype == torch.uint8
            saved = 1.0 - (layer0.memory_bytes() / layer0.fp16_equivalent_bytes())
            assert 0.68 <= saved <= 0.76, f"unexpected INT4 KV savings: {saved:.4f}"

            # Native INT4 decode flag returns packed uint8 for T=1
            cache.set_native_int4_decode(True)
            k1 = torch.randn((2, 2, 1, 64), dtype=torch.float16)
            v1 = torch.randn((2, 2, 1, 64), dtype=torch.float16)
            k_nat, v_nat = cache.update(
                k1, v1, layer_idx=0, cache_kwargs={"cache_position": torch.tensor([4], dtype=torch.long)}
            )
            assert k_nat.dtype == torch.uint8 and k_nat.shape == (2, 2, 16, 32)
            assert v_nat.dtype == torch.uint8 and v_nat.shape == (2, 2, 16, 32)
            assert int(cache.get_seq_length(0)) == 5

            # Rewind & reset
            w4.rewind_static_cache(cache, 3, zero_from=3)
            assert int(cache.get_seq_length(0)) == 3
            assert int(layer0.keys_int4[:, :, 3:, :].abs().sum().item()) == 0
            cache.reset()
            assert int(cache.get_seq_length(0)) == 0
            assert int(layer0.keys_int4.abs().sum().item()) == 0


def test_v220_int4_flash_decode_cpu_parity_gqa_and_mask():
    torch.manual_seed(220)
    B, H_q, H_kv, max_len, D = 2, 8, 2, 16, 64
    q = torch.randn((B, H_q, 1, D), dtype=torch.float32)
    k_fp = torch.randn((B, H_kv, max_len, D), dtype=torch.float32)
    v_fp = torch.randn((B, H_kv, max_len, D), dtype=torch.float32)
    lens = torch.tensor([7, 13], dtype=torch.int32)

    for quant_mode in ("asymmetric", "symmetric"):
        for num_groups in (1, 2):
            kp, ks, kz = w4._quantize_kv_int4(k_fp, num_groups=num_groups, quant_mode=quant_mode)
            vp, vs, vz = w4._quantize_kv_int4(v_fp, num_groups=num_groups, quant_mode=quant_mode)
            out4 = w4.triton_int4_flash_decode_attn(
                q, kp, vp, ks, vs, lens, k_zero=kz, v_zero=vz
            )
            out3 = w4.triton_int4_flash_decode_attn(
                q.squeeze(2), kp, vp, ks, vs, lens, k_zero=kz, v_zero=vz
            )
            assert out4.shape == (B, H_q, 1, D)
            assert out3.shape == (B, H_q, D)
            assert torch.allclose(out4.squeeze(2), out3, atol=1e-6, rtol=1e-6)

            # Verify against manual dequant + _flash_decode_attn_ref
            if quant_mode == "asymmetric":
                kd = w4._dequant_kv_int4_asym(kp, ks, kz)
                vd = w4._dequant_kv_int4_asym(vp, vs, vz)
            else:
                kd = w4._dequant_kv_int4_sym(kp, ks)
                vd = w4._dequant_kv_int4_sym(vp, vs)
            ref = w4._flash_decode_attn_ref(q, kd, vd, lens)
            assert torch.allclose(out4, ref, atol=1e-6, rtol=1e-6)

            # Masked batched decode (left-padded slot 0)
            mask = torch.zeros((B, 1, 1, max_len), dtype=torch.float32)
            mask[0, :, :, :3] = -1e9
            out_m = w4.triton_int4_flash_decode_attn(
                q, kp, vp, ks, vs, lens, k_zero=kz, v_zero=vz, attn_mask=mask
            )
            ref_m = w4._flash_decode_attn_ref(q, kd, vd, lens, attn_mask=mask)
            assert torch.allclose(out_m, ref_m, atol=1e-6, rtol=1e-6)


def test_v220_int4_flash_decode_validation():
    q = torch.randn((1, 4, 1, 64), dtype=torch.float32)
    kp = torch.zeros((1, 2, 8, 32), dtype=torch.uint8)
    ks = torch.ones((1, 2, 8, 1), dtype=torch.float32)
    lens = torch.tensor([4], dtype=torch.int32)
    with pytest.raises(ValueError, match="uint8"):
        w4.triton_int4_flash_decode_attn(q, kp.to(torch.int8), kp.to(torch.int8), ks, ks, lens)
    with pytest.raises(ValueError, match="shape mismatch"):
        w4.triton_int4_flash_decode_attn(q, torch.zeros((1, 2, 8, 16), dtype=torch.uint8), kp, ks, ks, lens)
    with pytest.raises(ValueError, match="both be provided"):
        w4.triton_int4_flash_decode_attn(q, kp, kp, ks, ks, lens, k_zero=ks, v_zero=None)


def test_v220_serve_and_bench_int4_cli():
    import w4a16_bench
    import w4a16_serve
    serve_args = w4a16_serve.build_arg_parser().parse_args(["--model", "m", "--kv-cache-dtype", "int4"])
    assert serve_args.kv_cache_dtype == "int4"

    bench_args = w4a16_bench.build_arg_parser().parse_args(["--int4-flash-decode"])
    assert bench_args.int4_flash_decode is True

    sample_rows = [
        {
            "preset": "qwen0.5b",
            "H_q": 14,
            "H_kv": 2,
            "D": 64,
            "B": 1,
            "L": 2048,
            "triton_us": 25.0,
            "pytorch_us": 400.0,
            "speedup_vs_pytorch": 16.0,
            "kv_vram_savings_pct": 71.88,
        }
    ]
    md = w4a16_bench.format_int4_flash_decode_markdown_table(sample_rows)
    assert "INT4 Flash-Decode (us)" in md and "71.9%" in md and "16.00x" in md
    rep = w4a16_bench.build_json_report({"gpu": "test"}, [], int4_flash_decode_rows=sample_rows)
    assert "int4_flash_decode_results" in rep and len(rep["int4_flash_decode_results"]) == 1


# ===========================================================================
# v2.3.0: Pure-Triton Zero-Copy GQA PagedAttention & PagedKVCache (CPU)
# ===========================================================================

def test_v230_paged_decode_attn_cpu_gqa_and_shuffled_blocks():
    torch.manual_seed(2301)
    B, H_q, H_kv, D, block_size = 3, 8, 2, 64, 16
    seq_lens = torch.tensor([17, 48, 35], dtype=torch.int32)
    max_blocks = 4
    num_blocks = 20

    q = torch.randn((B, H_q, 1, D), dtype=torch.float32)
    k_pool = torch.randn((num_blocks, H_kv, block_size, D), dtype=torch.float32)
    v_pool = torch.randn((num_blocks, H_kv, block_size, D), dtype=torch.float32)
    # Non-contiguous shuffled physical block IDs + shared prefix block 7 across all 3 sequences
    block_tables = torch.tensor(
        [
            [7, 13, 0, 0],
            [7, 2, 19, 0],
            [7, 11, 5, 0],
        ],
        dtype=torch.int32,
    )

    out4 = w4.triton_paged_decode_attn(q, k_pool, v_pool, block_tables, seq_lens)
    out3 = w4.triton_paged_decode_attn(q.squeeze(2), k_pool, v_pool, block_tables, seq_lens)
    assert out4.shape == (B, H_q, 1, D)
    assert out3.shape == (B, H_q, D)
    assert torch.allclose(out4.squeeze(2), out3, atol=1e-6, rtol=1e-6)

    # Compare against explicit contiguous gather + PyTorch SDPA
    gqa = H_q // H_kv
    for b in range(B):
        L = int(seq_lens[b].item())
        nb = (L + block_size - 1) // block_size
        phys = block_tables[b, :nb].long()
        kb = k_pool[phys].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :L, :]
        vb = v_pool[phys].permute(1, 0, 2, 3).reshape(H_kv, nb * block_size, D)[:, :L, :]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[b : b + 1],
            kb.unsqueeze(0).repeat_interleave(gqa, dim=1),
            vb.unsqueeze(0).repeat_interleave(gqa, dim=1),
        )
        assert torch.allclose(out4[b : b + 1], ref, atol=1e-5, rtol=1e-5)


def test_v230_paged_kv_scatter_cpu_3d_and_4d_and_negative_slots():
    torch.manual_seed(2302)
    num_blocks, H_kv, block_size, D = 8, 2, 16, 32
    k_pool = torch.zeros((num_blocks, H_kv, block_size, D), dtype=torch.float16)
    v_pool = torch.zeros_like(k_pool)

    # 3D scatter with a negative (skipped) slot
    k3 = torch.randn((3, H_kv, D), dtype=torch.float16)
    v3 = torch.randn((3, H_kv, D), dtype=torch.float16)
    slots3 = torch.tensor([5 * 16 + 3, -1, 2 * 16 + 15], dtype=torch.int32)
    w4.triton_paged_kv_scatter(k3, v3, k_pool, v_pool, slots3)
    assert torch.equal(k_pool[5, :, 3, :], k3[0])
    assert torch.equal(v_pool[5, :, 3, :], v3[0])
    assert torch.equal(k_pool[2, :, 15, :], k3[2])
    assert torch.equal(v_pool[2, :, 15, :], v3[2])

    # 4D [B, H_kv, T, D] scatter
    B, T = 2, 3
    k4 = torch.randn((B, H_kv, T, D), dtype=torch.float16)
    v4 = torch.randn((B, H_kv, T, D), dtype=torch.float16)
    slots4 = torch.tensor([[0, 1, 16], [32, 33, 48]], dtype=torch.int32)
    w4.triton_paged_kv_scatter(k4, v4, k_pool, v_pool, slots4)
    for b in range(B):
        for t in range(T):
            s = int(slots4[b, t].item())
            assert torch.equal(k_pool[s // block_size, :, s % block_size, :], k4[b, :, t, :])
            assert torch.equal(v_pool[s // block_size, :, s % block_size, :], v4[b, :, t, :])


def test_v230_paged_kv_cache_alloc_free_and_cow_fork_prefix():
    torch.manual_seed(2303)
    cache = w4.PagedKVCache(num_hidden_layers=2, num_blocks=16, block_size=16)
    for layer in cache.layers:
        layer.allocate_pool(num_kv_heads=2, head_dim=32, dtype=torch.float16, device="cpu")

    # Prefill 20 tokens into seq 0 (1 full block + 4 tokens in partial tail block)
    k0 = torch.randn((1, 2, 20, 32), dtype=torch.float16)
    v0 = torch.randn((1, 2, 20, 32), dtype=torch.float16)
    cache.allocate_seq(0, 0)
    cache.set_active_seqs([0])
    ko0, vo0 = cache.update(k0, v0, 0)
    ko1, vo1 = cache.update(k0, v0, 1)
    assert ko0.shape == (1, 2, 20, 32)
    assert torch.equal(ko0, k0) and torch.equal(vo0, v0)
    assert cache.utilization()["used_blocks"] == 2

    # Zero-copy CoW fork of seq 0 into seq 1 and seq 2
    cache.fork_prefix(0, 1)
    cache.fork_prefix(0, 2)
    u = cache.utilization()
    assert u["used_blocks"] == 2  # zero extra physical blocks allocated!
    assert u["shared_blocks"] == 2
    assert u["total_ref_blocks"] == 6
    assert cache.block_tables_tensor([0, 1, 2]).tolist()[0] == cache.block_tables_tensor([0, 1, 2]).tolist()[1]

    # Appending to seq 1 triggers Copy-on-Write on the partial tail block (offset 4 != 0)
    old_tail = cache._seq_block_tables[0][-1]
    k_new = torch.randn((1, 2, 1, 32), dtype=torch.float16)
    v_new = torch.randn((1, 2, 1, 32), dtype=torch.float16)
    cache.set_active_seqs([1])
    cache.set_native_paged_decode(False)
    k_s1, v_s1 = cache.update(k_new, v_new, 0)
    cache.update(k_new, v_new, 1)
    assert k_s1.shape == (1, 2, 21, 32)
    # Prefix tokens preserved bit-exact, new token written, and seq 0 untouched!
    assert torch.equal(k_s1[:, :, :20, :], k0)
    assert torch.equal(k_s1[:, :, 20:21, :], k_new)
    assert cache._seq_block_tables[1][0] == cache._seq_block_tables[0][0]  # full prefix block still shared!
    assert cache._seq_block_tables[1][1] != old_tail  # partial tail block CoW-copied!
    assert cache.utilization()["used_blocks"] == 3

    # Free all sequences -> all 16 blocks returned to free list
    cache.free_seq(0)
    cache.free_seq(1)
    cache.free_seq(2)
    u_end = cache.utilization()
    assert u_end["used_blocks"] == 0 and u_end["free_blocks"] == 16 and u_end["active_seqs"] == 0


def test_v230_paged_kv_cache_vram_metrics_and_static_decode_mode():
    cache = w4.PagedKVCache(num_hidden_layers=2, num_blocks=32, block_size=16)
    for layer in cache.layers:
        layer.allocate_pool(num_kv_heads=2, head_dim=64, dtype=torch.float16, device="cpu")
    # 4 sequences sharing a 64-token prefix + 16 unique tokens each = 4 + 4*1 = 8 physical blocks
    cache.allocate_seq(0, 64)
    for sid in (1, 2, 3):
        cache.fork_prefix(0, sid)
    for sid in (0, 1, 2, 3):
        cache.append_slots(sid, 16)
    assert cache.utilization()["used_blocks"] == 8
    active_b = cache.active_vram_bytes()
    static_b = cache.fp16_static_equivalent_bytes(max_cache_len=2048, num_seqs=4)
    assert active_b > 0 and static_b > active_b * 10
    assert cache.vram_bytes() == cache.memory_bytes()

    # Static decode buffers work on CPU too
    cache.prepare_static_decode_buffers(batch_size=2, max_blocks_per_seq=8, device="cpu")
    cache.step_decode_static([0, 1])
    assert cache._gpu_seq_lens.tolist() == [81, 81]
    cache.end_static_decode_mode()


def test_v230_paged_decode_validation_and_bench_cli():
    q = torch.randn((1, 4, 1, 32), dtype=torch.float32)
    k_pool = torch.zeros((4, 2, 16, 32), dtype=torch.float32)
    v_pool = torch.zeros_like(k_pool)
    bt = torch.zeros((1, 2), dtype=torch.int32)
    lens = torch.tensor([8], dtype=torch.int32)

    with pytest.raises(ValueError, match="expects S=1"):
        w4.triton_paged_decode_attn(torch.randn((1, 4, 2, 32)), k_pool, v_pool, bt, lens)
    with pytest.raises(ValueError, match="divisible"):
        w4.triton_paged_decode_attn(torch.randn((1, 3, 1, 32)), k_pool, v_pool, bt, lens)
    with pytest.raises(ValueError, match="block_tables"):
        w4.triton_paged_decode_attn(q, k_pool, v_pool, torch.zeros((2, 2), dtype=torch.int32), lens)
    with pytest.raises(ValueError, match="power of 2"):
        w4.PagedKVCache(num_hidden_layers=1, num_blocks=4, block_size=12)

    import w4a16_bench
    args = w4a16_bench.build_arg_parser().parse_args(["--paged-decode", "--batch", "1,4,8,16"])
    assert args.paged_decode is True
    sample = [{
        "preset": "qwen0.5b", "H_q": 14, "H_kv": 2, "D": 64, "block_size": 16,
        "B": 4, "L": 1024, "triton_us": 29.4, "pytorch_us": 412.0, "speedup_vs_pytorch": 14.01,
    }]
    md = w4a16_bench.format_paged_decode_markdown_table(sample)
    assert "Triton Paged (us)" in md and "14.01x" in md
    rep = w4a16_bench.build_json_report({"gpu": "test"}, [], paged_decode_rows=sample)
    assert "paged_decode_results" in rep and len(rep["paged_decode_results"]) == 1
    assert w4.__version__ == "2.10.0"


# ---------------------------------------------------------------------------
# v2.4.0: Quantized INT8 & INT4 Zero-Copy GQA PagedAttention + CoW PagedKVCache
# ---------------------------------------------------------------------------

def test_v240_int8_paged_decode_attn_cpu_asym_and_sym():
    torch.manual_seed(2401)
    B, H_q, H_kv, D, block_size = 3, 14, 2, 64, 16
    num_blocks = 12
    seq_lens = torch.tensor([17, 35, 9], dtype=torch.int32)
    block_tables = torch.tensor([[5, 1, 0], [9, 2, 7], [4, 0, 0]], dtype=torch.int32)

    for is_asym in (True, False):
        for G in (1, 2):
            q = torch.randn((B, H_q, 1, D), dtype=torch.float16)
            k_fp = torch.randn((num_blocks, H_kv, block_size, D), dtype=torch.float16)
            v_fp = torch.randn((num_blocks, H_kv, block_size, D), dtype=torch.float16)
            pool_dtype = torch.uint8 if is_asym else torch.int8
            k_pool = torch.zeros((num_blocks, H_kv, block_size, D), dtype=pool_dtype)
            v_pool = torch.zeros_like(k_pool)
            ks_pool = torch.ones((num_blocks, H_kv, block_size, G), dtype=torch.float16)
            vs_pool = torch.ones_like(ks_pool)
            kz_pool = torch.zeros_like(ks_pool) if is_asym else None
            vz_pool = torch.zeros_like(ks_pool) if is_asym else None

            # Scatter all blocks using triton_paged_kv_quant_scatter_int8 (CPU fallback)
            slots = torch.arange(num_blocks * block_size, dtype=torch.int32)
            w4.triton_paged_kv_quant_scatter_int8(
                k_fp.transpose(1, 2).reshape(-1, H_kv, D),
                v_fp.transpose(1, 2).reshape(-1, H_kv, D),
                k_pool, v_pool, ks_pool, vs_pool, slots,
                k_zero_pool=kz_pool, v_zero_pool=vz_pool,
            )

            out = w4.triton_int8_paged_decode_attn(
                q, k_pool, v_pool, ks_pool, vs_pool, block_tables, seq_lens,
                k_zero_pool=kz_pool, v_zero_pool=vz_pool,
            )
            assert out.shape == (B, H_q, 1, D) and out.dtype == torch.float16
            # Compare against dequantized FP16 paged decode
            if is_asym:
                k_dq = w4._dequant_kv_uint8_asym(k_pool, ks_pool, kz_pool)
                v_dq = w4._dequant_kv_uint8_asym(v_pool, vs_pool, vz_pool)
            else:
                k_dq = w4._dequant_kv_int8(k_pool, ks_pool)
                v_dq = w4._dequant_kv_int8(v_pool, vs_pool)
            ref = w4.triton_paged_decode_attn(q, k_dq, v_dq, block_tables, seq_lens)
            assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_v240_int4_paged_decode_attn_cpu_asym_and_sym():
    torch.manual_seed(2402)
    B, H_q, H_kv, D, block_size = 2, 8, 2, 64, 16
    num_blocks = 8
    seq_lens = torch.tensor([21, 32], dtype=torch.int32)
    block_tables = torch.tensor([[6, 2], [3, 5]], dtype=torch.int32)

    for is_asym in (True, False):
        for G in (1, 2):
            q = torch.randn((B, H_q, 1, D), dtype=torch.float16)
            k_fp = torch.randn((num_blocks, H_kv, block_size, D), dtype=torch.float16)
            v_fp = torch.randn((num_blocks, H_kv, block_size, D), dtype=torch.float16)
            k_pool = torch.zeros((num_blocks, H_kv, block_size, D // 2), dtype=torch.uint8)
            v_pool = torch.zeros_like(k_pool)
            ks_pool = torch.ones((num_blocks, H_kv, block_size, G), dtype=torch.float16)
            vs_pool = torch.ones_like(ks_pool)
            kz_pool = torch.zeros_like(ks_pool) if is_asym else None
            vz_pool = torch.zeros_like(ks_pool) if is_asym else None

            slots = torch.arange(num_blocks * block_size, dtype=torch.int32)
            w4.triton_paged_kv_quant_scatter_int4(
                k_fp.transpose(1, 2).reshape(-1, H_kv, D),
                v_fp.transpose(1, 2).reshape(-1, H_kv, D),
                k_pool, v_pool, ks_pool, vs_pool, slots,
                k_zero_pool=kz_pool, v_zero_pool=vz_pool,
            )

            out = w4.triton_int4_paged_decode_attn(
                q, k_pool, v_pool, ks_pool, vs_pool, block_tables, seq_lens,
                k_zero_pool=kz_pool, v_zero_pool=vz_pool,
            )
            assert out.shape == (B, H_q, 1, D) and out.dtype == torch.float16
            if is_asym:
                k_dq = w4._dequant_kv_int4_asym(k_pool, ks_pool, kz_pool)
                v_dq = w4._dequant_kv_int4_asym(v_pool, vs_pool, vz_pool)
            else:
                k_dq = w4._dequant_kv_int4_sym(k_pool, ks_pool)
                v_dq = w4._dequant_kv_int4_sym(v_pool, vs_pool)
            ref = w4.triton_paged_decode_attn(q, k_dq, v_dq, block_tables, seq_lens)
            assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_v240_quantized_paged_scatter_negative_slots_skipped():
    k_pool = torch.full((2, 2, 16, 32), 7, dtype=torch.uint8)
    v_pool = torch.full((2, 2, 16, 32), 9, dtype=torch.uint8)
    ks_pool = torch.full((2, 2, 16, 1), 2.0, dtype=torch.float16)
    vs_pool = torch.full((2, 2, 16, 1), 3.0, dtype=torch.float16)
    kz_pool = torch.full((2, 2, 16, 1), 1.0, dtype=torch.float16)
    vz_pool = torch.full((2, 2, 16, 1), -1.0, dtype=torch.float16)
    k = torch.randn((2, 2, 32), dtype=torch.float16)
    v = torch.randn((2, 2, 32), dtype=torch.float16)
    w4.triton_paged_kv_quant_scatter_int8(
        k, v, k_pool, v_pool, ks_pool, vs_pool,
        torch.tensor([-1, -1], dtype=torch.int32),
        k_zero_pool=kz_pool, v_zero_pool=vz_pool,
    )
    assert bool((k_pool == 7).all()) and bool((v_pool == 9).all())

    k4 = torch.full((2, 2, 16, 16), 5, dtype=torch.uint8)
    v4 = torch.full((2, 2, 16, 16), 6, dtype=torch.uint8)
    w4.triton_paged_kv_quant_scatter_int4(
        k, v, k4, v4, ks_pool, vs_pool,
        torch.tensor([-1, -1], dtype=torch.int32),
        k_zero_pool=kz_pool, v_zero_pool=vz_pool,
    )
    assert bool((k4 == 5).all()) and bool((v4 == 6).all())


def test_v240_paged_kv_cache_quantized_cow_and_vram_savings():
    torch.manual_seed(2403)
    for kv_dtype in ("int8", "int4"):
        cache = w4.PagedKVCache(
            num_hidden_layers=2,
            num_blocks=16,
            block_size=16,
            kv_cache_dtype=kv_dtype,
            kv_quant_mode="asymmetric",
        )
        k0 = torch.randn((1, 2, 20, 64), dtype=torch.float16)
        v0 = torch.randn((1, 2, 20, 64), dtype=torch.float16)
        cache.allocate_seq(0, 0)
        cache.set_active_seqs([0])
        ko0, vo0 = cache.update(k0, v0, 0)
        cache.update(k0, v0, 1)
        assert ko0.shape == (1, 2, 20, 64) and ko0.dtype == torch.float16
        assert cache.utilization()["used_blocks"] == 2
        assert cache.utilization()["kv_cache_dtype"] == kv_dtype

        # Fork prefix into seq 1 & seq 2 (zero extra blocks)
        cache.fork_prefix(0, 1)
        cache.fork_prefix(0, 2)
        assert cache.utilization()["used_blocks"] == 2

        # CoW split on partial tail block copies quantized pool + scales + zeros!
        old_tail = cache._seq_block_tables[0][-1]
        k_new = torch.randn((1, 2, 1, 64), dtype=torch.float16)
        v_new = torch.randn((1, 2, 1, 64), dtype=torch.float16)
        cache.set_active_seqs([1])
        cache.set_native_paged_decode(False)
        k_s1, v_s1 = cache.update(k_new, v_new, 0)
        cache.update(k_new, v_new, 1)
        assert k_s1.shape == (1, 2, 21, 64)
        assert torch.equal(k_s1[:, :, :20, :], ko0)
        assert torch.equal(v_s1[:, :, :20, :], vo0)
        assert cache._seq_block_tables[1][0] == cache._seq_block_tables[0][0]
        assert cache._seq_block_tables[1][1] != old_tail
        assert cache.utilization()["used_blocks"] == 3

        # Verify pool VRAM savings vs FP16 equivalent
        fp16_cache = w4.PagedKVCache(num_hidden_layers=2, num_blocks=16, block_size=16, kv_cache_dtype="fp16")
        for l in fp16_cache.layers:
            l.allocate_pool(2, 64, torch.float16, "cpu")
        ratio = cache.vram_bytes() / fp16_cache.vram_bytes()
        if kv_dtype == "int8":
            assert 0.50 < ratio < 0.60  # ~53.1% of FP16 (46.9% savings at D=64)
        else:
            assert 0.25 < ratio < 0.35  # ~28.1% of FP16 (71.9% savings at D=64)
        assert cache.fp16_static_equivalent_bytes(2048, num_seqs=3) == fp16_cache.fp16_static_equivalent_bytes(2048, num_seqs=3)

        cache.free_seq(0)
        cache.free_seq(1)
        cache.free_seq(2)
        assert cache.utilization()["used_blocks"] == 0


def test_v240_quantized_paged_validation_and_bench_cli():
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        w4.PagedKVCache(num_hidden_layers=1, num_blocks=4, kv_cache_dtype="fp8")
    with pytest.raises(ValueError, match="kv_quant_mode"):
        w4.PagedKVCache(num_hidden_layers=1, num_blocks=4, kv_cache_dtype="int8", kv_quant_mode="invalid")

    q = torch.randn((1, 4, 1, 32), dtype=torch.float16)
    k8 = torch.zeros((2, 2, 16, 32), dtype=torch.uint8)
    ks = torch.ones((2, 2, 16, 1), dtype=torch.float16)
    bt = torch.zeros((1, 1), dtype=torch.int32)
    lens = torch.tensor([8], dtype=torch.int32)
    with pytest.raises(ValueError, match="both be provided"):
        w4.triton_int8_paged_decode_attn(q, k8, k8, ks, ks, bt, lens, k_zero_pool=ks, v_zero_pool=None)
    k4 = torch.zeros((2, 2, 16, 16), dtype=torch.uint8)
    with pytest.raises(ValueError, match="both be provided"):
        w4.triton_int4_paged_decode_attn(q, k4, k4, ks, ks, bt, lens, k_zero_pool=None, v_zero_pool=ks)

    import w4a16_bench
    args = w4a16_bench.build_arg_parser().parse_args(["--int8-paged-decode", "--int4-paged-decode", "--batch", "1,4,8,16"])
    assert args.int8_paged_decode is True and args.int4_paged_decode is True
    sample = [{
        "preset": "llama8b", "H_q": 32, "H_kv": 8, "D": 128, "block_size": 16,
        "B": 8, "L": 2048, "triton_us": 38.2, "pytorch_us": 4200.0,
        "speedup_vs_pytorch": 109.95, "kv_vram_savings_pct": 73.44,
    }]
    md8 = w4a16_bench.format_int8_paged_decode_markdown_table(sample)
    md4 = w4a16_bench.format_int4_paged_decode_markdown_table(sample)
    assert "INT8 Paged (us)" in md8 and "Pool VRAM Saved" in md8
    assert "INT4 Paged (us)" in md4 and "73.4%" in md4
    rep = w4a16_bench.build_json_report(
        {"gpu": "test"}, [],
        int8_paged_decode_rows=sample,
        int4_paged_decode_rows=sample,
    )
    assert "int8_paged_decode_results" in rep and "int4_paged_decode_results" in rep


# ---------------------------------------------------------------------------
# v2.5.0: PagedKVCache.truncate_seq, NgramPromptProposer, SpeculativeDecoder,
# w4a16-serve --speculative-ngram, and w4a16-bench --speculative
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kv_dtype", ["fp16", "int8", "int4"])
def test_paged_kv_cache_truncate_seq_and_cow_refcounts(kv_dtype):
    """truncate_seq frees trailing blocks cleanly and strictly respects CoW shared refcounts."""
    cache = w4.PagedKVCache(
        num_blocks=16,
        block_size=4,
        num_hidden_layers=2,
        kv_cache_dtype=kv_dtype,
    )
    cache.allocate_seq(0, num_tokens=10)  # 3 blocks (4, 4, 2)
    assert cache.utilization()["used_blocks"] == 3
    assert cache._seq_lens[0] == 10

    # Fork 8-token shared prefix (first 2 blocks) to seq 1
    cache.fork_prefix(0, 1, prefix_tokens=8)
    shared_b0, shared_b1 = cache._seq_block_tables[0][0], cache._seq_block_tables[0][1]
    assert cache._ref_counts[shared_b0] == 2
    assert cache._ref_counts[shared_b1] == 2
    assert cache.utilization()["used_blocks"] == 3

    # Append 5 tokens to seq 1 -> adds 2 private blocks (total used = 5)
    cache.append_slots(1, 5)
    assert cache._seq_lens[1] == 13
    assert cache.utilization()["used_blocks"] == 5

    # Truncate seq 1 from 13 -> 9 (releases 1 private block)
    cache.set_active_seqs([1])
    cache.truncate_seq(1, 9)
    assert cache._seq_lens[1] == 9
    assert cache.utilization()["used_blocks"] == 4
    assert cache.layers[0]._layer_seq_len == 9

    # Truncate seq 1 all the way to 4 (releases private block + decrefs shared_b1 from 2->1)
    cache.truncate_seq(1, 4)
    assert cache._seq_lens[1] == 4
    assert cache._ref_counts[shared_b1] == 1  # Still held by seq 0!
    assert cache._ref_counts[shared_b0] == 2
    assert cache.utilization()["used_blocks"] == 3

    # Truncate seq 0 from 10 -> 0 (releases seq 0's private tail block + shared_b1 -> 0 + decrefs shared_b0 2->1)
    cache.truncate_seq(0, 0)
    assert cache._seq_lens[0] == 0
    assert cache._ref_counts[shared_b1] == 0
    assert cache._ref_counts[shared_b0] == 1
    assert cache.utilization()["used_blocks"] == 1

    # Invalid bounds raise ValueError / KeyError
    with pytest.raises(ValueError):
        cache.truncate_seq(1, -1)
    with pytest.raises(ValueError):
        cache.truncate_seq(1, 5)
    with pytest.raises(KeyError):
        cache.truncate_seq(99, 0)


def test_ngram_prompt_proposer_longest_and_most_recent_match():
    """NgramPromptProposer finds the longest matching suffix and most recent prior match."""
    prop = w4.NgramPromptProposer(max_ngram=4, min_ngram=2, num_draft_tokens=5)
    # Prompt has [1, 2, 3, 10, 11, 12, 13, 14, 15, 2, 3, 20, 21, 1, 2, 3]
    # Longest suffix of len 3 is [1, 2, 3] -> follows with [10, 11, 12, 13, 14]
    seq = [1, 2, 3, 10, 11, 12, 13, 14, 15, 2, 3, 20, 21, 1, 2, 3]
    assert prop.propose(seq) == [10, 11, 12, 13, 14]
    assert prop.propose(seq, max_draft=3) == [10, 11, 12]

    # Most recent match for [2, 3] when 3-gram does not match
    seq2 = [9, 2, 3, 50, 51, 8, 2, 3, 60, 61, 7, 2, 3]
    assert prop.propose(seq2, max_draft=2) == [60, 61]

    # No match -> empty list
    assert prop.propose([1, 2, 3, 4, 5]) == []

    # Validation errors
    with pytest.raises(ValueError):
        w4.NgramPromptProposer(min_ngram=0)
    with pytest.raises(ValueError):
        w4.NgramPromptProposer(max_ngram=2, min_ngram=3)
    with pytest.raises(ValueError):
        w4.NgramPromptProposer(num_draft_tokens=0)


class _MockNextTokenLM(torch.nn.Module):
    """Deterministic toy causal LM where next token = (token + shift) % vocab (or custom table)."""

    def __init__(self, vocab_size: int = 32, shift: int = 1, noise_scale: float = 0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.shift = shift
        self.noise_scale = noise_scale
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        self.forward_calls = 0

    def forward(self, input_ids: torch.Tensor, **kwargs):
        self.forward_calls += 1
        B, T = input_ids.shape
        logits = torch.full((B, T, self.vocab_size), -10.0, dtype=torch.float32, device=input_ids.device)
        next_toks = (input_ids + self.shift) % self.vocab_size
        logits.scatter_(2, next_toks.unsqueeze(-1), 10.0)
        if self.noise_scale > 0.0:
            alt_toks = (next_toks + 1) % self.vocab_size
            logits.scatter_(2, alt_toks.unsqueeze(-1), 10.0 - self.noise_scale)
        return type("Out", (), {"logits": logits})()


def test_speculative_decoder_ngram_greedy_exact_match():
    """SpeculativeDecoder in N-gram mode produces 100% identical greedy output with fewer forward passes."""
    target = _MockNextTokenLM(vocab_size=16, shift=1)
    # Prompt contains the repeating cycle 0..15 so n-gram proposer matches every step!
    prompt = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2]], dtype=torch.long)

    with w4.SpeculativeDecoder(
        target,
        max_cache_len=128,
        num_draft_tokens=5,
        use_cuda_graph=False,
    ) as dec:
        out, stats = dec.generate(prompt, max_new_tokens=24, do_sample=False, return_stats=True)

    gen = out[0, prompt.shape[1] :].tolist()
    expected = [(2 + i + 1) % 16 for i in range(24)]
    assert gen == expected
    assert stats["mode"] == "ngram"
    assert stats["acceptance_rate"] == 1.0
    assert stats["mean_tokens_per_step"] > 4.0
    assert stats["target_forward_passes"] < 10  # 24 tokens in <= 6 target passes!


def test_speculative_decoder_draft_model_greedy_and_rejection_sampling():
    """SpeculativeDecoder with draft_model is lossless for both greedy (imperfect draft) and rejection sampling."""
    target = _MockNextTokenLM(vocab_size=16, shift=1, noise_scale=0.5)
    # Draft model has a different shift=2 -> 0% acceptance in greedy, must still match target 100%!
    bad_draft = _MockNextTokenLM(vocab_size=16, shift=2)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)

    with w4.SpeculativeDecoder(target, bad_draft, max_cache_len=64, num_draft_tokens=4, use_cuda_graph=False) as dec:
        out_bad, stats_bad = dec.generate(prompt, max_new_tokens=10, do_sample=False, return_stats=True)
    assert out_bad[0, 3:].tolist() == [(3 + i + 1) % 16 for i in range(10)]
    assert stats_bad["acceptance_rate"] == 0.0

    # Matching draft -> 100% acceptance in greedy
    good_draft = _MockNextTokenLM(vocab_size=16, shift=1)
    with w4.SpeculativeDecoder(target, good_draft, max_cache_len=64, num_draft_tokens=4, use_cuda_graph=False) as dec:
        out_good, stats_good = dec.generate(prompt, max_new_tokens=10, do_sample=False, return_stats=True)
    assert out_good[0, 3:].tolist() == [(3 + i + 1) % 16 for i in range(10)]
    assert stats_good["acceptance_rate"] == 1.0

    # Lossless Leviathan rejection sampling (do_sample=True) runs cleanly and respects EOS / max_new_tokens
    with w4.SpeculativeDecoder(target, good_draft, max_cache_len=64, num_draft_tokens=3, use_cuda_graph=False) as dec:
        out_samp, stats_samp = dec.generate(
            prompt, max_new_tokens=12, do_sample=True, temperature=0.8, top_p=0.95, seed=42, return_stats=True
        )
    assert out_samp.shape == (1, 15)
    assert stats_samp["generated_tokens"] == 12
    assert 0.0 <= stats_samp["acceptance_rate"] <= 1.0


def test_serve_and_bench_v250_speculative_cli_and_report():
    """Verify w4a16-serve --speculative-ngram/--speculative-k and w4a16-bench --speculative formatting."""
    import w4a16_serve as ws
    import w4a16_bench as wb

    s_args = ws.build_arg_parser().parse_args(["--model", "demo", "--speculative-ngram", "--speculative-k", "7"])
    assert s_args.speculative_ngram is True
    assert s_args.speculative_k == 7

    b_args = wb.build_arg_parser().parse_args(["--speculative", "--model", "demo", "--speculative-k", "6", "--speculative-tokens", "64"])
    assert b_args.speculative is True
    assert b_args.model == "demo"
    assert b_args.speculative_k == 6
    assert b_args.speculative_tokens == 64

    rows = [
        {
            "prompt": "code_refactor",
            "cache": "StaticCache",
            "baseline_tok_s": 118.5,
            "spec_tok_s": 245.0,
            "speedup": 2.07,
            "acceptance_rate": 0.72,
            "mean_tokens_per_step": 3.85,
            "exact_match": "128/128",
        }
    ]
    md = wb.format_speculative_markdown_table(rows)
    assert "code_refactor" in md and "2.07x" in md and "128/128" in md
    rep = wb.build_json_report({"version": w4.__version__}, [], speculative_rows=rows)
    assert "speculative_results" in rep and len(rep["speculative_results"]) == 1
    assert w4.__version__ == "2.10.0"


# ---------------------------------------------------------------------------
# v2.6.0: Automatic Block-Level Prefix Caching + ContinuousBatchingEngine
# ---------------------------------------------------------------------------

class _TinyPagedMockModel(torch.nn.Module):
    """Lightweight deterministic CPU CausalLM supporting PagedKVCache for unit tests."""

    def __init__(self, vocab_size: int = 64, num_layers: int = 2, num_kv_heads: int = 2, head_dim: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.embed = torch.nn.Embedding(vocab_size, num_kv_heads * head_dim)
        self.proj = torch.nn.Linear(num_kv_heads * head_dim, vocab_size, bias=False)
        torch.manual_seed(42)
        with torch.no_grad():
            self.embed.weight.normal_(0, 0.25)
            self.proj.weight.normal_(0, 0.25)

        class _Cfg:
            num_hidden_layers = num_layers
            eos_token_id = 2

        self.config = _Cfg()

    def forward(self, input_ids, position_ids=None, cache_position=None, past_key_values=None, cache=None, use_cache=True):
        kv = cache if cache is not None else past_key_values
        B, T = input_ids.shape
        x = self.embed(input_ids).to(torch.float16)  # [B, T, H*D]
        if position_ids is not None:
            pos_scale = (1.0 + 0.01 * position_ids.to(torch.float16)).unsqueeze(-1)
            x = x * pos_scale
        h = x.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()  # [B, H, T, D]
        out_h = h
        if kv is not None:
            for layer in kv.layers:
                k_all, v_all = layer.update(h, h)
                # Simple deterministic causal mean over valid sequence tokens
                if hasattr(kv, "_gpu_seq_lens") and kv._gpu_seq_lens is not None:
                    seq_lens = kv._gpu_seq_lens.tolist()
                else:
                    seq_lens = [k_all.shape[2]] * B
                ctx_list = []
                for b in range(B):
                    sl = int(seq_lens[b])
                    # Attend over 0..sl-1 for each query token
                    if T == 1:
                        ctx_b = v_all[b : b + 1, :, :sl, :].mean(dim=2, keepdim=True)
                    else:
                        prev_l = sl - T
                        qs = []
                        for t_i in range(T):
                            qs.append(v_all[b : b + 1, :, : prev_l + t_i + 1, :].mean(dim=2, keepdim=True))
                        ctx_b = torch.cat(qs, dim=2)
                    ctx_list.append(ctx_b)
                out_h = torch.cat(ctx_list, dim=0)
        flat = out_h.transpose(1, 2).contiguous().view(B, T, -1).to(torch.float32)
        logits = self.proj(flat)

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        return o


@pytest.mark.parametrize("kv_dtype", ["fp16", "bf16", "int8", "int4"])
def test_v260_paged_kv_cache_prefix_caching_and_lru_eviction(kv_dtype):
    """Verify deterministic rolling block hashing, CoW prefix hit/miss, LRU eviction, and zero leaks."""
    h1 = w4.hash_prefix_block(0, list(range(16)))
    h2 = w4.hash_prefix_block(0, list(range(16)))
    h3 = w4.hash_prefix_block(h1, list(range(16, 32)))
    assert h1 == h2 and h1 != h3

    cache = w4.PagedKVCache(
        num_hidden_layers=2,
        num_blocks=6,
        block_size=16,
        kv_cache_dtype=kv_dtype,
        enable_prefix_caching=True,
    )
    dtype = torch.bfloat16 if kv_dtype == "bf16" else torch.float16
    for layer in cache.layers:
        layer.allocate_pool(num_kv_heads=2, head_dim=32, dtype=dtype, device="cpu")

    # Sequence 0 populates 3 full blocks (48 tokens)
    toks_a = list(range(100, 148))
    cache.allocate_seq(0, 48)
    reg = cache.register_prefix_blocks(0, toks_a)
    assert reg == 3
    cache.free_seq(0)

    # All 3 blocks move to evictable prefix cache (0 active, 3 cached, 3 free => 6 total)
    u = cache.utilization()
    assert u["used_blocks"] == 0
    assert u["cached_blocks"] == 3
    assert u["free_blocks"] == 3
    assert u["available_blocks"] == 6

    # Sequence 1 has EXACTLY 48 matching tokens -> must leave at least 1 token uncached (matches 2 blocks = 32 tokens)
    cache.allocate_seq(1, 0)
    matched = cache.match_prefix(1, toks_a)
    assert matched == 32
    assert cache.utilization()["used_blocks"] == 2
    assert cache.utilization()["cached_blocks"] == 1
    cache.free_seq(1)
    assert cache.utilization()["used_blocks"] == 0
    assert cache.utilization()["cached_blocks"] == 3

    # Sequence 2 has 48 matching tokens + 5 unique suffix tokens -> matches all 3 full blocks (48 tokens)!
    toks_b = toks_a + [500, 501, 502, 503, 504]
    cache.allocate_seq(2, 0)
    matched_b = cache.match_prefix(2, toks_b)
    assert matched_b == 48
    cache.free_seq(2)

    # Tight pressure: allocate 5 fresh blocks (3 free + 2 LRU evictions from the 3 cached blocks!)
    cache.allocate_seq(3, 5 * 16)
    st = cache.prefix_cache_stats()
    assert st["evictions"] == 2
    assert st["cached_blocks"] == 1
    assert cache.utilization()["used_blocks"] == 5
    cache.free_seq(3)
    evicted = cache.clear_prefix_cache()
    assert evicted == 1
    assert cache.utilization()["used_blocks"] == 0
    assert cache.utilization()["cached_blocks"] == 0
    assert cache.utilization()["free_blocks"] == 6


def test_v260_continuous_batching_engine_mixed_lengths_prefix_and_chunked_prefill():
    """Verify ContinuousBatchingEngine exact greedy match, chunked prefill, dynamic refill, and zero block leaks."""
    model = _TinyPagedMockModel(vocab_size=64, num_layers=2, num_kv_heads=2, head_dim=16)
    prefix = list(range(10, 46))  # 36 shared prefix tokens (2 full 16-token blocks)
    prompts = [
        prefix + [50, 51, 52],
        prefix + [53, 54, 55, 56, 57],
        prefix + [58, 59],
        prefix + [60, 61, 62, 63],
        [3, 4, 5, 6, 7, 8, 9],  # totally different short prompt
    ]
    max_news = [6, 12, 4, 10, 5]

    # Single-request reference (no prefix caching, no chunking)
    ref_ids = []
    with w4.ContinuousBatchingEngine(
        model, max_batch_size=1, max_num_blocks=64, block_size=16,
        kv_cache_dtype="fp16", enable_prefix_caching=False, prefill_chunk_size=0,
    ) as ref_eng:
        for p, m in zip(prompts, max_news):
            o = ref_eng.generate_batch([p], w4.SamplingParams(max_new_tokens=m, temperature=0.0, ignore_eos=True))[0]
            ref_ids.append(o.generated_ids)
        assert ref_eng.stats().kv_blocks_used == 0

    # ContinuousBatchingEngine with max_batch_size=3 (forces waiting->admit refill!), chunk=16, prefix_caching=True
    with w4.ContinuousBatchingEngine(
        model, max_batch_size=3, max_num_blocks=64, block_size=16,
        kv_cache_dtype="fp16", enable_prefix_caching=True, prefill_chunk_size=16,
    ) as cb_eng:
        params = [w4.SamplingParams(max_new_tokens=m, temperature=0.0, ignore_eos=True) for m in max_news]
        outs = cb_eng.generate_batch(prompts, params)
        st = cb_eng.stats()

    assert len(outs) == len(prompts)
    for idx, (r, o) in enumerate(zip(ref_ids, outs)):
        assert o.generated_ids == r, f"Mismatch on request {idx}: {o.generated_ids} != {r}"
    assert st.active_requests == 0
    assert st.waiting_requests == 0
    assert st.finished_requests == len(prompts)
    assert st.kv_blocks_used == 0
    assert st.total_cached_prompt_tokens >= 64  # concurrent chunked prefill hits shared prefix blocks
    assert st.prefix_cache_hit_rate > 0.0


def test_v260_continuous_batching_engine_abort_and_sampling():
    """Verify abort_request frees KV blocks immediately and SamplingParams works cleanly."""
    model = _TinyPagedMockModel(vocab_size=64, num_layers=2, num_kv_heads=2, head_dim=16)
    with w4.ContinuousBatchingEngine(
        model, max_batch_size=2, max_num_blocks=32, block_size=16,
        kv_cache_dtype="fp16", enable_prefix_caching=True, prefill_chunk_size=32,
    ) as eng:
        r0 = eng.add_request(list(range(5, 25)), w4.SamplingParams(max_new_tokens=20, temperature=0.8, top_k=10, top_p=0.9, seed=123, ignore_eos=True))
        r1 = eng.add_request(list(range(5, 28)), w4.SamplingParams(max_new_tokens=20, temperature=0.0, ignore_eos=True))
        r2 = eng.add_request(list(range(30, 42)), w4.SamplingParams(max_new_tokens=5, temperature=0.0, ignore_eos=True))

        # Run 2 steps so r0 & r1 are actively decoding while r2 is waiting
        eng.step()
        eng.step()
        assert eng.stats().active_requests == 2
        assert eng.stats().waiting_requests == 1

        # Abort active r0 and waiting r2
        assert eng.abort_request(r0) is True
        assert eng.abort_request(r2) is True
        assert eng.abort_request("nonexistent") is False

        # Finish remaining r1
        while eng.has_unfinished_requests():
            eng.step()
        st = eng.stats()
        assert st.active_requests == 0
        assert st.waiting_requests == 0
        assert st.finished_requests == 1
        assert st.aborted_requests == 2
        assert st.kv_blocks_used == 0


def test_v260_serve_and_bench_cli_and_live_paged_cb_http():
    """Verify w4a16-serve --continuous-batching, /health, /v1/metrics, concurrent HTTP, and w4a16-bench CLI."""
    import json
    import threading
    import urllib.request
    import w4a16_serve as ws
    import w4a16_bench as wb

    # CLI flags
    s_args = ws.build_arg_parser().parse_args([
        "--model", "demo", "--continuous-batching", "--max-batch-size", "8",
        "--prefix-caching", "--prefill-chunk-size", "128", "--max-num-blocks", "512",
    ])
    assert s_args.continuous_batching is True
    assert s_args.max_batch_size == 8
    assert s_args.prefix_caching is True
    assert s_args.prefill_chunk_size == 128
    assert s_args.max_num_blocks == 512

    s_args_no = ws.build_arg_parser().parse_args(["--model", "demo", "--no-prefix-caching"])
    assert s_args_no.prefix_caching is False

    b_args = wb.build_arg_parser().parse_args([
        "--continuous-batching", "--model", "demo", "--cb-requests", "4,8",
        "--cb-kv-dtypes", "fp16,int8", "--cb-prefill-chunk", "128",
    ])
    assert b_args.continuous_batching is True
    assert b_args.cb_requests == "4,8"
    assert b_args.cb_kv_dtypes == "fp16,int8"
    assert b_args.cb_prefill_chunk == 128

    sample_rows = [{
        "kv_cache_dtype": "fp16", "num_requests": 8, "seq_tok_s": 30.0, "cb_tok_s": 120.0,
        "speedup": 4.0, "seq_ttft_ms": 25.0, "cb_ttft_ms": 12.0, "prefix_cache_hit_rate": 0.75,
        "peak_kv_mib": 1.25, "exact_match": "96/96", "leaked_blocks": 0,
    }]
    md = wb.format_continuous_batching_markdown_table(sample_rows)
    assert "4.00x" in md and "75.0%" in md and "96/96" in md
    rep = wb.build_json_report({"version": w4.__version__}, [], continuous_batching_rows=sample_rows)
    assert "continuous_batching_results" in rep and len(rep["continuous_batching_results"]) == 1

    # Live HTTP smoke test with tiny CPU mock model + W4A16ServerEngine(paged_continuous_batching=True)
    model = _TinyPagedMockModel(vocab_size=64, num_layers=2, num_kv_heads=2, head_dim=16)

    class _DummyTok:
        eos_token_id = 2
        def __call__(self, text, return_tensors="pt"):
            ids = [3 + (ord(c) % 50) for c in text][:36] or [5]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(f"t{int(i)}" for i in ids)

    class _DummyDecoder:
        def __init__(self, m):
            self.model = m
            self.max_cache_len = 256
            self.kv_cache_dtype = "fp16"
            self.kv_quant_mode = "asymmetric"
            self.kv_group_size = None
            self.prefill_chunk_size = 32
        def close(self):
            pass

    eng = ws.W4A16ServerEngine(
        decoder=_DummyDecoder(model),
        tokenizer=_DummyTok(),
        model_name="tiny-mock",
        max_batch_size=4,
        prefix_cache=True,
        paged_continuous_batching=True,
        max_num_blocks=64,
        cb_prefill_chunk_size=16,
    )
    server = ws.create_server(eng, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    t_srv = threading.Thread(target=server.serve_forever, daemon=True)
    t_srv.start()
    try:
        # Check /health and /v1/metrics
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            h = json.loads(r.read().decode())
        assert h["status"] == "ok" and h["paged_continuous_batching"] is True
        assert "kv_blocks_total" in h and h["kv_blocks_total"] == 64

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/metrics") as r:
            m0 = json.loads(r.read().decode())
        assert m0["paged_continuous_batching"] is True

        # Concurrent non-streaming + streaming requests
        results = {}
        def _call(idx, stream):
            body = json.dumps({
                "model": "tiny-mock",
                "messages": [{"role": "user", "content": "Shared system prefix text " + f"query {idx}"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": stream,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read().decode()
            results[idx] = (stream, raw)

        threads = [threading.Thread(target=_call, args=(i, i % 2 == 1)) for i in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert len(results) == 4
        for idx, (is_stream, raw) in results.items():
            if is_stream:
                assert "data: [DONE]" in raw
            else:
                obj = json.loads(raw)
                assert obj["choices"][0]["message"]["content"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            h_after = json.loads(r.read().decode())
        assert h_after["kv_blocks_used"] == 0
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
# ---------------------------------------------------------------------------
# v2.7.0: Multi-Bucket Paged CUDA-Graph Pool (PagedCUDAGraphPool)
# ---------------------------------------------------------------------------

def test_cuda_graph_bucket_helpers():
    """Verify default power-of-two bucket generation and bucket selection."""
    assert w4.default_cuda_graph_buckets(1) == (1,)
    assert w4.default_cuda_graph_buckets(4) == (1, 2, 4)
    assert w4.default_cuda_graph_buckets(16) == (1, 2, 4, 8, 16)
    assert w4.default_cuda_graph_buckets(12) == (1, 2, 4, 8, 12)

    buckets = (1, 2, 4, 8, 16)
    assert w4.select_cuda_graph_bucket(0, buckets) is None
    assert w4.select_cuda_graph_bucket(-1, buckets) is None
    assert w4.select_cuda_graph_bucket(1, buckets) == 1
    assert w4.select_cuda_graph_bucket(2, buckets) == 2
    assert w4.select_cuda_graph_bucket(3, buckets) == 4
    assert w4.select_cuda_graph_bucket(5, buckets) == 8
    assert w4.select_cuda_graph_bucket(12, buckets) == 16
    assert w4.select_cuda_graph_bucket(16, buckets) == 16
    assert w4.select_cuda_graph_bucket(17, buckets) is None

    with pytest.raises(ValueError):
        w4.default_cuda_graph_buckets(0)


@pytest.mark.parametrize("kv_dtype", ["fp16", "int8", "int4"])
def test_paged_scatter_negative_slot_noop(kv_dtype):
    """Verify slot_mapping=-1 cleanly no-ops without mutating block 0 across fp16/int8/int4."""
    torch.manual_seed(42)
    num_blocks, H_kv, block_size, D = 4, 2, 8, 16
    k = torch.randn(3, H_kv, D, dtype=torch.float16)
    v = torch.randn(3, H_kv, D, dtype=torch.float16)
    slots = torch.tensor([1, -1, -1], dtype=torch.int32)

    if kv_dtype == "fp16":
        kp = torch.full((num_blocks, H_kv, block_size, D), 7.0, dtype=torch.float16)
        vp = torch.full_like(kp, -3.0)
        w4.triton_paged_kv_scatter(k, v, kp, vp, slots)
        assert torch.allclose(kp[0, :, 1, :], k[0])
        assert torch.allclose(vp[0, :, 1, :], v[0])
        assert torch.all(kp[0, :, 0, :] == 7.0)
        assert torch.all(vp[0, :, 0, :] == -3.0)
        kp_snap, vp_snap = kp.clone(), vp.clone()
        w4.triton_paged_kv_scatter(k, v, kp, vp, torch.tensor([-1, -1, -1], dtype=torch.int32))
        assert torch.equal(kp, kp_snap) and torch.equal(vp, vp_snap)
    elif kv_dtype == "int8":
        kp = torch.full((num_blocks, H_kv, block_size, D), 42, dtype=torch.uint8)
        vp = torch.full_like(kp, 99)
        ks = torch.full((num_blocks, H_kv, block_size, 1), 1.5, dtype=torch.float16)
        vs = torch.full_like(ks, 2.5)
        kz = torch.full_like(ks, -0.5)
        vz = torch.full_like(ks, 0.5)
        w4.triton_paged_kv_quant_scatter_int8(k, v, kp, vp, ks, vs, slots, k_zero_pool=kz, v_zero_pool=vz)
        assert torch.all(kp[0, :, 0, :] == 42) and torch.all(vp[0, :, 0, :] == 99)
        kp_snap, vp_snap = kp.clone(), vp.clone()
        w4.triton_paged_kv_quant_scatter_int8(
            k, v, kp, vp, ks, vs, torch.tensor([-1, -1, -1], dtype=torch.int32),
            k_zero_pool=kz, v_zero_pool=vz,
        )
        assert torch.equal(kp, kp_snap) and torch.equal(vp, vp_snap)
    else:
        kp = torch.full((num_blocks, H_kv, block_size, D // 2), 0x5A, dtype=torch.uint8)
        vp = torch.full_like(kp, 0xA5)
        ks = torch.full((num_blocks, H_kv, block_size, 1), 1.5, dtype=torch.float16)
        vs = torch.full_like(ks, 2.5)
        kz = torch.full_like(ks, -0.5)
        vz = torch.full_like(ks, 0.5)
        w4.triton_paged_kv_quant_scatter_int4(k, v, kp, vp, ks, vs, slots, k_zero_pool=kz, v_zero_pool=vz)
        assert torch.all(kp[0, :, 0, :] == 0x5A) and torch.all(vp[0, :, 0, :] == 0xA5)
        kp_snap, vp_snap = kp.clone(), vp.clone()
        w4.triton_paged_kv_quant_scatter_int4(
            k, v, kp, vp, ks, vs, torch.tensor([-1, -1, -1], dtype=torch.int32),
            k_zero_pool=kz, v_zero_pool=vz,
        )
        assert torch.equal(kp, kp_snap) and torch.equal(vp, vp_snap)


def test_paged_cuda_graph_pool_cpu_fallback_and_stats():
    """Verify PagedCUDAGraphPool CPU graceful fallback, EngineStats CG fields, and CLI/Markdown formatting."""
    import w4a16_serve as ws
    import w4a16_bench as wb

    model = _TinyPagedMockModel(vocab_size=64, num_layers=2, num_kv_heads=2, head_dim=16)
    with w4.ContinuousBatchingEngine(
        model,
        max_batch_size=4,
        max_num_blocks=64,
        block_size=8,
        enable_cuda_graph=True,
        cuda_graph_batch_sizes=(1, 2, 4),
        cuda_graph_capture_mode="eager",
    ) as eng:
        assert eng.capture_cuda_graphs() == ()
        outs = eng.generate_batch(
            [[3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4, 5, 6, 7, 8, 9, 10, 12]],
            w4.SamplingParams(max_new_tokens=5, temperature=0.0, ignore_eos=True),
        )
        assert len(outs) == 2
        st = eng.stats()
        assert st.cuda_graph_enabled is False
        assert st.cuda_graph_buckets == ()
        assert st.cuda_graph_decode_steps == 0
        assert st.eager_decode_steps > 0
        assert st.kv_blocks_used == 0

    cache = w4.PagedKVCache(num_blocks=32, block_size=8, num_hidden_layers=2)
    pool = w4.PagedCUDAGraphPool(model, cache, max_batch_size=12, device="cpu")
    assert pool.buckets == (1, 2, 4, 8, 12)
    assert pool.select_bucket(5) == 8
    assert pool.select_bucket(13) is None
    assert pool.captured_buckets == ()
    assert pool.decode([0], [5], [1]) is None
    with pytest.raises(RuntimeError):
        pool.capture_bucket(1)

    s_args = ws.build_arg_parser().parse_args([
        "--model", "demo", "--continuous-batching", "--no-cb-cuda-graph",
        "--cb-cuda-graph-buckets", "1,2,4,8",
    ])
    assert s_args.cb_cuda_graph is False
    assert s_args.cb_cuda_graph_buckets == "1,2,4,8"

    s_args_def = ws.build_arg_parser().parse_args(["--model", "demo", "--continuous-batching"])
    assert s_args_def.cb_cuda_graph is True

    b_args = wb.build_arg_parser().parse_args(["--continuous-batching", "--model", "demo", "--cb-no-cuda-graph"])
    assert b_args.cb_no_cuda_graph is True

    cg_rows = [{
        "kv_cache_dtype": "int4", "num_requests": 16, "seq_tok_s": 25.0, "cb_tok_s": 140.0,
        "cb_cg_tok_s": 420.0, "cg_vs_seq_speedup": 16.8, "cg_vs_eager_speedup": 3.0,
        "speedup": 5.6, "seq_ttft_ms": 20.0, "cb_ttft_ms": 10.0, "prefix_cache_hit_rate": 0.75,
        "peak_kv_mib": 3.59, "cg_decode_steps": 80, "exact_match": "896/896", "leaked_blocks": 0,
    }]
    md = wb.format_continuous_batching_markdown_table(cg_rows)
    assert "CB CG (tok/s)" in md and "420.00" in md and "16.80x" in md and "3.00x" in md and "896/896" in md


# ===========================================================================
# v2.8.0: Structured Outputs (json_object / json_schema) + CB Throughput Tests
# ===========================================================================

class _JsonDummyTokenizer:
    """Minimal byte-free ASCII tokenizer with exact JSON grammar & word pieces."""

    def __init__(self, extra_tokens=()):
        base = [
            "<eos>",
            "{", "}", "[", "]", ":", ",", '"', " ", "\n",
            "true", "false", "null",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", ".", "e",
            "a", "b", "c", "d", "f", "g", "h", "i", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            "name", "age", "active", "role", "admin", "user", "tags", "meta", "score", "note",
            '{"', '":', '",', '"}', r'\"', r'\\', r'\n',
        ]
        for tok in extra_tokens:
            if tok not in base:
                base.append(tok)
        self._id_to_str = base
        self._str_to_id = {s: i for i, s in enumerate(base)}
        self.eos_token_id = 0
        self.all_special_ids = [0]

    def get_vocab(self):
        return dict(self._str_to_id)

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for tid in ids:
            tid = int(tid)
            if skip_special_tokens and tid == self.eos_token_id:
                continue
            if 0 <= tid < len(self._id_to_str):
                out.append(self._id_to_str[tid])
        return "".join(out)

    def encode(self, text, add_special_tokens=False):
        ids = [self._str_to_id.get(ch, 1) for ch in text[:8]]
        return ids or [1]

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


def _run_constrained_loop(proc, tok, preferred_tokens: list[str], max_steps: int = 80) -> tuple[list[int], str]:
    """Greedily decode using preferred_tokens bias while strictly obeying proc's mask."""
    V = len(tok._id_to_str)
    gen: list[int] = []
    for step in range(max_steps):
        logits = torch.zeros(V, dtype=torch.float32)
        # Mild descending bias across vocab so argmax is deterministic
        logits -= torch.arange(V, dtype=torch.float32) * 1e-4
        if step < len(preferred_tokens) and preferred_tokens[step] in tok._str_to_id:
            logits[tok._str_to_id[preferred_tokens[step]]] = 10.0
        masked = proc(gen, logits)
        tid = int(masked.argmax(dim=-1).item())
        gen.append(tid)
        if tid == tok.eos_token_id:
            break
    return gen, tok.decode(gen, skip_special_tokens=True)


def test_v280_validate_json_schema():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "score": {"type": "number"},
            "active": {"type": "boolean"},
            "role": {"type": "string", "enum": ["admin", "user"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "note": {"type": "null"},
            "meta": {
                "type": "object",
                "properties": {"v": {"type": "integer"}},
                "required": ["v"],
                "additionalProperties": False,
            },
        },
        "required": ["name", "age", "active", "role", "meta"],
        "additionalProperties": False,
    }
    good = {
        "name": "alice",
        "age": 30,
        "score": 9.5,
        "active": True,
        "role": "admin",
        "tags": ["a", "b"],
        "note": None,
        "meta": {"v": 2},
    }
    ok, err = w4.validate_json_schema(good, schema)
    assert ok and err == ""

    # Bool must not pass integer
    bad_bool = dict(good, age=True)
    ok, err = w4.validate_json_schema(bad_bool, schema)
    assert not ok and "integer" in err

    # Enum violation
    bad_enum = dict(good, role="guest")
    ok, err = w4.validate_json_schema(bad_enum, schema)
    assert not ok and "enum" in err

    # Missing required
    bad_req = {k: v for k, v in good.items() if k != "name"}
    ok, err = w4.validate_json_schema(bad_req, schema)
    assert not ok and "missing required" in err

    # Additional property disallowed
    bad_addl = dict(good, extra=1)
    ok, err = w4.validate_json_schema(bad_addl, schema)
    assert not ok and "additional property" in err

    # Array item type mismatch
    bad_arr = dict(good, tags=["ok", 123])
    ok, err = w4.validate_json_schema(bad_arr, schema)
    assert not ok and "tags[1]" in err


def test_v280_json_object_logits_processor():
    tok = _JsonDummyTokenizer()
    proc = w4.JsonObjectLogitsProcessor(tok, eos_token_ids=[tok.eos_token_id])
    # First step must allow '{' (or whitespace) and forbid EOS and plain letters
    logits0 = torch.zeros(len(tok._id_to_str))
    m0 = proc([], logits0)
    assert torch.isfinite(m0[tok._str_to_id["{"]])
    assert torch.isinf(m0[tok.eos_token_id])
    assert torch.isinf(m0[tok._str_to_id["name"]])

    # Drive a nested JSON object with array, bool, null, number, escaped string
    pref = [
        "{", '"', "name", '"', ":", '"', "a", r'\"', "b", '"', ",",
        '"', "age", '"', ":", "4", "2", ",",
        '"', "active", '"', ":", "true", ",",
        '"', "note", '"', ":", "null", ",",
        '"', "tags", '"', ":", "[", '"', "x", '"', ",", "1", ".", "5", "]",
        "}",
    ]
    gen, txt = _run_constrained_loop(proc, tok, pref, max_steps=60)
    assert gen[-1] == tok.eos_token_id
    parsed = json.loads(txt)
    assert parsed == {"name": 'a"b', "age": 42, "active": True, "note": None, "tags": ["x", 1.5]}


def test_v280_json_schema_logits_processor_strict():
    tok = _JsonDummyTokenizer()
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "active": {"type": "boolean"},
            "role": {"type": "string", "enum": ["admin", "user"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "meta": {
                "type": "object",
                "properties": {"score": {"type": "number"}},
                "required": ["score"],
                "additionalProperties": False,
            },
        },
        "required": ["name", "age", "active", "role", "tags", "meta"],
        "additionalProperties": False,
    }
    proc = w4.JsonSchemaLogitsProcessor(schema, tok, eos_token_ids=[tok.eos_token_id])

    # Even if logits strongly try to close '}' early before required keys, proc must forbid '}'!
    gen_partial = [tok._str_to_id["{"]]
    m_after_open = proc(gen_partial, torch.zeros(len(tok._id_to_str)))
    assert torch.isinf(m_after_open[tok._str_to_id["}"]]), "Must forbid closing before required keys"

    # Drive full schema-valid object (also test that '.' is forbidden for integer 'age')
    pref = [
        "{",
        '"', "name", '"', ":", '"', "a", '"', ",",
        '"', "age", '"', ":", "2", "5", ",",
        '"', "active", '"', ":", "false", ",",
        '"', "role", '"', ":", '"', "admin", '"', ",",
        '"', "tags", '"', ":", "[", '"', "t", '"', "]", ",",
        '"', "meta", '"', ":", "{", '"', "score", '"', ":", "3", ".", "5", "}",
        "}",
    ]
    proc.reset()
    gen, txt = _run_constrained_loop(proc, tok, pref, max_steps=80)
    assert gen[-1] == tok.eos_token_id
    parsed = json.loads(txt)
    ok, err = w4.validate_json_schema(parsed, schema)
    assert ok, f"Schema validation failed: {err} for {txt!r}"
    assert parsed["age"] == 25 and isinstance(parsed["age"], int)
    assert parsed["role"] == "admin"
    assert parsed["meta"]["score"] == 3.5


def test_v280_build_logits_processor_from_response_format():
    tok = _JsonDummyTokenizer()
    assert w4.build_logits_processor_from_response_format(None, tok) is None
    assert w4.build_logits_processor_from_response_format({"type": "text"}, tok) is None
    p_obj = w4.build_logits_processor_from_response_format({"type": "json_object"}, tok)
    assert isinstance(p_obj, w4.JsonObjectLogitsProcessor)
    p_sch = w4.build_logits_processor_from_response_format(
        {"type": "json_schema", "json_schema": {"name": "t", "schema": {"type": "object"}}},
        tok,
    )
    assert isinstance(p_sch, w4.JsonSchemaLogitsProcessor)
    with pytest.raises(ValueError):
        w4.build_logits_processor_from_response_format({"type": "xml"}, tok)
    with pytest.raises(ValueError):
        w4.build_logits_processor_from_response_format({"type": "json_schema"}, tok)


def test_v280_cb_engine_structured_outputs_and_batched_prefill():
    """Verify ContinuousBatchingEngine with response_format, repetition_penalty, and same-shape batched prefill."""
    tok = _JsonDummyTokenizer()
    V = len(tok._id_to_str)
    # Build a tiny CPU dummy model matching ContinuousBatchingEngine's PagedKVCache interface
    model = _TinyPagedMockModel(vocab_size=V)
    model.eval()
    # Mildly penalize whitespace logits on random-weight mock model so it closes '}' instead of looping on spaces
    with torch.no_grad():
        if hasattr(model, "proj") and hasattr(model.proj, "weight"):
            for ws_tok in (" ", "\n"):
                if ws_tok in tok._str_to_id:
                    model.proj.weight[tok._str_to_id[ws_tok]].zero_()
            model.proj.weight[tok._str_to_id["}"]].fill_(0.5)

    schema = {
        "type": "object",
        "properties": {
            "active": {"type": "boolean"},
            "role": {"type": "string", "enum": ["admin", "user"]},
        },
        "required": ["active", "role"],
        "additionalProperties": False,
    }
    eng = w4.ContinuousBatchingEngine(
        model,
        tok,
        max_batch_size=8,
        max_num_blocks=64,
        block_size=8,
        kv_cache_dtype="fp16",
        enable_prefix_caching=True,
        enable_cuda_graph=False,
        eos_token_id=tok.eos_token_id,
    )
    prompts = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [1, 2, 3, 4, 5, 6, 7, 8, 11, 12],
        [1, 2, 3, 4, 5, 6, 7, 8, 13, 14],
        [1, 2, 3, 4, 5, 6, 7, 8, 15, 16],
    ]
    params = [
        w4.SamplingParams(max_new_tokens=32, temperature=0.0, response_format={"type": "json_object"}),
        w4.SamplingParams(
            max_new_tokens=96,
            temperature=0.0,
            repetition_penalty=1.5,
            response_format={"type": "json_schema", "json_schema": {"name": "s", "schema": schema, "strict": True}},
        ),
        w4.SamplingParams(max_new_tokens=16, temperature=0.0, repetition_penalty=1.2),
        w4.SamplingParams(max_new_tokens=16, temperature=0.0),
    ]
    outs = eng.generate_batch(prompts, sampling_params=params)
    assert len(outs) == 4
    # Request 0: constrained by json_object (starts with '{' and every generated token was valid JSON prefix)
    t0 = outs[0].text.strip()
    assert t0.startswith("{")
    if outs[0].finish_reason == "stop":
        assert isinstance(json.loads(t0), dict)
    # Request 1: valid json_schema
    o1 = json.loads(outs[1].text.strip())
    ok1, err1 = w4.validate_json_schema(o1, schema)
    assert ok1, f"CB json_schema invalid: {err1} ({outs[1].text!r})"
    # Zero leaked blocks
    assert eng.stats().kv_blocks_used == 0


def test_v280_serve_response_format_and_bench_cli():
    import w4a16_serve as ws
    import w4a16_bench as wb

    # Chat completions parsing preserves raw_response_format
    req_chat = ws.parse_chat_completion_request(
        {
            "model": "demo",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}},
            },
        },
        default_model="demo",
    )
    assert req_chat["response_format"] == "json_schema"
    assert req_chat["raw_response_format"]["type"] == "json_schema"

    # /v1/completions also supports response_format and rejects malformed ones with ValueError (HTTP 400)
    req_comp = ws.parse_completion_request(
        {"model": "demo", "prompt": "hi", "response_format": {"type": "json_object"}},
        default_model="demo",
    )
    assert req_comp["response_format"] == "json_object"
    assert req_comp["raw_response_format"] == {"type": "json_object"}

    with pytest.raises(ValueError):
        ws.parse_completion_request(
            {"model": "demo", "prompt": "hi", "response_format": {"type": "bad_type"}},
            default_model="demo",
        )

    # w4a16-bench --structured-json CLI + report formatting
    b_args = wb.build_arg_parser().parse_args(["--structured-json", "--model", "demo"])
    assert b_args.structured_json is True
    sj_rows = [{
        "mode": "mixed json_object + json_schema",
        "requests": 8,
        "valid_json": "8/8",
        "schema_pass": "4/4",
        "tok_s": 312.5,
        "leaked_blocks": 0,
    }]
    md = wb.format_structured_json_markdown_table(sj_rows)
    assert "8/8" in md and "4/4" in md and "312.50" in md
    rep = wb.build_json_report({"version": w4.__version__}, [], structured_json_rows=sj_rows)
    assert "structured_json_results" in rep and len(rep["structured_json_results"]) == 1
    assert w4.__version__ == "2.10.0"


def test_v280_serve_http_response_format_200_and_400():
    """Verify w4a16-serve HTTP /v1/chat/completions with response_format (200 valid JSON + 400 malformed)."""
    import urllib.request
    import urllib.error
    import threading
    import w4a16_serve as ws

    tok = _JsonDummyTokenizer()
    V = len(tok._id_to_str)
    model = _TinyPagedMockModel(vocab_size=V)
    model.eval()
    # Mildly penalize whitespace logits on random-weight mock model so it closes '}' instead of looping on spaces
    with torch.no_grad():
        if hasattr(model, "proj") and hasattr(model.proj, "weight"):
            for ws_tok in (" ", "\n"):
                if ws_tok in tok._str_to_id:
                    model.proj.weight[tok._str_to_id[ws_tok]].zero_()
            model.proj.weight[tok._str_to_id["}"]].fill_(0.5)

    import types as _types
    dec_stub = _types.SimpleNamespace(
        model=model,
        max_cache_len=256,
        kv_cache_dtype="fp16",
        kv_quant_mode="asymmetric",
        kv_group_size=None,
    )
    eng = ws.W4A16ServerEngine(
        decoder=dec_stub,
        tokenizer=tok,
        model_name="tiny-v280",
        max_batch_size=4,
        paged_continuous_batching=True,
        max_num_blocks=64,
        cb_cuda_graph=False,
    )
    server = ws.create_server(eng, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        schema = {
            "type": "object",
            "properties": {
                "active": {"type": "boolean"},
                "role": {"type": "string", "enum": ["admin", "user"]},
            },
            "required": ["active", "role"],
            "additionalProperties": False,
        }
        # 1. Valid json_schema request -> HTTP 200 & schema-valid JSON
        body = json.dumps({
            "model": "tiny-v280",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 96,
            "temperature": 0.0,
            "repetition_penalty": 1.5,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "cfg", "schema": schema, "strict": True},
            },
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        ok, err = w4.validate_json_schema(parsed, schema)
        assert ok, f"HTTP json_schema invalid: {err} ({content!r})"

        # 2. Malformed response_format -> HTTP 400
        bad_body = json.dumps({
            "model": "tiny-v280",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "missing_schema"}},
        }).encode("utf-8")
        bad_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=bad_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req, timeout=10)
            assert False, "Expected HTTP 400 for malformed response_format"
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        server.shutdown()
        server.server_close()
        eng.close()


# =============================================================================
# v2.9.0 Multi-LoRA Concurrent Serving & Adapter-Isolated Prefix Caching Tests
# =============================================================================

def test_lora_w4a16_linear_qkv_swiglu_exactness():
    """Verify W4A16Linear, W4A16QKV, and W4A16SwiGLU LoRA math exactness (uniform & mixed batch)."""
    import torch.nn.functional as F
    torch.manual_seed(42)
    K, N_lin, N_inter = 64, 64, 64
    q_dim, k_dim, v_dim = 64, 32, 32
    gs = 32

    class _MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            lin_o = nn.Linear(K, N_lin, bias=True, dtype=torch.float32)
            self.o_proj = w4.W4A16Linear.from_linear(lin_o, group_size=gs)
            lq = nn.Linear(K, q_dim, bias=True, dtype=torch.float32)
            lk = nn.Linear(K, k_dim, bias=False, dtype=torch.float32)
            lv = nn.Linear(K, v_dim, bias=True, dtype=torch.float32)
            self.qkv_proj = w4.W4A16QKV.from_linears(lq, lk, lv, group_size=gs)
            lg = nn.Linear(K, N_inter, bias=False, dtype=torch.float32)
            lu = nn.Linear(K, N_inter, bias=False, dtype=torch.float32)
            self.swiglu = w4.W4A16SwiGLU.from_gate_up(lg, lu, group_size=gs)

    blk = _MiniBlock()
    lm = w4.attach_lora_manager(blk)
    ad_a = w4.LoRAAdapter.random_for_model(blk, "ad_a", rank=4, alpha=8.0, seed=1, init_scale=0.1)
    ad_b = w4.LoRAAdapter.random_for_model(blk, "ad_b", rank=8, alpha=16.0, seed=2, init_scale=0.1)
    lm.register_adapter(ad_a)
    lm.register_adapter(ad_b)

    x = torch.randn(4, 3, K, dtype=torch.float16)

    # Base fast path
    base_o = blk.o_proj(x)
    base_q, base_k, base_v = blk.qkv_proj(x)
    base_sw = blk.swiglu(x)

    # Verify explicit [None, None, None, None] produces bit-exact base outputs
    with lm.active([None, None, None, None]):
        assert torch.equal(blk.o_proj(x), base_o)
        q0, k0, v0 = blk.qkv_proj(x)
        assert torch.equal(q0, base_q) and torch.equal(k0, base_k) and torch.equal(v0, base_v)
        assert torch.equal(blk.swiglu(x), base_sw)

    # Uniform single-adapter check vs explicit (W_dequant + scaling * B @ A) @ x
    def _ref_delta(x_in, adapter, key):
        a, b = adapter.weights[key]
        return F.linear(F.linear(x_in.to(a.dtype), a) * adapter.scaling, b).to(x_in.dtype)

    with lm.active(["ad_a"] * 4):
        out_o = blk.o_proj(x)
        ref_o = base_o + _ref_delta(x, ad_a, "o_proj")
        assert torch.allclose(out_o, ref_o, atol=2e-3, rtol=2e-3)

        out_q, out_k, out_v = blk.qkv_proj(x)
        assert torch.allclose(out_q, base_q + _ref_delta(x, ad_a, "q_proj"), atol=2e-3, rtol=2e-3)
        assert torch.allclose(out_k, base_k + _ref_delta(x, ad_a, "k_proj"), atol=2e-3, rtol=2e-3)
        assert torch.allclose(out_v, base_v + _ref_delta(x, ad_a, "v_proj"), atol=2e-3, rtol=2e-3)

        # SwiGLU: LoRA delta MUST be applied BEFORE silu(gate) * up!
        w_gu = w4.fast_dequant(blk.swiglu.qweight, blk.swiglu.scales, blk.swiglu.zeros, gs, blk.swiglu.scales.dtype).t()
        gu_base = F.linear(x, w_gu.to(x.dtype))
        g_base, u_base = gu_base.chunk(2, dim=-1)
        ref_sw = F.silu(g_base + _ref_delta(x, ad_a, "gate_proj")) * (u_base + _ref_delta(x, ad_a, "up_proj"))
        out_sw = blk.swiglu(x)
        assert torch.allclose(out_sw, ref_sw, atol=3e-3, rtol=3e-3)

    # Mixed batch across 4 rows: [ad_a, None, ad_b, ad_a] with DIFFERENT ranks (r=4 vs r=8)!
    with lm.active(["ad_a", None, "ad_b", "ad_a"]):
        mix_o = blk.o_proj(x)
        mix_q, mix_k, mix_v = blk.qkv_proj(x)
        mix_sw = blk.swiglu(x)

    # Row 1 (None) must equal base
    assert torch.allclose(mix_o[1], base_o[1], atol=1e-4)
    assert torch.allclose(mix_q[1], base_q[1], atol=1e-4)
    assert torch.allclose(mix_sw[1], base_sw[1], atol=1e-4)

    # Row 0 & 3 (ad_a) must match isolated ad_a
    with lm.active(["ad_a"]):
        iso_o0 = blk.o_proj(x[0:1])[0]
        iso_sw3 = blk.swiglu(x[3:4])[0]
    assert torch.allclose(mix_o[0], iso_o0, atol=2e-3, rtol=2e-3)
    assert torch.allclose(mix_sw[3], iso_sw3, atol=3e-3, rtol=3e-3)

    # Row 2 (ad_b) must match isolated ad_b
    with lm.active(["ad_b"]):
        iso_o2 = blk.o_proj(x[2:3])[0]
        iso_q2, iso_k2, iso_v2 = blk.qkv_proj(x[2:3])
        iso_sw2 = blk.swiglu(x[2:3])[0]
    assert torch.allclose(mix_o[2], iso_o2, atol=2e-3, rtol=2e-3)
    assert torch.allclose(mix_q[2], iso_q2[0], atol=2e-3, rtol=2e-3)
    assert torch.allclose(mix_k[2], iso_k2[0], atol=2e-3, rtol=2e-3)
    assert torch.allclose(mix_v[2], iso_v2[0], atol=2e-3, rtol=2e-3)
    assert torch.allclose(mix_sw[2], iso_sw2, atol=3e-3, rtol=3e-3)


def test_lora_peft_dir_roundtrip_and_bin_fallback(tmp_path):
    """Verify LoRAAdapter.save_peft_dir / from_peft_dir (safetensors + .bin fallback)."""
    lin = nn.Linear(64, 64, bias=False, dtype=torch.float32)
    qmod = w4.W4A16Linear.from_linear(lin, group_size=32)
    ad = w4.LoRAAdapter.random_for_model(qmod, "sql_expert", rank=8, alpha=16.0, target_modules=("linear",), seed=7)
    assert ad.memory_bytes() > 0

    # 1. Standard save_peft_dir + from_peft_dir roundtrip
    d1 = tmp_path / "sql_peft"
    ad.save_peft_dir(str(d1))
    loaded = w4.LoRAAdapter.from_peft_dir(str(d1), name="sql_loaded")
    assert loaded.name == "sql_loaded"
    assert loaded.rank == 8 and loaded.alpha == 16.0 and loaded.scaling == 2.0
    assert set(loaded.weights.keys()) == set(ad.weights.keys())
    for k in ad.weights:
        assert torch.equal(loaded.weights[k][0], ad.weights[k][0].cpu())
        assert torch.equal(loaded.weights[k][1], ad.weights[k][1].cpu())

    # 2. Pure .bin fallback (no safetensors file present)
    d2 = tmp_path / "sql_bin"
    d2.mkdir()
    (d2 / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16.0}), encoding="utf-8")
    torch.save(ad.to_state_dict(prefix="base_model.model."), d2 / "adapter_model.bin")
    loaded_bin = w4.LoRAAdapter.from_peft_dir(str(d2), name="sql_bin")
    assert loaded_bin.rank == 8 and set(loaded_bin.weights.keys()) == set(ad.weights.keys())


def test_paged_kv_adapter_isolated_prefix_cache():
    """Verify PagedKVCache CoW prefix caching strictly isolates namespaces per LoRA adapter."""
    toks = list(range(10, 50))  # 40 tokens -> 2 full blocks of 16 + 8 remainder
    h_base = w4.hash_prefix_block(0, toks[:16])
    h_base_explicit = w4.hash_prefix_block(0, toks[:16], namespace=None)
    h_a = w4.hash_prefix_block(0, toks[:16], namespace="adapter_a")
    h_b = w4.hash_prefix_block(0, toks[:16], namespace="adapter_b")
    assert h_base == h_base_explicit
    assert len({h_base, h_a, h_b}) == 3

    cache = w4.PagedKVCache(num_blocks=32, block_size=16, num_hidden_layers=1, enable_prefix_caching=True)
    # Populate & register prefix for adapter_a
    cache.allocate_seq(1, 0)
    assert cache.match_prefix(1, toks, namespace="adapter_a") == 0
    cache.append_slots(1, len(toks))
    assert cache.register_prefix_blocks(1, toks, namespace="adapter_a") == 2

    # Second request for adapter_a MUST hit 32 tokens (2 blocks) CoW!
    cache.allocate_seq(2, 0)
    assert cache.match_prefix(2, toks, namespace="adapter_a") == 32
    assert cache._seq_block_tables[2][:2] == cache._seq_block_tables[1][:2]

    # Same prompt tokens for adapter_b and base (None) MUST miss (0 cross-adapter contamination)!
    cache.allocate_seq(3, 0)
    assert cache.match_prefix(3, toks, namespace="adapter_b") == 0
    cache.allocate_seq(4, 0)
    assert cache.match_prefix(4, toks, namespace=None) == 0

    for sid in (1, 2, 3, 4):
        cache.free_seq(sid)
    assert cache.utilization()["used_blocks"] == 0


def test_continuous_batching_mixed_multi_lora():
    """Verify ContinuousBatchingEngine runs Base + Adapter A + Adapter B in ONE mixed batch."""
    from types import SimpleNamespace

    class _TinyLoRACausalLM(nn.Module):
        def __init__(self, vocab=64, hidden=32):
            super().__init__()
            self.config = SimpleNamespace(
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                head_dim=16, hidden_size=hidden, vocab_size=vocab, eos_token_id=0,
            )
            self.embed = nn.Embedding(vocab, hidden)
            self.q_proj = w4.W4A16Linear.from_linear(nn.Linear(hidden, hidden, bias=False), group_size=32)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self._attn_impl = "eager"

        def forward(self, input_ids, position_ids=None, cache_position=None, use_cache=True, past_key_values=None, **kw):
            B, S = input_ids.shape
            h = self.embed(input_ids).to(torch.float16)
            h = self.q_proj(h)
            if past_key_values is not None and isinstance(past_key_values, w4.PagedKVCache):
                k = h.view(B, S, 2, 16).transpose(1, 2)
                v = k.clone()
                kc, _vc = past_key_values.layers[0].update(k, v)
                # Mix cached K mean into hidden state so KV isolation directly affects logits!
                ctx = kc.mean(dim=2).reshape(B, 1, -1).to(h.dtype)
                h = h + 0.25 * ctx
            logits = self.lm_head(h.float())
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    torch.manual_seed(123)
    mdl = _TinyLoRACausalLM()
    lm = w4.attach_lora_manager(mdl)
    ad_a = w4.LoRAAdapter.random_for_model(mdl, "adapter_a", rank=4, alpha=16.0, target_modules=("q_proj",), seed=11, init_scale=0.35)
    ad_b = w4.LoRAAdapter.random_for_model(mdl, "adapter_b", rank=8, alpha=32.0, target_modules=("q_proj",), seed=22, init_scale=0.35)
    lm.register_adapter(ad_a)
    lm.register_adapter(ad_b)

    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]

    # Isolated references
    refs = {}
    for lid in (None, "adapter_a", "adapter_b"):
        eng_ref = w4.ContinuousBatchingEngine(
            mdl, max_batch_size=1, max_num_blocks=32, block_size=16,
            enable_prefix_caching=False, eos_token_id=0, lora_manager=lm,
        )
        try:
            out = eng_ref.generate_batch([prompt], sampling_params=w4.SamplingParams(max_new_tokens=6, temperature=0.0, lora_id=lid))[0]
            refs[lid] = out.generated_ids
        finally:
            eng_ref.close()

    # Unknown adapter must raise ValueError
    eng = w4.ContinuousBatchingEngine(
        mdl, max_batch_size=4, max_num_blocks=64, block_size=16,
        enable_prefix_caching=True, eos_token_id=0, lora_manager=lm,
    )
    try:
        try:
            eng.add_request(prompt, sampling_params=w4.SamplingParams(max_new_tokens=4, lora_id="nonexistent"))
            assert False, "Expected ValueError for unknown lora_id"
        except ValueError:
            pass

        # Mixed batch: [None, adapter_a, adapter_b, adapter_a]
        lids = [None, "adapter_a", "adapter_b", "adapter_a"]
        sps = [w4.SamplingParams(max_new_tokens=6, temperature=0.0, lora_id=lid) for lid in lids]
        outs = eng.generate_batch([prompt] * 4, sampling_params=sps)
        for o, lid in zip(outs, lids):
            assert o.generated_ids == refs[lid], f"Mismatch for {lid}: {o.generated_ids} != {refs[lid]}"
        # Second adapter_a request should hit the CoW prefix cache (16 tokens), while adapter_b & base get 0!
        assert outs[3].cached_prompt_tokens == 16
        assert outs[2].cached_prompt_tokens == 0
        st = eng.stats()
        assert st.kv_blocks_used == 0
        assert set(st.lora_adapters_loaded) == {"adapter_a", "adapter_b"}
        assert st.lora_memory_mib >= 0.0
    finally:
        eng.close()


def test_serve_multi_lora_http_endpoints(tmp_path):
    """Verify w4a16-serve GET /v1/models, POST /v1/lora/load, /v1/lora/unload, and adapter routing."""
    import w4a16_serve as w4_serve
    import threading
    import urllib.error
    import urllib.request
    from types import SimpleNamespace

    class _TinyTok:
        eos_token_id = 0
        def encode(self, text, add_special_tokens=True):
            return [1, 2, 3, 4]
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(f"t{i}" for i in ids)
        def __call__(self, text, return_tensors=None, add_special_tokens=True):
            ids = [1, 2, 3, 4]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([ids], dtype=torch.long)}
            return {"input_ids": ids}

    class _TinyServeLM(nn.Module):
        def __init__(self, vocab=32, hidden=32):
            super().__init__()
            self.config = SimpleNamespace(
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                head_dim=16, hidden_size=hidden, vocab_size=vocab, eos_token_id=0,
            )
            self.embed = nn.Embedding(vocab, hidden)
            self.q_proj = w4.W4A16Linear.from_linear(nn.Linear(hidden, hidden, bias=False), group_size=32)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids, position_ids=None, cache_position=None, use_cache=True, past_key_values=None, **kw):
            B, S = input_ids.shape
            h = self.q_proj(self.embed(input_ids).to(torch.float16))
            if past_key_values is not None and isinstance(past_key_values, w4.PagedKVCache):
                k = h.view(B, S, 2, 16).transpose(1, 2)
                past_key_values.layers[0].update(k, k.clone())
            return SimpleNamespace(logits=self.lm_head(h.float()), past_key_values=past_key_values)

    torch.manual_seed(99)
    mdl = _TinyServeLM()
    ad_a = w4.LoRAAdapter.random_for_model(mdl, "alpha", rank=4, alpha=16.0, target_modules=("q_proj",), seed=1, init_scale=0.5)
    ad_b = w4.LoRAAdapter.random_for_model(mdl, "beta", rank=4, alpha=16.0, target_modules=("q_proj",), seed=2, init_scale=0.5)
    dir_a = tmp_path / "alpha"
    dir_b = tmp_path / "beta"
    ad_a.save_peft_dir(str(dir_a))
    ad_b.save_peft_dir(str(dir_b))

    fake_dec = SimpleNamespace(model=mdl, device=torch.device("cpu"), kv_cache_dtype="fp16", kv_quant_mode="asymmetric", kv_group_size=None, max_cache_len=128)
    eng = w4_serve.W4A16ServerEngine(
        decoder=fake_dec,
        tokenizer=_TinyTok(),
        model_name="base-tiny",
        paged_continuous_batching=True,
        max_batch_size=4,
        max_num_blocks=64,
        cb_cuda_graph=False,
        lora_adapters={"alpha": str(dir_a)},
    )
    server = w4_serve.create_server(eng, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    def _req(method, path, payload=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        r = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method=method,
        )
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    try:
        # 1. GET /v1/models lists base + startup adapter 'alpha'
        st, models = _req("GET", "/v1/models")
        assert st == 200
        ids = [m["id"] for m in models["data"]]
        assert ids == ["base-tiny", "alpha"]
        assert models["data"][1]["parent"] == "base-tiny"

        # 2. POST /v1/lora/load dynamically loads 'beta'
        st, meta = _req("POST", "/v1/lora/load", {"name": "beta", "path": str(dir_b)})
        assert st == 200 and meta["name"] == "beta" and meta["rank"] == 4

        # Invalid path -> HTTP 400
        try:
            _req("POST", "/v1/lora/load", {"name": "bad", "path": str(tmp_path / "missing")})
            assert False, "Expected HTTP 400 for missing path"
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # 3. /health and /v1/metrics report loaded adapters
        st, health = _req("GET", "/health")
        assert st == 200 and set(health["lora_adapters"]) == {"alpha", "beta"}

        # 4. /v1/chat/completions routes by model name
        outputs = {}
        for mname in ("base-tiny", "alpha", "beta"):
            st, resp = _req(
                "POST",
                "/v1/chat/completions",
                {"model": mname, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "temperature": 0.0},
            )
            assert st == 200
            outputs[mname] = resp["choices"][0]["message"]["content"]
        assert len(set(outputs.values())) >= 2, f"Expected adapters to alter outputs: {outputs}"

        # 5. POST /v1/lora/unload
        st, ures = _req("POST", "/v1/lora/unload", {"name": "beta"})
        assert st == 200 and ures["status"] == "unloaded"
        try:
            _req("POST", "/v1/lora/unload", {"name": "beta"})
            assert False, "Expected HTTP 404 for already-unloaded adapter"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        server.shutdown()
        server.server_close()
        eng.close()


# ---------------------------------------------------------------------------
# v2.10.0: True token-by-token streaming + OpenAI SSE
# ---------------------------------------------------------------------------

class _StreamTok:
    eos_token_id = 2

    def __call__(self, text, return_tensors="pt"):
        ids = [3 + (ord(c) % 50) for c in text][:36] or [5]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for i in ids:
            t = int(i)
            if skip_special_tokens and t in (0, 2):
                continue
            out.append(f"t{t}")
        return " ".join(out)


class _Utf8HoldTok:
    """Tokenizer whose first generated piece is an incomplete UTF-8 sequence for '你'."""

    eos_token_id = 2
    _pieces = {
        10: b"\xe4\xbd",
        11: b"\xa0",
        12: b"!",
    }

    def decode(self, ids, skip_special_tokens=True):
        raw = b"".join(self._pieces.get(int(i), b"") for i in ids)
        return raw.decode("utf-8", errors="replace")


def test_v2100_incremental_decode_holds_incomplete_utf8():
    tok = _Utf8HoldTok()
    delta, emitted = w4.incremental_decode_delta(tok, [10], "", finished=False)
    assert delta == ""
    assert emitted == ""
    delta, emitted = w4.incremental_decode_delta(tok, [10, 11], emitted, finished=False)
    assert delta == "你"
    assert "\ufffd" not in delta
    delta, emitted = w4.incremental_decode_delta(tok, [10, 11, 12], emitted, finished=True)
    assert delta == "!"
    assert emitted == "你!"


@pytest.mark.parametrize("kv_dtype", ["fp16", "int4"])
def test_v2100_cb_generate_stream_matches_non_streaming(kv_dtype):
    """Streamed tokens concatenate identically to generate_batch, with 0 leaked KV blocks."""
    model = _TinyPagedMockModel(vocab_size=64, num_layers=2, num_kv_heads=2, head_dim=16)
    tok = _StreamTok()
    prompt = list(range(10, 28))
    params = w4.SamplingParams(max_new_tokens=8, temperature=0.0, ignore_eos=True)

    with w4.ContinuousBatchingEngine(
        model, tok, max_batch_size=2, max_num_blocks=64, block_size=16,
        kv_cache_dtype=kv_dtype, enable_prefix_caching=True, prefill_chunk_size=16,
        eos_token_id=2,
    ) as eng:
        ref = eng.generate_batch([prompt], sampling_params=params)[0]
        events = list(eng.generate_stream(prompt, sampling_params=params))
        token_events = [e for e in events if e.token_id is not None]
        streamed_ids = [e.token_id for e in token_events]
        assert streamed_ids == ref.generated_ids
        assert "".join(e.text_delta for e in events) == tok.decode(ref.generated_ids, skip_special_tokens=True)
        assert events[-1].finished is True
        assert events[-1].finish_reason in ("stop", "length")
        assert events[-1].prompt_tokens == len(prompt)
        assert events[-1].completion_tokens == len(ref.generated_ids)
        assert events[0].ttft_ms is not None and events[0].ttft_ms >= 0.0
        assert events[-1].tok_per_sec is not None and events[-1].tok_per_sec >= 0.0
        # Tokens must arrive as separate events, not one buffered payload.
        assert len(token_events) == len(ref.generated_ids)
        assert all(not e.finished for e in token_events[:-1])
        st = eng.stats()
        assert st.kv_blocks_used == 0
        assert st.active_requests == 0


def test_v2100_cb_stream_early_cancel_frees_kv_blocks():
    """Aborting a streaming request mid-generation frees 100% of its KV blocks."""
    model = _TinyPagedMockModel(vocab_size=64, num_layers=2, num_kv_heads=2, head_dim=16)
    tok = _StreamTok()
    prompt = list(range(8, 40))
    params = w4.SamplingParams(max_new_tokens=24, temperature=0.0, ignore_eos=True)

    with w4.ContinuousBatchingEngine(
        model, tok, max_batch_size=2, max_num_blocks=64, block_size=16,
        kv_cache_dtype="fp16", enable_prefix_caching=True, eos_token_id=2,
    ) as eng:
        gen = eng.generate_stream(prompt, sampling_params=params)
        first = next(gen)
        assert first.token_id is not None
        assert eng.stats().kv_blocks_used > 0
        gen.close()
        st = eng.stats()
        assert st.kv_blocks_used == 0
        assert st.active_requests == 0
        assert st.aborted_requests >= 1

        # submit_streaming + abort_request also releases blocks immediately
        rid = eng.submit_streaming(prompt, sampling_params=params)
        eng.step()
        assert eng.stats().kv_blocks_used > 0
        assert eng.abort_request(rid) is True
        assert eng.stats().kv_blocks_used == 0


def test_v2100_cb_stream_multi_lora_and_prefix_cache():
    """Streaming with Multi-LoRA matches non-streaming output and reuses adapter-isolated prefixes."""
    from types import SimpleNamespace

    class _TinyLoRACausalLM(nn.Module):
        def __init__(self, vocab=64, hidden=32):
            super().__init__()
            self.config = SimpleNamespace(
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                head_dim=16, hidden_size=hidden, vocab_size=vocab, eos_token_id=0,
            )
            self.embed = nn.Embedding(vocab, hidden)
            self.q_proj = w4.W4A16Linear.from_linear(nn.Linear(hidden, hidden, bias=False), group_size=32)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids, position_ids=None, cache_position=None, use_cache=True, past_key_values=None, **kw):
            B, S = input_ids.shape
            h = self.embed(input_ids).to(torch.float16)
            h = self.q_proj(h)
            if past_key_values is not None and isinstance(past_key_values, w4.PagedKVCache):
                k = h.view(B, S, 2, 16).transpose(1, 2)
                v = k.clone()
                kc, _vc = past_key_values.layers[0].update(k, v)
                ctx = kc.mean(dim=2).reshape(B, 1, -1).to(h.dtype)
                h = h + 0.25 * ctx
            logits = self.lm_head(h.float())
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    torch.manual_seed(123)
    mdl = _TinyLoRACausalLM()
    lm = w4.attach_lora_manager(mdl)
    ad_a = w4.LoRAAdapter.random_for_model(mdl, "adapter_a", rank=4, alpha=16.0, target_modules=("q_proj",), seed=11, init_scale=0.35)
    lm.register_adapter(ad_a)
    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    tok = _StreamTok()
    tok.eos_token_id = 0

    eng = w4.ContinuousBatchingEngine(
        mdl, tok, max_batch_size=2, max_num_blocks=64, block_size=16,
        enable_prefix_caching=True, eos_token_id=0, lora_manager=lm,
    )
    try:
        params = w4.SamplingParams(max_new_tokens=6, temperature=0.0, ignore_eos=True, lora_id="adapter_a")
        ref = eng.generate_batch([prompt], sampling_params=params)[0]
        streamed = list(eng.generate_stream(prompt, sampling_params=params))
        streamed_ids = [e.token_id for e in streamed if e.token_id is not None]
        assert streamed_ids == ref.generated_ids
        # Second identical adapter_a stream should hit the isolated CoW prefix (16 tokens).
        streamed2 = list(eng.generate_stream(prompt, sampling_params=params))
        assert streamed2[-1].cached_prompt_tokens == 16
        base_params = w4.SamplingParams(max_new_tokens=6, temperature=0.0, ignore_eos=True, lora_id=None)
        base_stream = list(eng.generate_stream(prompt, sampling_params=base_params))
        assert base_stream[-1].cached_prompt_tokens == 0
        assert eng.stats().kv_blocks_used == 0
    finally:
        eng.close()


def test_v2100_serve_openai_sse_stream_include_usage_and_lora(tmp_path):
    """HTTP stream:true returns OpenAI SSE chunks, usage, [DONE], X-Accel-Buffering, and lora_id routing."""
    import threading
    import urllib.request
    import w4a16_serve as w4_serve
    from types import SimpleNamespace

    class _TinyServeLM(nn.Module):
        def __init__(self, vocab=64, hidden=32):
            super().__init__()
            self.config = SimpleNamespace(
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                head_dim=16, hidden_size=hidden, vocab_size=vocab, eos_token_id=2,
            )
            self.embed = nn.Embedding(vocab, hidden)
            self.q_proj = w4.W4A16Linear.from_linear(nn.Linear(hidden, hidden, bias=False), group_size=32)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids, position_ids=None, cache_position=None, use_cache=True, past_key_values=None, **kw):
            B, S = input_ids.shape
            h = self.embed(input_ids).to(torch.float16)
            h = self.q_proj(h)
            if past_key_values is not None and isinstance(past_key_values, w4.PagedKVCache):
                k = h.view(B, S, 2, 16).transpose(1, 2)
                kc, _vc = past_key_values.layers[0].update(k, k.clone())
                ctx = kc.mean(dim=2).reshape(B, 1, -1).to(h.dtype)
                h = h + 0.25 * ctx
            logits = self.lm_head(h.float())
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    torch.manual_seed(7)
    mdl = _TinyServeLM()
    lm = w4.attach_lora_manager(mdl)
    adapter = w4.LoRAAdapter.random_for_model(mdl, "alpha", rank=4, alpha=16.0, target_modules=("q_proj",), seed=3, init_scale=0.4)
    adapter_dir = tmp_path / "alpha"
    adapter.save_peft_dir(str(adapter_dir))

    fake_dec = SimpleNamespace(
        model=mdl, device=torch.device("cpu"), kv_cache_dtype="fp16",
        kv_quant_mode="asymmetric", kv_group_size=None, max_cache_len=128,
    )
    eng = w4_serve.W4A16ServerEngine(
        decoder=fake_dec,
        tokenizer=_StreamTok(),
        model_name="base-tiny",
        paged_continuous_batching=True,
        max_batch_size=4,
        max_num_blocks=64,
        cb_cuda_graph=False,
        lora_adapters={"alpha": str(adapter_dir)},
    )
    server = w4_serve.create_server(eng, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    def _post_sse(payload):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        frames = []
        arrival = []
        with urllib.request.urlopen(req, timeout=15) as resp:
            assert resp.status == 200
            ctype = resp.headers.get("Content-Type", "")
            assert "text/event-stream" in ctype
            assert "utf-8" in ctype.lower()
            assert resp.headers.get("Cache-Control") == "no-cache"
            assert resp.headers.get("X-Accel-Buffering") == "no"
            saw_done = False
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                arrival.append(line)
                if line == "data: [DONE]":
                    saw_done = True
                    break
                frames.append(json.loads(line[6:]))
        return frames, saw_done, arrival

    try:
        frames, saw_done, arrival = _post_sse({
            "model": "base-tiny",
            "messages": [{"role": "user", "content": "hello stream"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert saw_done
        assert arrival[-1] == "data: [DONE]"
        assert frames[0]["object"] == "chat.completion.chunk"
        assert frames[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
        assert frames[0]["choices"][0]["finish_reason"] is None
        content_frames = [
            f for f in frames
            if f.get("choices") and f["choices"][0].get("delta", {}).get("content")
        ]
        assert len(content_frames) >= 2, "tokens must arrive incrementally, not as one buffered chunk"
        # Role chunk must be a distinct earlier SSE event than the first content delta.
        assert arrival[0].startswith("data: ")
        assert json.loads(arrival[0][6:])["choices"][0]["delta"].get("role") == "assistant"
        finish_frames = [
            f for f in frames
            if f.get("choices") and f["choices"][0].get("finish_reason") in ("stop", "length")
        ]
        assert finish_frames, frames
        usage_frames = [f for f in frames if f.get("choices") == [] and "usage" in f]
        assert len(usage_frames) == 1
        usage = usage_frames[0]["usage"]
        assert usage["completion_tokens"] >= 1
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        streamed_text = "".join(f["choices"][0]["delta"]["content"] for f in content_frames)

        # Non-streaming parity
        body = json.dumps({
            "model": "base-tiny",
            "messages": [{"role": "user", "content": "hello stream"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            ns = json.loads(resp.read().decode("utf-8"))
        assert ns["choices"][0]["message"]["content"] == streamed_text

        # Explicit lora_id and model:base:lora_id both route to the adapter
        for payload in (
            {"model": "base-tiny", "lora_id": "alpha", "messages": [{"role": "user", "content": "hello stream"}],
             "max_tokens": 4, "temperature": 0.0, "stream": True},
            {"model": "base-tiny:alpha", "messages": [{"role": "user", "content": "hello stream"}],
             "max_tokens": 4, "temperature": 0.0, "stream": True},
        ):
            lframes, lsaw, _ = _post_sse(payload)
            assert lsaw
            assert lframes[0]["choices"][0]["delta"].get("role") == "assistant"
            assert any(f.get("choices") and f["choices"][0].get("delta", {}).get("content") for f in lframes)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["kv_blocks_used"] == 0
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
        t.join(timeout=5)


def test_v2100_serve_sse_client_disconnect_frees_kv_blocks():
    """HTTP client disconnect mid-stream cancels generation and frees paged KV blocks."""
    import http.client
    import threading
    import time
    import w4a16_serve as w4_serve
    from types import SimpleNamespace

    model = _TinyPagedMockModel(vocab_size=64, num_layers=2, num_kv_heads=2, head_dim=16)
    fake_dec = SimpleNamespace(
        model=model, device=torch.device("cpu"), kv_cache_dtype="fp16",
        kv_quant_mode="asymmetric", kv_group_size=None, max_cache_len=256,
    )
    eng = w4_serve.W4A16ServerEngine(
        decoder=fake_dec,
        tokenizer=_StreamTok(),
        model_name="tiny-mock",
        paged_continuous_batching=True,
        max_batch_size=2,
        max_num_blocks=64,
        cb_cuda_graph=False,
    )
    server = w4_serve.create_server(eng, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        payload = json.dumps({
            "messages": [{"role": "user", "content": "disconnect me please"}],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": True,
        })
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        # Read the role chunk, then drop the connection while tokens are still generating.
        _ = resp.readline()
        resp.close()
        conn.close()

        deadline = time.perf_counter() + 3.0
        health = {}
        while time.perf_counter() < deadline:
            health = eng.health_info()
            if health.get("kv_blocks_used", 1) == 0 and health.get("active_requests", 1) == 0:
                break
            time.sleep(0.02)
        assert health.get("kv_blocks_used") == 0, health
        assert eng.metrics_info()["cancelled_requests_total"] >= 1
    finally:
        server.shutdown()
        server.server_close()
        eng.close()
        th.join(timeout=5)
