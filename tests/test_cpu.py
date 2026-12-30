import copy
import json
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

