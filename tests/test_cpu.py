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
