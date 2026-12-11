"""CPU wiring checks; MINIMIND_SOURCE enables the pinned upstream integration."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def example():
    pytest.importorskip("torch")
    from bo_kernel_tuner.examples import minimind_prefill

    return minimind_prefill


def test_ragged_layout_and_module_eps(example):
    torch = example.torch
    x = torch.randn(17, 2, 768).transpose(0, 1)
    assert not x.is_contiguous()
    weight = torch.nn.Parameter(torch.linspace(-0.7, 1.5, 768))
    original = SimpleNamespace(weight=weight, eps=0.25)
    calls = []

    def record(flat, w, out, params, epsilon):
        assert flat.shape == (34, 768) and flat.is_contiguous() and out.is_contiguous()
        assert w is weight and params == example.PARAMS and epsilon == 0.25
        calls.append(1)
        example.cpu_reference(flat, w, out, params, epsilon)

    norm = example.DecoderRMSNorm(original, record)
    with torch.inference_mode():
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.25) * weight
        torch.testing.assert_close(norm(x), expected, atol=0, rtol=0)
        with pytest.raises(ValueError, match="batch, sequence, hidden"):
            norm(x.flatten(0, 1))
        with pytest.raises(ValueError, match="batch, sequence, hidden"):
            norm(x[..., :-1])
    assert norm.calls == len(calls) == 1


def test_failed_launch_does_not_count_or_fall_back(example):
    def fail(*args, **kwargs):
        raise RuntimeError("launch failed")

    torch = example.torch
    norm = example.DecoderRMSNorm(SimpleNamespace(weight=torch.ones(8), eps=1e-6), fail)
    with pytest.raises(RuntimeError, match="launch failed"):
        norm(torch.ones(1, 3, 8))
    assert norm.calls == 0


def test_numeric_gate(example):
    torch = example.torch
    x = torch.tensor([1.0, 1.5])
    assert example.compare(x, x, 0, 0)["passed"]
    assert not example.compare(x + 0.5, x, 0.01, 0.01)["passed"]
    nonfinite = example.compare(x * float("nan"), x, 0.01, 0.01)
    assert not nonfinite["passed"] and nonfinite["max_abs"] is None


def test_pair_order_and_units(example, monkeypatch):
    clock = 0
    order = []

    def call(arm, cost):
        nonlocal clock
        order.append(arm)
        clock += cost

    monkeypatch.setattr(example.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(example, "perf_counter_ns", lambda: clock)
    result = example.paired_times(
        lambda: call("N", 2_000_000),
        lambda: call("T", 3_000_000),
        warmup=1,
        repeats=4,
        inner=2,
        tokens=128,
    )
    assert "".join(order) == "NT" + "NNTTTTNN" * 2
    assert result["native"]["samples_ms"] == [2] * 4 and result["triton"]["latency_ms"] == 3
    assert result["speedup"] == pytest.approx(2 / 3) and result["latency_change_pct"] == 50
    assert result["native"]["tokens_per_second"] == 64000
    assert result["tokens_per_second_change_pct"] == pytest.approx(-100 / 3)


def test_pinned_model_cpu(example):
    source = os.getenv("MINIMIND_SOURCE")
    if not source:
        pytest.skip("Set MINIMIND_SOURCE to the pinned MiniMind checkout")
    import copy

    torch = example.torch
    with torch.inference_mode():
        native, weights = example.load_model(Path(source), None, 42)
        assert weights == {"source": "seeded initialization", "seed": 42}
        candidate = copy.deepcopy(native)
        before = dict(candidate.named_modules())
        state = candidate.state_dict(keep_vars=True)
        norms = example.install_candidate(candidate, example.cpu_reference)
        after = dict(candidate.named_modules())
        assert len(norms) == 16
        assert set(norms) == {k for k in before if after[k] is not before[k]}
        assert set(state) == set(candidate.state_dict())
        assert all(state[k] is v for k, v in candidate.state_dict(keep_vars=True).items())
        assert candidate.lm_head.weight is candidate.model.embed_tokens.weight
        assert all(type(m).__name__ == "RMSNorm" for m in example.decoder_norms(native).values())
        ids = torch.arange(34).reshape(2, 17)
        checks, activation = example.check_shape(native, candidate.eval(), norms, ids)
        assert checks["passed"] and sum(checks["calls_by_layer"].values()) == 16
        assert checks["logits_shape"] == [2, 17, 6400] and activation.shape == (2, 17, 768)
        # Bypass one adapter: an identical numerical result must still fail coverage.
        candidate.model.layers[2].input_layernorm = native.model.layers[2].input_layernorm
        with pytest.raises(RuntimeError, match="Incomplete decoder norm execution"):
            example.check_shape(native, candidate, norms, ids)


@pytest.mark.compile
@pytest.mark.parametrize("rows", [127, 128, 512])
def test_minimind_rmsnorm_offline_compile(rows):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from bo_kernel_tuner.kernels.rmsnorm import _rmsnorm

    source = ASTSource(
        _rmsnorm,
        signature={p: "*fp16" for p in ("X", "W", "Y")},
        constexprs=dict(M=rows, N=768, EPS=1e-6, BLOCK=1024, ROWS_PER_CTA=4),
    )
    binary = triton.compile(source, target=GPUTarget("cuda", 89, 32), options={"num_warps": 4})
    assert binary.asm["cubin"]
