"""Same kernel math in a separate interpreter invocation and on real CUDA devices."""

import os
from dataclasses import asdict

import pytest

from bo_kernel_tuner.configs.search_spaces import Workload
from bo_kernel_tuner.tests.test_correctness import selected_cuda_device
from bo_kernel_tuner.tuner.hardware import Hardware
from bo_kernel_tuner.tuner.worker import (
    Measurement,
    causal_reference,
    check_output,
    evaluate_confirmation,
    flash_baseline,
    prepare,
)

TILE = dict(BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2)
LENGTHS = (1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513)


@pytest.fixture(scope="module", params=["interpreter", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    if request.param == "interpreter":
        if not interpreting:
            pytest.skip("Set TRITON_INTERPRET=1 in a fresh process to exercise the CPU interpreter")
        return torch.device("cpu")
    if interpreting:
        pytest.fail("Do not mix interpretation with CUDA validation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return selected_cuda_device(torch)


def run_checked(q, k, v, params=TILE):
    import torch

    from bo_kernel_tuner.kernels.flash_attn_fwd import launch

    # Guard both ends as well as poisoning every logical element.
    buf = q.new_full((q.numel() + 32,), -123)
    out = buf[16:-16].view_as(q).fill_(float("nan"))
    launch(q, k, v, out, params)
    ref = causal_reference(q, k, v)
    check_output(out, ref, "fp16")
    assert torch.all(buf[:16] == -123) and torch.all(buf[-16:] == -123)
    if q.is_cuda:
        check_output(flash_baseline(q, k, v), ref, "fp16")
    return out


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("d", [64, 128])
def test_attention_tails(device, length, d):
    import torch

    rng = torch.Generator(device=device).manual_seed(17)
    q, k, v = torch.randn(
        3, 1, 1, length, d, generator=rng, dtype=torch.float16, device=device
    ).unbind()
    run_checked(q, k, v)
    # Validate the blocked reference across the 256-row chunk boundary.
    if length == 513:
        dense = torch.nn.functional.scaled_dot_product_attention(
            q.double(), k.double(), v.double(), is_causal=True, dropout_p=0.0
        )
        torch.testing.assert_close(causal_reference(q, k, v), dense.float(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("d", [64, 128])
def test_zero_scores_multi_batch_head_and_future_invariance(device, d):
    import torch

    length = 129
    z = torch.zeros(2, 3, length, d, device=device, dtype=torch.float16)
    v = (
        torch.arange(length, device=device, dtype=torch.float16)[None, None, :, None]
        .expand_as(z)
        .clone()
    )
    v += torch.arange(6, device=device, dtype=torch.float16).reshape(2, 3, 1, 1)
    mean = v.float().cumsum(-2) / torch.arange(1, length + 1, device=device)[:, None]
    torch.testing.assert_close(run_checked(z, z, v).float(), mean, rtol=0, atol=0)
    rng = torch.Generator(device=device).manual_seed(18)
    q, k, v = torch.randn(3, *z.shape, device=device, dtype=z.dtype, generator=rng).unbind()
    q.mul_(8)
    k.mul_(8)
    params = dict(TILE, BLOCK_M=128, BLOCK_N=32)
    expected = run_checked(q, k, v, params)
    k[:, :, 65:, :].neg_()
    v[:, :, 65:, :].add_(2.0)
    changed = run_checked(q, k, v, params)
    assert torch.equal(expected[:, :, :65, :], changed[:, :, :65, :])
    assert not torch.equal(expected[:, :, 65:, :], changed[:, :, 65:, :])


def test_worker_preparation_and_invalid_launch(device):
    import torch

    from bo_kernel_tuner.kernels.flash_attn_fwd import launch

    w = Workload("flash_attn_fwd", model_batch=2, q_heads=2, kv_heads=2, seq_len=67)
    call, out, ref = prepare(w, device, 17, 1)
    assert out.shape == (2, 2, 67, 64)
    call(dict(TILE, BLOCK_N=64))
    check_output(out, ref, "fp16")
    other, _, same = prepare(w, device, 17, 1, "torch")
    assert torch.equal(ref, same)
    if device.type == "cpu":
        with pytest.raises(ValueError, match="CUDA"):
            other(None)
    else:
        check_output(other(None), same, "fp16")
    q = torch.zeros_like(out)
    for bad in [q.float(), q[:, 0:1], q.repeat(1, 1, 1, 2)[..., ::2]]:
        with pytest.raises(ValueError, match="matching contiguous"):
            launch(q, bad, q, out, TILE)
    with pytest.raises(ValueError, match="overlap"):
        launch(q, q, q, q, TILE)
    with pytest.raises(ValueError, match="prune_bn_gt_bm"):
        launch(q, q, q, out, dict(TILE, BLOCK_M=32, BLOCK_N=64))


@pytest.mark.gpu
def test_flash_sdpa_graph_pair():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from bo_kernel_tuner.tuner.confirmation import validate_pair

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.fail("Interpreter results cannot be timed")
    device = selected_cuda_device(torch)
    w = Workload("flash_attn_fwd", seq_len=129)
    config = Measurement(2, 3, 2, 2)
    order = ["torch", "candidate"]
    pair = evaluate_confirmation(
        dict(
            workload=asdict(w),
            measurement=asdict(config),
            params=TILE,
            device=device.index,
            order=order,
        )
    )
    pair["status"] = "ok"
    validate_pair(
        pair,
        dict(order=order, data_seed=w.data_seed),
        Hardware.detect(device.index).to_dict(),
        w,
        config,
    )
