"""Attention workload, dry run, and search accounting. No torch, CUDA or Triton needed."""

import json
from collections import Counter
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from bo_kernel_tuner.configs.search_spaces import Workload, grid_configs, search_space
from bo_kernel_tuner.run_benchmark import app
from bo_kernel_tuner.tuner.engine import EvaluationFailure, run_search
from bo_kernel_tuner.tuner.hardware import prune_reason, resource_estimate
from bo_kernel_tuner.tuner.transfer import load_warm_start

KERNEL = "flash_attn_fwd"


@pytest.mark.parametrize(
    "opts",
    [
        {"model_batch": 0},
        {"seq_len": -1},
        {"q_heads": 0, "kv_heads": 0},
        {"seq_len": 1.5},
        {"head_dim": True},
        {"kv_heads": 4},
        {"head_dim": 96},
        {"layout": "BSHD"},
        {"causal": False},
        {"causal": 1},
        {"dtype": "bf16"},
    ],
)
def test_reject_unsupported_attention(opts):
    with pytest.raises(ValueError):
        Workload(KERNEL, **opts)


def test_attention_signature_and_legacy_roundtrip():
    w = Workload(KERNEL, model_batch=2, q_heads=3, kv_heads=3, seq_len=65, head_dim=128)
    assert w.signature() == dict(
        kernel=KERNEL,
        dtype="fp16",
        data_seed=17,
        model_batch=2,
        q_heads=3,
        kv_heads=3,
        seq_len=65,
        head_dim=128,
        layout="BHSD_contiguous",
        causal=True,
    )
    assert replace(w, m=7, n=3, k=88, epsilon=0.01).signature() == w.signature()
    for changes in (
        {"seq_len": 66},
        {"head_dim": 64},
        {"model_batch": 1},
        {"q_heads": 1, "kv_heads": 1},
        {"data_seed": 19},
    ):
        assert replace(w, **changes).signature() != w.signature()
    common = dict(kernel="gemm", dtype="fp16", data_seed=17, n=1024)
    for sig in (
        w.signature(),
        dict(common, m=1024, k=1024),
        dict(common, kernel="rmsnorm", m=1024, epsilon=1e-6),
        dict(common, kernel="moe_grouped_gemm", k=1024, expert_tokens=[64, 128, 256, 512]),
    ):
        assert Workload(**sig).signature() == sig


@pytest.mark.parametrize(
    "d,expected",
    [
        (64, {"attempt": 30, "prune_bn_gt_d": 18, "prune_bn_gt_bm": 6}),
        (128, {"attempt": 36, "prune_bn_gt_bm": 18}),
    ],
)
def test_attention_inventory(hardware, d, expected):
    grid = list(grid_configs(search_space(KERNEL)))
    assert len(grid) == len({tuple(p.items()) for p in grid}) == 54
    assert Counter(prune_reason(hardware, KERNEL, p, d) or "attempt" for p in grid) == expected
    assert all(
        not prune_reason(hardware, KERNEL, p, d)
        for p in grid_configs(search_space(KERNEL, "smoke"))
    )
    p = dict(BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=4)
    est = resource_estimate(KERNEL, p, d)
    assert est["accumulator_bytes"] == 4 * 128 * (d + 2)
    assert est["shared_bytes_estimate"] == 2 * d * (128 + 2 * 64 * 4)
    assert prune_reason(hardware, KERNEL, p, d) is None
    assert bool(prune_reason(hardware, KERNEL, p, d, True)) == (d == 128)
    with pytest.raises(ValueError):
        prune_reason(hardware, KERNEL, p, 1024)


def test_dry_run_distinguishes_model_batch_and_graph(tmp_path, monkeypatch):
    from bo_kernel_tuner.tuner.hardware import Hardware

    monkeypatch.setattr(Hardware, "detect", lambda *args: pytest.fail("CUDA accessed by dry run"))
    args = [
        "--kernel",
        KERNEL,
        "--mode",
        "tune",
        "--method",
        "grid",
        "--seeds",
        "0",
        "--dry-run",
        "--trials",
        "54",
        "--model-batch",
        "3",
        "--batch",
        "16",
        "--seq-len",
        "129",
        "--q-heads",
        "2",
        "--kv-heads",
        "2",
        "--output",
        str(tmp_path / "never"),
    ]
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    for text in (
        "'model_batch': 3",
        "'calls_per_replay': 16",
        "'seq_len': 129",
        "'grid_size': 54",
        "'attempt': 30",
        "'prune_bn_gt_d': 18",
    ):
        assert text in result.output
    assert not (tmp_path / "never").exists()
    for option in (["--no-causal"], ["--dtype", "bf16"], ["--layout", "SHBD"], ["--kv-heads", "1"]):
        assert runner.invoke(app, args + option).exit_code == 2


def test_attention_trial_accounting_and_transfer(tmp_path, hardware):
    # Small subgrid with two successes, one worker error and two exclusion reasons.
    w = Workload(KERNEL, n=128, head_dim=64, seq_len=513)
    space = dict(BLOCK_M=[32, 64], BLOCK_N=[32, 64, 128], num_warps=[4], num_stages=[2])

    def evaluate(p):
        assert p["BLOCK_N"] <= min(p["BLOCK_M"], w.head_dim)
        if p["BLOCK_M"] == 32:
            raise EvaluationFailure("synthetic numerical failure")
        return {"latency_ms": float(p["BLOCK_N"])}

    result = run_search(w, hardware, space, "grid", 0, 6, tmp_path, evaluator=evaluate)
    assert result["attempts"] == 6
    assert result["successful_evaluations"] == 2
    assert result["best"]["params"]["BLOCK_N"] == 32
    assert Counter(t["attrs"].get("prune_reason", t["state"]) for t in result["trials"]) == {
        "COMPLETE": 2,
        "FAIL": 1,
        "prune_bn_gt_d": 2,
        "prune_bn_gt_bm": 1,
    }
    assert any(t["attrs"].get("failure") == "synthetic numerical failure" for t in result["trials"])
    path = tmp_path / "result.json"
    assert json.loads(path.read_text()) == result
    with pytest.raises(ValueError, match="workload"):
        load_warm_start(path, replace(w, seq_len=512), space, 1, hardware, lambda p: None)


def test_legacy_suite_cannot_expand_or_mislabel_attention(tmp_path):
    from runpod.launch import load_config

    cfg = load_config("smoke")
    cfg["cases"][0]["workload"] = Workload(KERNEL).signature()
    path = tmp_path / "attention.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Suite v1 cannot validate"):
        load_config(str(path))
