"""CPU control/trace checks and an opt-in real CUDA Graph integration test."""

import copy
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples import minimind_summary as summary
from examples import minimind_trace as trace


@pytest.fixture
def diag():
    pytest.importorskip("torch")
    from examples import minimind_diagnostics

    return minimind_diagnostics


def pinned_source():
    if not os.environ.get("MINIMIND_SOURCE"):
        pytest.skip("Set MINIMIND_SOURCE to the pinned upstream checkout")
    return Path(os.environ["MINIMIND_SOURCE"])


def test_static_dense_matches_original_for_both_arms(diag, tmp_path):
    torch = diag.torch
    profiler = torch.profiler
    checkpoint = os.environ.get("MINIMIND_CHECKPOINT")
    with torch.inference_mode():
        native, _ = diag.base.load_model(
            pinned_source(), Path(checkpoint) if checkpoint else None, 42
        )
        candidate = copy.deepcopy(native)
        norms = diag.base.install_candidate(candidate, diag.base.cpu_reference)
        candidate.eval()
        ids = torch.arange(254).reshape(2, 127)

        def forward(fn, scalar_reads):
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU], with_stack=True
            ) as prof:
                with profiler.record_function("prefill"):
                    logits = fn(native, ids)
            path = tmp_path / f"{fn.__name__}.json"
            prof.export_chrome_trace(str(path))
            events = json.loads(path.read_bytes())["traceEvents"]
            host = trace.host_summary([e for e in events if e["ph"] == "X"], "prefill")
            assert host["scalar_reads"] == scalar_reads
            return logits

        original = forward(diag.base.prefill, 1)
        torch.testing.assert_close(forward(diag.static_prefill, 0), original, rtol=0, atol=0)
        torch.testing.assert_close(diag.static_prefill(candidate, ids), original, rtol=0, atol=0)
        assert diag.counts(norms) == dict.fromkeys(norms, 1)
        candidate.model.freqs_cos[0, 0] = 0
        with pytest.raises(RuntimeError, match="RoPE"):
            diag.prepare(native, candidate, norms, {}, None)


def test_cli_rejects_invalid_measurements(diag, tmp_path, monkeypatch):
    argv = ["mm", "--minimind", ".", "--seeded-weights"]
    (tmp_path / "old.json").write_text("{}")
    for args in (
        ["--diagnostics"],
        ["--device", "cuda", "--diagnostics", "--repeats", "5"],
        ["--device", "cuda", "--trace-dir", str(tmp_path)],
    ):
        monkeypatch.setattr(sys, "argv", argv + args)
        with pytest.raises(SystemExit) as err:
            diag.base.main()
        assert err.value.code == 2


def test_order_summary_reproduces_archived_prefill():
    path = Path(__file__).parents[1] / "runpod/evidence/minimind-20261213-record.json"
    record = json.loads(path.read_text())
    text = "\n".join(summary.summary(record))
    assert "1.0034x" in text and "167,593 -> 168,384 tokens/s" in text
    assert "graph" not in text
    timings = record["result"]["report"]["timings"]
    for length, wins in (("128", [6, 14]), ("512", [5, 15])):
        order = summary.order_summary(timings[length]["prefill"])
        assert [x["triton_wins"] for x in order.values()] == wins
        assert (
            order["native_first"]["median_saved_us"] < 0 < order["triton_first"]["median_saved_us"]
        )


def test_simulated_capture_checks_side_stream_and_counts(diag, monkeypatch):
    cuda = diag.torch.cuda
    norm = SimpleNamespace(calls=0)
    log = []
    side = SimpleNamespace(
        wait_stream=lambda current: log.append(current), synchronize=lambda: log.append("sync")
    )
    monkeypatch.setattr(cuda, "Stream", lambda: side)
    monkeypatch.setattr(cuda, "current_stream", lambda: "current")
    monkeypatch.setattr(cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(cuda, "CUDAGraph", object)

    def graph(_, stream):
        assert stream is side
        log.append("capture")
        return nullcontext()

    monkeypatch.setattr(cuda, "graph", graph)

    def call():
        norm.calls += 1
        log.append("call")
        return norm.calls

    replay, captured = diag.capture(call, 2, 1, {"norm": norm}, {"norm": 2})
    assert replay.output == 5 and captured == {"norm": 2}
    assert log == ["current", "call", "call", "call", "sync", "capture", "call", "call"]
    with pytest.raises(RuntimeError, match="decoder launches"):
        diag.capture(call, 2, 1, {"norm": norm}, {"norm": 1})


@pytest.mark.parametrize("bad", [None, "stale", "static"])
def test_replay_is_numerically_gated(diag, monkeypatch, bad):
    value = diag.torch.ones(2, 3, 4)
    eager = lambda: value
    static = lambda: value + int(bad == "static")

    def fake_capture(call, units, warmup, norms, expected):
        original = call()
        output = original.clone()
        replay = lambda: None if bad == "stale" else output.copy_(original)
        return diag.Replay(SimpleNamespace(replay=replay), output), expected

    monkeypatch.setattr(diag, "capture", fake_capture)
    plan = {"prefill": {"eager": (eager, eager), "static_eager": (static, static)}}
    check = diag.check_plan(plan, {}, SimpleNamespace(warmup=1))
    assert check["passed"] == (bad is None)
    if bad == "stale":
        assert check["against_same_arm_eager"]["graph_prefill_triton"]["max_abs"] is None


def test_replay_units_and_separate_event_and_profiler_passes(diag, monkeypatch, tmp_path):
    clock = 0
    order = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            self.t = clock

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return (end.t - self.t) / 1e6 + 0.5

    def call(arm, cost):
        nonlocal clock
        order.append(arm)
        clock += cost

    def graph(arm, cost):
        fake = SimpleNamespace(replay=lambda: call(arm, cost))
        return diag.Replay(fake, None, replays=1)

    monkeypatch.setattr(diag.torch.cuda, "Event", Event)
    monkeypatch.setattr(diag.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(diag, "perf_counter_ns", lambda: clock)
    monkeypatch.setattr(diag.base, "perf_counter_ns", lambda: clock)
    calls = (graph("N", 2_000_000), graph("T", 3_000_000))
    plans = {128: {"rmsnorm": {"graph": calls}}}
    report = {"diagnostics": {}, "passed": True, "timings": {128: {"rmsnorm": {}}}}
    args = SimpleNamespace(op_inner=2, warmup=1, repeats=4, trace_dir=tmp_path)

    def incomplete(path, call, **kwargs):
        assert "".join(order) == ("NT" + "NTTN" * 2) * 2
        expected = 2 if path.stem.endswith("triton") else 0
        assert kwargs == {"graph": True, "inner": 1, "triton_kernels": expected}
        raise trace.IncompleteTrace("missing CUPTI")

    monkeypatch.setattr(trace, "profile_case", incomplete)
    diag.measure(plans, {diag.FIRST: SimpleNamespace(calls=0)}, report, args)
    row = report["diagnostics"]["measurements"][128]["rmsnorm"]["graph"]
    assert row["wall"]["native"]["latency_ms"] == 1
    assert row["host_submit"]["triton"]["samples_ms"] == [1.5] * 4
    assert row["stream_span"]["triton"]["latency_ms"] == 1.75
    assert row["additional_python_adapter_calls"] == {diag.FIRST: 0}
    assert row["replays_including_check_and_warmups"] == {"native": 11, "triton": 11}
    assert not report["passed"] and report["diagnostics"]["trace_error"].count("missing CUPTI") == 2
    with pytest.raises(ValueError, match="CUPTI"):
        list(summary.summary(report))


def event(cat, name, ts, dur, tid=1):
    return {"ph": "X", "pid": 1, "tid": tid, "cat": cat, "name": name, "ts": ts, "dur": dur}


def test_host_and_device_overlaps_and_missing_events():
    events = [
        event("user_annotation", "run", 10, 30),
        event("python_function", "outer", 0, 70),
        event("python_function", "inner", 11, 20),
        event("cpu_op", "aten::_local_scalar_dense", 15, 15),
        event("cuda_runtime", "cudaStreamSynchronize", 16, 2),
        event("cuda_runtime", "cudaLaunchKernel", 20, 5),
        event("cuda_driver", "cuLaunchKernel", 21, 3),
        event("cuda_runtime", "cudaGraphLaunch", 20, 2, tid=2),
        event("cuda_runtime", "cudaDeviceSynchronize", 41, 10),
        event("kernel", "_rmsnorm", 28, 10, tid=2),
        event("kernel", "gemm", 31, 9, tid=3),
        event("kernel", "linear", 42, 3, tid=2),
    ]
    data = {"traceEvents": events}
    summary = trace.summarize_trace(data, "run", graph=False, triton_kernels=1)
    host, gpu = summary["host"], summary["device"]
    assert host["exclusive_us"] == {
        "launch": 5,
        "sync": 2,
        "other_cuda": 0,
        "aten": 8,
        "python": 15,
        "unattributed": 0,
    }
    assert host["scalar_reads"] == 1 and host["submission_us"] == 30
    assert gpu["kernel_busy_us"] == 15 and gpu["kernel_sum_us"] == 22
    assert gpu["between_kernels_us"] == 2 and gpu["triton_rmsnorm_sum_us"] == 10
    with pytest.raises(trace.IncompleteTrace, match="replay mode"):
        trace.summarize_trace(data, "run", graph=True, triton_kernels=1)
    with pytest.raises(trace.IncompleteTrace, match="Expected 16"):
        trace.summarize_trace(data, "run", graph=False, triton_kernels=16)
    with pytest.raises(trace.IncompleteTrace, match="CUPTI"):
        trace.summarize_trace({"traceEvents": events[:-3]}, "run", graph=False, triton_kernels=1)


def test_real_kineto_cpu_trace_has_no_gpu_evidence(diag, tmp_path):
    profiler = diag.torch.profiler
    path = tmp_path / "cpu.json"
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU], with_stack=True) as prof:
        with profiler.record_function("run"):
            diag.torch.ones(16).mean().item()
    prof.export_chrome_trace(str(path))
    data = json.loads(path.read_text())
    host = trace.host_summary([e for e in data["traceEvents"] if e["ph"] == "X"], "run")
    assert host["scalar_reads"] == 1
    assert sum(host["exclusive_us"].values()) == pytest.approx(host["submission_us"])
    with pytest.raises(trace.IncompleteTrace, match="CUPTI"):
        trace.summarize_trace(data, "run", graph=False, triton_kernels=0)


@pytest.mark.gpu
def test_cuda_diagnostics(diag, tmp_path, monkeypatch):
    if not diag.torch.cuda.is_available():
        pytest.skip("NVIDIA CUDA required")
    result = tmp_path / "result.json"
    argv = [
        "mm",
        "--device",
        "cuda",
        "--seeded-weights",
        "--minimind",
        str(pinned_source()),
        "--lengths",
        "128",
        "--warmup",
        "3",
        "--repeats",
        "4",
        "--op-inner",
        "4",
        "--trace-dir",
        str(tmp_path / "traces"),
        "--output",
        str(result),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert diag.base.main() == 0
    report = json.loads(result.read_text())
    checks = report["diagnostics"]["checks"]
    assert set(checks) == {"127", "128"} and all(v["passed"] for v in checks.values())
    assert len(list((tmp_path / "traces").glob("*.json"))) == 10
    modes = report["diagnostics"]["measurements"]["128"]["prefill"]
    assert modes["graph"]["traces"]["triton"]["device"]["triton_rmsnorm_kernels"] == 16
    assert modes["static_eager"]["traces"]["native"]["host"]["scalar_reads"] == 0
