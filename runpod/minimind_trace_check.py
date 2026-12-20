"""Recompute the fixed MiniMind graph experiment from its samples and 20 Kineto files."""

import hashlib
import json
import tarfile

from examples.minimind_summary import ARMS, order_summary
from examples.minimind_trace import summarize_trace
from runpod.launch import sha256

MODES = {"prefill": ("eager", "static_eager", "graph"), "rmsnorm": ("eager", "graph")}
FIRST = "model.layers.0.input_layernorm"


def counts(names, workload, value):
    return {n: value if workload == "prefill" or n == FIRST else 0 for n in names}


def verify_checks(diag, names):
    exact = {"passed": True, "max_abs": 0, "mean_abs": 0, "atol": 0, "rtol": 0}
    expected = {
        "passed": True,
        "against_same_arm_eager": {
            f"{mode}_{arm}": exact
            for mode in ("static_eager", "graph_prefill", "graph_rmsnorm")
            for arm in ARMS
        },
        "triton_calls_at_capture": {
            "prefill": counts(names, "prefill", 1),
            "rmsnorm": counts(names, "rmsnorm", 32),
        },
    }
    if (
        "trace_error" in diag
        or diag["checks"] != dict.fromkeys(("127", "128", "512"), expected)
        or diag["protocol"]["profiler"] != "separate pass"
        or diag["protocol"]["side_stream_warmup"] != 10
        or set(diag["measurements"]) != {"128", "512"}
    ):
        raise ValueError("Diagnostic shape, replay or capture checks failed")


def verify_traces(result, path, check_timings):
    report = result["report"]
    diag = report["diagnostics"]
    names = report["eps"]
    verify_checks(diag, names)
    metadata = {"size": path.stat().st_size, "sha256": sha256(path)}
    if metadata != result["archive"]:
        raise ValueError("Profiler archive mismatch")
    pending, ratios = {}, {}
    for length, work in diag["measurements"].items():
        if set(work) != set(MODES):
            raise ValueError("Incomplete diagnostic workloads")
        ratios[length] = {}
        for workload, modes in MODES.items():
            if set(work[workload]) != set(modes):
                raise ValueError("Incomplete diagnostic modes")
            prefill = workload == "prefill"
            units = 1 if prefill else 32
            for mode in modes:
                row = work[workload][mode]
                graph = mode == "graph"
                calls = {"eager": 40 if prefill else 970, "static_eager": 80, "graph": 0}[mode]
                if (
                    row["units_per_sample"] != units
                    or row["submissions_per_sample"] != (1 if graph else units)
                    or row["additional_python_adapter_calls"] != counts(names, workload, calls)
                    or (
                        graph
                        and row["replays_including_check_and_warmups"] != dict.fromkeys(ARMS, 81)
                    )
                    or set(row["traces"]) != set(ARMS)
                ):
                    raise ValueError("Diagnostic invocation count mismatch")
                wall = report["timings"][length][workload] if mode == "eager" else row["wall"]
                speedup = check_timings(wall, int(length) if prefill else None)
                ratios[length][f"{workload}_{mode}"] = speedup
                if order_summary(wall) != row["wall_order"]:
                    raise ValueError("Order summary mismatch")
                for key in ("host_submit", "stream_span"):
                    check_timings(row[key])
                for arm in ARMS:
                    filename = f"s{length}-{workload}-{mode}-{arm}.json"
                    kernels = (16 if prefill else 32) if arm == "triton" else 0
                    pending[filename] = row["traces"][arm], graph, kernels

    # Never extract files or trust paths/labels supplied by the worker.
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if member.name not in pending or not member.isfile() or not 0 < member.size <= 32 << 20:
                raise ValueError("Unexpected, oversized or duplicate trace")
            saved, graph, kernels = pending.pop(member.name)
            raw = archive.extractfile(member).read()
            digest = hashlib.sha256(raw).hexdigest()
            summary = summarize_trace(
                json.loads(raw), member.name[:-5], graph=graph, triton_kernels=kernels
            )
            if saved != {"file": member.name, "sha256": digest, **summary}:
                raise ValueError("Profiler digest or timeline mismatch")
    if pending:
        raise ValueError("Missing profiler traces")
    return {"traces": 20, "archive": metadata, "speedups": ratios}
