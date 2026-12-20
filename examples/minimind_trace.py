"""Summarize a single, isolated Kineto sample. Chrome trace times are in µs."""

import hashlib
import json
import math
from collections import Counter

# Higher priority ranges replace enclosing ranges on the submitting thread.
PRIORITY = ("launch", "sync", "other_cuda", "aten", "python", "unattributed")


class IncompleteTrace(ValueError):
    """Do not substitute CPU time for missing device activity."""


def host_summary(events, label):
    markers = [e for e in events if e.get("cat") == "user_annotation" and e["name"] == label]
    if len(markers) != 1:
        raise IncompleteTrace("Expected one submission range")
    marker = markers[0]
    start, stop = marker["ts"], marker["ts"] + marker["dur"]
    boundaries = [(start, "unattributed", 1), (stop, "unattributed", -1)]
    launches = Counter()
    scalar_reads = 0
    python_frames = 0
    for event in events:
        if (event["pid"], event["tid"]) != (marker["pid"], marker["tid"]):
            continue
        left = max(start, event["ts"])
        right = min(stop, event["ts"] + event["dur"])
        if right <= left:
            continue
        name, category = event["name"], event.get("cat")
        if category in ("cuda_runtime", "cuda_driver"):
            if "GraphLaunch" in name or "LaunchKernel" in name or "LaunchCooperativeKernel" in name:
                launches[name] += 1
                bucket = "launch"
            elif "Synchronize" in name:
                bucket = "sync"
            else:
                bucket = "other_cuda"
        elif category == "cpu_op":
            scalar_reads += name == "aten::_local_scalar_dense"
            bucket = "aten"
        elif category == "python_function":
            python_frames += 1
            bucket = "python"
        else:
            continue
        boundaries.extend(((left, bucket, 1), (right, bucket, -1)))

    if not python_frames:
        raise IncompleteTrace("Missing Python frames. Enable Kineto stack collection.")
    # Nested Python frames, ATen operators and driver/runtime calls overlap.
    # Charge each interval exactly once, including gaps within the marker.
    active = Counter()
    times = dict.fromkeys(PRIORITY, 0.0)
    last = start
    for timestamp, bucket, delta in sorted(boundaries):
        if timestamp > last:
            owner = next(key for key in PRIORITY if active[key])
            times[owner] += timestamp - last
            last = timestamp
        active[bucket] += delta
    return {
        "submission_us": stop - start,
        "exclusive_us": times,
        "launch_api_events": dict(launches),
        "scalar_reads": scalar_reads,
    }


def summarize_trace(trace, label, *, graph, triton_kernels):
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    host = host_summary(events, label)
    # Exactly one workload per file. Kernels can run after the CPU range exits.
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    if not kernels or not all(math.isfinite(k["dur"]) and k["dur"] >= 0 for k in kernels):
        raise IncompleteTrace("Missing CUDA kernel activity. Check Kineto/CUPTI support.")
    launches = host["launch_api_events"]
    if not launches or any("GraphLaunch" in name for name in launches) != graph:
        raise IncompleteTrace("CUDA launch activity missing or inconsistent with replay mode")
    norms = [k for k in kernels if "_rmsnorm" in k["name"]]
    if len(norms) != triton_kernels:
        raise IncompleteTrace(
            f"Expected {triton_kernels} Triton RMSNorm kernels, observed {len(norms)}. "
            "Check per-node CUDA Graph tracing."
        )
    first = end = kernels[0]["ts"]
    busy = 0.0
    for k in kernels:
        stop = k["ts"] + k["dur"]
        busy += max(0.0, stop - max(end, k["ts"]))
        end = max(end, stop)
    if busy <= 0:
        raise IncompleteTrace("No measurable kernel durations")
    return {
        "host": host,
        "device": {
            "kernels": len(kernels),
            "kernel_sum_us": sum(k["dur"] for k in kernels),
            "kernel_busy_us": busy,
            "kernel_span_us": end - first,
            "between_kernels_us": end - first - busy,
            "triton_rmsnorm_kernels": len(norms),
            "triton_rmsnorm_sum_us": sum(k["dur"] for k in norms),
        },
    }


def profile_case(path, call, *, inner, graph, triton_kernels):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as prof:
        with record_function(path.stem):
            for _ in range(inner):
                call()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    data = path.read_bytes()
    try:
        summary = summarize_trace(
            json.loads(data), path.stem, graph=graph, triton_kernels=triton_kernels
        )
    except IncompleteTrace as exc:
        raise IncompleteTrace(f"{path.name}: {exc}") from exc
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), **summary}
