"""Optional CUDA-only diagnostics for the pinned MiniMind Dense prefill example."""

from dataclasses import dataclass
from functools import partial
from time import perf_counter_ns

import torch

from examples import minimind_prefill as base
from examples.minimind_summary import ARMS, order_summary

FIRST = "model.layers.0.input_layernorm"


def static_prefill(model, ids):
    """All-token Dense logits with prevalidated RoPE, no cache, mask, loss or HF container."""
    core = model.model
    hidden = core.dropout(core.embed_tokens(ids))
    positions = (core.freqs_cos[: ids.size(1)], core.freqs_sin[: ids.size(1)])
    for layer in core.layers:
        hidden, _ = layer(hidden, positions, use_cache=False)
    return model.lm_head(core.norm(hidden))


@dataclass
class Replay:
    # Keep graph-owned output storage alive. The plan also retains both eager
    # callables, hence their original model parameters, inputs and RoPE buffers.
    graph: torch.cuda.CUDAGraph
    output: torch.Tensor
    replays: int = 0

    def __call__(self):
        self.graph.replay()
        self.replays += 1
        return self.output


def counts(norms):
    return {name: norm.calls for name, norm in norms.items()}


def check_counts(norms, before, expected):
    actual = {name: norm.calls - before[name] for name, norm in norms.items()}
    if actual != expected:
        raise RuntimeError(f"Unexpected decoder launches: {actual}, expected {expected}")
    return actual


def capture(call, units, warmup, norms, expected):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(max(warmup, 3)):
            call()
    side.synchronize()
    before = counts(norms)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        for _ in range(units):
            output = call()
    captured = check_counts(norms, before, expected)
    return Replay(graph, output), captured


def expected_calls(norms, workload, n):
    return {name: n if workload == "prefill" or name == FIRST else 0 for name in norms}


def prepare(native, candidate, norms, inputs, args):
    # Upstream reads a CUDA scalar in a Python RoPE recovery branch. Validate
    # its invariant outside capture and leave the original eager path intact.
    models = (native, candidate)
    for model in models:
        core = model.model
        if core.freqs_cos[0, 0].item() != 1 or core.freqs_sin[0, 0].item() != 0:
            raise RuntimeError("Expected initialized MiniMind RoPE buffers")

    plans, checks = {}, {}
    for length, (ids, activation) in inputs.items():
        plan = {
            "prefill": {
                "eager": tuple(partial(base.prefill, model, ids) for model in models),
                "static_eager": tuple(partial(static_prefill, model, ids) for model in models),
            },
            "rmsnorm": {
                "eager": tuple(
                    partial(base.decoder_norms(model)[FIRST], activation) for model in models
                )
            },
        }
        checks[length] = check_plan(plan, norms, args)
        if length in args.lengths:
            plans[length] = plan
    return plans, checks


def check_plan(plan, norms, args):
    errors, captured = {}, {}
    for workload, modes in plan.items():
        units = args.op_inner if workload == "rmsnorm" else 1
        replays = []
        for arm, eager, call in zip(
            ARMS, modes["eager"], modes.get("static_eager", modes["eager"]), strict=True
        ):
            reference = eager()
            if workload == "prefill":
                errors[f"static_eager_{arm}"] = base.compare(call(), reference, 0, 0)
            expected = expected_calls(norms, workload, units if arm == "triton" else 0)
            replay, launches = capture(call, units, args.warmup, norms, expected)
            if arm == "triton":
                captured[workload] = launches
            # Catch a no-op replay or stale output even on identical static inputs.
            replay.output.fill_(float("nan"))
            errors[f"graph_{workload}_{arm}"] = base.compare(replay(), reference, 0, 0)
            replays.append(replay)
        modes["graph"] = tuple(replays)
    return {
        "passed": all(item["passed"] for item in errors.values()),
        "against_same_arm_eager": errors,
        "triton_calls_at_capture": captured,
    }


def event_times(calls, warmup, repeats, inner, units):
    """Separate pass. Submission can block and a stream span can include idle gaps."""
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    arms = tuple(zip(ARMS, calls, strict=True))
    submit, stream = ({name: [] for name in ARMS} for _ in range(2))
    for _ in range(warmup):
        for _, call in arms:
            call()
    # Prime event creation before either arm is measured.
    begin.record()
    end.record()
    end.synchronize()
    for i in range(repeats):
        for name, call in arms if i % 2 == 0 else arms[::-1]:
            begin.record()
            start = perf_counter_ns()
            for _ in range(inner):
                call()
            elapsed = perf_counter_ns() - start
            end.record()
            end.synchronize()
            submit[name].append(elapsed / (units * 1e6))
            stream[name].append(begin.elapsed_time(end) / units)
    return {"host_submit": base.paired_stats(submit), "stream_span": base.paired_stats(stream)}


def measure_case(calls, workload, mode, norms, tokens, eager_wall, args):
    units = args.op_inner if workload == "rmsnorm" else 1
    inner = 1 if mode == "graph" else units
    before = counts(norms)
    result = {"units_per_sample": units, "submissions_per_sample": inner}
    if mode == "eager":
        wall = eager_wall
    else:
        wall = base.paired_times(*calls, args.warmup, args.repeats, inner, tokens, units=units)
        result["wall"] = wall
    result["wall_order"] = order_summary(wall)
    result.update(event_times(calls, args.warmup, args.repeats, inner, units))
    if mode == "graph":
        # Python adapter counters only move during capture. Count actual
        # replay submissions independently of the number of nodes in a graph.
        replays = {arm: call.replays for arm, call in zip(ARMS, calls, strict=True)}
        if set(replays.values()) != {1 + 2 * (args.warmup + args.repeats)}:
            raise RuntimeError("Graph replay coverage mismatch")
        result["replays_including_check_and_warmups"] = replays
        expected = 0
    else:
        passes = 1 if mode == "eager" else 2
        expected = passes * (args.warmup + args.repeats * inner)
    result["additional_python_adapter_calls"] = check_counts(
        norms, before, expected_calls(norms, workload, expected)
    )
    return result


def measure(plans, norms, report, args):
    diag = report["diagnostics"]
    diag["protocol"] = {
        "wall": "synchronized AB/BA, original eager wall samples in timings",
        "events": "separate AB/BA pass, host submit and CUDA stream span in ms per unit",
        "side_stream_warmup": max(3, args.warmup),
        "profiler": "separate pass" if args.trace_dir else "not requested",
    }
    measurements = diag["measurements"] = {}
    for length, plan in plans.items():
        measurements[length] = {}
        for workload, modes in plan.items():
            rows = measurements[length][workload] = {}
            tokens = args.batch * length if workload == "prefill" else None
            for mode, calls in modes.items():
                rows[mode] = measure_case(
                    calls, workload, mode, norms, tokens, report["timings"][length][workload], args
                )
    # Do not even initialize Kineto until the last unprofiled measurement.
    if args.trace_dir:
        from examples.minimind_trace import IncompleteTrace

        try:
            profile_plans(plans, measurements, args.trace_dir, len(norms))
        except IncompleteTrace as exc:
            # Retain the unprofiled samples for diagnosis, but fail the CLI.
            report["passed"] = False
            diag["trace_error"] = str(exc)


def profile_plans(plans, measurements, directory, norm_count):
    from examples.minimind_trace import IncompleteTrace, profile_case

    errors = []
    directory.mkdir(parents=True, exist_ok=True)
    for length, plan in plans.items():
        for workload, modes in plan.items():
            for mode, calls in modes.items():
                row = measurements[length][workload][mode]
                row["traces"] = {}
                for arm, call in zip(ARMS, calls, strict=True):
                    label = f"s{length}-{workload}-{mode}-{arm}"
                    expected = row["units_per_sample"] if workload == "rmsnorm" else norm_count
                    try:
                        row["traces"][arm] = profile_case(
                            directory / f"{label}.json",
                            call,
                            inner=row["submissions_per_sample"],
                            graph=mode == "graph",
                            triton_kernels=expected if arm == "triton" else 0,
                        )
                    except IncompleteTrace as exc:
                        # Collect the remaining files even if this profiler lacks
                        # node-level evidence for one mode. Reject the run below.
                        errors.append(str(exc))
    if errors:
        raise IncompleteTrace(" | ".join(errors))
