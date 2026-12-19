"""Frozen grid and held-out three-way confirmation for causal FP16 attention."""

import statistics
from collections import Counter
from dataclasses import asdict

from bo_kernel_tuner.configs.search_spaces import (
    Workload,
    attention_prune_reason,
    grid_configs,
    search_space,
    validate_params,
)
from bo_kernel_tuner.tuner import worker
from bo_kernel_tuner.tuner.hardware import Hardware

PROTOCOL = "fa2_grid_triplet_v1"
SHAPES = ((2048, 64), (512, 128), (512, 64), (2048, 128))
KERNEL = "flash_attn_fwd"
FIXED = dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2)
ORDERS = ("ABC", "CBA", "BCA", "ACB", "CAB", "BAC")
TIMING = worker.Measurement(warmup=10, repeats=15, batch=16, validation_seeds=2)
TIMEOUT = 90


def plan():
    space = search_space(KERNEL)
    cases = []
    for s, d in SHAPES:
        workload = Workload(KERNEL, seq_len=s, head_dim=d)
        counts = Counter(attention_prune_reason(p, d) or "attempt" for p in grid_configs(space))
        cases.append(dict(id=f"s{s}_d{d}", workload=workload.signature(), counts=dict(counts)))
    attempts = sum(c["counts"]["attempt"] for c in cases)
    points = sum(sum(c["counts"].values()) for c in cases)
    return dict(
        protocol=PROTOCOL,
        cases=cases,
        studies=len(cases),
        target="NVIDIA GeForce RTX 4090",
        method="grid",
        seed=0,
        search_space=space,
        measurement=asdict(TIMING),
        trial_timeout_s=TIMEOUT,
        raw_points=points,
        static_prunes=points - attempts,
        max_candidate_workers=attempts,
        fixed=FIXED,
        baseline=worker.BASELINES[KERNEL],
        confirmation=[dict(order=o, seeds=[19 + 2 * i, 20 + 2 * i]) for i, o in enumerate(ORDERS)],
        triplets=len(cases) * len(ORDERS),
    )


def _profile_flash(spec):
    """Separate untimed dispatch check. Never infer the backend from the API name."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    w = Workload(**spec["workload"])
    call, _, _ = worker.prepare(w, torch.device("cuda", spec["device"]), w.data_seed, 0, "torch")
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        call(None)
        torch.cuda.synchronize()
    events = prof.events()
    return dict(
        operators=sorted(
            {e.name for e in events if e.name.startswith("aten::_scaled_dot_product")}
        ),
        kernels=[e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA],
    )


def evaluate_triplet(spec):
    """One worker for all three arms. Use the same two input seeds in every arm."""
    w = Workload(**spec["workload"])
    order = spec["order"]
    if (
        w.kernel != KERNEL
        or order not in ORDERS
        or w.data_seed != 19 + 2 * ORDERS.index(order)
        or spec["measurement"] != asdict(TIMING)
    ):
        raise ValueError("Invalid attention triplet")
    params = {"A": FIXED, "B": spec["params"], "C": None}
    arms = {}
    for key in order:
        arm = dict(spec, params=params[key], implementation="torch" if key == "C" else "triton")
        timing = worker.evaluate(arm)
        arms[key] = dict(params=arm["params"], timing=dict(timing, status="ok"))
    result = dict(
        protocol=PROTOCOL,
        order=order,
        workload=w.signature(),
        hardware=Hardware.detect(spec["device"]).to_dict(),
        arms=arms,
    )
    if order == ORDERS[-1]:
        result["flash_dispatch"] = _profile_flash(spec)
    return result


def _validate_timing(timing, implementation, hardware):
    from bo_kernel_tuner.tuner.confirmation import validate_timing

    validate_timing(timing, TIMING, "fp16", implementation)
    if implementation == "triton":
        shared = timing.get("compiled_shared_bytes")
        if type(shared) is not int or not 0 <= shared <= hardware["shared_memory_per_block"]:
            raise ValueError("Missing or excessive compiled shared memory")


def validate_grid(raw, workload, hardware, versions):
    """Check the entire Cartesian domain, including failed and pruned attempts."""
    from bo_kernel_tuner.tuner.confirmation import freeze_source

    source, actual, measurement = freeze_source(raw)
    meta = source["metadata"]
    domain = search_space(KERNEL)
    expected = dict(
        method="grid",
        seed=0,
        requested_budget=54,
        budget=54,
        search_space=domain,
        hardware=hardware,
        heuristic_smem=False,
        transfer=None,
        time_budget_s=None,
        trial_timeout_s=TIMEOUT,
    )
    if (
        actual != workload
        or measurement != TIMING
        or source["attempts"] != 54
        or any(meta[k] != v for k, v in expected.items())
        or meta["environment"]["versions"] != versions
    ):
        raise ValueError("Unexpected attention search protocol")
    seen = set()
    counts = Counter()
    fixed_valid = False
    for number, trial in enumerate(source["trials"]):
        attrs, p, state = trial["attrs"], trial["params"], trial["state"]
        if trial["number"] != number or not validate_params(p, domain):
            raise ValueError("Invalid grid trial")
        key = tuple(p[k] for k in domain)
        if key in seen or attrs["duplicate"] is not False:
            raise ValueError("Duplicate grid point")
        seen.add(key)
        reason = attention_prune_reason(p, workload.head_dim)
        if attrs.get("prune_reason") != reason or (state == "PRUNED") != bool(reason):
            raise ValueError("Incorrect static exclusion")
        counts[reason or state] += 1
        if state == "COMPLETE":
            timing = attrs["measurement"]
            _validate_timing(timing, "triton", hardware)
            if trial["value"] != timing["latency_ms"] or "failure" in attrs:
                raise ValueError("Invalid trial measurement")
            fixed_valid |= p == FIXED
        elif (
            state not in ("PRUNED", "FAIL")
            or trial["value"] is not None
            or "measurement" in attrs
            or (state == "FAIL" and not attrs.get("failure"))
        ):
            raise ValueError("Missing failure evidence")
    if not fixed_valid or source["unique_successful_configs"] != counts["COMPLETE"]:
        raise ValueError("Missing fixed control or invalid grid totals")
    return source["best"]["params"], dict(counts)


def summarize(triplets, workload, winner, hardware):
    """Ratios are paired within each worker. Never select using confirmation data."""
    if len(triplets) != len(ORDERS):
        raise ValueError("Incomplete attention triplets")
    latencies = []
    for i, (order, t) in enumerate(zip(ORDERS, triplets)):
        expected = dict(workload.signature(), data_seed=19 + 2 * i)
        if (
            t.get("status") != "ok"
            or t["protocol"] != PROTOCOL
            or t["order"] != order
            or t["workload"] != expected
            or t["hardware"] != hardware
            or list(t["arms"]) != list(order)
        ):
            raise ValueError("Triplet identity, input seeds or execution order changed")
        times = {}
        for key, params in (("A", FIXED), ("B", winner), ("C", None)):
            arm = t["arms"][key]
            if arm["params"] != params:
                raise ValueError("Triplet configuration changed")
            _validate_timing(
                arm["timing"], worker.BASELINES[KERNEL] if key == "C" else "triton", hardware
            )
            times[key] = arm["timing"]["latency_ms"]
        latencies.append(times)
    dispatch = triplets[-1]["flash_dispatch"]
    if dispatch["operators"] != ["aten::_scaled_dot_product_flash_attention"] or not any(
        "pytorch_flash::flash_fwd" in name for name in dispatch["kernels"]
    ):
        raise ValueError("Missing Flash SDPA dispatch evidence")
    same = winner == FIXED
    tuning = [row["A"] / row["B"] for row in latencies]
    flash = [row["C"] / row["B"] for row in latencies]
    return dict(
        winner=winner,
        same_config=same,
        triplet_ms=latencies,
        median_fixed_over_tuned=1.0 if same else statistics.median(tuning),
        wins_vs_fixed=0 if same else sum(r > 1 for r in tuning),
        median_flash_over_tuned=statistics.median(flash),
        wins_vs_flash=sum(r > 1 for r in flash),
    )
