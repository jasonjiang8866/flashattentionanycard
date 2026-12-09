"""Prepare the fixed RTX 5090 initialization comparison from the accepted 4090 pilot."""

import argparse
import random
import sys
import tempfile
from itertools import permutations
from pathlib import Path

from bo_kernel_tuner.configs.search_spaces import Workload, grid_configs, search_space
from bo_kernel_tuner.tuner.hardware import prune_reason
from bo_kernel_tuner.tuner.transfer import load_warm_start
from runpod.cross_gpu import SOURCE_SEED, TOP_K, encode, hardware, pinned, read, source_evidence

EVIDENCE = Path(__file__).resolve().parent / "evidence"
FROZEN = EVIDENCE / "initialization-plan-v1.json"
TARGET_RECORD = EVIDENCE / "transfer-20261205-record.json"
ARMS = ("cold", "source_top3", "random_legal3")
SEEDS = (2, 3, 4, 5, 6, 7)
PROTOCOL = "transfer_initialization_v1"


def schedule(cases, legal):
    first_case = next(iter(cases))
    orders = list(permutations(ARMS))
    blocks = []
    for index, seed in enumerate(SEEDS):
        names = list(cases)
        if index % 2:
            names.reverse()
        for name in names:
            # Across six seeds each workload gets each arm order once. Alternating
            # the first workload also keeps the two cases interleaved in time.
            offset = 0 if name == first_case else 3
            rng = random.Random(f"{PROTOCOL}/{name}/{seed}")
            blocks.append(
                {
                    "case": name,
                    "seed": seed,
                    "arm_order": list(orders[(index + offset) % len(orders)]),
                    "random_queue": rng.sample(legal[name], TOP_K),
                }
            )
    return blocks


def build_plan(source_archive):
    target = read(TARGET_RECORD)
    manifest = target["manifest"]
    hw = hardware(manifest["hardware"])
    with source_evidence(source_archive) as (source, record):
        config = record["original"]["manifest"]["config"]
        if record["archive"]["sha256"] != target["independent_acceptance"]["source_archive_sha256"]:
            raise ValueError("The two accepted records disagree on the source")
        cases, legal = {}, {}
        for case in config["cases"]:
            name = case["id"]
            workload = Workload(**case["workload"])
            space = search_space(workload.kernel, case["profile"])
            path = source / "cases" / name / f"tpe-seed-{SOURCE_SEED}" / "result.json"
            expected = manifest["sources"][name]["sha256"]
            pinned(path, expected)

            def prune(params, w=workload):
                return prune_reason(hw, w.kernel, params, w.n)

            queue, _ = load_warm_start(path, workload, space, TOP_K, hw, prune)
            if len(queue) != TOP_K:
                raise ValueError("This comparison requires three distinct legal source candidates")
            legal[name] = [p for p in grid_configs(space) if prune(p) is None]
            cases[name] = {
                **case,
                "legal_configurations": len(legal[name]),
                "source_result_sha256": expected,
                "source_queue": queue,
            }

    blocks = schedule(cases, legal)
    studies = len(blocks) * len(ARMS)
    repeats = manifest["confirmation_repetitions"]
    return {
        "protocol": PROTOCOL,
        "status": "planned_cpu_only",
        "launch_authorized": False,
        "source_archive_sha256": record["archive"]["sha256"],
        "source_seed": SOURCE_SEED,
        "source_workload_revision": manifest["source_revision"],
        "image": target["image"],
        "target_gpu": hw.name,
        "target_capability": list(hw.capability),
        "optuna": manifest["versions"]["optuna"],
        "sampler": "multivariate_tpe",
        "measurement": config["measurement"],
        "trial_timeout_seconds": config["trial_timeout"],
        "confirmation_pairs_per_study": repeats,
        "primary_comparison": "source_top3 / random_legal3 frozen-winner candidate median latency",
        "secondary_comparison": "source_top3 / cold and random_legal3 / cold",
        "cases": cases,
        "blocks": blocks,
        "counts": {
            "studies": studies,
            "target_attempts": sum(cases[b["case"]]["trials"] * len(ARMS) for b in blocks),
            "confirmation_pairs": studies * repeats,
        },
    }


def rehearse(plan):
    """Exercise the real search loop with a constant CPU objective and temporary storage."""
    import optuna

    from bo_kernel_tuner.tuner.engine import run_search
    from bo_kernel_tuner.tuner.worker import Measurement

    if optuna.__version__ != plan["optuna"]:
        raise ValueError(f"Rehearsal requires the declared Optuna version {plan['optuna']}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    hw = hardware(read(TARGET_RECORD)["manifest"]["hardware"])
    counts = {"studies": 0, "target_attempts": 0, "queued_attempts": 0}
    with tempfile.TemporaryDirectory() as tmp:
        for block in plan["blocks"]:
            case = plan["cases"][block["case"]]
            w = Workload(**case["workload"])
            queues = {
                "cold": [],
                "source_top3": case["source_queue"],
                "random_legal3": block["random_queue"],
            }
            for arm in block["arm_order"]:
                queue = queues[arm]
                result = run_search(
                    w,
                    hw,
                    search_space(w.kernel, case["profile"]),
                    "tpe",
                    block["seed"],
                    case["trials"],
                    Path(tmp) / case["id"] / str(block["seed"]) / arm,
                    measurement=Measurement(**plan["measurement"]),
                    trial_timeout=plan["trial_timeout_seconds"],
                    startup_trials=case["startup_trials"],
                    warm_params=queue,
                    evaluator=lambda params: {"latency_ms": 1.0},
                )
                trials = result["trials"]
                if len(trials) != case["trials"] or any(
                    t["state"] != "COMPLETE" or t["value"] != 1.0 for t in trials
                ):
                    raise ValueError("Synthetic trial count, state or objective mismatch")
                queued = [
                    (t["number"], t["attrs"]["warm_start_rank"], t["params"])
                    for t in trials
                    if "warm_start_rank" in t["attrs"]
                ]
                if queued != [(i, i, p) for i, p in enumerate(queue)]:
                    raise ValueError("Observed initialization differs from the frozen queue")
                counts["studies"] += 1
                counts["target_attempts"] += len(trials)
                counts["queued_attempts"] += len(queued)
    return {"status": "synthetic_cpu_rehearsal", **counts, "measured_confirmation_pairs": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_archive", type=Path, help="accepted RTX 4090 pilot.tar.gz")
    parser.add_argument("--rehearse", action="store_true", help="exercise all queues on CPU")
    args = parser.parse_args()
    plan = build_plan(args.source_archive)
    if args.rehearse:
        if plan != read(FROZEN):
            raise ValueError("Generated plan differs from frozen protocol")
        plan = rehearse(plan)
    sys.stdout.buffer.write(encode(plan))


if __name__ == "__main__":
    main()
