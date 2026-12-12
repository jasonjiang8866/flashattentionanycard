"""Injected one-shot driver. Only use APIs available in the pinned workload image."""

import csv
import hashlib
import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

DESIGN_SHA256 = "9f40fbccd272631b953ee7f17b0a7858c6bfa6d3bca9398c967d814be63a5da6"


def studies(design, config):
    raw = (json.dumps(design, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(raw).hexdigest() != DESIGN_SHA256:
        raise ValueError("Initialization design differs from the frozen bytes")
    cases = {case["id"]: case for case in config["cases"]}
    plan = []
    for block in design["blocks"]:
        name, seed = block["case"], block["seed"]
        for arm in block["arm_order"]:
            queue = {
                "cold": [],
                "source_top3": design["cases"][name]["source_queue"],
                "random_legal3": block["random_queue"],
            }[arm]
            plan.append(
                {
                    "case": cases[name],
                    "seed": seed,
                    "label": arm,
                    "queue": queue,
                    "path": f"cases/{name}/{arm}-seed-{seed}",
                }
            )
    return plan


def initialization(item, candidates, hardware):
    from bo_kernel_tuner.tuner.hardware import prune_reason

    case, queue = item["case"], item["queue"]
    if item["label"] == "cold":
        return [], None
    w = case["workload"]
    if any(prune_reason(hardware, w["kernel"], p, w["n"]) for p in queue):
        raise ValueError("Initialization is illegal on the allocated target")
    if item["label"] == "source_top3":
        ranked, provenance = candidates[case["id"]]
        if ranked != queue:
            raise ValueError("Live target source ranks differ from the frozen plan")
        return ranked, provenance
    return queue, {
        "strategy": "frozen_random_legal_without_replacement",
        "design_sha256": DESIGN_SHA256,
        "enqueued": len(queue),
    }


def run(contract, source, output):
    from bo_kernel_tuner.configs.search_spaces import Workload
    from bo_kernel_tuner.tuner.confirmation import confirm, verify_confirmation
    from bo_kernel_tuner.tuner.engine import run_search
    from bo_kernel_tuner.tuner.worker import Measurement
    from runpod import launch

    config = launch.load_config("pilot")
    design = contract["design"]
    plan = studies(design, config)
    if plan != contract["target_plan"] or config != contract["config"]:
        raise ValueError("Initialization plan/config mismatch")
    args = SimpleNamespace(
        device=0, source_run=source, source_seed=0, top_k=3, confirm_repetitions=6
    )
    output.mkdir()
    state = dict(
        status="running",
        phase="preflight",
        gpu_validation_passed=False,
        gpu_tests_passed=False,
        completed_studies=0,
        completed_confirmations=0,
    )

    def progress(phase):
        state["phase"] = phase
        launch.write_json(output / "status.json", state)

    try:
        progress("preflight")
        hardware, candidates, env, manifest = launch.run_context(args, config)
        if (
            hardware.name != design["target_gpu"]
            or list(hardware.capability) != design["target_capability"]
            or not hardware.uuid
            or hardware.uuid.lower() == "unknown"
            or hardware.uuid == contract["source"]["hardware"]["uuid"]
            or manifest["versions"]["optuna"] != design["optuna"]
            or manifest["sources"] != contract["sources"]
            or manifest["source_revision"] != design["source_workload_revision"]
        ):
            raise ValueError("Live target or source differs from the initialization design")
        queues = [initialization(item, candidates, hardware) for item in plan]
        manifest["design_sha256"] = DESIGN_SHA256
        launch.write_json(output / "manifest.json", manifest)
        launch.write_json(output / "environment.json", env)
        launch.write_json(output / "plan.json", plan)
        launch.run_logged([sys.executable, "-m", "pip", "freeze"], output / "pip-freeze.txt")
        progress("gpu_correctness")
        state["gpu_test_count"] = launch.gpu_tests(output, 0)
        state["gpu_tests_passed"] = True
        for item, (queue, provenance) in zip(plan, queues, strict=True):
            progress(item["path"])
            folder = output / item["path"]
            case = item["case"]
            expected = launch.expected_metadata({**item, "label": "tpe"}, config, hardware)
            run_search(
                Workload(**case["workload"]),
                hardware,
                expected["search_space"],
                "tpe",
                item["seed"],
                case["trials"],
                folder,
                measurement=Measurement(**config["measurement"]),
                trial_timeout=config["trial_timeout"],
                startup_trials=case["startup_trials"],
                warm_params=queue,
                transfer=provenance,
            )
            hashes = launch.verify_study(folder, expected, require_receipt=False)
            launch.write_json(folder / "receipt.json", hashes)
            state["completed_studies"] += 1
        rows = []
        for item in plan:
            progress("confirmations/" + item["path"])
            folder = output / "confirmations" / item["path"]
            report = confirm(
                output / item["path"] / "result.json", folder, 0, 6, config["trial_timeout"]
            )
            summary = verify_confirmation(folder)
            rows.append(
                {
                    "case": item["case"]["id"],
                    "method": item["label"],
                    "seed": item["seed"],
                    "baseline": report["baseline"],
                    "search_best_ms": report["search_best_ms"],
                    **{k: v for k, v in summary.items() if k != "paired_speedups"},
                }
            )
            state["completed_confirmations"] += 1
        with (output / "baseline-summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        state.update(status="complete", phase="complete", gpu_validation_passed=True)
    except BaseException as exc:
        state.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        launch.write_json(output / "status.json", state)
        launch.bundle(output)


def stop(signum, frame):
    # The parent allows a brief grace period before SIGKILL. Preserve a partial
    # bundle on a cooperative stop, without claiming successful completion.
    raise TimeoutError("Worker collection cutoff")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    # The parent verified the contract hash and extracted the pinned source.
    run(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3]))
