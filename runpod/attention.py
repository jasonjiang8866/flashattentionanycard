"""FA1 pilot on an attached RTX 4090. No provisioning, publication or paid dispatch."""

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from bo_kernel_tuner.configs.search_spaces import Workload
from bo_kernel_tuner.tuner import attention as fa
from runpod import launch

GPU_TEST = "bo_kernel_tuner/tests/test_flash_attn_fwd.py"
VERSIONS = {"torch": "2.9.0+cu128", "triton": "3.5.0", "optuna": "4.9.0"}


def read(path):
    return json.loads(path.read_bytes())


def _case_names(device):
    expected = {f"test_worker_preparation_and_invalid_launch[{device}]"}
    for dim in (64, 128):
        expected.add(f"test_zero_scores_multi_batch_head_and_future_invariance[{device}-{dim}]")
        for s in (1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513):
            expected.add(f"test_attention_tails[{device}-{dim}-{s}]")
    return expected


def validate_tests(path, *, interpreter=False):
    """Require exactly the selected suite. Interpreter evidence never qualifies for CUDA."""
    expected = _case_names("interpreter" if interpreter else "cuda")
    if not interpreter:
        expected.add("test_flash_sdpa_graph_pair")
    cases = list(ET.parse(path).iter("testcase"))
    if any(c.find(tag) is not None for c in cases for tag in ("failure", "error", "skipped")):
        raise RuntimeError("Attention tests must pass without errors, failures or skips")
    if (
        len(cases) != len(expected)
        or {c.get("name") for c in cases} != expected
        or any(c.get("classname") != "bo_kernel_tuner.tests.test_flash_attn_fwd" for c in cases)
    ):
        kind = "interpreter" if interpreter else "CUDA"
        raise ValueError(f"Expected all {len(expected)} attention {kind} tests exactly once")
    return sorted(expected)


def validate_context(manifest):
    from bo_kernel_tuner.tuner.engine import code_fingerprint

    hw = manifest["hardware"]
    if (
        hw["name"] != "NVIDIA GeForce RTX 4090"
        or hw["capability"] != [8, 9]
        or not hw["uuid"]
        or hw["uuid"] == "unknown"
        or any(manifest["versions"].get(k) != v for k, v in VERSIONS.items())
    ):
        raise ValueError("Expected the pinned 4090 pilot environment")
    if (
        manifest["config"] != fa.plan()
        or manifest["confirmation_repetitions"] != len(fa.ORDERS)
        or manifest["code_fingerprint"] != code_fingerprint()
        or manifest["runner_hash"] != launch.sha256(launch.ROOT / "runpod/launch.py")
        or manifest["attention_hash"] != launch.sha256(Path(__file__))
        or manifest["test_hash"] != launch.sha256(launch.ROOT / GPU_TEST)
        or not re.fullmatch("[0-9a-f]{40}", manifest["source_revision"])
    ):
        raise ValueError("Attention plan or code changed")


def freeze(folder, workload, manifest):
    raw = (folder / "result.json").read_bytes()
    params, counts = fa.validate_grid(raw, workload, manifest["hardware"], manifest["versions"])
    return dict(params=params, counts=counts, source=launch.sha256(folder / "result.json"))


def run_case(folder, workload, hardware, manifest):
    from bo_kernel_tuner.tuner.engine import isolated_evaluate, run_search

    config = manifest["config"]
    run_search(
        workload,
        hardware,
        config["search_space"],
        "grid",
        0,
        54,
        folder,
        measurement=fa.TIMING,
        trial_timeout=fa.TIMEOUT,
    )
    frozen = freeze(folder, workload, manifest)
    launch.write_json(folder / "winner.json", frozen)
    for i, rep in enumerate(config["confirmation"]):
        # One process per order with fresh caches. B stays frozen, even when A == B.
        result = isolated_evaluate(
            replace(workload, data_seed=rep["seeds"][0]),
            hardware,
            frozen["params"],
            fa.TIMING,
            fa.TIMEOUT,
            folder / "confirmation-logs",
            i,
            order=rep["order"],
        )
        launch.write_json(folder / f"triplet-{i}.json", result)


def rebuild(output):
    """Recompute every winner, paired ratio and win count from raw records."""
    manifest = read(output / "manifest.json")
    validate_context(manifest)
    validate_tests(output / "gpu-tests.xml")
    if read(output / "environment.json")["versions"] != manifest["versions"]:
        raise ValueError("Software versions changed")
    summary = {}
    for case in manifest["config"]["cases"]:
        folder = output / case["id"]
        workload = Workload(**case["workload"])
        frozen = freeze(folder, workload, manifest)
        if frozen != read(folder / "winner.json"):
            raise ValueError("Frozen winner or source changed")
        if any(not (folder / name).stat().st_size for name in ("trials.csv", "study.sqlite3")):
            raise ValueError("Incomplete study artifacts")
        files = [folder / f"triplet-{i}.json" for i in range(len(fa.ORDERS))]
        if set(folder.glob("triplet-*.json")) != set(files):
            raise ValueError("Incomplete or extra triplet records")
        stats = fa.summarize(
            [read(f) for f in files], workload, frozen["params"], manifest["hardware"]
        )
        summary[case["id"]] = dict(stats, counts=frozen["counts"])
    primary = summary["s2048_d64"]
    return dict(
        protocol=fa.PROTOCOL,
        cases=summary,
        repeat_primary=primary["median_fixed_over_tuned"] >= 1.05 and primary["wins_vs_fixed"] >= 5,
    )


def verify(output):
    sums = {
        str(p.relative_to(output)): launch.sha256(p)
        for p in output.rglob("*")
        if p.is_file() and p.name != "checksums.json"
    }
    if read(output / "checksums.json") != sums:
        raise ValueError("Archive contents changed")
    if read(output / "status.json") != {"status": "complete"}:
        raise ValueError("Incomplete attention run")
    summary = rebuild(output)
    if summary != read(output / "summary.json"):
        raise ValueError("Summary differs from raw evidence")
    return summary


def execute(output, device):
    launch.validate_output(output, None, False)
    output.mkdir(parents=True, exist_ok=False)
    phase = "preflight"
    try:
        args = SimpleNamespace(device=device, source_run=None, confirm_repetitions=len(fa.ORDERS))
        hardware, _, env, manifest = launch.run_context(args, fa.plan())
        manifest.update(
            attention_hash=launch.sha256(Path(__file__)),
            test_hash=launch.sha256(launch.ROOT / GPU_TEST),
        )
        validate_context(manifest)
        launch.write_json(output / "manifest.json", manifest)
        launch.write_json(output / "environment.json", env)
        phase = "gpu-tests"
        xml = output / "gpu-tests.xml"
        launch.run_logged(
            [sys.executable, "-m", "pytest", "-q", "-m", "gpu", GPU_TEST, f"--junitxml={xml}"],
            output / "gpu-tests.log",
            dict(os.environ, BO_TEST_CUDA_DEVICE=str(device), BO_TEST_CUDA_UUID=hardware.uuid),
        )
        validate_tests(xml)
        for case in manifest["config"]["cases"]:
            phase = case["id"]
            run_case(output / phase, Workload(**case["workload"]), hardware, manifest)
        phase = "validation"
        launch.write_json(output / "summary.json", rebuild(output))
        launch.write_json(output / "status.json", dict(status="complete"))
    except BaseException as exc:
        launch.write_json(
            output / "status.json", dict(status="incomplete", phase=phase, error=str(exc))
        )
        raise
    finally:
        launch.bundle(output)
    return verify(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="Print the plan without CUDA or writes"
    )
    mode.add_argument("--run", type=Path, metavar="NEW_DIRECTORY", help="Run on an existing device")
    mode.add_argument(
        "--verify", type=Path, metavar="DIRECTORY", help="Replay unpacked evidence on CPU"
    )
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    if args.device < 0:
        parser.error("Use a nonnegative GPU index")
    if args.dry_run:
        result = dict(fa.plan(), gpu_tests=30, versions=VERSIONS)
    elif args.verify:
        result = verify(args.verify.resolve())
    else:
        result = execute(args.run.resolve(), args.device)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
