"""Validate the FA1 experiment image without a GPU. Emit a JSON record on stdout."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from bo_kernel_tuner.configs.search_spaces import attention_prune_reason, grid_configs
from bo_kernel_tuner.tuner import attention as fa
from runpod import attention, launch

# Historical RTX 4090 pilot. This flag is advisory for non-control candidates.
SHARED_LIMIT = 101376


def check_image(expected_revision):
    if (
        not re.fullmatch("[0-9a-f]{40}", expected_revision)
        or (launch.ROOT / "SOURCE_REVISION").read_text().strip() != expected_revision
    ):
        raise ValueError("FA1 image source revision mismatch")
    installed = {name: version(name) for name in attention.VERSIONS}
    if installed != attention.VERSIONS:
        raise ValueError(f"FA1 image package mismatch: {installed}")
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise ValueError("Only the numerical test subprocess may enable the interpreter")
    return installed


def run_interpreter():
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "interpreter.xml"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-m",
                "not gpu",
                attention.GPU_TEST,
                f"--junitxml={xml}",
                "--disable-warnings",
            ],
            cwd=launch.ROOT,
            stdout=sys.stderr,
            env=dict(
                os.environ, TRITON_INTERPRET="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1"
            ),
            check=True,
            timeout=300,
        )
        return attention.validate_tests(xml, interpreter=True)


def check_inventory(plan, rows):
    """Match every compiler record to the actual runner's grid, including exclusions."""
    if plan != dict(fa.plan(), gpu_tests=30, versions=attention.VERSIONS):
        raise ValueError("Unexpected FA1 dry run")
    if len(rows) != plan["raw_points"]:
        raise ValueError("Incomplete or extra FA1 inventory rows")
    inventory = iter(rows)
    summary = {}
    for case in plan["cases"]:
        workload = case["workload"]
        length, dim = workload["seq_len"], workload["head_dim"]
        compiled = over = 0
        fixed_shared = None
        for params in grid_configs(plan["search_space"]):
            row = next(inventory)
            reason = attention_prune_reason(params, dim)
            if (
                row["arch"] != 89
                or row["triton"] != attention.VERSIONS["triton"]
                or row["pointer_alignment"] != 16
                or row["shared_limit"] != SHARED_LIMIT
                or (row["seq_len"], row["head_dim"]) != (length, dim)
                or row["params"] != params
                or row["state"] != (reason or "compiled")
            ):
                raise ValueError(f"Unexpected sm89 inventory row for {case['id']} {params}")
            if reason:
                continue
            shared = row["shared_bytes"]
            if (
                type(shared) is not int
                or shared < 0
                or row["over_shared_limit"] is not (shared > SHARED_LIMIT)
                or not re.fullmatch("[0-9a-f]{64}", row["cubin_sha256"])
                or not re.fullmatch("[0-9a-f]{64}", row.get("text_sha256", ""))
            ):
                raise ValueError("Invalid cubin or shared memory evidence")
            compiled += 1
            over += int(row["over_shared_limit"])
            if params == plan["fixed"]:
                fixed_shared = shared
        if (
            compiled != case["counts"]["attempt"]
            or fixed_shared is None
            or fixed_shared > SHARED_LIMIT
        ):
            raise ValueError(f"Incomplete compilation or unusable fixed control for {case['id']}")
        summary[case["id"]] = dict(
            compiled=compiled, over_limit=over, fixed_shared_bytes=fixed_shared
        )
    return summary


def run_module(*args):
    return subprocess.check_output([sys.executable, *args], cwd=launch.ROOT, text=True, timeout=600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-revision", required=True)
    revision = parser.parse_args().expected_revision
    versions = check_image(revision)
    plan = json.loads(run_module("-S", "-m", "runpod.attention", "--dry-run"))
    tests = run_interpreter()
    raw = run_module(
        "-m",
        "examples.flash_attn_compile",
        "--arch",
        "89",
        "--shared-limit",
        str(SHARED_LIMIT),
        "--hash-instructions",
    )
    rows = [json.loads(line) for line in raw.splitlines()]
    summary = check_inventory(plan, rows)
    print(f"FA1 offline only: {len(tests)} interpreter tests, sm89 {summary}", file=sys.stderr)
    print(
        json.dumps(
            dict(
                source_revision=revision,
                versions=versions,
                cuda_executed=False,
                plan=plan,
                interpreter_tests=tests,
                summary=summary,
                inventory=rows,
            ),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
