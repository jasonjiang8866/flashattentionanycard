"""One-shot RTX 4090 FA1 admission, evidence replay and independent acceptance."""

import json
import os
import re
import time
from pathlib import Path

from bo_kernel_tuner.configs.search_spaces import Workload
from bo_kernel_tuner.tuner import attention as fa
from runpod import attention, attention_image, budget_probe, provider
from runpod import paid_smoke as controller
from runpod.launch import sha256
from runpod.paid_policy import ATTENTION
from runpod.transfer_safety import receipt_window, work_verified
from runpod.verify_paid import unpack_results

TARGET = "NVIDIA GeForce RTX 4090"
IMAGE = "ghcr.io/" + provider.REPOSITORY + "-runpod"
REFERENCE = controller.ROOT / "runpod/evidence/fa1-sm89-20261220/fa1-offline.json"
WORKER = controller.ROOT / "runpod/paid_worker.py"
CONFIG = controller.ROOT / "runpod/attention.py"
BINDINGS = (
    "controller_sha",
    "image_source_sha",
    "image",
    "publication_run_id",
    "worker_sha256",
    "config_sha256",
)


def publication(folder, run, run_id, head):
    """Bind a successful same-repo publication and offline evidence to this exact checkout."""
    if (
        str(run["id"]) != run_id
        or run["repository"]["full_name"] != provider.REPOSITORY
        or run["head_repository"]["full_name"] != provider.REPOSITORY
        or run["head_branch"] != "main"
        or run["head_sha"] != head
        or run["path"] != ".github/workflows/runpod.yml"
        or run["event"] != "workflow_dispatch"
        or run["status"] != "completed"
        or run["conclusion"] != "success"
    ):
        raise ValueError("Require a successful main image publication for this revision")
    registry = (folder / "registry-manifest.txt").read_text()
    digests = re.findall(r"^Digest:[ \t]+(sha256:[a-f0-9]{64})$", registry, re.MULTILINE)
    if len(digests) != 1:
        raise ValueError("Missing or ambiguous registry digest")
    image = IMAGE + "@" + digests[0]
    lines = (folder / "publication.txt").read_text().splitlines()
    if lines[1:4] != [
        f"Source revision: {head}",
        f"SHA tag: {IMAGE}:sha-{head}",
        f"Immutable reference: {image}",
    ]:
        raise ValueError("Reviewed revision, tag or immutable image mismatch")

    offline = attention.read(folder / "fa1-offline.json")
    if (
        offline["source_revision"] != head
        or offline["cuda_executed"] is not False
        or offline["versions"] != attention.VERSIONS
        or offline["interpreter_tests"] != sorted(attention._case_names("interpreter"))
        or attention_image.check_inventory(offline["plan"], offline["inventory"])
        != offline["summary"]
    ):
        raise ValueError("Incomplete FA1 publication checks")

    def instructions(row):
        # Debug paths/timestamps in the full cubin vary across otherwise identical builds.
        return {k: v for k, v in row.items() if k != "cubin_sha256"}

    reference = attention.read(REFERENCE)["inventory"]
    if list(map(instructions, offline["inventory"])) != list(map(instructions, reference)):
        raise ValueError("Published sm89 instructions or resources differ from the reviewed grid")
    return image


def provenance(head):
    run_id = os.environ["PUBLICATION_RUN_ID"]
    if not re.fullmatch("[1-9][0-9]*", run_id) or head != os.environ["EXPECTED_SHA"]:
        raise ValueError("Invalid FA1 publication run or expected main SHA")
    run = provider.request(
        f"https://api.github.com/repos/{provider.REPOSITORY}/actions/runs/{run_id}",
        token=os.environ["GH_TOKEN"],
    )
    image = publication(Path("fa1-image"), run, run_id, head)
    return dict(
        suite="attention",
        controller_sha=head,
        image_source_sha=head,
        image=image,
        publication_run_id=run_id,
        config_sha256=sha256(CONFIG),
        worker_sha256=sha256(WORKER),
    )


def worker_payload(evidence):
    # Both controller and worker ship in this revision's image. No source upload.
    if evidence["worker_sha256"] != sha256(WORKER):
        raise ValueError("FA1 worker changed")
    return (
        "import hashlib,runpy,pathlib;"
        "p=pathlib.Path('/opt/bo-kernel-tuner/runpod/paid_worker.py');"
        f"hashlib.sha256(p.read_bytes()).hexdigest()=={evidence['worker_sha256']!r} "
        "or exit('FA1 worker mismatch');"
        "runpy.run_path(str(p),run_name='__main__')",
        {},
    )


def check_budget(api, *, reserve, horizon_hours):
    checked = provider.budget(api, reserve=reserve, horizon_hours=horizon_hours)
    report = budget_probe.probe(api, compare_legacy=True)
    if not all(
        report.get(k) is True
        for k in (
            "rest_v2_readable",
            "balance_matches",
            "hourly_spend_matches",
            "monthly_charges_match",
        )
    ):
        print(json.dumps(report), flush=True)
        raise RuntimeError("Resolve the account comparison before FA1 admission")
    return dict(checked, comparison_passed=True)


def _pick(data, keys):
    return {k: data[k] for k in keys}


def _timing(data):
    sample = _pick(
        data,
        (
            "status",
            "protocol",
            "precision_policy",
            "implementation",
            "compiled_shared_bytes",
            "latency_ms",
            "samples_ms",
            "min_ms",
            "max_ms",
            "mad_ms",
        ),
    )
    sample["validation"] = [
        _pick(row, ("atol", "rtol", "max_abs_error")) for row in data["validation"]
    ]
    for key in ("compiled_registers", "compiled_spills", "setup_compile_validate_s"):
        if provider.finite(data.get(key)):
            sample[key] = data[key]
    return sample


def measurements(folder, manifest):
    """Project already verified raw evidence to a replayable public subset."""
    from bo_kernel_tuner.tuner.engine import code_fingerprint

    hardware = _pick(
        manifest["hardware"], ("name", "capability", "device", "shared_memory_per_block")
    )
    cases = {}
    for case in fa.plan()["cases"]:
        path = folder / case["id"]
        raw = attention.read(path / "result.json")
        grid = _pick(
            raw,
            (
                "schema_version",
                "status",
                "attempts",
                "successful_evaluations",
                "unique_successful_configs",
            ),
        )
        grid["metadata"] = dict(
            _pick(
                raw["metadata"],
                (
                    "workload",
                    "search_space",
                    "method",
                    "seed",
                    "budget",
                    "requested_budget",
                    "time_budget_s",
                    "trial_timeout_s",
                    "heuristic_smem",
                    "measurement",
                    "transfer",
                    "protocol",
                    "precision_policy",
                ),
            ),
            code_fingerprint=code_fingerprint(),
            environment={"versions": attention.VERSIONS},
            hardware=hardware,
        )
        trials = []
        for trial in raw["trials"]:
            attrs = trial["attrs"]
            public = {"duplicate": attrs["duplicate"]}
            if trial["state"] == "COMPLETE":
                public["measurement"] = _timing(attrs["measurement"])
            elif trial["state"] == "PRUNED":
                public["prune_reason"] = attrs["prune_reason"]
            else:
                public["failure"] = "candidate_failed"
            trials.append(dict(_pick(trial, ("number", "value", "params", "state")), attrs=public))
        grid.update(trials=trials, best=trials[raw["best"]["number"]])
        triplets = []
        for i in range(len(fa.ORDERS)):
            row = attention.read(path / f"triplet-{i}.json")
            arms = {
                k: dict(params=v["params"], timing=_timing(v["timing"]))
                for k, v in row["arms"].items()
            }
            item = dict(
                _pick(row, ("status", "protocol", "order", "workload")),
                hardware=hardware,
                arms=arms,
            )
            if i == len(fa.ORDERS) - 1:
                # summarize() already verified both symbols on the original profile.
                profile = row["flash_dispatch"]
                item["flash_dispatch"] = dict(
                    operators=profile["operators"],
                    kernels=[
                        "pytorch_flash::flash_fwd"
                        for name in profile["kernels"]
                        if "pytorch_flash::flash_fwd" in name
                    ],
                )
            triplets.append(item)
        cases[case["id"]] = dict(grid=grid, triplets=triplets)
    return dict(
        hardware=hardware,
        versions=attention.VERSIONS,
        cases=cases,
        cuda_tests=attention.validate_tests(folder / "gpu-tests.xml"),
    )


def replay(data):
    plan = fa.plan()
    hardware = data["hardware"]
    expected_tests = attention._case_names("cuda") | {"test_flash_sdpa_graph_pair"}
    if (
        hardware["name"] != TARGET
        or hardware["capability"] != [8, 9]
        or hardware["device"] != 0
        or hardware["shared_memory_per_block"] != attention_image.SHARED_LIMIT
        or data["versions"] != attention.VERSIONS
        or data["cuda_tests"] != sorted(expected_tests)
        or set(data["cases"]) != {c["id"] for c in plan["cases"]}
    ):
        raise ValueError("Invalid RTX 4090 environment, tests or cases")
    cases = {}
    for case in plan["cases"]:
        row = data["cases"][case["id"]]
        workload = Workload(**case["workload"])
        winner, counts = fa.validate_grid(
            json.dumps(row["grid"]), workload, hardware, data["versions"]
        )
        stats = fa.summarize(row["triplets"], workload, winner, hardware)
        cases[case["id"]] = dict(stats, counts=counts)
    primary = cases["s2048_d64"]
    return dict(
        protocol=fa.PROTOCOL,
        cases=cases,
        repeat_primary=primary["median_fixed_over_tuned"] >= 1.05 and primary["wins_vs_fixed"] >= 5,
    )


def verify_download(evidence, result, *, state):
    out = controller.OUT
    archive = out / "attention.tar.gz"
    allocation = attention.read(out / "allocation.json")
    if (
        result.get("status") != "accepted"
        or result["run_id"] != state["run_id"]
        or result["source_sha"] != evidence["image_source_sha"]
        or any(
            result[key] != state[key] or state[key] != evidence[key]
            for key in ("config_sha256", "controller_sha")
        )
        or result["archive"] != {"sha256": sha256(archive), "size": archive.stat().st_size}
        or not state["pod_id"]
        or allocation["id"] != state["pod_id"]
        or allocation["gpu"] != TARGET
        or allocation["data_center"] not in evidence["regions"]
        or not provider.finite(allocation["observed_hourly_usd"], 0.001)
        or allocation["observed_hourly_usd"]
        > state["cost"]["gpu_hourly_usd"] + controller.DISK_HOURLY
    ):
        raise ValueError("FA1 worker, archive or allocation mismatch")
    with unpack_results(archive, "faac-attention-" + state["run_id"]) as folder:
        summary = attention.verify(folder)
        manifest = attention.read(folder / "manifest.json")
        if manifest["source_revision"] != result["source_sha"]:
            raise ValueError("Wrong FA1 image revision")
        data = measurements(folder, manifest)
        if replay(data) != summary:
            raise ValueError("Public measurement replay differs from original evidence")
    controller.save("measurements.json", data)
    verified = time.time()
    work_verified(state["started_epoch"], state["deadline_epoch"], verified)
    controller.save(
        "acceptance.json",
        dict(
            **_pick(evidence, BINDINGS),
            **_pick(state, ("run_id", "name", "cost", "started_epoch", "deadline_epoch")),
            status="cleanup_pending",
            verified_epoch=verified,
            archive_sha256=result["archive"]["sha256"],
            measurements_sha256=sha256(out / "measurements.json"),
            gpu_tests=len(data["cuda_tests"]),
            summary=summary,
        ),
    )


def finalize(folder):
    out = controller.OUT
    (out / "attention-acceptance.json").unlink(missing_ok=True)
    run = os.environ["ORIGIN_RUN_ID"]
    head = os.environ["ORIGIN_HEAD_SHA"]
    observer = controller.identity()
    pending = attention.read(folder / "acceptance.json")
    preflight = attention.read(folder / "preflight.json")
    original = attention.read(folder / "cleanup.json")
    independent = attention.read(out / "cleanup.json")
    cost = pending["cost"]
    name = ATTENTION.authorization + "-" + run
    if (
        os.environ["ORIGIN_CONCLUSION"] != "success"
        or head != controller.git("rev-parse", "HEAD")
        or pending["status"] != "cleanup_pending"
        or pending["run_id"] != run
        or pending["name"] != name
        or pending["gpu_tests"] != 30
        or pending["controller_sha"] != head
        or pending["image_source_sha"] != head
        or pending["worker_sha256"] != sha256(WORKER)
        or pending["config_sha256"] != sha256(CONFIG)
        or not re.fullmatch(re.escape(IMAGE) + "@sha256:[0-9a-f]{64}", pending["image"])
        or _pick(pending, BINDINGS) != _pick(preflight, BINDINGS)
        or preflight["status"] != "preflight_passed"
        or preflight["gpu"] != TARGET
        or preflight["budget"]["comparison_passed"] is not True
        or preflight["plan"] != fa.plan()
        or preflight["cost"] != cost
        or cost != controller.quote(cost["gpu_hourly_usd"], suite="attention")
        or pending["deadline_epoch"] != pending["started_epoch"] + cost["work_seconds"]
        or original.get("creation_confirmed") is not True
        or any(
            r["name"] != name
            or r["status"] != "verified_absent"
            or r["consecutive_absent_checks"] < 8
            for r in (original, independent)
        )
        or independent["checked_epoch"] > time.time()
    ):
        raise ValueError("FA1 origin, preflight or cleanup mismatch")
    receipt_window(
        pending,
        pending,
        original,
        independent,
        run_id=run,
        observer_run_id=observer,
        observer_run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        limits=ATTENTION,
    )
    elapsed = independent["checked_epoch"] - pending["started_epoch"]
    estimate = (cost["gpu_hourly_usd"] + controller.DISK_HOURLY) * elapsed / 3600
    if elapsed > ATTENTION.total_seconds or estimate > ATTENTION.approved_usd:
        raise ValueError("FA1 elapsed time or estimate exceeds the cap")
    path = folder / "measurements.json"
    if (
        sha256(path) != pending["measurements_sha256"]
        or replay(attention.read(path)) != pending["summary"]
    ):
        raise ValueError("FA1 measurements or summary mismatch")
    controller.save(
        "attention-acceptance.json",
        dict(
            pending,
            status="accepted",
            observer_run_id=observer,
            elapsed_billing_bound_s=elapsed,
            estimated_total_usd=estimate,
            cost_basis="intent_to_independent_absence_not_invoice",
        ),
    )


if __name__ == "__main__":
    finalize(Path("original-attention"))
