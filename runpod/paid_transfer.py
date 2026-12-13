"""Bounded transfer inputs and independent lifecycle acceptance; no provider credentials in Pods."""

import argparse
import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from runpod import cross_gpu
from runpod import paid_smoke as controller
from runpod.provider import IMAGE, REPOSITORY, SOURCE, NoRedirect, finite
from runpod.transfer_safety import receipt_window, work_verified

TARGET_GPU = "NVIDIA GeForce RTX 5090"
TARGET_CAPABILITY = [12, 0]
MAX_CONTRACT = 128 * 1024


def inputs(directory):
    return {
        "source": directory / "source/pilot.tar.gz",
        "contract": directory / "transfer-contract.json",
    }


def prepare_contract(rate):
    paths = inputs(controller.OUT)
    design = (
        cross_gpu.reviewed_design(paths["source"]) if controller.initialization_mode() else None
    )
    with cross_gpu.source_evidence(paths["source"]) as (source, record):
        contract = cross_gpu.build_contract(
            source,
            record,
            target_gpu=TARGET_GPU,
            target_capability=TARGET_CAPABILITY,
            rate=rate,
            design=design,
        )
    # The CPU contract and paid controller must use exactly the same cumulative ledger.
    if contract["budget"]["project_cumulative_estimate"] != controller.quote(
        rate, suite="transfer"
    ):
        raise ValueError("Transfer policy and source planning ledger differ")
    data = cross_gpu.encode(contract)
    if len(data) > MAX_CONTRACT:
        raise ValueError("Transfer contract too large")
    temporary = paths["contract"].with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(paths["contract"])
    return {
        "contract_sha256": hashlib.sha256(data).hexdigest(),
        "contract_bytes": len(data),
        "source_archive_sha256": contract["source"]["archive_sha256"],
        "source_archive_bytes": paths["source"].stat().st_size,
    }


def bound_inputs(directory, evidence):
    paths = inputs(directory)
    for label, prefix, limit in (
        ("source", "source_archive", controller.MAX_ARCHIVE),
        ("contract", "contract", MAX_CONTRACT),
    ):
        size = evidence[prefix + "_bytes"]
        if type(size) is not int or not 0 < size <= limit or paths[label].stat().st_size != size:
            raise ValueError("Transfer input size mismatch")
        cross_gpu.pinned(paths[label], evidence[prefix + "_sha256"])
    return paths


def worker_payload(evidence):
    bound_inputs(controller.OUT, evidence)
    base = (controller.ROOT / "runpod/paid_worker.py").read_bytes()
    driver = (controller.ROOT / "runpod/transfer_worker.py").read_bytes()
    if (
        hashlib.sha256(base).hexdigest() != evidence["worker_sha256"]
        or hashlib.sha256(driver).hexdigest() != evidence["transfer_worker_sha256"]
    ):
        raise ValueError("Injected worker changed after preflight")
    setup = ""
    if controller.initialization_mode():
        runner = (controller.ROOT / "runpod/initialization_runner.py").read_bytes()
        if hashlib.sha256(runner).hexdigest() != evidence["initialization_runner_sha256"]:
            raise ValueError("Initialization runner changed after preflight")
        setup = (
            "from pathlib import Path;"
            "m.INITIALIZATION_DRIVER=Path('/tmp/faac-transfer-input/runner.py');"
            "m.INITIALIZATION_DRIVER.parent.mkdir(exist_ok=True);"
            f"m.INITIALIZATION_DRIVER.write_bytes(base64.b64decode({base64.b64encode(runner).decode()!r}));"
        )
    # Inject only reviewed modules; the immutable image contains the unchanged workload.
    # Archive bytes go over the authenticated proxy, never through Pod environment fields.
    code = (
        "import base64,sys,types;"
        "m=types.ModuleType('faac_base_worker');sys.modules[m.__name__]=m;"
        f"exec(compile(base64.b64decode({base64.b64encode(base).decode()!r}),"
        "'paid_worker.py','exec'),m.__dict__);"
        f"{setup}"
        f"exec(compile(base64.b64decode({base64.b64encode(driver).decode()!r}),"
        "'transfer_worker.py','exec'))"
    )
    env = {
        "FAAC_SOURCE_ARCHIVE_SHA": evidence["source_archive_sha256"],
        "FAAC_SOURCE_ARCHIVE_BYTES": str(evidence["source_archive_bytes"]),
        "FAAC_CONTRACT_SHA": evidence["contract_sha256"],
        "FAAC_CONTRACT_BYTES": str(evidence["contract_bytes"]),
    }
    if setup:
        env["FAAC_INITIALIZATION_RUNNER_SHA"] = evidence["initialization_runner_sha256"]
    return code, env


def deliver_inputs(url, token, deadline):
    evidence = cross_gpu.read(controller.OUT / "preflight.json")
    paths = bound_inputs(controller.OUT, evidence)
    deliver_files(url, token, deadline, paths)


def deliver_files(url, token, deadline, paths):
    opener = urllib.request.build_opener(NoRedirect)
    for label, path in paths.items():
        data = path.read_bytes()
        request = urllib.request.Request(
            url + "/" + label,
            data=data,
            method="POST",
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/octet-stream",
                "User-Agent": "flashattentionanycard-actions/0.1",
            },
        )
        while time.time() < deadline:
            try:
                with opener.open(
                    request, timeout=min(30, max(1, deadline - time.time()))
                ) as response:
                    if response.status != 204:
                        raise ValueError("Worker did not acknowledge transfer input")
                break
            except urllib.error.HTTPError as exc:
                status = exc.code
                exc.close()
                # The proxy may report 404 before the new container/port is ready.
                if status not in {404, 408, 429, 502, 503, 504}:
                    raise RuntimeError("Worker rejected transfer input") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass  # Retry only an idempotent upload, never Pod creation or computation.
            time.sleep(min(10, max(0, deadline - time.time())))
        else:
            raise RuntimeError("Source delivery consumed the work deadline")


def verify_result(directory, evidence, result):
    paths = bound_inputs(directory, evidence)
    plan = controller.workload_plan("transfer")
    if (
        result.get("status") != "accepted"
        or result.get("source_sha") != SOURCE
        or result.get("controller_sha") != evidence["controller_sha"]
        or result.get("config_sha256") != evidence["config_sha256"]
        or result.get("contract_sha256") != evidence["contract_sha256"]
        or result.get("source_archive_sha256") != evidence["source_archive_sha256"]
        or any(result.get(k) != plan[k] for k in ("studies", "confirmations", "paired_workers"))
        or type(result.get("gpu_tests")) is not int
        or result["gpu_tests"] < 25
    ):
        raise ValueError("Transfer result provenance/completeness mismatch")
    contract = cross_gpu.read(paths["contract"])
    if contract["target"] != {
        "gpu": TARGET_GPU,
        "capability": TARGET_CAPABILITY,
        "hardware_verified": False,
    }:
        raise ValueError("Transfer target differs from reviewed scope")
    archive = directory / "transfer.tar.gz"
    if (
        archive.stat().st_size != result["archive"]["size"]
        or archive.stat().st_size > controller.MAX_ARCHIVE
    ):
        raise ValueError("Transfer result size mismatch")
    report = cross_gpu.verify_transfer(
        paths["source"],
        archive,
        paths["contract"],
        contract_sha256=evidence["contract_sha256"],
        target_sha256=result["archive"]["sha256"],
        initialization=controller.initialization_mode(),
    )
    if controller.initialization_mode() and (
        evidence.get("initialization_runner_sha256")
        != cross_gpu.sha256(controller.ROOT / "runpod/initialization_runner.py")
        or evidence.get("plan") != plan
        or result.get("versions") != report["versions"]
        or result.get("gpu_tests") != report["gpu_tests"]
    ):
        raise ValueError("Initialization driver, plan or measured environment mismatch")
    if report["target_hardware"] != result["hardware"]:
        raise ValueError("Worker and archive hardware differ")
    return report


def verify_download(evidence, result, *, state):
    report = verify_result(controller.OUT, evidence, result)
    verified_epoch = time.time()
    work_verified(state["started_epoch"], state["deadline_epoch"], verified_epoch)
    controller.save(
        "acceptance.json",
        {
            **report,
            "status": "artifact_verified_cleanup_pending",
            "paid_execution_accepted": False,
            "verified_epoch": verified_epoch,
        },
    )


def verify_workflow_origin(run_id, controller_sha):
    """Use the Actions event on the observer runner, outside the downloaded results."""
    expected_ref = f"{REPOSITORY}/.github/workflows/runpod-transfer-cleanup.yml@refs/heads/main"
    if (
        os.environ.get("GITHUB_EVENT_NAME") != "workflow_run"
        or os.environ.get("GITHUB_WORKFLOW_REF") != expected_ref
        or not os.environ.get("GITHUB_EVENT_PATH")
    ):
        raise ValueError("Missing trusted cleanup workflow context")
    event = cross_gpu.read(Path(os.environ["GITHUB_EVENT_PATH"]))
    run = event.get("workflow_run") or {}
    if (
        event.get("action") != "completed"
        or str(run.get("id")) != run_id
        or type(run.get("run_attempt")) is not int
        or run["run_attempt"] != 1
        or run.get("path") != ".github/workflows/runpod-gpu-transfer.yml"
        or run.get("event") != "workflow_dispatch"
        or run.get("conclusion") != "success"
        or run.get("head_sha") != controller_sha
        or run.get("head_branch") != "main"
        or (run.get("repository") or {}).get("full_name") != REPOSITORY
        or (run.get("head_repository") or {}).get("full_name") != REPOSITORY
    ):
        raise ValueError("Originating workflow metadata mismatch")


def finalize(origin, *, run_id, controller_sha):
    """Recheck archived evidence and combine original intent with fresh independent absence."""
    controller.save(
        "transfer-acceptance.json", {"status": "unverified", "paid_execution_accepted": False}
    )
    if not re.fullmatch(r"[0-9]+", run_id) or not re.fullmatch(r"[a-f0-9]{40}", controller_sha):
        raise ValueError("Invalid originating Actions identity")
    if controller.git("rev-parse", "HEAD") != controller_sha:
        raise ValueError("Recovery must verify the originating controller revision")
    verify_workflow_origin(run_id, controller_sha)
    state = cross_gpu.read(origin / "provision.json")
    evidence = cross_gpu.read(origin / "preflight.json")
    result = cross_gpu.read(origin / "result.json")
    allocation = cross_gpu.read(origin / "allocation.json")
    original_cleanup = cross_gpu.read(origin / "cleanup.json")
    independent = cross_gpu.read(controller.OUT / "cleanup.json")
    limits = controller.policy("transfer")
    name = limits.authorization + "-" + run_id
    cost = controller.quote(state["cost"]["gpu_hourly_usd"], suite="transfer")
    if (
        state.get("run_id") != run_id
        or state.get("name") != name
        or state.get("controller_sha") != controller_sha
        or evidence.get("controller_sha") != controller_sha
        or evidence.get("suite") != "transfer"
        or evidence.get("status") != "preflight_passed"
        or evidence.get("image") != IMAGE
        or evidence.get("image_source_sha") != SOURCE
        or evidence.get("config_sha256")
        != cross_gpu.sha256(controller.ROOT / "runpod/configs/pilot.json")
        or evidence.get("worker_sha256")
        != cross_gpu.sha256(controller.ROOT / "runpod/paid_worker.py")
        or evidence.get("transfer_worker_sha256")
        != cross_gpu.sha256(controller.ROOT / "runpod/transfer_worker.py")
        or any(
            state.get(k) != evidence.get(k) for k in ("contract_sha256", "source_archive_sha256")
        )
        or state["cost"] != cost
        or evidence.get("cost") != cost
        or evidence.get("gpu") != TARGET_GPU
        or allocation.get("gpu") != TARGET_GPU
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", state.get("pod_id") or "")
        or allocation.get("id") != state["pod_id"]
        or allocation.get("data_center") not in evidence.get("regions", [])
        or not finite(allocation.get("observed_hourly_usd"), 0.001)
        or allocation["observed_hourly_usd"] > cost["gpu_hourly_usd"] + controller.DISK_HOURLY
        or not finite(state.get("started_epoch"), 1)
        or state.get("deadline_epoch") != state["started_epoch"] + cost["work_seconds"]
    ):
        raise ValueError("Transfer intent/allocation/provenance mismatch")
    for cleanup in (original_cleanup, independent):
        unknown = cleanup.get("creation_initially_unknown")
        required = (
            8 if cleanup is independent or unknown or not cleanup.get("creation_confirmed") else 3
        )
        if (
            type(unknown) is not bool
            or type(cleanup.get("creation_confirmed")) is not bool
            or cleanup.get("status") != "verified_absent"
            or cleanup.get("name") != name
            or type(cleanup.get("consecutive_absent_checks")) is not int
            or cleanup["consecutive_absent_checks"] < required
            or not finite(cleanup.get("checked_epoch"), state["started_epoch"])
            or cleanup["checked_epoch"] > time.time()
        ):
            raise ValueError("Transfer cleanup evidence is missing, stale or unrelated")
    if independent["checked_epoch"] < original_cleanup["checked_epoch"]:
        raise ValueError("Independent absence predates original cleanup")
    elapsed = independent["checked_epoch"] - state["started_epoch"]
    cumulative = (
        limits.prior_usd + elapsed * (cost["gpu_hourly_usd"] + controller.DISK_HOURLY) / 3600
    )
    if cumulative > limits.approved_usd or elapsed + limits.prior_seconds > limits.total_seconds:
        raise ValueError("Transfer cumulative cost or time exceeds the reviewed cap")
    report = verify_result(origin, evidence, result)
    pending = cross_gpu.read(origin / "acceptance.json")
    receipt_window(
        state,
        pending,
        original_cleanup,
        independent,
        run_id=run_id,
        observer_run_id=os.environ.get("GITHUB_RUN_ID"),
        observer_run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
        limits=limits,
    )
    if pending != {
        **report,
        "status": "artifact_verified_cleanup_pending",
        "paid_execution_accepted": False,
        "verified_epoch": pending["verified_epoch"],
    }:
        raise ValueError("Original archive acceptance receipt differs")
    if report["budget_plan"]["project_cumulative_estimate"] != cost:
        raise ValueError("Executed quote differs from the verified contract")
    accepted = {
        **report,
        "status": "accepted",
        "paid_execution_accepted": True,
        "lifecycle_and_actual_cost": "cleanup_verified_cost_estimated_not_invoice",
        "run_id": run_id,
        "controller_sha": controller_sha,
        "authorization": limits.authorization,
        "receipt_schema_version": 2,
        "verified_epoch": pending["verified_epoch"],
        "original_cleanup": original_cleanup,
        "independent_cleanup": independent,
        "reconciliation": {
            "elapsed_billing_bound_s": elapsed,
            "project_seconds": elapsed + limits.prior_seconds,
            "target_incremental_estimate_usd": cumulative - limits.prior_usd,
            "prior_spend_reserve_usd": limits.prior_usd,
            "project_estimated_total_usd": cumulative,
            "within_budget": True,
            "within_time": True,
            "basis": "intent_to_independent_absence_including_gpu_and_ephemeral_disk_not_invoice",
        },
    }
    controller.save("transfer-acceptance.json", accepted)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("finalize",))
    parser.add_argument("--origin", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--controller-sha", required=True)
    args = parser.parse_args()
    result = finalize(args.origin, run_id=args.run_id, controller_sha=args.controller_sha)
    print(
        json.dumps({k: result[k] for k in ("status", "paid_execution_accepted", "reconciliation")})
    )


if __name__ == "__main__":
    main()
