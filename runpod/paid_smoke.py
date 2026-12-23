"""Bounded smoke/pilot/transfer execution; only Actions has account credentials."""

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import secrets
import shlex
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

from runpod.paid_policy import (
    ATTENTION,
    INITIALIZATION,
    MINIMIND,
    MINIMIND_TRACE,
    PILOT,
    TRANSFER,
    PaidPolicy,
)
from runpod.provider import (
    IMAGE,
    MIG,
    REPOSITORY,
    SOURCE,
    NoRedirect,
    RemoteHTTPError,
    Runpod,
    budget,
    finite,
    request,
)
from runpod.transfer_safety import (
    absence_checks,
    admission_window,
    cleanup_identity,
    require_transfer_grant,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runpod-results"
# Host admission floors, not the container's CUDA runtime version. Ampere/Ada
# can try CUDA 12.x minor compatibility; the unchanged real GPU gates decide.
MIN_CUDA_BY_GPU = {
    MIG: "12.8",
    "NVIDIA GeForce RTX 3090": "12.4",
    "NVIDIA GeForce RTX 4090": "12.4",
    "NVIDIA GeForce RTX 5090": "12.8",
}
GPUS = tuple(MIN_CUDA_BY_GPU)
OWNER = "FAAC_MANAGED_BY"
AUTHORIZATION = "faac-20261103-usd1"
# M1 continuation window; the original 2026-11-10 cutoff is retained in GPU_SMOKE.md.
# Same ID, total cap and reconciled ledger; never extend past artifact retention.
AUTHORIZATION_EXPIRES = 1795392000  # 2026-11-23 00:00 UTC
DISK_GB = 40
DISK_HOURLY = DISK_GB * 0.10 / (28 * 24)  # conservative 28-day billing month
CLEANUP_SECONDS = 360
MAX_WORK_SECONDS = 1200  # includes allocation, image pull, tests and result transfer
MAX_RATE = 1.50
MAX_ARCHIVE = 64 * 1024 * 1024
MARKER = "runpod-authorization-" + AUTHORIZATION
# Reconciled under the user's same total-$1 authorization, including retries.
# Run 41577245210: cleanup verified twice; conservative estimate $0.0483414.
# Evidence artifact 13204731341, SHA256 89ea9b5470bd66485a28fb12b1c9bc4db40c3efbf40b5a0a48de277218ceac5d.
# Run 41668287039 failed in preflight before provision intent or POST /pods.
# Original and recovery 41668355419 both verified absence; additional cost $0.
# Result artifact 13246853367, SHA256 bec60024869e410a80625c8ffa3a9e51d7afa235a1c8ee1b6bcfe68d94ce9359.
# Run 41675121064: POST returned HTTP 400, no Pod ID; recovery 41675661222
# verified absence. Reserve the entire 179.272 s intent-to-recovery interval
# at quoted GPU+disk rate ($0.034657), rather than claiming zero billed cost.
# Run 41686672779: MIG allocated, 19 GPU tests skipped; Pod hrv09j5hib0tgt
# deleted and recovery 41687375001 verified absence. Reserve $0.06 more for
# the full 280.470026 s intent-to-recovery interval ($0.0542205 including disk).
# M0 run 43743010737 accepted; recovery 43743491986 verified absence.
# Full intent-to-independent-absence interval: 318.414016 s, $0.061555832
# incremental GPU+disk. Round $0.16 + this estimate up to $0.23; not an invoice.
# Result artifact 14173576818 / recovery 14173507312 hashes in GPU_SMOKE.md.
# M1 run 43917307722 accepted; recovery 43920030853 verified absence.
# Full intent-to-independent-absence interval: 923.064658 s, $0.178446957
# incremental GPU+disk. Round $0.23 + this estimate up to $0.41; not an invoice.
# Result 14254340944 / recovery 14252468356 hashes in M1_ACCEPTANCE.md.
# Reconciliation does not extend AUTHORIZATION_EXPIRES or permit a new workload.
RECONCILED_MARKERS = {
    "41577245210": 13204770313,
    "41668287039": 13245909643,
    "41675121064": 13249184469,
    "41686672779": 13254599148,
    "43743010737": 14173177303,
    "43917307722": 14250806483,
}
PRIOR_SPEND_RESERVE = 0.41


def initialization_mode():
    # Fixed by the paired workflows, never a dispatch input or artifact field.
    return os.environ.get("FAAC_INITIALIZATION_STUDY") == "1"


def trace_mode():
    return os.environ.get("FAAC_MINIMIND_TRACE") == "1"


def policy(suite="smoke"):
    if suite == "attention":
        return ATTENTION
    if suite == "minimind":
        return MINIMIND_TRACE if trace_mode() else MINIMIND
    if suite == "transfer":
        return INITIALIZATION if initialization_mode() else TRANSFER
    if suite == "pilot":
        return PILOT
    if suite != "smoke":
        raise ValueError("Unsupported paid suite")
    return PaidPolicy(
        suite="smoke",
        authorization=AUTHORIZATION,
        expires=AUTHORIZATION_EXPIRES,
        approved_usd=1,
        prior_usd=PRIOR_SPEND_RESERVE,
        unallocated_usd=0.20,
        total_seconds=MAX_WORK_SECONDS + CLEANUP_SECONDS,
        prior_seconds=0,
        max_work_seconds=MAX_WORK_SECONDS,
        cleanup_seconds=CLEANUP_SECONDS,
        transfer_seconds=90,
        min_work_seconds=300,
        reconciled_markers=tuple(RECONCILED_MARKERS.items()),
    )


def workload_plan(suite):
    from runpod.launch import load_config, make_plan

    policy(suite)  # Only reviewed configurations, never an arbitrary path.
    if suite == "attention":
        from bo_kernel_tuner.tuner.attention import plan

        return plan()
    if suite == "minimind":
        from runpod.paid_minimind import PLAN

        return {**PLAN, "traces": 20} if trace_mode() else dict(PLAN)
    config = load_config("pilot" if suite == "transfer" else suite)
    if suite == "transfer" and initialization_mode():
        from runpod.initialization_runner import studies
        from runpod.plan_initialization import FROZEN

        plan = studies(json.loads(FROZEN.read_text()), config)
    else:
        plan = make_plan(config, with_transfer=suite == "transfer")
    return {
        "suite": suite,
        "studies": len(plan),
        "search_attempts": sum(item["case"]["trials"] for item in plan),
        "confirmations": len(plan),
        "paired_workers": len(plan) * 6,
    }


def save(name, value):
    OUT.mkdir(exist_ok=True)
    temporary = OUT / (name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(OUT / name)


def identity():
    if os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise RuntimeError("Unexpected repository")
    run = os.environ.get("GITHUB_RUN_ID", "")
    if not run.isdigit():
        raise RuntimeError("Invalid Actions run ID")
    return run


def quote(rate, *, suite="smoke"):
    limits = policy(suite)
    if not finite(rate, 0.001) or rate > MAX_RATE:
        raise ValueError("GPU rate missing or above $1.50/hour")
    if suite == "attention" and rate > 0.90:
        raise ValueError("FA1 GPU rate exceeds $0.90/hour")
    hourly = rate + DISK_HOURLY
    work = min(
        limits.max_work_seconds,
        limits.total_seconds - limits.prior_seconds - limits.cleanup_seconds,
        math.floor(
            (limits.approved_usd - limits.unallocated_usd - limits.prior_usd) / hourly * 3600
        )
        - limits.cleanup_seconds,
    )
    if work < limits.min_work_seconds:
        raise ValueError("Insufficient useful runtime within budget")
    return {
        "gpu_hourly_usd": rate,
        "disk_hourly_usd": DISK_HOURLY,
        "work_seconds": work,
        "cleanup_seconds": limits.cleanup_seconds,
        "transfer_seconds": limits.transfer_seconds,
        "approved_seconds": limits.total_seconds,
        "prior_seconds": limits.prior_seconds,
        "planned_total_seconds": limits.prior_seconds + work + limits.cleanup_seconds,
        "planned_total_usd": limits.prior_usd + hourly * (work + limits.cleanup_seconds) / 3600,
        "prior_spend_reserve_usd": limits.prior_usd,
        "approved_usd": limits.approved_usd,
        "unallocated_reserve_usd": limits.approved_usd
        - limits.prior_usd
        - hourly * (work + limits.cleanup_seconds) / 3600,
        "transfer_usd": 0,
        "storage_gb": DISK_GB,
        "pricing_source": "https://docs.runpod.io/pods/pricing",
        "note": "Estimate, not a provider-enforced spending cap; deletion failure can overrun.",
    }


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def provenance(*, suite="smoke"):
    policy(suite)
    head = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[a-f0-9]{40}", head):
        raise RuntimeError("Invalid source revision")
    if suite == "attention":
        from runpod.paid_attention import provenance as attention_provenance

        return attention_provenance(head)
    # The pinned image runs this exact workload; controller additions may differ.
    changed = git(
        "diff",
        "--name-only",
        SOURCE,
        head,
        "--",
        "bo_kernel_tuner",
        "runpod/launch.py",
        "runpod/configs",
        "runpod/requirements.txt",
        "runpod/install.sh",
        "pyproject.toml",
    )
    if changed:
        raise RuntimeError("Current workload differs from pinned image; review image/source pin")
    if suite == "minimind":
        from runpod.paid_minimind import provenance as minimind_provenance

        return minimind_provenance(head)
    evidence = {
        "controller_sha": head,
        "image_source_sha": SOURCE,
        "image": IMAGE,
        "suite": suite,
        "confirmation_repetitions": 6,
        "config_sha256": hashlib.sha256(
            (ROOT / f"runpod/configs/{'pilot' if suite == 'transfer' else suite}.json").read_bytes()
        ).hexdigest(),
        "worker_sha256": hashlib.sha256((ROOT / "runpod/paid_worker.py").read_bytes()).hexdigest(),
    }
    if suite == "transfer":
        if initialization_mode():
            evidence["initialization_runner_sha256"] = hashlib.sha256(
                (ROOT / "runpod/initialization_runner.py").read_bytes()
            ).hexdigest()
        evidence["transfer_worker_sha256"] = hashlib.sha256(
            (ROOT / "runpod/transfer_worker.py").read_bytes()
        ).hexdigest()
    return evidence


def preflight(api, *, suite="smoke"):
    limits = policy(suite)
    if suite == "transfer":
        require_transfer_grant(limits)
    identity()
    evidence = provenance(suite=suite)
    if suite == "transfer":
        from runpod import paid_transfer

        # Reject a missing/substituted source before inventory, quote or create.
        paid_transfer.prepare_contract(MAX_RATE)
    pods = api.listing("/pods", "pods")
    if any(p.get("env", {}).get(OWNER) == REPOSITORY for p in pods):
        raise RuntimeError("An owned Pod already exists; cleanup and inspect before launch")
    choices, catalog = [], []
    targets = MIN_CUDA_BY_GPU
    if suite == "transfer":
        targets = {paid_transfer.TARGET_GPU: MIN_CUDA_BY_GPU[paid_transfer.TARGET_GPU]}
    elif suite == "minimind":
        from runpod.paid_minimind import TARGET

        targets = {TARGET: "12.8"}
    elif suite == "attention":
        from runpod.paid_attention import TARGET

        targets = {TARGET: "12.8"}
    for name, minimum_cuda in targets.items():
        entry = {"gpu": name, "min_cuda_version": minimum_cuda, "rate": None, "regions": []}
        try:
            data = api.call(
                "/catalog/gpus/"
                + urllib.parse.quote(name, safe="")
                + "?"
                + urllib.parse.urlencode(
                    {
                        "include": "AVAILABILITY",
                        "product": "POD",
                        "cloud": "SECURE",
                        "count": 1,
                        "minCudaVersion": minimum_cuda,
                    }
                )
            )
            rate = data.get("price", {}).get("secure")
            entry["rate"] = rate if finite(rate) else None
            cost = quote(rate, suite=suite)
            regions = sorted(
                d["id"]
                for d in data.get("dataCenters", [])
                if d.get("availability") in {"LOW", "MEDIUM", "HIGH"}
                and re.fullmatch(r"[A-Za-z0-9-]+", d.get("id", ""))
            )
            entry.update(regions=regions, status="available" if regions else "no_capacity")
            if regions:
                choices.append((rate, name, regions, cost))
        except ValueError:
            entry["status"] = "quote_rejected"
        except RuntimeError as exc:
            entry["status"] = "catalog_request_failed"
            # Preserve only a fixed HTTP code, never provider text or credentials.
            match = re.search(r"Remote HTTP ([0-9]{3});", str(exc))
            if match:
                entry["http_status"] = int(match.group(1))
        catalog.append(entry)
    # Failed read-only preflight must leave evidence, too. No admission rule changes.
    evidence.update(
        status="catalog_checked" if choices else "blocked_no_approved_gpu",
        read_only=True,
        catalog=catalog,
        checked_epoch=time.time(),
    )
    save("preflight.json", evidence)
    if not choices:
        raise RuntimeError("No approved GPU with verified price/capacity")
    preferred = [c for c in choices if c[1] == "NVIDIA GeForce RTX 4090"]
    rate, name, regions, cost = min(preferred or choices) if suite == "pilot" else min(choices)
    account_check = budget
    if suite == "attention":
        from runpod.paid_attention import check_budget

        account_check = check_budget
    evidence.update(
        status="preflight_passed",
        read_only=True,
        catalog=catalog,
        gpu=name,
        min_cuda_version=targets[name],
        regions=regions,
        cost=cost,
        budget=account_check(
            api,
            reserve=(limits.approved_usd - limits.prior_usd)
            if suite in {"pilot", "transfer", "minimind", "attention"}
            else max(1, rate + DISK_HOURLY),
            horizon_hours=(cost["work_seconds"] + limits.cleanup_seconds) / 3600
            if suite in {"pilot", "transfer", "minimind", "attention"}
            else 1,
        ),
        plan=workload_plan(suite),
        selection_reason=("preferred_4090" if preferred else "lowest_available_approved_rate")
        if suite == "pilot"
        else "lowest_available_approved_rate",
        checked_epoch=time.time(),
    )
    if suite in {"minimind", "attention"}:
        evidence["selection_reason"] = "authorized_4090_only"
    if suite == "transfer":
        evidence.update(paid_transfer.prepare_contract(rate))
        evidence["selection_reason"] = "fixed_reviewed_cross_architecture_target"
    save("preflight.json", evidence)
    return evidence


def authorization_guard(*, require_marker=True, suite="smoke", work_seconds=None):
    limits = policy(suite)
    if suite == "transfer":
        require_transfer_grant(limits)
        if initialization_mode() and os.environ.get("GITHUB_WORKFLOW_REF") != (
            f"{REPOSITORY}/.github/workflows/runpod-gpu-transfer.yml@refs/heads/main"
        ):
            raise RuntimeError("Initialization requires the reviewed transfer workflow")
    elif limits.closed:
        raise RuntimeError("This paid authorization is closed after acceptance")
    if (
        suite == "minimind"
        and trace_mode()
        and os.environ.get("GITHUB_WORKFLOW_REF")
        != (f"{REPOSITORY}/.github/workflows/runpod-gpu-minimind.yml@refs/heads/main")
    ):
        raise RuntimeError("MiniMind traces require the reviewed workflow")
    if suite == "attention" and os.environ.get("GITHUB_WORKFLOW_REF") != (
        f"{REPOSITORY}/.github/workflows/runpod-gpu-attention.yml@refs/heads/main"
    ):
        raise RuntimeError("FA1 requires the reviewed attention workflow")
    run = identity()
    if (
        os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or os.environ.get("GITHUB_REF") != "refs/heads/main"
        or os.environ.get("GITHUB_RUN_ATTEMPT") != "1"
        or os.environ.get("CONFIRM_PAID") != "true"
        or os.environ.get("EXPECTED_SHA") != git("rev-parse", "HEAD")
        or time.time() >= limits.expires
    ):
        raise RuntimeError("Manual authorization/ref/SHA/attempt/expiry guard failed")
    # A persisted Actions artifact consumes this one-off authorization before POST /pods.
    # Re-dispatch and re-run cannot silently buy another experiment.
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        raise RuntimeError("Missing read-only Actions token")
    base = f"https://api.github.com/repos/{REPOSITORY}"
    remote = request(base + "/git/ref/heads/main", token=token)
    if remote.get("object", {}).get("sha") != os.environ["EXPECTED_SHA"]:
        raise RuntimeError("main moved; no paid launch")
    marker_seen = False
    for page in range(1, 101):
        data = request(
            base
            + "/actions/artifacts?"
            + urllib.parse.urlencode({"name": limits.marker, "per_page": 100, "page": page}),
            token=token,
        )
        artifacts = data.get("artifacts")
        if not isinstance(artifacts, list):
            raise RuntimeError("Cannot verify authorization ledger")
        for artifact in artifacts:
            if artifact.get("name") != limits.marker:
                continue
            artifact_run = str(artifact.get("workflow_run", {}).get("id"))
            if artifact_run == run:
                marker_seen = True
            elif (
                dict(limits.reconciled_markers).get(artifact_run) != artifact.get("id")
                or artifact.get("id") is None
            ):
                raise RuntimeError("An unreconciled attempt already consumed this authorization")
        if len(artifacts) < 100:
            break
    else:
        raise RuntimeError("Incomplete authorization ledger")
    if require_marker and not marker_seen:
        raise RuntimeError("Authorization marker must be uploaded before create")
    if suite in {"transfer", "minimind", "attention"} and work_seconds is not None:
        admission_window(limits, time.time(), work_seconds)


def owned(pod, state, *, suite="smoke"):
    limits = policy(suite)
    env = pod.get("env", {})
    return (
        pod.get("name") == state["name"]
        and env.get(OWNER) == REPOSITORY
        and env.get("FAAC_RUN_ID") == state["run_id"]
        and env.get("FAAC_AUTHORIZATION") == limits.authorization
        and (not state.get("pod_id") or pod.get("id") == state["pod_id"])
    )


def valid_transfer_accounting(state):
    """Use local accounting only when its timestamp and complete quote are usable."""
    try:
        cost = state["cost"]
        return (
            finite(state["started_epoch"], 1)
            and state["started_epoch"] <= time.time()
            and cost == quote(cost["gpu_hourly_usd"], suite="transfer")
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def cleanup(api, *, suite="smoke"):
    limits = policy(suite)
    path = OUT / "provision.json"
    run = identity()
    # Invalidate earlier success even if the local intent is corrupt or foreign.
    save("cleanup.json", {"status": "unknown", "name": limits.authorization + "-" + run})
    state = (
        json.loads(path.read_text())
        if path.exists()
        else {"name": limits.authorization + "-" + run, "run_id": run, "pod_id": None}
    )
    if state["run_id"] != run or state["name"] != limits.authorization + "-" + run:
        raise RuntimeError("Cleanup state does not belong to this run/authorization")
    invalid_local_cost = (
        suite == "transfer" and path.exists() and not valid_transfer_accounting(state)
    )
    if invalid_local_cost:
        # Retain the original bytes for investigation. Ownership is checked independently.
        state.pop("started_epoch", None)
        state.pop("cost", None)
    absent_checks = 0
    # Fresh transfer recovery has no local intent; allow late creation and deletion.
    unknown_transfer = suite == "transfer" and (
        not state.get("pod_id") or state.get("creation_initially_unknown") is True
    )
    if unknown_transfer:
        state["creation_initially_unknown"] = True
    cleanup_deadline = time.monotonic() + limits.cleanup_seconds
    attempts = 16 if suite in {"minimind", "attention"} else 8
    if suite == "transfer":
        attempts = 1 + limits.cleanup_seconds // 10
    for attempt in range(attempts):
        if suite == "transfer" and time.monotonic() >= cleanup_deadline:
            break
        pods = api.listing("/pods", "pods")
        matches = [
            p
            for p in pods
            if p.get("name") == state["name"]
            or (state.get("pod_id") and p.get("id") == state["pod_id"])
        ]
        if not matches:
            absent_checks += 1
            # Absence proves current inventory state, not zero historical billing.
            required = absence_checks(
                suite=suite,
                has_pod_id=bool(state.get("pod_id")) and not unknown_transfer,
                has_intent="started_epoch" in state,
            )
            if absent_checks >= required:
                evidence = {
                    "status": "verified_absent",
                    "name": state["name"],
                    "checked_epoch": time.time(),
                    "consecutive_absent_checks": absent_checks,
                    "creation_confirmed": bool(state.get("pod_id")),
                }
                if suite in {"transfer", "minimind", "attention"}:
                    evidence.update(cleanup_identity(run, os.environ, suite=suite))
                if suite == "transfer":
                    evidence["creation_initially_unknown"] = unknown_transfer
                if "started_epoch" in state:
                    elapsed = max(0, time.time() - state["started_epoch"])
                    estimate = state["cost"].get("prior_spend_reserve_usd", 0) + elapsed / 3600 * (
                        state["cost"]["gpu_hourly_usd"] + DISK_HOURLY
                    )
                    evidence.update(
                        elapsed_billing_bound_s=elapsed,
                        estimated_total_usd=estimate,
                        within_budget=estimate <= limits.approved_usd,
                        within_time=elapsed + limits.prior_seconds <= limits.total_seconds,
                        persistent_volumes_created=False,
                        cost_basis="conservative_intent_to_absence_estimate_not_invoice",
                    )
                else:
                    evidence["cost"] = (
                        "unverified_invalid_local_intent"
                        if invalid_local_cost
                        else "unverified_no_local_intent"
                    )
                save("cleanup.json", evidence)
                if evidence.get("within_budget") is False or evidence.get("within_time") is False:
                    raise RuntimeError("Estimated spend exceeded authorization")
                return
        else:
            absent_checks = 0
            if len(matches) != 1 or not owned(matches[0], state, suite=suite):
                raise RuntimeError("Cleanup ownership mismatch; refusing unrelated deletion")
            pod_id = matches[0].get("id", "")
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", pod_id):
                raise RuntimeError("Invalid Pod ID")
            if suite in {"transfer", "attention"} or (suite == "minimind" and trace_mode()):
                detail = api.call("/pods/" + pod_id)
                if (
                    detail.get("id") != pod_id
                    or not owned(detail, state, suite=suite)
                    # RunPod v2 returned {} for the unmounted 5090. Also support [].
                    # Require an explicit empty container in the live detail.
                    or detail.get("mounts") not in ([], {})
                    or ("mounts" in matches[0] and matches[0]["mounts"] not in ([], {}))
                ):
                    raise RuntimeError(
                        "Cannot verify Pod ownership and absence of persistent mounts"
                    )
            if matches[0].get("mounts"):
                raise RuntimeError("Unexpected persistent mount; inspect before deletion")
            if "started_epoch" not in state and not invalid_local_cost:
                try:
                    started = float(matches[0]["env"]["FAAC_STARTED"])
                    if not finite(started, 1) or started > time.time():
                        raise RuntimeError("Invalid recovered start time")
                    recovered_cost = quote(float(matches[0]["env"]["FAAC_RATE"]), suite=suite)
                except (KeyError, TypeError, ValueError, RuntimeError, OverflowError):
                    if suite not in {"transfer", "minimind", "attention"}:
                        raise
                    # Ownership is established; invalid billing data cannot block deletion.
                    state["recovered_intent_invalid"] = True
                else:
                    state.update(started_epoch=started, cost=recovered_cost)
            state["pod_id"] = pod_id
            if not invalid_local_cost:
                save("provision.json", state)
            try:
                api.call("/pods/" + pod_id, "DELETE")
            except RuntimeError:
                pass  # DELETE outcome is reconciled by next inventory, never claimed successful.
        if attempt < attempts - 1:
            time.sleep(10)
    save("cleanup.json", {"status": "unknown", "name": state["name"]})
    raise RuntimeError("Owned Pod removal not verified; inspect immediately")


def download(url, token, expected, inline=None, *, suite="smoke"):
    policy(suite)
    size, digest = expected.get("size"), expected.get("sha256")
    if (
        type(size) is not int
        or not 0 < size <= MAX_ARCHIVE
        or not re.fullmatch(r"[a-f0-9]{64}", digest or "")
    ):
        raise RuntimeError("Invalid result archive metadata")
    # Use the same explicit client headers as the successful /result requests.
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "User-Agent": "flashattentionanycard-actions/0.1",
        },
    )
    if inline is not None:
        if not isinstance(inline, str) or len(inline) > 180000 or size > 128 * 1024:
            raise RuntimeError("Oversized inline diagnostic archive")
        response = io.BytesIO(base64.b64decode(inline, validate=True))
    else:
        response = urllib.request.build_opener(NoRedirect).open(req, timeout=30)
    path = OUT / f"{suite}.tar.gz"
    hasher, count = hashlib.sha256(), 0
    with response, path.open("wb") as f:
        while block := response.read(1024 * 1024):
            count += len(block)
            if count > size:
                raise RuntimeError("Oversized result archive")
            hasher.update(block)
            f.write(block)
    if count != size or hasher.hexdigest() != digest:
        raise RuntimeError("Archive size/checksum mismatch")


class Deadline(BaseException):
    pass


def interrupt(signum, frame):
    raise Deadline("Work deadline or cancellation; begin cleanup")


def launch(api, *, suite="smoke"):
    limits = policy(suite)
    plan = workload_plan(suite)
    authorization_guard(suite=suite)
    evidence = preflight(api, suite=suite)
    experiment = None
    if suite == "transfer":
        from runpod import paid_transfer as experiment
    elif suite == "minimind":
        from runpod import paid_minimind as experiment
    elif suite == "attention":
        from runpod import paid_attention as experiment

    if experiment:
        code, worker_env = experiment.worker_payload(evidence)
        # Recheck admission after preflight and source verification.
        authorization_guard(suite=suite, work_seconds=evidence["cost"]["work_seconds"])
    else:
        worker = base64.b64encode((ROOT / "runpod/paid_worker.py").read_bytes()).decode()
        code = (
            "import base64;exec(compile(base64.b64decode("
            + repr(worker)
            + "),'paid_worker.py','exec'))"
        )
        worker_env = {}
    run = identity()
    token = secrets.token_urlsafe(32)
    print("::add-mask::" + token, flush=True)
    started = time.time()
    deadline = started + evidence["cost"]["work_seconds"]
    if experiment:
        admission_window(limits, started, evidence["cost"]["work_seconds"])
    state = {
        "name": limits.authorization + "-" + run,
        "run_id": run,
        "started_epoch": started,
        "deadline_epoch": deadline,
        "cost": evidence["cost"],
        "pod_id": None,
    }
    if suite in {"minimind", "attention"}:
        state.update(
            controller_sha=evidence["controller_sha"], config_sha256=evidence["config_sha256"]
        )
    if suite == "transfer":
        state.update(
            controller_sha=evidence["controller_sha"],
            contract_sha256=evidence["contract_sha256"],
            source_archive_sha256=evidence["source_archive_sha256"],
        )
    save("provision.json", state)  # durable intent BEFORE the only create request
    print("Phase: allocation/image startup; work deadline includes this time", flush=True)
    payload = {
        "name": state["name"],
        "image": evidence["image"] if suite == "attention" else IMAGE,
        "cloud": "SECURE",
        "disk": DISK_GB,
        "gpu": {
            "id": evidence["gpu"],
            "count": 1,
            "minRamPerGpu": 16,
            "minVcpuCountPerGpu": 4,
            "minCudaVersion": evidence.get("min_cuda_version", MIN_CUDA_BY_GPU[evidence["gpu"]]),
        },
        "dataCenterIds": evidence["regions"],
        "startSsh": False,
        "ports": ["8888/http"],
        "entrypoint": ["/bin/bash", "-lc"],
        "cmd": ["exec /opt/venv/bin/python -u -c " + shlex.quote(code)],
        "env": {
            OWNER: REPOSITORY,
            "FAAC_RUN_ID": run,
            "FAAC_AUTHORIZATION": limits.authorization,
            "FAAC_SUITE": suite,
            "FAAC_RESULT_TOKEN": token,
            "FAAC_DEADLINE": str(deadline - limits.transfer_seconds),
            "FAAC_SOURCE_SHA": evidence["image_source_sha"] if suite == "attention" else SOURCE,
            "FAAC_CONFIG_SHA": evidence["config_sha256"],
            "FAAC_CONTROLLER_SHA": evidence["controller_sha"],
            "FAAC_STARTED": str(started),
            "FAAC_RATE": str(evidence["cost"]["gpu_hourly_usd"]),
        },
    }
    payload["env"].update(worker_env)
    handlers = {
        s: signal.signal(s, interrupt) for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT)
    }
    try:
        if experiment:
            remaining = deadline - time.time()
            if remaining <= (limits.transfer_seconds if suite in {"transfer", "attention"} else 0):
                raise Deadline("Work deadline reached before create")
            signal.setitimer(signal.ITIMER_REAL, remaining)
        else:
            signal.alarm(evidence["cost"]["work_seconds"])
        try:
            pod = api.call("/pods", "POST", payload)  # never retry a create
        except RuntimeError as exc:
            error = {"status": "create_not_confirmed", "checked_epoch": time.time()}
            if isinstance(exc, RemoteHTTPError):
                error.update(http_status=exc.status, categories=exc.categories)
            else:
                error["categories"] = ["transport_or_response_error"]
            # Never serialize the request body, environment, tokens or raw error text.
            save("create-error.json", error)
            raise
        pod_id = pod.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", pod_id):
            raise RuntimeError("Create returned no valid Pod ID; reconcile by name")
        state["pod_id"] = pod_id
        save("provision.json", state)
        detail = api.call("/pods/" + pod_id)
        if (
            not owned(detail, state, suite=suite)
            or detail.get("gpu", {}).get("id") != evidence["gpu"]
            or detail.get("dataCenterId") not in evidence["regions"]
            or not finite(detail.get("cost"), 0.001)
            or detail["cost"] > evidence["cost"]["gpu_hourly_usd"] + DISK_HOURLY
        ):
            raise RuntimeError("Allocated Pod identity, GPU, placement or rate mismatch")
        save(
            "allocation.json",
            {
                "id": pod_id,
                "gpu": evidence["gpu"],
                "data_center": detail["dataCenterId"],
                "observed_hourly_usd": detail["cost"],
            },
        )
        url = "https://" + pod_id + "-8888.proxy.runpod.net"
        if experiment and suite != "attention":
            experiment.deliver_inputs(url, token, deadline - limits.transfer_seconds)
        previous_progress = None
        while time.time() < deadline - 35:
            try:
                result = request(url + "/result", token=token)
            except RuntimeError:
                time.sleep(10)
                continue
            if result.get("status") == "running":
                progress = {"phase": "worker_running"}
                phase = result.get("phase", "")
                if isinstance(phase, str) and (
                    phase
                    in {
                        "worker_startup",
                        "source_delivery",
                        "preflight",
                        "gpu_correctness",
                        "analysis",
                        "complete",
                    }
                    or re.fullmatch(
                        r"(?:confirmations/)?cases/[a-z0-9_]+/(?:grid|random|tpe|tpe_warm|cold|source_top3|random_legal3)-seed-[0-9]+",
                        phase,
                    )
                ):
                    progress["phase"] = phase
                for key in ("completed_studies", "completed_confirmations", "gpu_test_count"):
                    value = result.get(key)
                    if type(value) is int and 0 <= value <= 1000:
                        progress[key] = value
                if progress != previous_progress:
                    save("progress.json", progress)
                    print(json.dumps(progress), flush=True)
                    previous_progress = progress
            if result.get("status") in {"accepted", "rejected", "partial"}:
                # Worker returns only explicit evidence fields, never its environment.
                save("result.json", result)
                if result.get("archive"):
                    print("Phase: result transfer and independent CPU verification", flush=True)
                    download(
                        url + "/archive",
                        token,
                        result["archive"],
                        result.get("archive_inline_base64"),
                        suite=suite,
                    )
                if suite in {"minimind", "attention"}:
                    experiment.verify_download(evidence, result, state=state)
                    return
                if result.get("status") != "accepted":
                    raise RuntimeError("GPU experiment did not pass all acceptance gates")
                if (
                    result.get("source_sha") != SOURCE
                    or result.get("config_sha256") != evidence["config_sha256"]
                    or result.get("controller_sha") != evidence["controller_sha"]
                    or result.get("studies") != plan["studies"]
                    or result.get("gpu_tests", 0) < 25
                    or result.get("confirmations") != plan["confirmations"]
                    or result.get("paired_workers") != plan["paired_workers"]
                    or not (OUT / f"{suite}.tar.gz").is_file()
                ):
                    raise RuntimeError("Result provenance/completeness mismatch")
                from runpod.verify_paid import verify_archive

                if suite == "transfer":
                    experiment.verify_download(evidence, result, state=state)
                    return
                confirmation_counts = verify_archive(
                    OUT / f"{suite}.tar.gz", suite=suite, expected_gpu=evidence["gpu"]
                )
                save(
                    "acceptance.json",
                    {"status": "accepted", "archive_verified": True, **plan, **confirmation_counts},
                )
                return
            time.sleep(10)
        raise RuntimeError("Deadline reached without complete artifacts")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s, handler in handlers.items():
            signal.signal(s, handler)
        print("Phase: owned Pod cleanup", flush=True)
        cleanup(api, suite=suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "authorize", "preflight", "run", "cleanup"))
    parser.add_argument(
        "--suite", choices=("smoke", "pilot", "transfer", "minimind", "attention"), default="smoke"
    )
    parser.add_argument("--rate", type=float, help="Hypothetical plan rate only")
    args = parser.parse_args()
    if args.mode == "plan":
        if args.rate is None:
            args.rate = 0.90 if args.suite == "attention" else MAX_RATE
        print(
            json.dumps(
                {
                    **workload_plan(args.suite),
                    "authorization_closed": policy(args.suite).closed,
                    "cost": quote(args.rate, suite=args.suite),
                },
                indent=2,
            )
        )
        return
    identity()
    if args.mode == "authorize":
        # Read GitHub only, before recording a new attempt. launch() still checks
        # the full guard with the current marker immediately before preflight/create.
        authorization_guard(
            require_marker=False,
            suite=args.suite,
            work_seconds=policy(args.suite).max_work_seconds
            if args.suite == "attention"
            else quote(MAX_RATE, suite="transfer")["work_seconds"]
            if args.suite == "transfer"
            else None,
        )
        if args.suite in {"transfer", "attention"} and os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                print(f"marker={policy(args.suite).marker}", file=output)
        return
    if args.suite == "transfer" and args.mode in ("run", "preflight"):
        require_transfer_grant(policy("transfer"))
    api = Runpod()
    if args.mode == "preflight":
        preflight(api, suite=args.suite)
    elif args.mode == "cleanup":
        cleanup(api, suite=args.suite)
    else:
        launch(api, suite=args.suite)


if __name__ == "__main__":
    main()
