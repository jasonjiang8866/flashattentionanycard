"""Transfer-only admission and receipt guards; pure CPU, no provider I/O."""

import math
import re


def _epoch(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _run_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]+", value) is not None


def _attempt(value):
    return isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value) is not None


def require_transfer_grant(limits):
    """Enforce the reconciled floor at admission while retaining the old archive inputs."""
    if limits.closed:
        raise RuntimeError("Transfer execution approval is closed")
    if (
        limits.authorization == "faac-transfer-20261203-usd10-500m"
        or not _epoch(limits.prior_usd)
        or limits.prior_usd < 1.39
        or type(limits.prior_seconds) is not int
        or limits.prior_seconds < 3027
    ):
        raise RuntimeError("Future transfer grant requires a new ID and the reconciled reserve")


def admission_window(limits, started, work_seconds):
    """Do not admit a run whose planned work and cleanup cross expiry."""
    if (
        limits.closed
        or not _epoch(started)
        or type(work_seconds) is not int
        or not limits.min_work_seconds <= work_seconds <= limits.max_work_seconds
        or not _epoch(limits.expires)
        or started + work_seconds + limits.cleanup_seconds > limits.expires
    ):
        raise ValueError("Transfer authorization cannot cover the planned work and cleanup")


def cleanup_identity(origin_run_id, env, *, suite="transfer"):
    """Identify the observer separately from the originating run."""
    observer = env.get("FAAC_CLEANUP_OBSERVER_RUN_ID", origin_run_id)
    observer_attempt = env.get("GITHUB_RUN_ATTEMPT", "")
    origin_attempt = env.get("FAAC_ORIGIN_RUN_ATTEMPT", observer_attempt)
    if (
        not _run_id(origin_run_id)
        or not _run_id(observer)
        or not _attempt(origin_attempt)
        or not _attempt(observer_attempt)
        or (observer == origin_run_id and observer_attempt != origin_attempt)
        or (observer != origin_run_id and "FAAC_ORIGIN_RUN_ATTEMPT" not in env)
    ):
        raise ValueError("Invalid transfer cleanup observer identity")
    return {
        **({"receipt_schema_version": 2} if suite == "transfer" else {}),
        "origin_run_id": origin_run_id,
        "origin_run_attempt": origin_attempt,
        "observer_run_id": observer,
        "observer_run_attempt": observer_attempt,
    }


def absence_checks(*, suite, has_pod_id, has_intent):
    # A late discovery on a fresh MiniMind recovery must still be followed
    # by eight consecutive inventory observations after deletion.
    if suite in {"minimind", "attention"}:
        return 8
    # A fresh recovery runner has no provision.json: treat it like unknown create.
    return 8 if not has_pod_id and (suite == "transfer" or has_intent) else 3


def work_verified(started, deadline, verified):
    if not all(_epoch(x) for x in (started, deadline, verified)) or not (
        started <= verified <= deadline
    ):
        raise ValueError("Transfer artifact verification outside the work window")


def receipt_window(
    state, pending, original, independent, *, run_id, observer_run_id, observer_run_attempt, limits
):
    """Bind absence to this recovery execution and the original attempt."""
    admission_window(limits, state["started_epoch"], state["cost"]["work_seconds"])
    work_verified(state["started_epoch"], state["deadline_epoch"], pending.get("verified_epoch"))
    if (
        not _run_id(observer_run_id)
        or observer_run_id == run_id
        or not _attempt(observer_run_attempt)
    ):
        raise ValueError("Transfer cleanup must be independently observed")
    common = {"origin_run_id": run_id, "origin_run_attempt": "1"}
    if limits.suite == "transfer":
        common["receipt_schema_version"] = 2
    for receipt, observer, attempt in (
        (original, run_id, "1"),
        (independent, observer_run_id, observer_run_attempt),
    ):
        expected = {**common, "observer_run_id": observer, "observer_run_attempt": attempt}
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise ValueError("Transfer cleanup observer or originating attempt mismatch")
    if not all(_epoch(r.get("checked_epoch")) for r in (original, independent)):
        raise ValueError("Invalid cleanup observation time")
    if not (
        pending["verified_epoch"]
        <= original["checked_epoch"]
        <= state["deadline_epoch"] + limits.cleanup_seconds
        and independent["checked_epoch"] > original["checked_epoch"]
    ):
        raise ValueError("Transfer cleanup is stale or outside the original cleanup reserve")
    # Independent scheduling lag is covered by the outer cumulative budget/time gate.
