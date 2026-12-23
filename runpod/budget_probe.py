"""Manual, read-only migration check. No provisioning, account values or artifacts."""

import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from http.client import HTTPException

from runpod.account_budget import BudgetReadError, amount, read_account
from runpod.provider import Runpod, request

# Same scale as the REST records-vs-total check. Only classifies a discrepancy.
_ROUNDOFF = Decimal("1e-9")


def _legacy(api, now):
    # This isolated query can be retired after the side-by-side check.
    body = {
        "query": (
            "query BudgetComparison($start: DateTime!, $end: DateTime!) { "
            "myself { clientBalance currentSpendPerHr "
            "dailyCharges(startDate: $start, endDate: $end) { amount updatedAt } } }"
        ),
        "variables": {
            "start": now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat(),
            "end": now.isoformat(),
        },
    }
    result = request("https://api.runpod.io/graphql", token=api.key, method="POST", body=body)
    if not isinstance(result, dict) or result.get("errors"):
        raise ValueError
    user = result["data"]["myself"]
    charges = user["dailyCharges"]
    if not isinstance(charges, list):
        raise TypeError
    charged = sum((abs(amount(row["amount"], signed=True)) for row in charges), Decimal(0))
    return amount(user["clientBalance"]), amount(user["currentSpendPerHr"]), charged, charges


def _utc_date(value):
    if not isinstance(value, str):
        raise TypeError
    stamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if stamp.utcoffset() is None:
        raise ValueError
    return stamp.astimezone(timezone.utc).date()


def _component_flags(records, previous):
    """Compare each UTC bucket with narrower REST cost groups without logging costs."""
    fields = ("podGpuAmount", "podCpuAmount", "podDiskAmount")
    try:
        by_day = {
            _utc_date(row["startTime"]): [amount(row[key], signed=True) for key in fields]
            for row in records
        }
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return {"pod_components_readable": False}

    def matches(width):
        days = previous.keys() | by_day.keys()
        error = sum(
            abs(previous.get(day, 0) - abs(sum(by_day.get(day, [])[:width]))) for day in days
        )
        return error <= _ROUNDOFF

    return {
        "pod_components_readable": True,
        "pod_compute_matches_legacy_daily": matches(2),
        "pod_compute_and_disk_match_legacy_daily": matches(3),
    }


def _diagnose(history, charged, legacy, rows, today):
    """Return flags only. Neither billing data nor these flags enter a launch decision."""
    daily = {
        _utc_date(row["startTime"]): abs(amount(row["totalAmount"], signed=True))
        for row in history["records"]
    }
    aggregate = abs(amount(history["metadata"]["totals"]["totalAmount"], signed=True))
    flags = {
        "rest_covers_legacy": charged >= legacy,
        "monthly_within_roundoff": abs(charged - legacy) <= _ROUNDOFF,
        "daily_sum_matches_legacy": sum(daily.values(), Decimal(0)) == legacy,
        "aggregate_matches_legacy": aggregate == legacy,
    }
    # updatedAt is a diagnostic hint, not a contractual billing boundary.
    # Never discard an undated charge or assign it to the current day.
    previous = defaultdict(Decimal)
    try:
        for row in rows:
            day = _utc_date(row.get("updatedAt"))
            if not today.replace(day=1) <= day <= today:
                raise ValueError
            previous[day] += abs(amount(row["amount"], signed=True))
    except (TypeError, ValueError, OverflowError):
        return {**flags, "legacy_dates_usable": False}
    days = (daily.keys() | previous.keys()) - {today}
    closed = sum((abs(daily.get(d, 0) - previous.get(d, 0)) for d in days), Decimal(0))
    current = abs(daily.get(today, 0) - previous.get(today, 0))
    return {
        **flags,
        **_component_flags(history["records"], previous),
        "legacy_dates_usable": True,
        "rest_covers_each_day": all(daily.get(d, 0) >= v for d, v in previous.items()),
        "difference_limited_to_month_start": all(
            daily.get(d, 0) == previous.get(d, 0) for d in days | {today} if d.day != 1
        )
        and daily.get(today.replace(day=1), 0) != previous.get(today.replace(day=1), 0),
        "closed_days_match": closed == 0,
        "today_matches": current == 0,
        "daily_differences_within_roundoff": closed + current <= _ROUNDOFF,
    }


def probe(api, *, compare_legacy=False):
    now = datetime.now(timezone.utc)
    history = None

    def get(path):
        # Reuse the exact response validated by the reader. A second request
        # might sample a different bill and introduce its own discrepancy.
        nonlocal history
        response = api.call(path)
        if path.startswith("/billing?"):
            history = response
        return response

    current = read_account(get if compare_legacy else api.call, now)
    report = {"rest_v2_readable": True}
    if compare_legacy:
        try:
            old = _legacy(api, now)
        except (
            KeyError,
            TypeError,
            ValueError,
            ArithmeticError,
            RuntimeError,
            HTTPException,
            OSError,
        ):
            return {**report, "legacy_readable": False}
        report.update(
            balance_matches=current[0] == old[0],
            hourly_spend_matches=current[1] == old[1],
            monthly_charges_match=current[2] == old[2],
        )
        if not report["monthly_charges_match"]:
            report.update(_diagnose(history, current[2], old[2], old[3], now.date()))
    return report


def main():
    try:
        report = probe(Runpod(), compare_legacy=os.environ.get("COMPARE_LEGACY") == "true")
    except BudgetReadError as error:
        print(str(error))
        return 2
    except (RuntimeError, ValueError):
        print("Account comparison incomplete. Check the repository secret and API availability.")
        return 2
    print(json.dumps(report))
    if report.get("legacy_readable") is False:
        return 2
    return 0 if all(report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
