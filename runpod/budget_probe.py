"""Manual, read-only migration check. No provisioning, account values or artifacts."""

import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from http.client import HTTPException

from runpod.account_budget import BudgetReadError, amount, read_account
from runpod.provider import Runpod, request


def _legacy(api, now):
    # This isolated query can be retired after the side-by-side check.
    body = {
        "query": (
            "query BudgetComparison($start: DateTime!, $end: DateTime!) { "
            "myself { clientBalance currentSpendPerHr "
            "dailyCharges(startDate: $start, endDate: $end) { amount } } }"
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
    return amount(user["clientBalance"]), amount(user["currentSpendPerHr"]), charged


def probe(api, *, compare_legacy=False):
    now = datetime.now(timezone.utc)
    current = read_account(api.call, now)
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
