"""Read the REST v2 account snapshot on the controller. Never log its values."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from http.client import HTTPException


class BudgetReadError(RuntimeError):
    """Only a fixed diagnostic may leave the account boundary."""


def amount(value, *, signed=False):
    # A missing field, False or a numeric string must never become a free hour.
    if type(value) not in (int, float):
        raise ValueError
    number = Decimal(str(value))
    if not number.is_finite() or (not signed and number < 0):
        raise ValueError
    return number


def utc_stamp(value):
    if not isinstance(value, str):
        raise TypeError
    parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if parsed.utcoffset() is None:
        raise ValueError
    return parsed.astimezone(timezone.utc)


def _midnight(value):
    utc = utc_stamp(value)
    if utc.hour or utc.minute or utc.second or utc.microsecond:
        raise ValueError
    return utc


def _monthly_charges(history, today):
    # lastN includes the current, unfinished day. Verify the server's resolved
    # half-open range too, including when the month rolls over between reads.
    rows = history["records"]
    metadata = history["metadata"]
    query = metadata["query"]
    start = today.replace(day=1)
    end = today + timedelta(days=1)
    if (
        query["bucketSize"] != "day"
        or _midnight(query["startTime"]) != start
        or _midnight(query["endTime"]) != end
        or not isinstance(rows, list)
        or type(metadata["recordCount"]) is not int
        or metadata["recordCount"] != len(rows)
        or len(rows) > today.day
    ):
        raise ValueError

    days = {}
    for row in rows:
        day = _midnight(row["startTime"])
        if (
            not start <= day < end
            or day in days
            or _midnight(row["endTime"]) != day + timedelta(days=1)
        ):
            raise ValueError
        days[day] = amount(row["totalAmount"], signed=True)

    total = amount(metadata["totals"]["totalAmount"], signed=True)
    # Allow at most 1e-9 USD of rounding when summing JSON doubles.
    if (not days and total != 0) or abs(sum(days.values()) - total) > Decimal("1e-9"):
        raise ValueError
    # Keep the previous policy even if a refund has the opposite sign.
    return max(abs(total), sum(map(abs, days.values()), Decimal(0)))


def _response(data):
    if (
        not isinstance(data, dict)
        or data.get("error")
        or data.get("errors")
        or data.get("pagination")
    ):
        raise ValueError
    return data


def read_snapshot(get, now):
    """Use one authenticated GET client for USD, USD/hour and UTC-month charges."""
    if now.utcoffset() is None:
        raise ValueError("Account checks require a timezone-aware timestamp")
    today = now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    stage = "billing/balance (billing:read)"
    try:
        balance = amount(_response(get("/billing/balance"))["balanceAmount"])
        stage = "account/limits (account:read)"
        spend = amount(_response(get("/account/limits"))["spendRate"]["current"])
        stage = "billing (billing:read)"
        history = get(f"/billing?bucketSize=day&lastN={today.day}")
        charged = _monthly_charges(_response(history), today)
    except (KeyError, TypeError, ValueError, ArithmeticError, RuntimeError, HTTPException, OSError):
        raise BudgetReadError(f"RunPod budget unavailable at {stage}") from None
    return (balance, spend, charged), history


def read_account(get, now):
    current, _ = read_snapshot(get, now)
    return current
