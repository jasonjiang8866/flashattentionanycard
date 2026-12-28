"""Extra read-only evidence for a disputed month. Never used for paid admission."""

from collections import Counter, defaultdict
from datetime import timedelta
from decimal import Decimal
from http.client import HTTPException
from urllib.parse import urlencode

from runpod.account_budget import _response, amount, utc_stamp

_ROUNDOFF = Decimal("1e-9")
_ERRORS = (KeyError, TypeError, ValueError, ArithmeticError, RuntimeError, HTTPException, OSError)
_PODS = ("podGpuAmount", "podCpuAmount", "podDiskAmount")
_STORAGE = ("storageStandardAmount", "storageHighPerformanceAmount")
_COMPONENTS = (
    _PODS
    + _STORAGE
    + (
        "serverlessGpuAmount",
        "serverlessCpuAmount",
        "serverlessDiskAmount",
        "serverlessFeeAmount",
        "endpointAmount",
        "clusterGpuAmount",
        "clusterDiskAmount",
        "clusterNetworkingAmount",
    )
)


def _matches(left, right):
    # A different day or cost category must never cancel another difference.
    return (
        sum(abs(left.get(k, 0) - right.get(k, 0)) for k in left.keys() | right.keys()) <= _ROUNDOFF
    )


def _ledger(response, start, end, bucket, *, pods=False):
    """Rebuild a UTC day/component ledger, checking both axes against provider totals."""
    meta = _response(response)["metadata"]
    query, rows = meta["query"], response["records"]
    if (
        query["bucketSize"] != bucket
        or utc_stamp(query["startTime"]) != start
        or utc_stamp(query["endTime"]) != end
        or query.get("podId")
        or query.get("gpuTypeId")
        or not isinstance(rows, list)
        or type(meta["recordCount"]) is not int
        or meta["recordCount"] != len(rows)
    ):
        raise ValueError
    width = timedelta(hours=1) if bucket == "hour" else timedelta(days=1)
    fields = (
        dict(zip(("gpuAmount", "cpuAmount", "diskAmount"), _PODS))
        if pods
        else {k: k for k in _COMPONENTS}
    )
    seen = set()
    ledger = defaultdict(Decimal)
    sums = defaultdict(Decimal)
    error = Decimal(0)
    for row in rows:
        stamp = utc_stamp(row["startTime"])
        resource = row["podId"] if pods else "account"
        if (
            not isinstance(resource, str)
            or not resource
            or (stamp, resource) in seen
            or not start <= stamp < end
            or (stamp - start) % width
            or utc_stamp(row["endTime"]) != stamp + width
        ):
            raise ValueError
        seen.add((stamp, resource))
        if any(k.endswith("Amount") and k != "totalAmount" and k not in fields for k in row):
            raise ValueError
        values = {k: amount(row[k]) for k in fields}
        total = amount(row["totalAmount"])
        error += abs(sum(values.values()) - total)
        for k, value in values.items():
            ledger[stamp.date(), fields[k]] += value
            sums[k] += value
        sums["totalAmount"] += total
    error += sum(abs(sums[k] - amount(meta["totals"][k])) for k in (*fields, "totalAmount"))
    if set(meta["totals"]) != {*fields, "totalAmount"} or error > _ROUNDOFF:
        raise ValueError
    if pods and (
        type(meta["uniquePodCount"]) is not int
        or meta["uniquePodCount"] != len({r for _, r in seen})
    ):
        raise ValueError
    return ledger


def _windows(api, request, start, now):
    # Request disjoint windows in a single query. Refuse out-of-window rows
    # (including ambiguous inclusive boundaries) instead of silently deduplicating.
    variables = {"start": start.isoformat()}
    queries, windows = [], []
    left, name = start, "start"
    while left < now:
        right = min(left + timedelta(days=7), now)
        alias = f"part{len(windows)}"
        variables[alias] = right.isoformat()
        queries.append(
            f"{alias}: dailyCharges(startDate: ${name}, endDate: ${alias}) {{ amount updatedAt podCharges diskCharges }}"
        )
        windows.append((alias, left, right))
        left, name = right, alias
    args = ", ".join(f"${v}: DateTime!" for v in variables)
    body = {
        "query": f"query BillingWindows({args}) {{ myself {{ {' '.join(queries)} }} }}",
        "variables": variables,
    }
    result = request("https://api.runpod.io/graphql", token=api.key, method="POST", body=body)
    user = _response(result)["data"]["myself"]
    rows = []
    for alias, left, right in windows:
        part = user[alias]
        if not isinstance(part, list) or any(
            not left <= utc_stamp(row["updatedAt"]) < right for row in part
        ):
            raise ValueError
        rows.extend(part)
    return rows


def _charges(rows):
    return Counter((utc_stamp(r["updatedAt"]), amount(r["amount"], signed=True)) for r in rows)


def _daily(rows, *keys):
    days = defaultdict(Decimal)
    for row in rows:
        days[utc_stamp(row["updatedAt"]).date()] += sum(
            abs(amount(row[k], signed=True)) for k in keys
        )
    return days


def explain_difference(api, request, now, history, rows):
    """Return fixed boolean flags only. Failures in one view leave the other views usable."""
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    tomorrow = start + timedelta(days=now.day)
    flags = {}
    daily = {
        utc_stamp(r["startTime"]).date(): abs(amount(r["totalAmount"], signed=True))
        for r in history["records"]
    }
    try:
        previous = _daily(rows, "amount")
        if any(not start.date() <= day <= now.date() for day in previous):
            raise ValueError
        flags["legacy_covers_billed_dates"] = all(
            not v or previous.get(d) for d, v in daily.items()
        )
        flags["shared_days_match"] = _matches(
            {d: v for d, v in daily.items() if d in previous}, previous
        )
        without_storage = {
            utc_stamp(r["startTime"]).date(): abs(amount(r["totalAmount"], signed=True))
            - sum(amount(r[k]) for k in _STORAGE)
            for r in history["records"]
        }
        flags["legacy_matches_excluding_storage"] = _matches(without_storage, previous)
    except _ERRORS:
        flags["legacy_day_breakdown_readable"] = False

    try:
        ledger = _ledger(history, start, tomorrow, "day")
        flags["rest_components_consistent"] = True
        flags["rest_pods_explain_total"] = _matches(
            daily, {d: sum(ledger.get((d, k), 0) for k in _PODS) for d in daily}
        )
    except _ERRORS:
        flags["rest_components_consistent"] = False
    else:

        def get(path, bucket):
            params = urlencode(
                dict(bucketSize=bucket, startTime=start.isoformat(), endTime=now.isoformat())
            )
            return api.call(f"/billing{path}?{params}")

        try:
            end = now.replace(minute=0, second=0, microsecond=0)
            if end != now:
                end += timedelta(hours=1)
            hourly = _ledger(get("", "hour"), start, end, "hour")
            flags["rest_hourly_matches_daily"] = _matches(hourly, ledger)
        except _ERRORS:
            flags["rest_hourly_readable"] = False
        try:
            details = _ledger(get("/pods", "day"), start, tomorrow, "day", pods=True)
            flags["rest_pod_details_match_daily"] = _matches(
                details, {k: v for k, v in ledger.items() if k[1] in _PODS}
            )
        except _ERRORS:
            flags["rest_pod_details_readable"] = False

    if now <= start + timedelta(days=7):
        return flags  # A single window would just repeat the same month-to-date query.
    try:
        parts = _windows(api, request, start, now)
        split, month = _charges(parts), _charges(rows)
        flags["legacy_windows_equal_month"] = split == month
        flags["legacy_windows_recover_rows"] = split > month
        flags["legacy_windows_match_rest_daily"] = _matches(_daily(parts, "amount"), daily)
    except _ERRORS:
        flags["legacy_windows_readable"] = False
    else:
        try:
            pod_daily = {
                utc_stamp(r["startTime"]).date(): sum(amount(r[k]) for k in _PODS)
                for r in history["records"]
            }
            flags["legacy_pod_fields_explain_amount"] = _matches(
                _daily(parts, "podCharges", "diskCharges"), _daily(parts, "amount")
            )
            flags["legacy_pod_fields_match_rest_pods"] = _matches(
                _daily(parts, "podCharges", "diskCharges"), pod_daily
            )
        except _ERRORS:
            flags["legacy_pod_fields_readable"] = False
    return flags
