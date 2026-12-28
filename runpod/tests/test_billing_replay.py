"""Synthetic billing histories only. No account access or provisioning."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from runpod import billing_replay as replay
from runpod import budget_probe

START = datetime(2026, 12, 1, tzinfo=timezone.utc)
NOW = START + timedelta(days=9, hours=4, minutes=30)
END = START + timedelta(days=10)
HOUR_END = NOW.replace(minute=0) + timedelta(hours=1)


def history(*, hour=False, pods=False):
    rows = []
    for day, cost in [(1, 1), (8, 2)]:
        stamp = START + timedelta(days=day)
        row = {
            "startTime": stamp.isoformat(),
            "endTime": (stamp + timedelta(hours=1 if hour else 24)).isoformat(),
            "totalAmount": cost,
        }
        if pods:
            row.update(podId="private-pod", gpuAmount=cost, cpuAmount=0, diskAmount=0)
        else:
            row.update(dict.fromkeys(replay._COMPONENTS, 0))
            row["podGpuAmount"] = cost
        rows.append(row)
    meta = {
        "query": {
            "bucketSize": "hour" if hour else "day",
            "startTime": START.isoformat(),
            "endTime": (HOUR_END if hour else END).isoformat(),
        },
        "recordCount": 2,
        "totals": {k: sum(r[k] for r in rows) for k in rows[0] if k.endswith("Amount")},
    }
    if pods:
        meta["uniquePodCount"] = 1
    return {"metadata": meta, "records": rows}


def charge(day, cost):
    return {
        "updatedAt": (START + timedelta(days=day)).isoformat(),
        "amount": -cost,
        "podCharges": cost,
        "diskCharges": 0,
    }


class BillingReplayTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock(key="private-key")
        self.month = [charge(8, 2)]
        self.parts = {"part0": [charge(1, 1)], "part1": self.month.copy()}
        self.daily, self.hourly, self.pods = history(), history(hour=True), history(pods=True)

    def replay(self):
        self.api.call.side_effect = [self.hourly, self.pods]
        request = Mock(return_value={"data": {"myself": self.parts}})
        return replay.explain_difference(self.api, request, NOW, self.daily, self.month)

    def test_missing_rows_recovered_by_windows_are_evidence_only(self):
        user = {"clientBalance": 7.625, "currentSpendPerHr": 0, "dailyCharges": self.month}
        self.api.call.side_effect = [
            {"balanceAmount": 7.625},
            {"spendRate": {"current": 0}},
            self.daily,
            self.hourly,
            self.pods,
        ]
        with (
            patch.object(budget_probe, "datetime", wraps=datetime) as clock,
            patch.object(budget_probe, "Runpod", return_value=self.api),
            patch.object(
                budget_probe,
                "request",
                side_effect=[{"data": {"myself": user}}, {"data": {"myself": self.parts}}],
            ) as gql,
            patch.dict(os.environ, {"COMPARE_LEGACY": "true"}),
            redirect_stdout(io.StringIO()) as output,
        ):
            clock.now.return_value = NOW
            self.assertEqual(budget_probe.main(), 1)
        flags = json.loads(output.getvalue())
        self.assertFalse(flags["monthly_charges_match"])
        self.assertFalse(flags["legacy_covers_billed_dates"])
        self.assertFalse(flags["legacy_windows_equal_month"])
        for key in (
            "shared_days_match",
            "rest_components_consistent",
            "rest_hourly_matches_daily",
            "rest_pod_details_match_daily",
            "legacy_windows_recover_rows",
            "legacy_windows_match_rest_daily",
            "legacy_pod_fields_match_rest_pods",
        ):
            self.assertIs(flags[key], True)
        self.assertTrue(all(type(v) is bool for v in flags.values()))
        for private in ("private", "7.625", "2026-"):
            self.assertNotIn(private, output.getvalue())
        self.assertEqual(self.api.call.call_count, 5)
        for call, path, bucket in zip(
            self.api.call.call_args_list[3:], ["/billing", "/billing/pods"], ["hour", "day"]
        ):
            url = urlsplit(call.args[0])
            self.assertEqual(url.path, path)
            self.assertEqual(
                parse_qs(url.query),
                {
                    "bucketSize": [bucket],
                    "startTime": [START.isoformat()],
                    "endTime": [NOW.isoformat()],
                },
            )
        self.assertEqual(gql.call_count, 2)
        args = gql.call_args.kwargs
        self.assertEqual(args["token"], self.api.key)
        self.assertNotIn("mutation", args["body"]["query"].lower())
        self.assertEqual(
            args["body"]["variables"],
            {
                "start": START.isoformat(),
                "part0": (START + timedelta(days=7)).isoformat(),
                "part1": NOW.isoformat(),
            },
        )

    def test_shift_or_category_swap_cannot_hide_in_same_month_total(self):
        one, two = self.hourly["records"]
        one.update(podGpuAmount=0, podCpuAmount=1)
        two.update(podGpuAmount=1, podCpuAmount=1)
        self.hourly["metadata"]["totals"].update(podGpuAmount=1, podCpuAmount=2)
        self.pods["records"][0].update(gpuAmount=2, totalAmount=2)
        self.pods["records"][1].update(gpuAmount=1, totalAmount=1)
        flags = self.replay()
        self.assertFalse(flags["rest_hourly_matches_daily"])
        self.assertFalse(flags["rest_pod_details_match_daily"])

    def test_invalid_evidence_never_looks_like_agreement(self):
        for mutate in (
            lambda h: h.update(pagination={"hasNextPage": True}),
            lambda h: h["metadata"].update(recordCount=True),
            lambda h: h["metadata"]["query"].update(gpuTypeId="private-filter"),
            lambda h: h["metadata"]["query"].update(endTime=NOW.isoformat()),
            lambda h: h["records"][0].update(startTime="private"),
            lambda h: h["records"][0].update(podCpuAmount=True),
            lambda h: h["records"][0].update(podGpuAmount=float("nan")),
            lambda h: h["records"][0].pop("serverlessFeeAmount"),
            lambda h: h["metadata"]["totals"].update(podDiskAmount=1),
            lambda h: h["records"][0].update(h["records"][1]),
        ):
            self.hourly = history(hour=True)
            mutate(self.hourly)
            flags = self.replay()
            self.assertFalse(flags["rest_hourly_readable"])
            self.assertNotIn("rest_hourly_matches_daily", flags)
            self.assertTrue(flags["rest_pod_details_match_daily"])
        self.pods = RuntimeError("private")
        flags = self.replay()
        self.assertFalse(flags["rest_pod_details_readable"])
        self.assertNotIn("private", json.dumps(flags))

    def test_boundary_and_multiplicity_are_checked(self):
        self.parts["part0"] = [charge(7, 1)]
        self.assertFalse(self.replay()["legacy_windows_readable"])
        self.parts["part0"] = [charge(1, 1)]
        self.month.append(charge(8, 2))
        flags = self.replay()
        self.assertFalse(flags["legacy_windows_equal_month"])
        self.assertFalse(flags["legacy_windows_recover_rows"])
        self.assertTrue(flags["legacy_windows_match_rest_daily"])

    def test_partial_days_and_storage_have_distinct_evidence(self):
        self.daily["records"][0].update(podGpuAmount=0.75, storageStandardAmount=0.25)
        self.daily["metadata"]["totals"].update(podGpuAmount=2.75, storageStandardAmount=0.25)
        self.month.append(charge(1, 0.75))
        self.parts["part0"] = [charge(1, 0.75)]
        flags = self.replay()
        self.assertTrue(flags["legacy_covers_billed_dates"])
        self.assertFalse(flags["shared_days_match"])
        self.assertTrue(flags["legacy_matches_excluding_storage"])
        self.assertTrue(flags["legacy_windows_equal_month"])
        self.assertFalse(flags["legacy_windows_match_rest_daily"])
