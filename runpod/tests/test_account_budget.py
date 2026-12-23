"""Exercise real preflight code against fake RunPod responses. No secrets or network."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from unittest.mock import Mock, patch

from runpod import budget_probe
from runpod import provider as gate
from runpod.account_budget import read_account

NOW = datetime(2026, 12, 2, 14, 30, tzinfo=timezone.utc)
START = "2026-12-01T00:00:00Z"
MIDDLE = "2026-12-02T00:00:00.000Z"
END = "2026-12-03T00:00:00+00:00"


def responses(balance=9.25, current=0, first=0, second=0):
    return [
        {"balanceAmount": balance, "billingMode": "PREPAID"},
        {"spendRate": {"current": current, "limit": 9999}},
        {
            "records": [
                {"startTime": START, "endTime": MIDDLE, "totalAmount": first},
                {"startTime": MIDDLE, "endTime": END, "totalAmount": second},
            ],
            "metadata": {
                "query": {"startTime": START, "endTime": END, "bucketSize": "day"},
                "recordCount": 2,
                "totals": {"totalAmount": first + second},
            },
        },
    ]


class AccountBudgetTests(unittest.TestCase):
    def mismatch(self, fixture, rows):
        api = Mock(key="probe-secret")
        api.call.side_effect = fixture
        user = {"clientBalance": 9.25, "currentSpendPerHr": 0, "dailyCharges": rows}
        with (
            patch.object(budget_probe, "datetime", wraps=datetime) as clock,
            patch.object(budget_probe, "Runpod", return_value=api),
            patch.object(budget_probe, "request", return_value={"data": {"myself": user}}) as gql,
            patch.dict(os.environ, {"COMPARE_LEGACY": "true"}),
            redirect_stdout(io.StringIO()) as output,
        ):
            clock.now.return_value = NOW
            self.assertEqual(budget_probe.main(), 1)
        self.assertEqual(api.call.call_count, 3)
        gql.assert_called_once()
        self.assertIn("amount updatedAt", gql.call_args.kwargs["body"]["query"])
        report = json.loads(output.getvalue())
        self.assertTrue(all(type(v) is bool for v in report.values()))
        self.assertFalse(report["monthly_charges_match"])
        for value in ("probe-secret", "9.25", "2026-", "private-date", "1.125"):
            self.assertNotIn(value, output.getvalue())
        return report

    def test_higher_rest_aggregate_is_diagnostic_only(self):
        fixture = responses(first=0.1, second=0.2)
        rows = [{"amount": -0.1, "updatedAt": START}, {"amount": -0.2, "updatedAt": MIDDLE}]
        report = self.mismatch(fixture, rows)
        self.assertTrue(report["rest_covers_legacy"])
        self.assertTrue(report["monthly_within_roundoff"])
        self.assertTrue(report["daily_sum_matches_legacy"])
        self.assertFalse(report["aggregate_matches_legacy"])
        self.assertTrue(report["closed_days_match"] and report["today_matches"])

    def test_missing_spend_today_is_distinct_from_closed_days(self):
        rows = [
            {"amount": -1, "updatedAt": START},
            {"amount": 0.125, "updatedAt": "2026-12-02T06:59:59+08:00"},
            {"amount": -2, "updatedAt": MIDDLE},
        ]
        report = self.mismatch(responses(first=1.125, second=1), rows)
        self.assertFalse(report["rest_covers_legacy"])
        self.assertFalse(report["monthly_within_roundoff"])
        self.assertTrue(report["closed_days_match"])
        self.assertFalse(report["today_matches"])
        report = self.mismatch(responses(first=1, second=2), rows)
        self.assertFalse(report["closed_days_match"])
        self.assertTrue(report["today_matches"])

    def test_component_comparison_is_daily_and_never_relaxes_monthly_gate(self):
        fixture = responses(first=1.25, second=2)
        for row, gpu, disk in zip(fixture[2]["records"], (1, 2), (0.25, 0)):
            row.update(podGpuAmount=gpu, podCpuAmount=0, podDiskAmount=disk)
        rows = [{"amount": -1, "updatedAt": START}, {"amount": -2, "updatedAt": MIDDLE}]
        report = self.mismatch(fixture, rows)
        self.assertTrue(report["rest_covers_each_day"])
        self.assertTrue(report["difference_limited_to_month_start"])
        self.assertTrue(report["pod_compute_matches_legacy_daily"])
        self.assertFalse(report["pod_compute_and_disk_match_legacy_daily"])
        rows[0]["amount"], rows[1]["amount"] = -2, -1
        report = self.mismatch(fixture, rows)
        self.assertFalse(report["rest_covers_each_day"])
        self.assertFalse(report["difference_limited_to_month_start"])
        self.assertFalse(report["pod_compute_matches_legacy_daily"])

    def test_roundoff_cannot_hide_understatement_or_offsetting_day_errors(self):
        rows = [{"amount": -1, "updatedAt": START}, {"amount": -2, "updatedAt": MIDDLE}]
        report = self.mismatch(responses(first=0.9999999999, second=2), rows)
        self.assertTrue(report["monthly_within_roundoff"])
        self.assertTrue(report["daily_differences_within_roundoff"])
        self.assertFalse(report["rest_covers_legacy"])
        report = self.mismatch(responses(first=0.5, second=2.4999999999), rows)
        self.assertTrue(report["monthly_within_roundoff"])
        self.assertFalse(report["daily_differences_within_roundoff"])

    def test_unusable_legacy_dates_cannot_hide_charges_or_leak_provider_data(self):
        for stamp in (None, "private-date", "2026-12-02T00:00:00", END, "2026-11-30T08:00:00Z"):
            with self.subTest(stamp=stamp):
                rows = [{"amount": -1.125, "updatedAt": stamp}]
                report = self.mismatch(responses(first=1), rows)
                self.assertFalse(report["legacy_dates_usable"])
                self.assertFalse(report["rest_covers_legacy"])
                self.assertNotIn("closed_days_match", report)

    def check(self, replies, **kwargs):
        api = Mock()
        api.call.side_effect = replies
        with patch.object(gate, "datetime") as clock:
            clock.now.return_value = NOW
            return gate.budget(api, **kwargs)

    def test_zero_is_real_and_only_gets_are_used(self):
        with (
            patch.dict(os.environ, {"RUNPOD_API_KEY": "private-key"}),
            patch.object(gate, "request", side_effect=responses(first=499)) as request,
            patch.object(gate, "datetime") as clock,
        ):
            clock.now.return_value = NOW
            receipt = gate.budget(gate.Runpod())
        self.assertTrue(receipt["balance_sufficient"] and receipt["month_headroom_sufficient"])
        self.assertNotIn("9.25", json.dumps(receipt))
        self.assertNotIn("private-key", json.dumps(receipt))
        self.assertEqual(
            [c.args[0] for c in request.call_args_list],
            [
                "https://api.runpod.io/v2/billing/balance",
                "https://api.runpod.io/v2/account/limits",
                "https://api.runpod.io/v2/billing?bucketSize=day&lastN=2",
            ],
        )
        for call in request.call_args_list:
            self.assertEqual(call.kwargs["method"], "GET")
            self.assertEqual(call.kwargs["token"], "private-key")
            self.assertIsNone(call.kwargs["body"])

    def test_missing_or_invalid_spend_never_falls_back_to_limit(self):
        for bad in (
            {},
            {"spendRate": None},
            {"spendRate": []},
            {"spendRate": {"limit": 0}},
            *(
                {"spendRate": {"current": x, "limit": 0}}
                for x in (None, True, False, "0", -0.01, float("nan"), float("inf"), -float("inf"))
            ),
        ):
            fixture = responses()
            fixture[1] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "account:read"):
                self.check(fixture)
        fixture = responses(current=0.05)
        fixture[1]["spendRate"]["limit"] = None
        self.check(fixture)

    def test_reserve_balance_refunds_and_monthly_boundary(self):
        self.check(responses(balance=1, current=0.1, first=498.7, second=-0.2))
        for fixture in (
            responses(balance=0.99),
            responses(balance=True),
            responses(balance=float("nan")),
            responses(current=0.01, first=499),
            responses(first=497, second=-2.01),
            responses(first=-499.5),
            responses(first=True),
            responses(first=float("inf")),
        ):
            with self.subTest(fixture=fixture), self.assertRaises(RuntimeError):
                self.check(fixture)
        for bad in (False, -1, 0, float("nan")):
            with self.assertRaises((RuntimeError, ValueError)):
                self.check(responses(), reserve=bad)

    def test_wrong_month_incomplete_or_inconsistent_bills_fail_closed(self):
        for mutation in (
            lambda h: h.update(errors=["bad"]),
            lambda h: h.update(pagination={"hasNextPage": True}),
            lambda h: h.pop("records"),
            lambda h: h.pop("metadata"),
            lambda h: h["records"].pop(),
            lambda h: h["records"][1].pop("totalAmount"),
            lambda h: h["records"][1].update(startTime=START, endTime=MIDDLE),
            lambda h: h["records"][0].update(endTime=END),
            lambda h: h["metadata"].update(recordCount=1),
            lambda h: h["metadata"]["totals"].update(totalAmount=99),
            lambda h: h["metadata"]["query"].update(startTime=MIDDLE),
            lambda h: h["metadata"]["query"].update(endTime=MIDDLE),
            lambda h: h["metadata"]["query"].update(bucketSize="month"),
        ):
            fixture = responses()
            mutation(fixture[2])
            with self.assertRaisesRegex(RuntimeError, "billing:read"):
                self.check(fixture)

    def test_utc_rollover_and_explicit_empty_month(self):
        now = datetime.fromisoformat("2027-01-01T08:00:00+08:00")
        fixture = responses()
        fixture[2]["records"] = []
        meta = fixture[2]["metadata"]
        meta.update(recordCount=0)
        meta["query"].update(startTime="2027-01-01T00:00:00Z", endTime="2027-01-02T00:00:00Z")
        get = Mock(side_effect=fixture)
        self.assertEqual(read_account(get, now)[2], 0)
        get.assert_called_with("/billing?bucketSize=day&lastN=1")
        meta["totals"]["totalAmount"] = 1
        with self.assertRaises(RuntimeError):
            read_account(Mock(side_effect=fixture), now)

    def test_permission_failures_are_terminal_and_private(self):
        for index in range(3):
            replies = responses()
            replies[index] = RuntimeError("403 private-provider-body")
            with self.assertRaises(RuntimeError) as error:
                self.check(replies)
            self.assertNotIn("private-provider-body", str(error.exception))

    def test_comparison_is_opt_in_read_only_and_sanitized(self):
        api = Mock(key="same-key")
        old = {"clientBalance": 9.25, "currentSpendPerHr": 0, "dailyCharges": [{"amount": -4}]}
        with (
            patch.object(budget_probe, "datetime") as clock,
            patch.object(budget_probe, "request", return_value={"data": {"myself": old}}) as legacy,
        ):
            clock.now.return_value = NOW
            api.call.side_effect = responses()
            self.assertEqual(budget_probe.probe(api), {"rest_v2_readable": True})
            legacy.assert_not_called()
            api.call.side_effect = responses(first=4)
            report = budget_probe.probe(api, compare_legacy=True)
            self.assertTrue(all(value is True for value in report.values()))
            kwargs = legacy.call_args.kwargs
            self.assertEqual(kwargs["token"], "same-key")
            self.assertEqual(kwargs["method"], "POST")
            self.assertNotIn("mutation", kwargs["body"]["query"].lower())
            self.assertEqual(kwargs["body"]["variables"]["end"], NOW.isoformat())
            with (
                patch.object(budget_probe, "Runpod", return_value=api),
                patch.dict(os.environ, {"COMPARE_LEGACY": "true"}),
                redirect_stdout(io.StringIO()) as output,
            ):
                api.call.side_effect = responses(first=4, current=0.125)
                self.assertEqual(budget_probe.main(), 1)
                self.assertFalse(json.loads(output.getvalue())["hourly_spend_matches"])
                legacy.side_effect = RuntimeError("secret-error")
                api.call.side_effect = responses()
                self.assertEqual(budget_probe.main(), 2)
            for value in ("secret-error", "9.25", "0.125", "same-key"):
                self.assertNotIn(value, output.getvalue())

    def test_monthly_guard_accounts_for_other_pods_during_full_horizon(self):
        self.check(responses(balance=20, current=2, first=487), reserve=9.59, horizon_hours=1)
        with self.assertRaisesRegex(RuntimeError, "headroom"):
            self.check(
                responses(balance=20, current=2, first=487), reserve=9.59, horizon_hours=7800 / 3600
            )
