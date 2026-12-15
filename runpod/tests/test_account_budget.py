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
