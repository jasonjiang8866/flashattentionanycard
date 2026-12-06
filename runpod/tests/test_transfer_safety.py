"""CPU-only regressions for transfer-specific guards."""

import unittest
from dataclasses import replace

from runpod.paid_policy import TRANSFER
from runpod.transfer_safety import (
    absence_checks,
    admission_window,
    cleanup_identity,
    receipt_window,
    work_verified,
)


class TransferSafetyTests(unittest.TestCase):
    def setUp(self):
        self.limits = replace(TRANSFER, closed=False, expires=10000)
        self.state = {
            "started_epoch": 1000,
            "deadline_epoch": 8200,
            "cost": {"work_seconds": 7200},
        }
        self.pending = {"verified_epoch": 8199}
        self.original = {
            **cleanup_identity("123", {"GITHUB_RUN_ATTEMPT": "1"}),
            "checked_epoch": 8300,
        }
        self.independent = {
            **cleanup_identity(
                "123",
                {
                    "FAAC_CLEANUP_OBSERVER_RUN_ID": "456",
                    "FAAC_ORIGIN_RUN_ATTEMPT": "1",
                    "GITHUB_RUN_ATTEMPT": "1",
                },
            ),
            "checked_epoch": 9000,
        }

    def check(
        self,
        *,
        pending=None,
        original=None,
        independent=None,
        limits=None,
        observer="456",
        observer_attempt="1",
    ):
        return receipt_window(
            self.state,
            self.pending if pending is None else pending,
            self.original if original is None else original,
            self.independent if independent is None else independent,
            run_id="123",
            observer_run_id=observer,
            observer_run_attempt=observer_attempt,
            limits=limits or self.limits,
        )

    def test_closed_policy_and_insufficient_expiry(self):
        for limits in (TRANSFER, replace(self.limits, expires=8799)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                admission_window(limits, 1000, 7200)
        admission_window(replace(self.limits, expires=8800), 1000, 7200)

    def test_invalid_work_duration(self):
        for value in (True, 7201, 1799, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                admission_window(self.limits, 1000, value)

    def test_no_intent_recovery_uses_full_absence_window(self):
        self.assertEqual(absence_checks(suite="transfer", has_pod_id=False, has_intent=False), 8)
        self.assertEqual(absence_checks(suite="transfer", has_pod_id=False, has_intent=True), 8)
        self.assertEqual(absence_checks(suite="transfer", has_pod_id=True, has_intent=False), 3)
        self.assertEqual(absence_checks(suite="pilot", has_pod_id=False, has_intent=False), 3)
        self.assertEqual(absence_checks(suite="pilot", has_pod_id=False, has_intent=True), 8)

    def test_observer_identity_rejects_missing_origin_attempt(self):
        with self.assertRaises(ValueError):
            cleanup_identity(
                "123", {"FAAC_CLEANUP_OBSERVER_RUN_ID": "456", "GITHUB_RUN_ATTEMPT": "1"}
            )

    def test_verification_deadline_and_nonfinite_values(self):
        work_verified(1000, 8200, 8200)
        for value in (None, 999, 8200.1, True, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                work_verified(1000, 8200, value)

    def test_independent_cleanup_lag_allowed_subject_to_outer_cumulative_gate(self):
        self.check()
        self.check(independent={**self.independent, "checked_epoch": 12000})

    def test_copied_origin_cleanup_not_independent(self):
        with self.assertRaises(ValueError):
            self.check(independent={**self.original, "checked_epoch": 9000})
        with self.assertRaises(ValueError):
            self.check(observer="123")

    def test_foreign_or_stale_observer_attempt_rejected(self):
        for changes in (
            {"origin_run_id": "999"},
            {"origin_run_attempt": "2"},
            {"observer_run_id": "789"},
            {"observer_run_attempt": "2"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.check(independent={**self.independent, **changes})
        self.check(
            independent={**self.independent, "observer_run_attempt": "2"}, observer_attempt="2"
        )

    def test_original_cleanup_must_follow_verification_and_fit_reserve(self):
        for epoch in (8198, 8800.01):
            with self.subTest(epoch=epoch), self.assertRaises(ValueError):
                self.check(original={**self.original, "checked_epoch": epoch})
        self.check(original={**self.original, "checked_epoch": 8800})

    def test_independent_cleanup_must_be_strictly_later(self):
        for epoch in (8299, 8300, float("nan")):
            with self.subTest(epoch=epoch), self.assertRaises(ValueError):
                self.check(independent={**self.independent, "checked_epoch": epoch})

    def test_finalizer_rejects_closed_policy_or_late_verification(self):
        with self.assertRaises(ValueError):
            self.check(limits=TRANSFER)
        for pending in ({}, {"verified_epoch": 8201}):
            with self.subTest(pending=pending), self.assertRaises(ValueError):
                self.check(pending=pending)


if __name__ == "__main__":
    unittest.main()
