"""CPU synthetic evidence tests; never interpreted as measured GPU performance."""

import copy
import csv
import importlib.util
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from runpod import diagnose_pilot as d
from runpod.tests import test_m1_verification as fixtures
from runpod.tests.test_m1_verification import sha, write
from runpod.verify_paid import verified_archive


@unittest.skipUnless(importlib.util.find_spec("optuna"), "Pilot diagnostics require Optuna")
class PilotDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.fixture = f = fixtures.ArchiveTests()
        f.suite = "pilot"
        f.setUp()
        self.addCleanup(f.doCleanups)
        for item in f.plan:
            folder = f.output / item["path"]
            result = d.read(folder / "result.json")
            result["elapsed_s"] = result["attempts"] + 1
            result["unique_successful_configs"] = 1
            for trial in result["trials"]:
                trial["attrs"].update(
                    duplicate=trial["number"] > 0,
                    elapsed_s=trial["number"] + 1,
                    evaluation_wall_s=0.5,
                )
            result["best"] = copy.deepcopy(result["trials"][0])
            self.save_source(item, result)

    def save_source(self, item, result):
        f = self.fixture
        folder = f.output / item["path"]
        write(folder / "result.json", result)
        write(
            folder / "receipt.json",
            {name: sha(folder / name) for name in ("result.json", "trials.csv", "study.sqlite3")},
        )
        confirmation = f.output / "confirmations" / item["path"]
        (confirmation / "source-result.json").write_bytes((folder / "result.json").read_bytes())
        report = d.read(confirmation / "confirmation.json")
        report["source_sha256"] = sha(folder / "result.json")
        write(confirmation / "confirmation.json", report)
        f.receipt(confirmation)

    def diagnose(self):
        archive = self.fixture.archive()
        return d.diagnose_archive(archive, expected_sha256=sha(archive))

    def test_rebuild_counts_coverage_and_search_confirmation_gap(self):
        report = self.diagnose()
        self.assertEqual(
            report["totals"],
            {
                "attempts": 216,
                "successful": 216,
                "failed": 0,
                "pruned": 0,
                "duplicate_attempts": 204,
                "unique_attempted_configs": 12,
                "unique_successful_configs": 12,
                "regressed_studies": 0,
            },
        )
        gemm = report["studies"][0]
        self.assertEqual(gemm["attempted_coverage_fraction"], 1 / 432)
        self.assertEqual(gemm["median_paired_speedup"], 2)
        self.assertEqual(gemm["confirmation_to_search_ratio"], 2)
        self.assertEqual(gemm["confirmation_delta_percent"], 100)
        self.assertEqual(gemm["target_hit_attempt"], 1)
        self.assertEqual(report["acceptance"]["paired_workers"], 72)
        self.assertTrue(all(c["all_winners_same_params"] for c in report["cases"]))

    def test_failures_prunes_regressions_and_censored_hits_are_retained(self):
        item = self.fixture.plan[0]
        result = d.read(self.fixture.output / item["path"] / "result.json")
        confirmation = d.read(
            self.fixture.output / "confirmations" / item["path"] / "confirmation.json"
        )
        for trial, state in zip(result["trials"][-2:], ("FAIL", "PRUNED")):
            trial.update(state=state, value=None)
        confirmation["summary"]["median_paired_speedup"] = 0.9
        row = d.study_diagnostics(item, result, confirmation, 0.5)
        self.assertEqual((row["successful"], row["failed"], row["pruned"]), (22, 1, 1))
        self.assertEqual(row["attempts"], 24)
        self.assertEqual(row["duplicate_attempts"], 23)
        self.assertTrue(row["regressed_vs_torch"] and row["target_right_censored"])
        self.assertIsNone(row["target_hit_attempt"])
        self.assertIsNone(row["target_hit_elapsed_s"])

    def test_wrong_hash_rejected_before_archive_verification(self):
        archive = self.fixture.archive()
        with (
            patch.object(d, "verified_archive") as verify,
            self.assertRaisesRegex(RuntimeError, "SHA-256"),
        ):
            d.diagnose_archive(archive, expected_sha256="0" * 64)
        verify.assert_not_called()

    def test_rehashed_semantic_tampering_is_rejected(self):
        item = self.fixture.plan[0]
        original = d.read(self.fixture.output / item["path"] / "result.json")
        for field, value, error in (
            ("duplicate", False, "Duplicate"),
            ("elapsed_s", 0, "timeline"),
            ("evaluation_wall_s", -1, "wall time"),
            ("elapsed_s", None, "elapsed time"),
        ):
            with self.subTest(field=field, value=value):
                result = copy.deepcopy(original)
                result["trials"][1]["attrs"][field] = value
                self.save_source(item, result)
                with self.assertRaisesRegex(RuntimeError, error):
                    self.diagnose()
        self.save_source(item, {**original, "unique_successful_configs": 2})
        with self.assertRaisesRegex(RuntimeError, "Unique successful"):
            self.diagnose()

    def test_safe_extraction_lifetime_and_gpu_binding(self):
        archive = self.fixture.archive()
        with verified_archive(archive, suite="pilot") as (root, _):
            self.assertTrue(root.is_dir())
        self.assertFalse(root.exists())
        with self.assertRaisesRegex(RuntimeError, "allocated GPU"):
            d.diagnose_archive(archive, expected_sha256=sha(archive), expected_gpu="wrong GPU")
        with self.assertRaisesRegex(RuntimeError, "consumer failed"):
            with verified_archive(archive, suite="pilot") as (root, _):
                raise RuntimeError("consumer failed")
        self.assertFalse(root.exists())

    def test_cli_deterministic_no_overwrite_and_no_outputs_on_invalid_input(self):
        archive = self.fixture.archive()
        directories = [Path(self.fixture.tmp.name) / name for name in ("first", "second")]
        for destination in directories:
            args = [
                "diagnose_pilot",
                str(archive),
                "--expected-sha256",
                sha(archive),
                "--output",
                str(destination),
            ]
            with patch("sys.argv", args), redirect_stdout(io.StringIO()):
                d.main()
        first = {p.name: p.read_bytes() for p in directories[0].iterdir()}
        self.assertEqual(first, {p.name: p.read_bytes() for p in directories[1].iterdir()})
        self.assertEqual(set(first), {"diagnostics.json", "diagnostics.csv", "diagnostics.md"})
        self.assertEqual(json.loads(first["diagnostics.json"])["archive_sha256"], sha(archive))
        with patch("sys.argv", args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            d.main()
        destination = Path(self.fixture.tmp.name) / "invalid"
        args = [
            "diagnose_pilot",
            str(archive),
            "--expected-sha256",
            "0" * 64,
            "--output",
            str(destination),
        ]
        with patch("sys.argv", args), self.assertRaises(RuntimeError):
            d.main()
        self.assertFalse(destination.exists())


class CheckedInEvidenceTests(unittest.TestCase):
    def test_reports_and_original_csv_remain_bound_to_the_accepted_record(self):
        prefix = Path(__file__).parents[1] / "evidence/pilot-20261129-"
        record = d.read(Path(str(prefix) + "record.json"))
        report = d.read(Path(str(prefix) + "diagnostics.json"))
        baseline = Path(str(prefix) + "baseline-summary.csv")
        self.assertEqual(sha(baseline), record["baseline_summary_sha256"])
        self.assertEqual(report["archive_sha256"], record["archive"]["sha256"])
        self.assertEqual(
            report["source_revision"], record["original"]["manifest"]["source_revision"]
        )
        self.assertEqual(
            report["hardware"],
            record["original"]["manifest"]["hardware"],
        )
        self.assertEqual(report["hardware"]["name"], record["original"]["allocation"]["gpu"])
        for name, content in d.render(report).items():
            self.assertEqual(Path(str(prefix) + name).read_bytes(), content)
        with baseline.open(newline="") as f:
            rows = {
                (row["case"], row["method"], int(row["seed"])): row for row in csv.DictReader(f)
            }
        self.assertEqual(len(rows), len(report["studies"]))
        for study in report["studies"]:
            row = rows[(study["case"], study["method"], study["seed"])]
            for field in (
                "search_best_ms",
                "candidate_median_ms",
                "baseline_median_ms",
                "median_paired_speedup",
                "ci95_low",
                "ci95_high",
            ):
                self.assertEqual(study[field], float(row[field]))


if __name__ == "__main__":
    unittest.main()
