"""Offline tests for observed repeats and first-replacement diagnostics."""

import csv
import importlib.util
import io
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

from runpod import diagnose_initialization as diag

ITEM = {
    "case": {"id": "toy", "startup_trials": 2, "trials": 3},
    "seed": 3,
    "label": "cold",
    "queue": [],
    "path": "toy",
}


def trial(p, value):
    return {"params": dict(p), "value": value, "seconds": 1.25}


def bit_point(*values):
    return diag.point(dict(zip("abc", values, strict=True)))


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.legal = {bit_point(*p) for p in product(range(2), repeat=3)}
        self.a = bit_point(0, 0, 0)
        self.b = bit_point(0, 0, 1)

    def test_unseen_only_and_ties_against_whole_prefix(self):
        pools = diag.alternatives(self.legal, {self.a, self.b}, self.a)
        self.assertEqual(pools["uniform"], self.legal - {self.a, self.b})
        self.assertEqual(pools["nearest"], {bit_point(0, 1, 0), bit_point(1, 0, 0)})
        self.assertEqual(pools["maximin"], {bit_point(1, 1, 0), bit_point(1, 1, 1)})
        self.assertEqual(diag.alternatives(self.legal, self.legal, self.b), {})
        with self.assertRaises(ValueError):
            diag.alternatives(self.legal, {self.a}, self.b)
        with self.assertRaises(ValueError):
            diag.alternatives({self.a}, {self.a, self.b}, self.b)

    def test_pair_coverage_and_labels_never_drive_selection(self):
        self.assertEqual(len(diag.pairs(self.a) | diag.pairs(self.b)), 5)
        self.assertEqual(diag.point(dict(reversed(self.a))), self.a)

        def scores(refs):
            return list(diag.first_repeat_scores(self.legal, {self.a}, self.a, refs))

        rows = scores({self.b})
        self.assertEqual([r["options"] for r in rows], [7, 3, 1])
        self.assertEqual([r["reference_options"] for r in rows], [1, 1, 0])
        self.assertEqual([r["new_pairs_sum"] for r in rows], [18, 6, 3])
        for row, other in zip(rows, scores(set()), strict=True):
            self.assertIsNone(other.pop("reference_options"))
            row.pop("reference_options")
            self.assertEqual(row, other)

    def test_mask_selects_by_config_and_ties_keep_first(self):
        a, b = self.a, self.b
        examples = [
            ([(a, 3), (b, 2), (a, 1)], True, True, 1, 2),
            ([(a, 2), (b, 3), (a, 1)], True, False, 1, 1),
            ([(a, 1), (b, 2), (a, 1)], False, False, 0, 1),
        ]
        for values, repeated, changed, updates, first in examples:
            with self.subTest(values=values):
                row, _ = diag.trace(ITEM, [trial(*t) for t in values], self.legal, set())
                self.assertEqual(row["repeat_evaluation_s"], 1.25)
                self.assertIs(row["winner_is_repeat"], repeated)
                self.assertIs(row["winner_changed"], changed)
                self.assertEqual(row["repeat_improvements"], updates)
                self.assertEqual(row["first_only_winner"], first)

    def test_decision_only_uses_prefix_before_first_repeat(self):
        prefix = [trial(self.a, 1), trial(self.a, 2)]
        row, left = diag.trace(ITEM, prefix + [trial(self.a, 3)], self.legal, set())
        _, right = diag.trace(
            ITEM, [trial(self.a, 1), trial(self.a, 0.01), trial(self.b, 1)], self.legal, set()
        )
        self.assertEqual(left, right)
        self.assertEqual(row["startup_repeats"], 1)
        self.assertEqual(row["first_repeat"], 2)
        self.assertEqual(row["repeats"], 2)
        self.assertEqual(len(left), 3)
        clean, options = diag.trace(ITEM, [trial(self.a, 1), trial(self.b, 2)], self.legal, set())
        self.assertEqual(options, [])
        self.assertIsNone(clean["first_repeat"])

    def test_invalid_zip_and_bad_trial_order_or_timing_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "other.zip"
            archive.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Original result ZIP"):
                diag.project(archive, diag.cross_gpu.read(diag.RECORD))
        sample = diag.TRIALS.read_bytes().splitlines()
        plan = diag.initialization_runner.studies(
            diag.cross_gpu.read(diag.FROZEN), diag.launch.load_config("pilot")
        )
        for lines in (
            sample[:-1],
            sample + [sample[-1]],
            [sample[0], sample[2], sample[1]],
            [sample[0], sample[1].rsplit(b",", 1)[0] + b",nan"],
        ):
            with self.assertRaises(ValueError):
                list(diag.load_trials(b"\n".join(lines), plan))


@unittest.skipUnless(importlib.util.find_spec("optuna"), "Optuna not installed")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        import optuna

        self.addCleanup(optuna.logging.set_verbosity, optuna.logging.get_verbosity())
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    def test_fail_on_first_proposal_mismatch(self):
        with self.assertRaisesRegex(ValueError, "proposal mismatch at attempt 1"):
            diag.replay(ITEM, [{"params": {"a": 2}, "value": 1.0}], {"a": [1]})

    def test_pinned_evidence_reproduces_outputs_or_rejects_wrong_sampler(self):
        import optuna

        raw = diag.TRIALS.read_bytes()
        record = diag.cross_gpu.read(diag.RECORD)
        if optuna.__version__ != "4.9.0":
            with self.assertRaisesRegex(ValueError, "requires Optuna"):
                diag.diagnose(raw, record)
            return
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            diag.diagnose(raw + b"\n", record)
        outputs = diag.diagnose(raw, record)
        for name, data in outputs.items():
            suffix = "json" if name == "summary" else "csv"
            path = diag.EVIDENCE / f"initialization-20261213-replay-{name}.{suffix}"
            self.assertEqual(data, path.read_bytes())
        summary = json.loads(outputs["summary"])
        self.assertIs(summary["paid_execution_accepted"], False)
        self.assertEqual(summary["proposals_matched"], 648)
        rows = list(csv.DictReader(io.StringIO(outputs["studies"].decode())))
        with (diag.EVIDENCE / "initialization-20261213-studies.csv").open(newline="") as f:
            for replay, original in zip(rows, csv.DictReader(f), strict=True):
                for key in ("case", "seed", "arm", "attempts", "distinct"):
                    self.assertEqual(replay[key], original[key])
                self.assertEqual(replay["winner"], original["winner_attempt"])
                self.assertEqual(replay["repeats"], original["duplicates"])
        self.assertEqual(sum(int(row["repeats"]) for row in rows), 137)
        self.assertEqual(sum(row["winner_changed"] == "True" for row in rows), 3)
