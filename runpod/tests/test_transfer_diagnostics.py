import csv
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from runpod import diagnose_transfer as d


class TransferDiagnosticsTests(unittest.TestCase):
    def test_exact_configs_ranks_repeats_and_running_best(self):
        def trial(number, params, value, state="COMPLETE", **attrs):
            return dict(
                number=number,
                params=params,
                value=value,
                state=state,
                attrs={"elapsed_s": number * 3.5 + 1, **attrs},
            )

        a = {"BLOCK_K": 64, "GROUP_M": 4}
        b = {"BLOCK_K": 64, "GROUP_M": 8}
        reordered = {"GROUP_M": 4, "BLOCK_K": 64}
        source = d.ranked_configs([trial(0, a, 5), trial(1, a, 3), trial(2, b, 3)])
        trials = [
            trial(0, b, None, "PRUNED", warm_start_rank=0),
            trial(1, a, 4),
            trial(2, reordered, 2),
            trial(3, b, None, "FAIL"),
            trial(4, {"BLOCK_K": 32, "GROUP_M": 4}, 3),
        ]
        item = {"case": {"id": "gemm_fp16", "trials": 5}, "label": "tpe_warm", "seed": 1}
        result = {"metadata": {"startup_trials": 3}, "trials": trials, "best": trials[2]}
        confirmation = {
            "selected_params": a,
            "search_best_ms": 2,
            "summary": {"candidate_median_ms": 2.1},
        }
        rows = list(d.study_rows(item, result, confirmation, source))
        self.assertEqual([r["first_trial"] for r in rows], [0, 1, 1, 0, 4])
        self.assertEqual([r["best_so_far_ms"] for r in rows], [None, 4, 2, 2, 2])
        self.assertEqual([r["confirmed_ms"] for r in rows], [None, None, 2.1, None, None])
        self.assertEqual([r["source_rank"] for r in rows], [2, 1, 1, 2, None])
        self.assertEqual([r["target_rank"] for r in rows], [None, 1, 1, None, 2])
        self.assertEqual([r["queue_rank"] for r in rows], [1, None, None, None, None])
        self.assertEqual((rows[2]["source_trial"], rows[2]["source_best_ms"]), (1, 3))
        self.assertEqual([r["unique_so_far"] for r in rows], [1, 2, 2, 2, 3])
        self.assertEqual(rows[2]["elapsed_s"], 8)
        self.assertEqual(rows[2]["repeat_delta_vs_first_measured_ms"], -2)
        self.assertAlmostEqual(rows[1]["confirmation_minus_this_search_ms"], -1.9)
        (summary,) = d.summaries(rows)
        self.assertEqual(summary["queued_startup_observations"], 1)
        self.assertEqual([r["attempt"] for r in summary["repeats"]], [3, 4])
        for invalid in (0, 1, float("nan")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "search clock"):
                bad_trial = {**trials[2], "attrs": {"elapsed_s": invalid}}
                list(
                    d.study_rows(
                        item,
                        {**result, "trials": [*trials[:2], bad_trial, *trials[3:]]},
                        confirmation,
                        source,
                    )
                )
        with self.assertRaisesRegex(ValueError, "winner"):
            list(d.study_rows(item, result, {**confirmation, "selected_params": b}, source))

    def test_derived_clocks_and_confirmation_for_every_study(self):
        data = json.loads((d.EVIDENCE / "transfer-20261205-study-diagnostics.json").read_text())
        self.assertEqual(len(data), 16)
        self.assertEqual(sum(r["attempts"] for r in data), 288)
        for r in data:
            self.assertGreaterEqual(r["last_trial_elapsed_s"], r["winner_elapsed_s"])
            self.assertEqual(len(r["repeats"]), r["attempts"] - r["unique_configs"])
            self.assertEqual(
                r["queued_startup_observations"], 3 if r["method"] == "tpe_warm" else 0
            )
        warm = next(
            r for r in data if (r["method"], r["case"], r["seed"]) == ("tpe_warm", "gemm_fp16", 1)
        )
        self.assertEqual(warm["winner_attempt"], 21)
        self.assertEqual([r["target_rank"] for r in warm["queue"]], [10, 9, 5])

    def test_wrong_zip_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "untrusted.zip"
            path.write_bytes(b"unrelated input")
            with self.assertRaisesRegex(ValueError, "result ZIP: SHA-256"):
                d.diagnose(path)

    def test_all_committed_trials_match_accepted_budgets_and_frozen_medians(self):
        with (d.EVIDENCE / "transfer-20261205-trials.csv").open(newline="") as stream:
            studies = defaultdict(list)
            for row in csv.DictReader(stream):
                studies[row["case"], row["seed"], row["method"]].append(row)
        with (d.EVIDENCE / "transfer-20261205-baseline-summary.csv").open(newline="") as stream:
            baseline = {(r["case"], r["seed"], r["method"]): r for r in csv.DictReader(stream)}
        self.assertEqual(studies.keys(), baseline.keys())
        record = json.loads(d.RECORD.read_text())
        budgets = {c["id"]: c["trials"] for c in record["manifest"]["config"]["cases"]}
        for key, study in studies.items():
            with self.subTest(key=key):
                self.assertEqual([int(r["trial"]) for r in study], list(range(budgets[key[0]])))
                self.assertEqual({r["state"] for r in study}, {"COMPLETE"})
                (winner,) = [r for r in study if r["confirmed_ms"]]
                self.assertEqual(winner["confirmed_ms"], baseline[key]["candidate_median_ms"])
                self.assertEqual(winner["search_ms"], baseline[key]["search_best_ms"])
                self.assertEqual(study[-1]["best_so_far_ms"], winner["search_ms"])
                if key[0] == "gemm_fp16":
                    self.assertEqual(winner["source_rank"], "")
                else:
                    self.assertIn(winner["source_rank"], {"1", "2", "3"})

        warm = studies["gemm_fp16", "1", "tpe_warm"]
        cold = studies["gemm_fp16", "1", "tpe"]
        grid = studies["gemm_fp16", "0", "grid"]
        warm_params = {r["params"] for r in warm}
        self.assertEqual((len(warm_params), len({r["params"] for r in cold})), (19, 22))
        for study in (cold, grid):
            (winner,) = [r for r in study if r["confirmed_ms"]]
            self.assertNotIn(winner["params"], warm_params)


if __name__ == "__main__":
    unittest.main()
