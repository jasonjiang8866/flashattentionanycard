"""Exercise the frozen three-arm execution path without provider calls or GPU timing."""

import csv
import hashlib
import importlib.util
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from runpod import cross_gpu, launch, paid_transfer, paid_worker
from runpod import initialization_analysis as analysis
from runpod import initialization_runner as runner
from runpod import paid_smoke as controller
from runpod import plan_initialization as init


@patch.dict(os.environ, {"FAAC_INITIALIZATION_STUDY": "1"})
class InitializationExecutionTests(unittest.TestCase):
    def setUp(self):
        self.design = init.read(init.FROZEN)
        self.config = launch.load_config("pilot")
        self.plan = runner.studies(self.design, self.config)
        self.hardware = init.hardware(init.read(init.TARGET_RECORD)["manifest"]["hardware"])

    def test_new_limits_and_historical_isolation(self):
        self.assertIs(controller.policy("transfer"), controller.INITIALIZATION)
        self.assertTrue(controller.TRANSFER.closed)
        self.assertNotEqual(controller.INITIALIZATION.marker, controller.TRANSFER.marker)
        self.assertTrue(controller.INITIALIZATION.closed)
        self.assertEqual(
            controller.INITIALIZATION.reconciled_markers, (("49108313235", 16673946149),)
        )
        self.assertEqual(
            controller.workload_plan("transfer"),
            {
                "suite": "transfer",
                "studies": 36,
                "search_attempts": 648,
                "confirmations": 36,
                "paired_workers": 216,
            },
        )
        cost = controller.quote(1.5, suite="transfer")
        self.assertEqual(cost["planned_total_seconds"], 3027 + 7800)
        self.assertLessEqual(cost["planned_total_usd"], 1.39 + 4)
        self.assertEqual(cost["cleanup_seconds"], 600)
        self.assertEqual(cost["transfer_seconds"], 180)
        with self.assertRaises(ValueError):
            controller.quote(1.501, suite="transfer")
        api = Mock()
        for require_marker in (False, True):
            with (
                patch.object(controller, "request") as network,
                self.assertRaisesRegex(RuntimeError, "closed"),
            ):
                controller.authorization_guard(suite="transfer", require_marker=require_marker)
            network.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            controller.preflight(api, suite="transfer")
        with self.assertRaisesRegex(RuntimeError, "closed"):
            controller.launch(api, suite="transfer")
        self.assertFalse(api.mock_calls)
        with patch.dict(os.environ, {"FAAC_INITIALIZATION_STUDY": "0"}):
            self.assertIs(controller.policy("transfer"), controller.TRANSFER)
            self.assertEqual(controller.workload_plan("transfer")["studies"], 16)

    def test_recovered_run_preserves_provisional_measurements_and_failed_cleanup(self):
        folder = init.FROZEN.parent
        record = init.read(folder / "initialization-20261213-record.json")
        receipt = record["provisional_measurements"]
        limits = controller.INITIALIZATION
        self.assertTrue(record["authorization_closed"] and limits.closed)
        self.assertEqual(record["authorization"], limits.authorization)
        self.assertEqual(receipt["design_sha256"], runner.DESIGN_SHA256)
        self.assertEqual(receipt["status"], "artifact_verified_cleanup_pending")
        self.assertIs(receipt["paid_execution_accepted"], False)
        self.assertIs(record["paid_execution_accepted"], False)
        self.assertEqual(record["original_cleanup"]["status"], "unknown")
        self.assertEqual(record["initial_observer"]["status"], "unknown")
        run = str(record["original_run_id"])
        self.assertEqual(limits.reconciled_markers, ((run, record["artifacts"]["marker"]["id"]),))
        self.assertEqual(record["artifacts"]["marker"]["name"], limits.marker)
        observer = record["independent_cleanup"]
        recovery = record["recovery"]
        self.assertEqual(observer["observer_run_id"], str(record["independent_run_id"]))
        self.assertEqual(observer["observer_run_attempt"], "2")
        self.assertTrue(recovery["delete_requested"])
        self.assertEqual(len({run, recovery["recovery_run_id"], observer["observer_run_id"]}), 3)
        self.assertLess(receipt["verified_epoch"], recovery["absent_epochs"][0])
        self.assertLess(recovery["absent_epochs"][-1], observer["checked_epoch"])
        for cleanup, count in ((recovery, 3), (observer, 8)):
            self.assertEqual(cleanup["origin_run_id"], run)
            self.assertEqual(cleanup["status"], "verified_absent")
            self.assertGreaterEqual(cleanup["consecutive_absent_checks"], count)
        cost = record["local_reconciliation"]
        rate = receipt["budget_plan"]["project_cumulative_estimate"]
        self.assertAlmostEqual(
            cost["target_incremental_estimate_usd"],
            cost["elapsed_billing_bound_s"]
            * (rate["gpu_hourly_usd"] + rate["disk_hourly_usd"])
            / 3600,
        )
        self.assertEqual(cost["prior_spend_reserve_usd"], limits.prior_usd)
        self.assertLessEqual(cost["project_estimated_total_usd"], limits.approved_usd)
        self.assertLessEqual(cost["project_seconds"], limits.total_seconds)
        for name, sha in record["csv_sha256"].items():
            self.assertEqual(hashlib.sha256((folder / name).read_text().encode()).hexdigest(), sha)
        with (folder / "initialization-20261213-studies.csv").open(newline="") as handle:
            studies = list(csv.DictReader(handle))
        self.assertEqual(len(studies), len(self.plan))
        reports = {}
        for item, row in zip(self.plan, studies, strict=True):
            key = (row["case"], int(row["seed"]), row["arm"])
            self.assertEqual(key, (item["case"]["id"], item["seed"], item["label"]))
            reports[key] = {"summary": {"candidate_median_ms": float(row["confirmed_ms"])}}
            detail = receipt["diagnostics"][item["path"]]
            self.assertEqual(int(row["distinct"]), detail["distinct_configurations"])
            self.assertEqual(int(row["duplicates"]), detail["repeated_attempts"])
            self.assertEqual(float(row["search_best_ms"]), detail["best_so_far_ms"][-1])
        for name, value in analysis.comparisons(self.design, reports).items():
            self.assertEqual(receipt[name], value)

    def test_initialization_requires_matching_workflow_marker_and_full_time_window(self):
        limits = controller.INITIALIZATION
        self.assertEqual(limits.authorization, "faac-init-20261213-5090")
        self.assertEqual(limits.approved_usd - limits.prior_usd, 4)
        self.assertEqual(limits.total_seconds - limits.prior_seconds, 130 * 60)
        self.assertEqual(limits.max_work_seconds + limits.cleanup_seconds, 130 * 60)
        repo = controller.REPOSITORY
        sha = "a" * 40
        env = {
            "GITHUB_WORKFLOW_REF": f"{repo}/.github/workflows/runpod-gpu-transfer.yml@refs/heads/main",
            "GITHUB_REPOSITORY": repo,
            "GITHUB_RUN_ID": "123",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "CONFIRM_PAID": "true",
            "EXPECTED_SHA": sha,
            "GH_TOKEN": "test-only",
        }
        ref = {"object": {"sha": sha}}
        own = {"artifacts": [{"name": limits.marker, "workflow_run": {"id": 123}}]}
        used = {"artifacts": [{"name": limits.marker, "id": 456, "workflow_run": {"id": 99}}]}

        def check():
            controller.authorization_guard(suite="transfer", work_seconds=limits.max_work_seconds)

        # Exercise the original admission checks under an unconsumed test policy.
        with (
            patch.object(
                controller, "INITIALIZATION", replace(limits, closed=False, reconciled_markers=())
            ),
            patch.dict(os.environ, env),
            patch.object(controller, "git", return_value=sha),
            patch.object(controller.time, "time", return_value=limits.expires - 7800) as clock,
            patch.object(controller, "request") as request,
        ):
            with patch.dict(os.environ, {"GITHUB_WORKFLOW_REF": "unrelated"}):
                with self.assertRaisesRegex(RuntimeError, "reviewed transfer workflow"):
                    check()
                request.assert_not_called()
            request.side_effect = [ref, own, ref, used, ref, {"artifacts": []}, ref, own]
            check()
            with self.assertRaisesRegex(RuntimeError, "already consumed"):
                check()
            with self.assertRaisesRegex(RuntimeError, "must be uploaded"):
                check()
            clock.return_value += 1
            with self.assertRaisesRegex(ValueError, "cleanup"):
                check()

    def test_shared_controller_keeps_minimind_admission_and_receipts_separate(self):
        from runpod.transfer_safety import cleanup_identity

        self.assertIs(controller.policy("minimind"), controller.MINIMIND)
        self.assertNotEqual(controller.MINIMIND.marker, controller.INITIALIZATION.marker)
        self.assertEqual(controller.workload_plan("minimind")["suite"], "minimind")
        env = {"GITHUB_RUN_ATTEMPT": "1"}
        self.assertNotIn("receipt_schema_version", cleanup_identity("123", env, suite="minimind"))
        self.assertEqual(
            cleanup_identity("123", env, suite="transfer")["receipt_schema_version"], 2
        )

    def test_order_and_queues_are_bound_to_frozen_bytes(self):
        self.assertEqual(len({item["path"] for item in self.plan}), 36)
        self.assertEqual(sum(len(item["queue"]) for item in self.plan), 72)
        for index, block in enumerate(self.design["blocks"]):
            items = self.plan[3 * index : 3 * index + 3]
            self.assertEqual([item["label"] for item in items], block["arm_order"])
            for item in items:
                name = block["case"]
                self.assertEqual(item["case"]["id"], name)
                self.assertEqual(item["seed"], block["seed"])
                source = self.design["cases"][name]["source_queue"]
                candidates = {name: (source, {"strategy": "source"})}
                queue, provenance = runner.initialization(item, candidates, self.hardware)
                self.assertEqual(
                    queue,
                    {"cold": [], "source_top3": source, "random_legal3": block["random_queue"]}[
                        item["label"]
                    ],
                )
                if item["label"] == "random_legal3":
                    self.assertEqual(provenance["design_sha256"], runner.DESIGN_SHA256)
                elif item["label"] == "source_top3":
                    with self.assertRaisesRegex(ValueError, "source ranks"):
                        runner.initialization(item, {name: (source[::-1], {})}, self.hardware)
                else:
                    self.assertIsNone(provenance)
        self.design["blocks"][0]["random_queue"].reverse()
        with self.assertRaisesRegex(ValueError, "frozen bytes"):
            runner.studies(self.design, self.config)

    def test_frozen_driver_binding_and_reviewed_command(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            evidence = {}
            for prefix, filename in (
                ("worker", "paid_worker"),
                ("transfer_worker", "transfer_worker"),
                ("initialization_runner", "initialization_runner"),
            ):
                evidence[prefix + "_sha256"] = launch.sha256(
                    controller.ROOT / f"runpod/{filename}.py"
                )
            for key, path in paid_transfer.inputs(directory).items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic")
                prefix = "source_archive" if key == "source" else "contract"
                evidence[prefix + "_sha256"] = launch.sha256(path)
                evidence[prefix + "_bytes"] = path.stat().st_size
            with patch.object(controller, "OUT", directory):
                script, env = paid_transfer.worker_payload(evidence)
                compile(script, "payload", "exec")
                self.assertEqual(
                    env["FAAC_INITIALIZATION_RUNNER_SHA"], evidence["initialization_runner_sha256"]
                )
                with self.assertRaisesRegex(ValueError, "runner changed"):
                    paid_transfer.worker_payload(
                        {**evidence, "initialization_runner_sha256": "0" * 64}
                    )
            with (
                patch.object(paid_worker, "INITIALIZATION_DRIVER", directory / "runner.py"),
                patch.object(paid_worker, "INITIALIZATION_PLAN", self.plan),
                patch.object(paid_worker, "SOURCE_RUN", directory / "source"),
            ):
                command = paid_worker.suite_command()
                self.assertEqual(
                    command[-3:],
                    [
                        str(directory / "contract"),
                        str(directory / "source"),
                        str(paid_worker.OUTPUT),
                    ],
                )
                self.assertNotIn("runpod.launch", command)

    def test_initialization_ratios_are_per_seed_then_per_workload(self):
        reports = {}
        for item in self.plan:
            name, seed, arm = item["case"]["id"], item["seed"], item["label"]
            value = {
                "cold": 2,
                "source_top3": 1 if name == "gemm_fp16" else 4,
                "random_legal3": seed,
            }[arm]
            reports[name, seed, arm] = {"summary": {"candidate_median_ms": value}}
        result = analysis.comparisons(self.design, reports)
        self.assertEqual(len(result["comparisons"]), 12)
        gemm = result["six_seed_median_ratios"]["gemm_fp16"]
        self.assertAlmostEqual(gemm["source_over_random"], (1 / 4 + 1 / 5) / 2)
        self.assertEqual(gemm["source_over_cold"], 0.5)
        self.assertEqual(gemm["random_over_cold"], 2.25)
        self.assertEqual(result["six_seed_median_ratios"]["rmsnorm_fp16"]["source_over_cold"], 2)
        reports.popitem()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analysis.comparisons(self.design, reports)

    def test_diagnostics_include_failed_and_repeated_attempts(self):
        trials = [
            {"params": {"x": param}, "state": state, "value": value}
            for param, state, value in (
                (1, "FAIL", None),
                (2, "COMPLETE", 3),
                (2, "PRUNED", None),
                (1, "COMPLETE", 2),
            )
        ]
        self.assertEqual(
            analysis.coverage(trials),
            {
                "distinct_configurations": 2,
                "repeated_attempts": 2,
                "best_so_far_ms": [None, 3, 3, 2],
            },
        )

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "Runner requires Optuna")
    def test_incomplete_study_is_bundled_and_never_confirmed(self):
        sources = {name: (case["source_queue"], {}) for name, case in self.design["cases"].items()}
        manifest = {
            "source_revision": self.design["source_workload_revision"],
            "sources": {},
            "versions": {"optuna": self.design["optuna"]},
        }
        contract = {
            "design": self.design,
            "target_plan": self.plan,
            "config": self.config,
            "source": {"hardware": {"uuid": "source"}},
            "sources": {},
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                launch, "run_context", return_value=(self.hardware, sources, {}, manifest)
            ),
            patch.object(launch, "run_logged"),
            patch.object(launch, "gpu_tests", return_value=25),
            patch(
                "bo_kernel_tuner.tuner.engine.run_search", side_effect=RuntimeError("synthetic")
            ) as search,
            patch("bo_kernel_tuner.tuner.confirmation.confirm") as confirm,
        ):
            output = Path(tmp) / "faac-pilot"
            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                runner.run(contract, Path(tmp) / "source", output)
            self.assertEqual(search.call_args.args[3:6], ("tpe", 2, 24))
            self.assertNotIn("evaluator", search.call_args.kwargs)
            self.assertEqual(search.call_args.kwargs["warm_params"], [])
            confirm.assert_not_called()
            state = cross_gpu.read(output / "status.json")
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["phase"], self.plan[0]["path"])
            self.assertFalse(state["gpu_validation_passed"])
            self.assertTrue(output.with_suffix(".tar.gz").is_file())
