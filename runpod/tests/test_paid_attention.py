"""FA1 controller tests. All account, capacity and Pod I/O is simulated."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from runpod import attention_image, paid_worker, provider
from runpod import paid_attention as paid
from runpod import paid_smoke as controller
from runpod.paid_policy import ATTENTION
from runpod.tests.test_account_budget import NOW, responses

HEAD = "a" * 40
DIGEST = "sha256:" + "b" * 64
IMAGE = paid.IMAGE + "@" + DIGEST
REPO = provider.REPOSITORY


class TestFA1(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.env = dict(
            GITHUB_REPOSITORY=REPO,
            GITHUB_RUN_ID="123",
            GITHUB_RUN_ATTEMPT="1",
            GITHUB_EVENT_NAME="workflow_dispatch",
            GITHUB_REF="refs/heads/main",
            GITHUB_WORKFLOW_REF=f"{REPO}/.github/workflows/runpod-gpu-attention.yml@refs/heads/main",
            EXPECTED_SHA=HEAD,
            CONFIRM_PAID="true",
            GH_TOKEN="synthetic",
            PUBLICATION_RUN_ID="45",
        )
        for context in (
            patch.dict(os.environ, self.env, clear=True),
            patch.object(controller, "OUT", self.folder),
            patch.object(controller, "git", return_value=HEAD),
            patch.object(controller.time, "time", return_value=ATTENTION.expires - 7200),
            patch.object(controller.time, "sleep"),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.evidence = dict(
            controller_sha=HEAD,
            image_source_sha=HEAD,
            image=IMAGE,
            config_sha256=paid.sha256(paid.CONFIG),
            worker_sha256=paid.sha256(paid.WORKER),
            publication_run_id="45",
            suite="attention",
        )

    def test_publication_checks_origin_registry_and_instruction_bytes(self):
        repo = {"full_name": REPO}
        run = dict(
            id=45,
            repository=repo,
            head_repository=repo,
            head_branch="main",
            head_sha=HEAD,
            path=".github/workflows/runpod.yml",
            event="workflow_dispatch",
            status="completed",
            conclusion="success",
        )
        data = json.loads(attention_image.REFERENCE.read_text())
        data["source_revision"] = HEAD
        data["inventory"][0]["cubin_sha256"] = "d" * 64
        offline = self.folder / "fa1-offline.json"
        offline.write_text(json.dumps(data))
        manifest = self.folder / "registry-manifest.txt"
        manifest.write_text("Digest:  " + DIGEST + "\n")
        (self.folder / "publication.txt").write_text(
            f"## Verified GHCR publication (offline tests only)\nSource revision: {HEAD}\n"
            f"SHA tag: {paid.IMAGE}:sha-{HEAD}\nImmutable reference: {IMAGE}\n"
        )
        self.assertEqual(paid.publication(self.folder, run, "45", HEAD), IMAGE)
        for change in (
            dict(id=47),
            dict(head_sha="f" * 40),
            dict(event="pull_request"),
            dict(head_repository={"full_name": "other/repo"}),
            dict(conclusion="failure"),
        ):
            with self.assertRaises(ValueError):
                paid.publication(self.folder, dict(run, **change), "45", HEAD)
        compiled = data["inventory"][0]
        excluded = next(r for r in data["inventory"] if r["state"] != "compiled")
        for row, change, message in (
            (excluded, {"cubin_sha256": "d" * 64}, "fields"),
            (compiled, {"text_sha256": "e" * 64}, "instructions"),
            (compiled, {"shared_bytes": compiled["shared_bytes"] + 1}, "resources"),
        ):
            with self.subTest(change=change), patch.dict(row, change):
                offline.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, message):
                    paid.publication(self.folder, run, "45", HEAD)
        offline.write_text(json.dumps(data))
        manifest.write_text("Digest: sha256:" + "c" * 64)
        with self.assertRaisesRegex(ValueError, "immutable"):
            paid.publication(self.folder, run, "45", HEAD)

    def test_reject_malformed_publication_id_before_request(self):
        with (
            patch.dict(os.environ, PUBLICATION_RUN_ID="1/../2"),
            patch.object(provider, "request") as get,
        ):
            with self.assertRaises(ValueError):
                paid.provenance(HEAD)
            get.assert_not_called()

    def test_quote_and_preflight_only_check_4090(self):
        api = Mock()
        api.listing.return_value = []
        api.call.return_value = {
            "price": {"secure": 0.9},
            "dataCenters": [{"availability": "MEDIUM", "id": "ZONE"}],
        }
        with (
            patch.object(paid, "provenance", return_value=self.evidence),
            patch.object(paid, "check_budget", return_value={"comparison_passed": True}) as checked,
        ):
            result = controller.preflight(api, suite="attention")
        checked.assert_called_once_with(api, reserve=1, horizon_hours=1)
        self.assertEqual(api.call.call_count, 1)
        self.assertIn("RTX%204090", api.call.call_args.args[0])
        self.assertIn("minCudaVersion=12.8", api.call.call_args.args[0])
        self.assertEqual(result["gpu"], paid.TARGET)
        self.assertEqual(result["plan"]["raw_points"], 216)
        self.assertEqual(result["cost"]["planned_total_seconds"], 3600)
        self.assertLess(result["cost"]["planned_total_usd"], 1)
        with self.assertRaises(ValueError):
            controller.quote(0.91, suite="attention")

    def test_budget_ambiguity_stops_before_create(self):
        api = Mock()
        flags = dict(
            rest_v2_readable=True,
            balance_matches=True,
            hourly_spend_matches=True,
            monthly_charges_match=True,
        )
        with (
            patch.object(provider, "checked_snapshot", return_value=({}, NOW, (9, 0, 4), {})),
            patch.object(paid.budget_probe, "compare") as probe,
        ):
            for bad in (
                {},
                {"legacy_readable": False},
                dict(flags, monthly_charges_match=False, rest_covers_legacy=True),
            ):
                probe.return_value = bad
                with self.assertRaisesRegex(RuntimeError, "comparison"):
                    paid.check_budget(api, reserve=1, horizon_hours=1)
            probe.return_value = flags
            self.assertTrue(paid.check_budget(api, reserve=1, horizon_hours=1)["comparison_passed"])
        api.call.assert_not_called()

    def test_same_snapshot_for_monthly_headroom_and_comparison(self):
        api = Mock(key="private")
        old = {"clientBalance": 9.25, "currentSpendPerHr": 0, "dailyCharges": [{"amount": -4}]}
        with (
            patch.object(provider, "datetime") as clock,
            patch.object(
                paid.budget_probe, "request", return_value={"data": {"myself": old}}
            ) as gql,
        ):
            clock.now.return_value = NOW
            api.call.side_effect = responses(first=4)
            receipt = paid.check_budget(api, reserve=1, horizon_hours=1)
            self.assertTrue(receipt["comparison_passed"])
            self.assertEqual(receipt["checked_utc"], NOW.isoformat())
            self.assertNotIn("9.25", json.dumps(receipt))
            self.assertEqual(api.call.call_count, 3)
            self.assertEqual(gql.call_args.kwargs["body"]["variables"]["end"], NOW.isoformat())
            api.call.side_effect = responses(first=499, current=0.01)
            with self.assertRaisesRegex(RuntimeError, "headroom"):
                paid.check_budget(api, reserve=1, horizon_hours=1)
            gql.assert_called_once()
            api.call.side_effect = responses(first=5)
            with self.assertRaisesRegex(RuntimeError, "comparison"):
                paid.check_budget(api, reserve=1, horizon_hours=1)
            self.assertEqual(api.call.call_count, 9)
            self.assertEqual(gql.call_count, 2)

    def test_admission_marker_sha_expiry_workflow_and_attempt(self):
        def check(artifact_id):
            marker = {"name": ATTENTION.marker, "workflow_run": {"id": artifact_id}, "id": 50}
            with patch.object(
                controller,
                "request",
                side_effect=[
                    {"object": {"sha": HEAD}},
                    {"artifacts": [marker] if artifact_id else []},
                ],
            ):
                controller.authorization_guard(suite="attention", work_seconds=3000)

        check(123)
        for change in (
            dict(GITHUB_RUN_ATTEMPT="2"),
            dict(GITHUB_WORKFLOW_REF="other"),
            dict(CONFIRM_PAID="false"),
            dict(EXPECTED_SHA="c" * 40),
        ):
            with patch.dict(os.environ, change), self.assertRaises(RuntimeError):
                check(123)
        for other in (None, 124):
            with self.assertRaises(RuntimeError):
                check(other)
        with (
            patch.object(controller.time, "time", return_value=ATTENTION.expires - 3599),
            self.assertRaises(ValueError),
        ):
            check(123)

    def test_create_timeout_never_retries_and_reconciles(self):
        api = Mock()
        api.call.side_effect = RuntimeError("unknown create")
        api.listing.return_value = []
        evidence = dict(
            self.evidence,
            cost=controller.quote(0.75, suite="attention"),
            gpu=paid.TARGET,
            min_cuda_version="12.8",
            regions=["ZONE"],
        )
        with (
            patch.object(controller, "authorization_guard"),
            patch.object(controller, "preflight", return_value=evidence),
            patch.object(controller.secrets, "token_urlsafe", return_value="synthetic"),
            self.assertRaisesRegex(RuntimeError, "unknown create"),
        ):
            controller.launch(api, suite="attention")
        api.call.assert_called_once()
        path, method, payload = api.call.call_args.args
        self.assertEqual((path, method), ("/pods", "POST"))
        self.assertEqual(payload["image"], IMAGE)
        self.assertEqual(payload["gpu"]["id"], paid.TARGET)
        self.assertEqual(payload["gpu"]["minCudaVersion"], "12.8")
        self.assertEqual(payload["env"]["FAAC_SOURCE_SHA"], HEAD)
        self.assertFalse({"RUNPOD_API_KEY", "GH_TOKEN", "GITHUB_TOKEN"} & payload["env"].keys())
        self.assertNotIn("mounts", payload)
        self.assertEqual(api.listing.call_count, 8)
        self.assertFalse(
            json.loads((self.folder / "cleanup.json").read_text())["creation_confirmed"]
        )

    def test_recovery_requires_live_owned_unmounted_pod(self):
        pod = dict(
            id="owned",
            name=ATTENTION.authorization + "-123",
            env={
                controller.OWNER: REPO,
                "FAAC_RUN_ID": "123",
                "FAAC_AUTHORIZATION": ATTENTION.authorization,
            },
        )
        api = Mock()
        api.listing.return_value = [pod]
        for detail in (pod, dict(pod, mounts={"volume": "mounted"}), dict(pod, env={}, mounts=[])):
            api.call.reset_mock()
            api.call.return_value = detail
            with self.assertRaises(RuntimeError):
                controller.cleanup(api, suite="attention")
            api.call.assert_called_once_with("/pods/owned")
        api.call.return_value = dict(pod, mounts={})
        api.listing.side_effect = [[pod]] + [[]] * 8
        controller.cleanup(api, suite="attention")
        api.call.assert_called_with("/pods/owned", "DELETE")
        self.assertEqual(
            json.loads((self.folder / "cleanup.json").read_text())["consecutive_absent_checks"], 8
        )

    def test_worker_runs_only_attached_entrypoint(self):
        command, extra = paid.worker_payload(self.evidence)
        compile(command, "FA1 worker", "exec")
        self.assertEqual(extra, {})
        self.assertIn(self.evidence["worker_sha256"], command)
        with self.assertRaises(ValueError):
            paid.worker_payload(dict(self.evidence, worker_sha256="0" * 64))
        with (
            patch.object(paid_worker, "SUITE", "attention"),
            patch.object(paid_worker, "OUTPUT", self.folder),
        ):
            self.assertEqual(
                paid_worker.suite_command()[1:],
                ["-m", "runpod.attention", "--run", str(self.folder)],
            )
            self.assertEqual(paid_worker.progress()["phase"], "gpu_correctness")
