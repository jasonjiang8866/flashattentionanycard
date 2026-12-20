"""Synthetic CPU lifecycle tests; no provider calls or real GPU performance claims."""

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from bo_kernel_tuner.tuner.hardware import Hardware
from runpod import cross_gpu, paid_worker, provider
from runpod import paid_smoke as c
from runpod import paid_transfer as transfer
from runpod import transfer_worker as worker
from runpod.tests import test_cross_gpu as fixtures
from runpod.tests.image_fixture import historical_checkout
from runpod.tests.test_m1_verification import write


def future_policy(**changes):
    return replace(
        c.TRANSFER,
        closed=False,
        authorization="synthetic-transfer",
        prior_usd=1.39,
        prior_seconds=3027,
        reconciled_markers=(),
        **changes,
    )


class TransferAdmissionTests(unittest.TestCase):
    def test_closed_execution_never_contacts_provider_or_consumes_a_marker(self):
        self.assertTrue(c.TRANSFER.closed)
        self.assertEqual(c.TRANSFER.reconciled_markers, (("47496660836", 15923096632),))
        for require_marker in (False, True):
            with (
                patch.object(c, "request") as network,
                patch.object(c, "identity") as identity,
                self.assertRaisesRegex(RuntimeError, "approval is closed"),
            ):
                c.authorization_guard(suite="transfer", require_marker=require_marker)
            network.assert_not_called()
            identity.assert_not_called()
        api = Mock()
        with self.assertRaisesRegex(RuntimeError, "approval is closed"):
            c.preflight(api, suite="transfer")
        api.listing.assert_not_called()
        api.call.assert_not_called()
        plan = c.workload_plan("transfer")
        self.assertEqual(
            (plan["studies"], plan["search_attempts"], plan["paired_workers"]), (16, 288, 96)
        )
        cost = c.quote(1.5, suite="transfer")
        self.assertEqual(cost["prior_spend_reserve_usd"], 0.80)
        self.assertEqual(cost["prior_seconds"], 1530)
        self.assertEqual(cost["planned_total_seconds"], 9330)
        self.assertLess(cost["planned_total_usd"], 10)

    def test_future_grant_must_inherit_both_reserves_and_use_a_fresh_id(self):
        for changes in (
            {"authorization": c.TRANSFER.authorization},
            {"prior_usd": 1.38},
            {"prior_usd": float("nan")},
            {"prior_seconds": 3026},
        ):
            with (
                self.subTest(changes=changes),
                patch.object(c, "TRANSFER", replace(future_policy(), **changes)),
                patch.object(c, "request") as network,
                self.assertRaisesRegex(RuntimeError, "reserve"),
            ):
                c.authorization_guard(suite="transfer")
            network.assert_not_called()

    def test_authorize_exports_only_the_successfully_checked_grant_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output"
            with (
                patch.dict(c.os.environ, {"GITHUB_OUTPUT": str(path)}),
                patch.object(sys, "argv", ["controller", "authorize", "--suite", "transfer"]),
                patch.object(c, "identity", return_value="1234"),
            ):
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    c.main()
                self.assertFalse(path.exists())
                with (
                    patch.object(c, "TRANSFER", future_policy()),
                    patch.object(c, "authorization_guard") as guard,
                ):
                    c.main()
                guard.assert_called_once_with(
                    require_marker=False, suite="transfer", work_seconds=7200
                )
                self.assertEqual(path.read_text(), f"marker={future_policy().marker}\n")

    def test_worker_subtracts_startup_and_rejects_late_success(self):
        child = Mock(args=["synthetic-suite"])
        child.wait.return_value = 0
        with patch.object(paid_worker.time, "time", side_effect=[775, 800]):
            self.assertEqual(paid_worker.wait_for_suite(child, 800), 0)
        child.wait.assert_called_once_with(timeout=25)
        for begin, end in ((799, 800.1), (802, 802)):
            with (
                self.subTest(begin=begin),
                patch.object(paid_worker.time, "time", side_effect=[begin, end]),
                self.assertRaises(paid_worker.subprocess.TimeoutExpired),
            ):
                paid_worker.wait_for_suite(child, 800)
            child.wait.assert_called_with(timeout=max(0, 800 - begin))

    def guard(self, *, env=None, markers=None, remote_sha=None, now=None, require_marker=True):
        environment = {
            "GITHUB_REPOSITORY": provider.REPOSITORY,
            "GITHUB_RUN_ID": "1234",
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_REF": "refs/heads/main",
            "CONFIRM_PAID": "true",
            "EXPECTED_SHA": "a" * 40,
            "GH_TOKEN": "cpu-test-only",
        }
        environment.update(env or {})
        own = {"name": future_policy().marker, "id": 900, "workflow_run": {"id": 1234}}
        with (
            # Exercise the historical activation's remaining gates. Production
            # policy stays closed even when all these inputs are valid.
            patch.object(c, "TRANSFER", future_policy()),
            patch.dict(c.os.environ, environment, clear=True),
            patch.object(c, "git", return_value="a" * 40),
            patch.object(
                c.time, "time", return_value=c.TRANSFER.expires - 1 if now is None else now
            ),
            patch.object(
                c,
                "request",
                side_effect=[
                    {"object": {"sha": remote_sha or "a" * 40}},
                    {"artifacts": [own] if markers is None else markers},
                ],
            ),
        ):
            c.authorization_guard(suite="transfer", require_marker=require_marker)

    def test_approved_transfer_requires_exact_manual_main_revision_and_first_attempt(self):
        self.assertTrue(c.PILOT.closed)
        self.assertEqual(c.TRANSFER.expires, 1796601600)
        self.guard()
        for env in (
            {"CONFIRM_PAID": "false"},
            {"GITHUB_REF": "refs/heads/feature"},
            {"GITHUB_EVENT_NAME": "push"},
            {"GITHUB_RUN_ATTEMPT": "2"},
            {"EXPECTED_SHA": "b" * 40},
            {"GH_TOKEN": ""},
        ):
            with self.subTest(env=env), self.assertRaises(RuntimeError):
                self.guard(env=env)
        with self.assertRaisesRegex(RuntimeError, "main moved"):
            self.guard(remote_sha="b" * 40)

    def test_transfer_expiry_and_one_off_marker_block_reuse(self):
        self.guard(markers=[], require_marker=False)
        with self.assertRaisesRegex(RuntimeError, "marker must"):
            self.guard(markers=[])
        for now in (c.TRANSFER.expires, c.TRANSFER.expires + 86400):
            with self.assertRaisesRegex(RuntimeError, "expiry"):
                self.guard(now=now)
        previous = {"name": future_policy().marker, "id": 901, "workflow_run": {"id": 5678}}
        for require_marker in (False, True):
            with self.assertRaisesRegex(RuntimeError, "already consumed"):
                self.guard(markers=[previous], require_marker=require_marker)

    def test_missing_source_rejects_before_any_provider_call(self):
        api = Mock()
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(c, "OUT", Path(temporary)),
            patch.object(c, "identity", return_value="1234"),
            patch.object(c, "provenance", return_value={}),
            patch.object(c, "TRANSFER", future_policy()),
            self.assertRaises(OSError),
        ):
            c.preflight(api, suite="transfer")
        api.assert_not_called()
        api.call.assert_not_called()
        api.listing.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("optuna"), "Transfer evidence requires Optuna")
class TransferLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        target = {**fixtures.TARGET_HW, "name": transfer.TARGET_GPU}
        p = patch.object(fixtures, "TARGET_HW", target)
        p.start()
        self.addCleanup(p.stop)
        self.fixture = fixtures.CrossGPUArchiveTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        for p in (
            patch.object(c, "OUT", self.out),
            # Mock lifecycle only; production authorization remains closed.
            patch.object(c, "TRANSFER", future_policy(expires=int(time.time()) + 10000)),
            patch.dict(
                c.os.environ,
                {
                    "GITHUB_REPOSITORY": provider.REPOSITORY,
                    "GITHUB_RUN_ID": "1234",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "GITHUB_EVENT_NAME": "workflow_dispatch",
                    "GITHUB_REF": "refs/heads/main",
                },
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        (self.out / "source").mkdir()
        (self.out / "source/pilot.tar.gz").write_bytes(self.fixture.source_archive.read_bytes())
        with historical_checkout():
            provenance = c.provenance(suite="transfer")
        self.evidence = {
            **provenance,
            **transfer.prepare_contract(1.5),
            "cost": c.quote(1.5, suite="transfer"),
            "gpu": transfer.TARGET_GPU,
            "regions": ["TEST-1"],
            "status": "preflight_passed",
            "plan": c.workload_plan("transfer"),
        }
        c.save("preflight.json", self.evidence)
        self.data = self.fixture.target.archive().read_bytes()
        self.result = {
            "status": "accepted",
            "source_sha": provider.SOURCE,
            "controller_sha": self.evidence["controller_sha"],
            "config_sha256": self.evidence["config_sha256"],
            "contract_sha256": self.evidence["contract_sha256"],
            "source_archive_sha256": self.evidence["source_archive_sha256"],
            "studies": 16,
            "confirmations": 16,
            "paired_workers": 96,
            "gpu_tests": 25,
            "hardware": target,
            "archive": {"size": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest()},
        }

    def test_target_catalog_is_fixed_and_has_no_capacity_fallback(self):
        api = Mock()
        api.listing.return_value = []
        for capacity in (True, False):
            api.call.reset_mock()
            api.call.return_value = {
                "price": {"secure": 1.39},
                "dataCenters": [{"id": "TEST-1", "availability": "HIGH"}] if capacity else [],
            }
            with historical_checkout(), patch.object(c, "budget", return_value={}):
                if capacity:
                    evidence = c.preflight(api, suite="transfer")
                    self.assertEqual(evidence["gpu"], transfer.TARGET_GPU)
                    self.assertEqual(evidence["cost"]["gpu_hourly_usd"], 1.39)
                    self.assertEqual(
                        cross_gpu.read(self.out / "transfer-contract.json")["budget"][
                            "project_cumulative_estimate"
                        ],
                        evidence["cost"],
                    )
                else:
                    with self.assertRaisesRegex(RuntimeError, "No approved GPU"):
                        c.preflight(api, suite="transfer")
            self.assertEqual(api.call.call_count, 1)
            self.assertIn("RTX%205090", api.call.call_args.args[0])
            self.assertIn("minCudaVersion=12.8", api.call.call_args.args[0])

    def test_payload_binds_both_injected_modules_and_keeps_archive_out_of_environment(self):
        code, env = transfer.worker_payload(self.evidence)
        compile(code, "injected.py", "exec")
        self.assertIn("faac_base_worker", code)
        self.assertEqual(
            set(env),
            {
                "FAAC_SOURCE_ARCHIVE_SHA",
                "FAAC_SOURCE_ARCHIVE_BYTES",
                "FAAC_CONTRACT_SHA",
                "FAAC_CONTRACT_BYTES",
            },
        )
        self.assertLess(len(code), 64 * 1024)
        self.assertLess(len(json.dumps(env)), 1000)
        for key in (
            "worker_sha256",
            "transfer_worker_sha256",
            "source_archive_sha256",
            "contract_sha256",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                transfer.worker_payload({**self.evidence, key: "0" * 64})

    def test_injected_entrypoint_loads_current_base_and_selects_pilot_with_upload_hook(self):
        code, env = transfer.worker_payload(self.evidence)
        env["FAAC_RESULT_TOKEN"] = "cpu-test-token"
        with (
            patch.dict(sys.modules),
            patch.dict(c.os.environ, env),
            patch("threading.Thread") as thread,
            patch("http.server.ThreadingHTTPServer") as server,
        ):
            exec(code, {"__name__": "__main__"})
            injected = sys.modules["faac_base_worker"]
            self.assertEqual(injected.SUITE, "pilot")
            self.assertEqual(injected.OUTPUT, Path("/tmp/faac-pilot"))
            self.assertEqual(injected.TOKEN, "cpu-test-token")
            self.assertNotIn("FAAC_RESULT_TOKEN", c.os.environ)
            self.assertEqual(thread.call_args.kwargs["target"], injected.work)
            self.assertEqual(thread.call_args.kwargs["args"][0].__name__, "prepare")
            thread.return_value.start.assert_called_once()
            server.return_value.serve_forever.assert_called_once()

    def server(self):
        _, env = transfer.worker_payload(self.evidence)
        env.update(FAAC_DEADLINE=str(time.time() + 60), FAAC_SOURCE_SHA=provider.SOURCE)
        for p in (
            patch.dict(worker.os.environ, env),
            patch.object(worker, "INPUT", self.out / "received"),
            patch.object(worker, "READY", threading.Event()),
            patch.object(worker, "RECEIVED", set()),
            patch.object(paid_worker, "TOKEN", "cpu-test-only"),
            patch.object(paid_worker, "SOURCE_RUN", None),
            patch.object(paid_worker, "EXPECTED_SOURCES", {}),
            patch.object(paid_worker, "RESULT", {"status": "running"}),
        ):
            p.start()
            self.addCleanup(p.stop)
        server = ThreadingHTTPServer(("127.0.0.1", 0), worker.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_real_authenticated_upload_idempotence_and_target_source_validation(self):
        url = self.server()
        transfer.deliver_inputs(url, "cpu-test-only", time.time() + 5)
        transfer.deliver_inputs(url, "cpu-test-only", time.time() + 5)
        self.assertTrue(worker.READY.is_set())
        self.assertEqual(
            (worker.INPUT / "source").read_bytes(), self.fixture.source_archive.read_bytes()
        )
        with patch("runpod.launch.gpu_preflight", return_value=Hardware(**self.result["hardware"])):
            bindings = worker.prepare()
        self.assertEqual(bindings["contract_sha256"], self.evidence["contract_sha256"])
        self.assertEqual(
            paid_worker.EXPECTED_SOURCES,
            cross_gpu.read(self.out / "transfer-contract.json")["sources"],
        )
        self.assertIn("--source-run", paid_worker.suite_command())
        self.assertEqual(paid_worker.suite_command()[-4:], ["--source-seed", "0", "--top-k", "3"])
        with (
            self.assertRaises(FileExistsError),
            patch("runpod.launch.gpu_preflight", return_value=Hardware(**self.result["hardware"])),
        ):
            worker.prepare()  # Never silently reuse a previous extraction/attempt.

    def test_receiver_rejects_wrong_token_path_length_and_digest(self):
        url = self.server()
        data = (self.out / "transfer-contract.json").read_bytes()
        for path, token, body, status in (
            ("contract", "wrong", data, 403),
            ("arbitrary", "cpu-test-only", data, 404),
            ("contract", "cpu-test-only", data[:-1], 400),
            ("contract", "cpu-test-only", b"x" * len(data), 400),
        ):
            req = urllib.request.Request(
                url + "/" + path, data=body, headers={"Authorization": "Bearer " + token}
            )
            with (
                self.subTest(path=path, status=status),
                self.assertRaises(urllib.error.HTTPError) as error,
            ):
                urllib.request.urlopen(req)
            self.assertEqual(error.exception.code, status)
            error.exception.close()
        self.assertFalse(worker.READY.is_set())
        self.assertFalse((worker.INPUT / "contract").exists())

    def test_upload_deadline_and_rejected_upload_do_not_retry_forever(self):
        with (
            patch.object(transfer.urllib.request, "build_opener") as opener,
            self.assertRaisesRegex(RuntimeError, "deadline"),
        ):
            transfer.deliver_inputs("http://unused", "token", time.time() - 1)
        opener.return_value.open.assert_not_called()
        error = urllib.error.HTTPError("http://unused", 403, "denied", {}, None)
        opener = Mock()
        opener.open.side_effect = error
        with (
            patch.object(transfer.urllib.request, "build_opener", return_value=opener),
            self.assertRaisesRegex(RuntimeError, "rejected"),
        ):
            transfer.deliver_inputs("http://unused", "token", time.time() + 60)
        self.assertEqual(opener.open.call_count, 1)

    def test_proxy_startup_404_is_retried_without_recreating_a_pod(self):
        opener = Mock()
        accepted = Mock()
        accepted.__enter__ = Mock(return_value=Mock(status=204))
        accepted.__exit__ = Mock(return_value=False)
        opener.open.side_effect = [
            urllib.error.HTTPError("http://unused", 404, "starting", {}, None),
            accepted,
            accepted,
        ]
        with (
            patch.object(transfer.urllib.request, "build_opener", return_value=opener),
            patch.object(transfer.time, "sleep"),
        ):
            transfer.deliver_inputs("http://unused", "token", time.time() + 60)
        self.assertEqual(opener.open.call_count, 3)
        requests = [call.args[0] for call in opener.open.call_args_list]
        self.assertEqual(
            [req.full_url for req in requests],
            ["http://unused/source", "http://unused/source", "http://unused/contract"],
        )
        self.assertTrue(
            all(
                req.get_header("User-agent") == "flashattentionanycard-actions/0.1"
                for req in requests
            )
        )

    def test_worker_rejects_wrong_target_before_extracting_or_launching(self):
        url = self.server()
        transfer.deliver_inputs(url, "cpu-test-only", time.time() + 5)
        for hw in (
            {**self.result["hardware"], "capability": [8, 9]},
            {**self.result["hardware"], "uuid": "source-test"},
        ):
            with (
                patch("runpod.launch.gpu_preflight", return_value=Hardware(**hw)),
                self.assertRaisesRegex(ValueError, "different architecture"),
            ):
                worker.prepare()
        self.assertIsNone(paid_worker.SOURCE_RUN)
        self.assertFalse((worker.INPUT / "extracted").exists())

    def test_source_extractor_rejects_traversal_links_and_duplicate_members(self):
        for kind in ("traversal", "symlink", "duplicate"):
            path = self.out / (kind + ".tar.gz")
            with tarfile.open(path, "w:gz") as tar:
                info = tarfile.TarInfo(
                    "faac-pilot/../../escape" if kind == "traversal" else "faac-pilot/file"
                )
                if kind == "symlink":
                    info.type, info.linkname = tarfile.SYMTYPE, "/tmp/escape"
                tar.addfile(info)
                if kind == "duplicate":
                    tar.addfile(info)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "Unsafe"):
                worker.extract_source(path, self.out / (kind + "-out"))

    def execute_mock_lifecycle(self, result=None):
        api, pod = Mock(), {}

        def call(path, method="GET", body=None):
            if method == "POST":
                pod.update(body, id="transfer123", dataCenterId="TEST-1", cost=1.5, mounts=[])
                return {"id": "transfer123"}
            return None if method == "DELETE" else pod

        api.call.side_effect = call
        api.listing.side_effect = [[pod], [], [], []]
        opener = Mock()
        opener.open.return_value = io.BytesIO(self.data)
        with (
            patch.object(c, "authorization_guard"),
            patch.object(c, "preflight", return_value=self.evidence),
            patch.object(transfer, "deliver_inputs") as deliver,
            patch.object(c, "request", return_value=result or self.result),
            patch.object(c.urllib.request, "build_opener", return_value=opener),
            patch.object(c.time, "sleep"),
            patch("builtins.print"),
        ):
            c.launch(api, suite="transfer")
        self.assertEqual(sum(call.args[1:2] == ("POST",) for call in api.call.call_args_list), 1)
        self.assertEqual(sum(call.args[1:2] == ("DELETE",) for call in api.call.call_args_list), 1)
        deliver.assert_called_once()
        self.assertNotIn("RUNPOD_API_KEY", pod["env"])
        return api

    def final_check(self, independent=None, *, preserve_observer=False, event_changes=None):
        recovery = self.out / "recovery"
        recovery.mkdir(exist_ok=True)
        receipt = dict(independent or cross_gpu.read(self.out / "cleanup.json"))
        if independent is None:
            receipt["checked_epoch"] += 10
        if not preserve_observer:
            receipt.update(
                observer_run_id="5678",
                observer_run_attempt="1",
                creation_confirmed=False,
                consecutive_absent_checks=8,
            )
        write(recovery / "cleanup.json", receipt)
        event_file = recovery / "event.json"
        run = {
            "id": 1234,
            "run_attempt": 1,
            "path": ".github/workflows/runpod-gpu-transfer.yml",
            "event": "workflow_dispatch",
            "head_branch": "main",
            "conclusion": "success",
            "head_sha": self.evidence["controller_sha"],
            "repository": {"full_name": provider.REPOSITORY},
            "head_repository": {"full_name": provider.REPOSITORY},
            **(event_changes or {}),
        }
        write(event_file, {"action": "completed", "workflow_run": run})
        with (
            patch.object(c, "OUT", recovery),
            patch.object(c, "git", return_value=self.evidence["controller_sha"]),
            patch.dict(
                c.os.environ,
                {
                    "GITHUB_RUN_ID": "5678",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "GITHUB_EVENT_NAME": "workflow_run",
                    "GITHUB_EVENT_PATH": str(event_file),
                    "GITHUB_WORKFLOW_REF": f"{provider.REPOSITORY}/.github/workflows/runpod-transfer-cleanup.yml@refs/heads/main",
                },
            ),
            patch.object(c.time, "time", return_value=time.time() + 20),
        ):
            return transfer.finalize(
                self.out, run_id="1234", controller_sha=self.evidence["controller_sha"]
            )

    def test_full_controller_real_verifier_cleanup_and_independent_acceptance(self):
        self.execute_mock_lifecycle()
        pending = cross_gpu.read(self.out / "acceptance.json")
        self.assertEqual(pending["status"], "artifact_verified_cleanup_pending")
        self.assertFalse(pending["paid_execution_accepted"])
        independent = cross_gpu.read(self.out / "cleanup.json")
        independent["checked_epoch"] += 10
        independent["cost"] = "unverified_no_local_intent"
        accepted = self.final_check(independent)
        self.assertTrue(accepted["paid_execution_accepted"])
        self.assertEqual(
            (accepted["studies"], accepted["search_attempts"], accepted["paired_workers"]),
            (16, 288, 96),
        )
        self.assertGreater(accepted["reconciliation"]["project_estimated_total_usd"], 0.80)
        self.assertGreaterEqual(accepted["reconciliation"]["elapsed_billing_bound_s"], 10)

    def test_copied_original_cleanup_rejected_even_with_later_timestamp(self):
        self.execute_mock_lifecycle()
        receipt = cross_gpu.read(self.out / "cleanup.json")
        receipt["checked_epoch"] += 10
        with self.assertRaisesRegex(ValueError, "observer|cleanup evidence"):
            self.final_check(receipt, preserve_observer=True)

    def test_acceptance_requires_completed_original_workflow_metadata(self):
        self.execute_mock_lifecycle()
        for change in (
            {"id": 9090},
            {"run_attempt": 2},
            {"head_sha": "0" * 40},
            {"head_repository": {"full_name": "other/project"}},
            {"path": "other.yml"},
            {"conclusion": "cancelled"},
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "workflow metadata"),
            ):
                self.final_check(event_changes=change)
        receipt = cross_gpu.read(self.out / "cleanup.json")
        receipt.update(
            checked_epoch=time.time() + 1, observer_run_id="5678", consecutive_absent_checks=3
        )
        with self.assertRaisesRegex(ValueError, "cleanup evidence"):
            self.final_check(receipt, preserve_observer=True)

    def test_recovery_without_intent_waits_for_late_owned_pod(self):
        api = Mock()
        pod = {
            "id": "late123",
            "mounts": [],
            "name": c.TRANSFER.authorization + "-1234",
            "env": {
                c.OWNER: provider.REPOSITORY,
                "FAAC_RUN_ID": "1234",
                "FAAC_AUTHORIZATION": c.TRANSFER.authorization,
                "FAAC_RATE": "invalid",
            },
        }
        # Seven absences, then two inventories seeing the Pod while deletion settles.
        api.call.return_value = pod
        api.listing.side_effect = [[]] * 7 + [[pod]] * 2 + [[]] * 8
        with patch.object(c.time, "sleep"):
            c.cleanup(api, suite="transfer")
        self.assertEqual(api.listing.call_count, 17)
        self.assertIn(unittest.mock.call("/pods/late123", "DELETE"), api.call.call_args_list)
        self.assertEqual(cross_gpu.read(self.out / "cleanup.json")["consecutive_absent_checks"], 8)
        self.assertEqual(cross_gpu.read(self.out / "cleanup.json")["status"], "verified_absent")

    def test_recovery_checks_live_details_before_deletion(self):
        api = Mock()
        pod = {
            "id": "pod1",
            "name": c.TRANSFER.authorization + "-1234",
            "env": {
                c.OWNER: provider.REPOSITORY,
                "FAAC_AUTHORIZATION": c.TRANSFER.authorization,
                "FAAC_RUN_ID": "1234",
                "FAAC_STARTED": "1",
                "FAAC_RATE": "nan",
            },
        }
        for changed in (
            {},
            {"mounts": None},
            {"mounts": ""},
            {"mounts": False},
            {"mounts": {"workspace": "persistent"}},
            {"mounts": [{"id": "persistent"}]},
            {"mounts": [], "id": "other"},
            {"mounts": [], "env": {}},
        ):
            with self.subTest(changed=changed):
                api.listing.return_value = [pod]
                api.call.return_value = {**pod, **changed}
                with self.assertRaisesRegex(RuntimeError, "persistent mounts"):
                    c.cleanup(api, suite="transfer")
                self.assertTrue(all("DELETE" not in call.args for call in api.call.call_args_list))
        api.listing.side_effect = [[pod]] + [[]] * 8
        api.call.return_value = {**pod, "mounts": []}
        with patch.object(c.time, "sleep"):
            c.cleanup(api, suite="transfer")
        self.assertIn(unittest.mock.call("/pods/pod1", "DELETE"), api.call.call_args_list)
        self.assertEqual(
            cross_gpu.read(self.out / "cleanup.json")["cost"], "unverified_no_local_intent"
        )

    def test_cleanup_handles_empty_mount_maps_and_rejects_inventory_conflicts(self):
        api = Mock()
        pod = {
            "id": "mapped1",
            "name": c.TRANSFER.authorization + "-1234",
            "mounts": {},
            "env": {
                c.OWNER: provider.REPOSITORY,
                "FAAC_AUTHORIZATION": c.TRANSFER.authorization,
                "FAAC_RUN_ID": "1234",
            },
        }
        api.call.return_value = pod
        for mounts in ({"workspace": "volume"}, ["persistent"], False, None, ""):
            with self.subTest(mounts=mounts):
                api.listing.return_value = [{**pod, "mounts": mounts}]
                with self.assertRaisesRegex(RuntimeError, "persistent mount"):
                    c.cleanup(api, suite="transfer")
                self.assertTrue(all("DELETE" not in call.args for call in api.call.call_args_list))
        api.listing.side_effect = [[pod]] + [[]] * 8
        with patch.object(c.time, "sleep"):
            c.cleanup(api, suite="transfer")
        api.call.assert_called_with("/pods/mapped1", "DELETE")
        result = cross_gpu.read(self.out / "cleanup.json")
        self.assertEqual(result["consecutive_absent_checks"], 8)
        self.assertEqual(result["status"], "verified_absent")

    def test_post_preflight_guard_stops_before_intent_or_create(self):
        api = Mock()
        with (
            patch.object(c, "preflight", return_value=self.evidence),
            patch.object(
                c, "authorization_guard", side_effect=[None, RuntimeError("main moved")]
            ) as guard,
            self.assertRaisesRegex(RuntimeError, "main moved"),
        ):
            c.launch(api, suite="transfer")
        self.assertEqual(guard.call_args.kwargs["work_seconds"], 7200)
        api.call.assert_not_called()
        self.assertFalse((self.out / "provision.json").exists())

    def test_remaining_alarm_and_result_reserve_before_create(self):
        handlers = {
            sig: c.signal.getsignal(sig)
            for sig in (c.signal.SIGTERM, c.signal.SIGINT, c.signal.SIGALRM)
        }
        for remaining in (181, 180):
            clock = [time.time()]

            def consume_time(name, value):
                if name == "provision.json":
                    clock[0] = value["deadline_epoch"] - remaining

            api = Mock()
            api.call.side_effect = c.Deadline("cancelled")
            with (
                patch.object(c, "preflight", return_value=self.evidence),
                patch.object(c, "authorization_guard"),
                patch.object(c, "save", side_effect=consume_time),
                patch.object(c.time, "time", side_effect=lambda: clock[0]),
                patch.object(c.signal, "setitimer") as timer,
                patch.object(c, "cleanup") as cleanup,
                patch("builtins.print"),
                self.assertRaises(c.Deadline),
            ):
                c.launch(api, suite="transfer")
            self.assertEqual(api.call.call_count, int(remaining > 180))
            if remaining > 180:
                self.assertEqual(timer.call_args_list[0].args, (c.signal.ITIMER_REAL, remaining))
            self.assertEqual(timer.call_args.args, (c.signal.ITIMER_REAL, 0))
            self.assertEqual(handlers, {sig: c.signal.getsignal(sig) for sig in handlers})
            cleanup.assert_called_once_with(api, suite="transfer")

    def test_corrupt_local_billing_does_not_block_owned_deletion_or_rewrite_intent(self):
        pod = {
            "id": "known1",
            "name": c.TRANSFER.authorization + "-1234",
            "mounts": [],
            "env": {
                c.OWNER: provider.REPOSITORY,
                "FAAC_AUTHORIZATION": c.TRANSFER.authorization,
                "FAAC_RUN_ID": "1234",
            },
        }
        intent = {"name": pod["name"], "run_id": "1234", "pod_id": pod["id"], "started_epoch": 1000}
        path = self.out / "provision.json"
        for extra in (
            {},
            {"cost": None},
            {"cost": {"gpu_hourly_usd": float("nan")}},
            {"cost": self.evidence["cost"], "started_epoch": float("nan")},
        ):
            with self.subTest(extra=extra):
                original = json.dumps({**intent, **extra}).encode()
                path.write_bytes(original)
                api = Mock()
                api.listing.side_effect = [[pod], [], [], []]
                api.call.return_value = pod
                with patch.object(c.time, "sleep"):
                    c.cleanup(api, suite="transfer")
                self.assertIn(unittest.mock.call("/pods/known1", "DELETE"), api.call.call_args_list)
                self.assertEqual(path.read_bytes(), original)
                receipt = cross_gpu.read(self.out / "cleanup.json")
                self.assertEqual(receipt["status"], "verified_absent")
                self.assertEqual(receipt["cost"], "unverified_invalid_local_intent")
                self.assertNotIn("estimated_total_usd", receipt)

    def test_bad_worker_binding_still_deletes_owned_pod(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.execute_mock_lifecycle({**self.result, "contract_sha256": "0" * 64})
        self.assertEqual(cross_gpu.read(self.out / "cleanup.json")["status"], "verified_absent")
        self.assertFalse((self.out / "acceptance.json").exists())

    def test_unknown_create_or_interrupt_never_retries_and_always_cleans_up(self):
        for exception in (RuntimeError("unknown create"), c.Deadline("cancelled")):
            api = Mock()
            api.call.side_effect = exception
            with (
                patch.object(c, "authorization_guard"),
                patch.object(c, "preflight", return_value=self.evidence),
                patch.object(c, "cleanup") as cleanup,
                patch("builtins.print"),
                self.assertRaises(type(exception)),
            ):
                c.launch(api, suite="transfer")
            self.assertEqual(api.call.call_count, 1)
            cleanup.assert_called_once_with(api, suite="transfer")

    def test_finalizer_rejects_tampering_and_clears_previous_success(self):
        self.execute_mock_lifecycle()
        self.final_check()
        mutations = (
            ("provision.json", "run_id", "5678"),
            ("provision.json", "controller_sha", "0" * 40),
            ("provision.json", "contract_sha256", "0" * 64),
            ("allocation.json", "gpu", "NVIDIA GeForce RTX 4090"),
            ("allocation.json", "observed_hourly_usd", 2),
            ("cleanup.json", "status", "unknown"),
            ("cleanup.json", "consecutive_absent_checks", 2),
            ("cleanup.json", "checked_epoch", 1),
            ("result.json", "source_archive_sha256", "0" * 64),
            ("acceptance.json", "status", "accepted"),
        )
        for filename, key, value in mutations:
            path = self.out / filename
            original = path.read_bytes()
            data = json.loads(original)
            data[key] = value
            write(path, data)
            try:
                with self.subTest(filename=filename, key=key), self.assertRaises(ValueError):
                    self.final_check()
                self.assertFalse(
                    cross_gpu.read(self.out / "recovery/transfer-acceptance.json")[
                        "paid_execution_accepted"
                    ]
                )
            finally:
                path.write_bytes(original)

    def test_independent_absence_must_follow_original_and_stay_within_cumulative_caps(self):
        self.execute_mock_lifecycle()
        original = cross_gpu.read(self.out / "cleanup.json")
        for change in (
            {"checked_epoch": original["checked_epoch"] - 10},
            {"name": "foreign"},
            {"checked_epoch": float("nan")},
        ):
            # NaN is deliberately written by stdlib JSON to test finite-number rejection.
            recovery = self.out / "recovery"
            recovery.mkdir(exist_ok=True)
            (recovery / "cleanup.json").write_text(json.dumps({**original, **change}))
            with (
                patch.object(c, "OUT", recovery),
                patch.object(c, "git", return_value=self.evidence["controller_sha"]),
                self.assertRaises(ValueError),
            ):
                transfer.finalize(
                    self.out, run_id="1234", controller_sha=self.evidence["controller_sha"]
                )
        state = cross_gpu.read(self.out / "provision.json")
        state["started_epoch"] -= 30000
        state["deadline_epoch"] -= 30000
        write(self.out / "provision.json", state)
        with self.assertRaisesRegex(ValueError, "cost or time"):
            self.final_check()


if __name__ == "__main__":
    unittest.main()
