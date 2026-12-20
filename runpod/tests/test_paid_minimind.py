"""MiniMind controller regression with synthetic timings and a local provider double."""

import hashlib
import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from bo_kernel_tuner.tuner.worker import sample_statistics
from examples.minimind_summary import order_summary
from examples.minimind_trace import summarize_trace
from runpod import minimind_trace_check as checks
from runpod import minimind_worker, provider
from runpod import paid_minimind as mini
from runpod import paid_smoke as controller
from runpod.paid_policy import MINIMIND, MINIMIND_TRACE
from runpod.tests.image_fixture import historical_checkout


def synthetic_trace(label, graph, kernels, folder):
    def event(cat, name):
        return {"cat": cat, "name": name, "ph": "X", "pid": 1, "tid": 1, "ts": 1, "dur": 2}

    trace = {
        "traceEvents": [
            event("user_annotation", label),
            event("python_function", "caller"),
            event("cuda_runtime", "cudaGraphLaunch" if graph else "cudaLaunchKernel"),
            event("kernel", "gemm"),
            *[event("kernel", "_rmsnorm") for _ in range(kernels)],
        ]
    }
    path = folder / f"{label}.json"
    path.write_text(json.dumps(trace))
    summary = summarize_trace(trace, label, graph=graph, triton_kernels=kernels)
    return {"file": path.name, "sha256": mini.sha256(path), **summary}


def synthetic_pair(tokens=None):
    result = {
        "native": sample_statistics([1.0] * 30),
        "triton": sample_statistics([2.0] * 30),
        "speedup": 0.5,
        "latency_change_pct": 100,
    }
    if tokens:
        result["native"]["tokens_per_second"] = tokens * 1000
        result["triton"]["tokens_per_second"] = tokens * 500
        result["tokens_per_second_change_pct"] = -50
    return result


def fake_result(evidence):
    names = [
        f"model.layers.{i}.{attr}"
        for i in range(8)
        for attr in ("input_layernorm", "post_attention_layernorm")
    ]
    layer = {"passed": True, "atol": 0.002, "rtol": 0.002, "max_abs": 0.0, "mean_abs": 0.0}
    report = {
        "faanycard_revision": evidence["controller_sha"],
        "backend": "triton",
        "device": "cuda",
        "minimind_revision": "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98",
        "weights": {
            "source": "jingyaogong/minimind-3-pytorch/full_sft_768.pth",
            "revision": "edba70ec15e06bc4280fbb96ac3383d73a7eab91",
            "sha256": mini.WEIGHTS_SHA,
        },
        "parameters": 63912192,
        "cuda_status": "passed",
        "passed": True,
        "use_cache": False,
        "hardware": {
            "name": mini.TARGET,
            "capability": [8, 9],
            "uuid": "synthetic",
            "driver_version": "test",
        },
        "dtype": "torch.float16",
        "batch": 1,
        "input_seed": 42,
        "replaced_norms": 16,
        "logits_to_keep": 0,
        "eps": dict.fromkeys(names, 1e-6),
        "kernel_params": {"ROWS_PER_CTA": 4, "BLOCK": 1024, "num_warps": 4},
        "torch": "2.9.0+cu128",
        "triton": "3.5.0",
        "cuda": "12.8",
        "transformers": "4.57.6",
        "protocol": {
            "timer": "synchronized eager wall time, alternating AB/BA",
            "warmup_per_arm": 10,
            "repeats_per_arm": 30,
            "op_calls_per_sample": 32,
            "prefills_per_sample": 1,
        },
        "correctness": {
            str(s): {
                "passed": True,
                "logits_shape": [1, s, 6400],
                "calls_by_layer": dict.fromkeys(names, 1),
                "layers": dict.fromkeys(names, layer),
                "logits": {**layer, "atol": 0.05, "rtol": 0.01},
            }
            for s in (127, 128, 512)
        },
        "timings": {
            str(s): {
                "prefill": synthetic_pair(s),
                "rmsnorm": synthetic_pair(),
                "op_calls_including_warmup": 970,
                "prefill_calls_including_warmup": dict.fromkeys(names, 40),
            }
            for s in (128, 512)
        },
    }
    return {
        "report": report,
        "status": "accepted",
        "gpu_tests": 25,
        "run_id": "1234",
        "report_sha256": hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest(),
        "source_sha": provider.SOURCE,
        "controller_sha": evidence["controller_sha"],
        "config_sha256": evidence["config_sha256"],
    }


class MiniMindRecord(unittest.TestCase):
    def test_accepted_4090_samples_and_receipts(self):
        self.check_record("20261213", MINIMIND)

    def check_record(self, date, policy):
        path = controller.ROOT / f"runpod/evidence/minimind-{date}-record.json"
        record = json.loads(path.read_text())
        run_id = record["original_run_id"]
        marker = record["artifacts"]["marker"]
        self.assertTrue(record["authorization_closed"] and policy.closed)
        self.assertEqual(marker["name"], policy.marker)
        self.assertIn((run_id, marker["id"]), policy.reconciled_markers)
        receipt = record["independent_acceptance"]
        summary = mini.verify_result(record["inputs"], record["result"], run_id)
        self.assertEqual(receipt["status"], "accepted")
        self.assertEqual(receipt["run_id"], run_id)
        self.assertEqual(receipt["controller_sha"], record["inputs"]["controller_sha"])
        self.assertEqual(receipt["report_sha256"], summary["report_sha256"])
        self.assertEqual(receipt["speedups"], summary["speedups"])
        self.assertNotEqual(run_id, record["independent_run_id"])
        for key, observer in (
            ("original_cleanup", run_id),
            ("independent_cleanup", record["independent_run_id"]),
        ):
            check = receipt[key]
            self.assertEqual(check["origin_run_id"], run_id)
            self.assertEqual(check["observer_run_id"], observer)
            self.assertEqual(check["status"], "verified_absent")
            self.assertGreaterEqual(check["consecutive_absent_checks"], 8)
        elapsed = receipt["independent_cleanup"]["checked_epoch"] - record["started_epoch"]
        cost = record["cost"]
        rate = cost["gpu_hourly_usd"] + cost["disk_hourly_usd"]
        self.assertEqual(receipt["elapsed_seconds"], elapsed)
        self.assertAlmostEqual(receipt["incremental_estimate_usd"], elapsed * rate / 3600)
        return record

    def test_accepted_4090_graph_samples_and_trace_summaries(self):
        record = self.check_record("20261215", MINIMIND_TRACE)
        result = record["result"]
        report = result["report"]
        receipt = record["independent_acceptance"]["diagnostics"]
        self.assertEqual(result["archive"], receipt["archive"])
        diag = report["diagnostics"]
        checks.verify_checks(diag, report["eps"])
        files = set()
        for length, workloads in diag["measurements"].items():
            for workload, modes in checks.MODES.items():
                prefill = workload == "prefill"
                for mode in modes:
                    row = workloads[workload][mode]
                    wall = report["timings"][length][workload] if mode == "eager" else row["wall"]
                    ratio = mini.check_timings(wall, int(length) if prefill else None)
                    self.assertEqual(ratio, receipt["speedups"][length][f"{workload}_{mode}"])
                    self.assertEqual(order_summary(wall), row["wall_order"])
                    for clock in ("host_submit", "stream_span"):
                        mini.check_timings(row[clock])
                    for arm in ("native", "triton"):
                        trace = row["traces"][arm]
                        self.assertEqual(trace["file"], f"s{length}-{workload}-{mode}-{arm}.json")
                        files.add(trace["file"])
                        count = (16 if prefill else 32) if arm == "triton" else 0
                        self.assertEqual(trace["device"]["triton_rmsnorm_kernels"], count)
                        self.assertEqual(
                            trace["host"]["scalar_reads"], int(prefill and mode == "eager")
                        )
        self.assertEqual(len(files), 20)
        self.assertEqual(receipt["traces"], len(files))


class MiniMindValidation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "original"
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.head = controller.git("rev-parse", "HEAD")
        for p in (
            patch.object(controller, "OUT", self.out),
            patch.object(mini, "STAGE", self.stage),
            patch.dict(
                os.environ,
                {
                    "GITHUB_RUN_ID": "1234",
                    "GITHUB_REPOSITORY": provider.REPOSITORY,
                    "GITHUB_RUN_ATTEMPT": "1",
                    "GITHUB_REF": "refs/heads/main",
                    "CONFIRM_PAID": "true",
                    "GITHUB_EVENT_NAME": "workflow_dispatch",
                    "EXPECTED_SHA": self.head,
                    "GH_TOKEN": "test-only",
                },
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        for name in ("full_sft_768.pth", "model_minimind.py", "transformers-4.57.6-fake.whl"):
            (self.stage / name).write_bytes(b"synthetic")
        digest = hashlib.sha256(b"synthetic").hexdigest()
        with patch.object(mini, "MODEL_SHA", digest), patch.object(mini, "WEIGHTS_SHA", digest):
            mini.stage()
        self.evidence = {
            **mini.provenance(self.head),
            "gpu": mini.TARGET,
            "regions": ["TEST-1"],
            "status": "preflight_passed",
            "plan": mini.PLAN,
            "min_cuda_version": "12.8",
            "cost": controller.quote(1.5, suite="minimind"),
        }

    def test_reviewed_inputs_and_launch_code(self):
        code, env = mini.worker_payload(self.evidence)
        compile(code, "payload", "exec")
        self.assertLess(len(code), 64 * 1024)
        self.assertEqual(set(env), {"FAAC_PARTS"})
        parts = json.loads(env["FAAC_PARTS"])
        dest = self.root / "worker"
        mini_paths = mini.bound_parts(self.evidence)
        minimind_worker.unpack(parts, self.stage, dest, self.evidence["config_sha256"])
        self.assertEqual((dest / "model/model_minimind.py").read_bytes(), b"synthetic")
        mini_paths["part0"].write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            mini.worker_payload(self.evidence)
        with self.assertRaises(ValueError):
            mini.stage()

    @patch.dict(os.environ, {"FAAC_MINIMIND_TRACE": "1"})
    def test_trace_admission_and_staged_package(self):
        cost = controller.quote(1.5, suite="minimind")
        self.assertEqual((cost["approved_usd"], cost["approved_seconds"]), (1, 2400))
        self.assertLess(cost["planned_total_usd"], 0.76)
        self.assertEqual(cost["planned_total_seconds"], 1800)
        self.assertTrue(MINIMIND.closed)
        self.assertNotEqual(controller.policy("minimind").marker, MINIMIND.marker)
        with (
            patch.dict(os.environ, {"GITHUB_WORKFLOW_REF": "foreign"}),
            patch.object(controller, "MINIMIND_TRACE", replace(MINIMIND_TRACE, closed=False)),
            self.assertRaisesRegex(RuntimeError, "reviewed workflow"),
        ):
            controller.authorization_guard(suite="minimind")
        digest = hashlib.sha256(b"synthetic").hexdigest()
        with patch.object(mini, "MODEL_SHA", digest), patch.object(mini, "WEIGHTS_SHA", digest):
            mini.stage()
        evidence = mini.provenance(self.head)
        _, env = mini.worker_payload(evidence)
        self.assertEqual(env["FAAC_MINIMIND_TRACE"], "1")
        dest = self.root / "trace-worker"
        minimind_worker.unpack(evidence["parts"], self.stage, dest, evidence["config_sha256"])
        for name, expected in mini.trace_sources().items():
            self.assertEqual(mini.sha256(dest / "examples" / name), expected)
        with self.assertRaises(KeyError):
            mini.verify_execution(evidence, fake_result(evidence), "1234", self.root)

    def test_trace_archive_replay_and_tamper_rejection(self):
        result = fake_result(self.evidence)
        report = result["report"]
        names = report["eps"]
        exact = {"passed": True, "max_abs": 0, "mean_abs": 0, "atol": 0, "rtol": 0}
        gate = {
            "passed": True,
            "against_same_arm_eager": {
                f"{mode}_{arm}": exact
                for mode in ("static_eager", "graph_prefill", "graph_rmsnorm")
                for arm in ("native", "triton")
            },
            "triton_calls_at_capture": {
                "prefill": dict.fromkeys(names, 1),
                "rmsnorm": checks.counts(names, "rmsnorm", 32),
            },
        }
        measurements = {}
        report["diagnostics"] = {
            "checks": dict.fromkeys(("127", "128", "512"), gate),
            "protocol": {"profiler": "separate pass", "side_stream_warmup": 10},
            "measurements": measurements,
        }
        traces = self.root / "traces"
        traces.mkdir()
        for length in ("128", "512"):
            measurements[length] = {}
            for workload, modes in checks.MODES.items():
                prefill = workload == "prefill"
                units = 1 if prefill else 32
                rows = measurements[length][workload] = {}
                for mode in modes:
                    graph = mode == "graph"
                    n = {"eager": 40 if prefill else 970, "static_eager": 80, "graph": 0}[mode]
                    wall = report["timings"][length][workload]
                    rows[mode] = {
                        "units_per_sample": units,
                        "submissions_per_sample": 1 if graph else units,
                        "additional_python_adapter_calls": checks.counts(names, workload, n),
                        "replays_including_check_and_warmups": {"native": 81, "triton": 81},
                        "host_submit": synthetic_pair(),
                        "stream_span": synthetic_pair(),
                        "wall": wall,
                        "wall_order": order_summary(wall),
                        "traces": {},
                    }
                    for arm in ("native", "triton"):
                        label = f"s{length}-{workload}-{mode}-{arm}"
                        data = synthetic_trace(
                            label, graph, (16 if prefill else 32) if arm == "triton" else 0, traces
                        )
                        rows[mode]["traces"][arm] = data
        path = self.root / "minimind.tar.gz"
        result["archive"] = minimind_worker.archive_traces(self.root, path)
        verify = lambda: checks.verify_traces(result, path, mini.check_timings)
        self.assertEqual(verify()["traces"], 20)
        row = measurements["128"]["prefill"]["graph"]
        row["replays_including_check_and_warmups"]["triton"] -= 1
        with self.assertRaisesRegex(ValueError, "invocation"):
            verify()
        row["replays_including_check_and_warmups"]["triton"] += 1
        row["traces"]["native"]["device"]["kernel_sum_us"] += 1
        with self.assertRaisesRegex(ValueError, "timeline"):
            verify()
        row["traces"]["native"]["device"]["kernel_sum_us"] -= 1
        next(traces.iterdir()).unlink()
        result["archive"] = minimind_worker.archive_traces(self.root, path)
        with self.assertRaisesRegex(ValueError, "Missing profiler"):
            verify()

    def test_price_time_and_no_fallback(self):
        cost = self.evidence["cost"]
        self.assertEqual((cost["approved_usd"], cost["approved_seconds"]), (10, 60000))
        self.assertEqual((cost["work_seconds"], cost["cleanup_seconds"]), (1800, 600))
        self.assertLess(cost["planned_total_usd"], 2.4)
        api = Mock()
        api.listing.return_value = []
        for price, capacity in [(1.51, True), (0.8, False), (0.8, True)]:
            api.call.reset_mock()
            api.call.return_value = {
                "price": {"secure": price},
                "dataCenters": [{"id": "TEST-1", "availability": "HIGH"}] if capacity else [],
            }
            with historical_checkout(), patch.object(controller, "budget", return_value={}):
                if price > 1.5 or not capacity:
                    with self.assertRaisesRegex(RuntimeError, "No approved GPU"):
                        controller.preflight(api, suite="minimind")
                else:
                    self.assertEqual(
                        controller.preflight(api, suite="minimind")["gpu"], mini.TARGET
                    )
            self.assertEqual(api.call.call_count, 1)
            self.assertIn("RTX%204090", api.call.call_args.args[0])
            self.assertIn("minCudaVersion=12.8", api.call.call_args.args[0])

    def test_closed_grant_blocks_launch_before_any_network_access(self):
        self.assertTrue(MINIMIND.closed)
        self.assertEqual(MINIMIND.reconciled_markers, (("49107275541", 16673666386),))
        api = Mock()
        with patch.object(controller, "request") as request:
            for flag in ("0", "1"):
                with (
                    patch.dict(os.environ, {"FAAC_MINIMIND_TRACE": flag}),
                    self.assertRaisesRegex(RuntimeError, "authorization is closed"),
                ):
                    controller.launch(api, suite="minimind")
        request.assert_not_called()
        self.assertEqual(api.mock_calls, [])

    def test_consumed_grant_and_rerun_fail_before_create(self):
        prior = {"name": MINIMIND.marker, "id": 234, "workflow_run": {"id": 999}}
        self.enter_open_policy()
        with (
            patch.object(
                controller,
                "request",
                side_effect=[{"object": {"sha": self.head}}, {"artifacts": [prior]}],
            ),
            patch.object(controller.time, "time", return_value=MINIMIND.expires - 4000),
            self.assertRaisesRegex(RuntimeError, "already consumed"),
        ):
            controller.authorization_guard(suite="minimind")
        with patch.dict(os.environ, {"GITHUB_RUN_ATTEMPT": "2"}), self.assertRaises(RuntimeError):
            controller.authorization_guard(suite="minimind")

    def test_rehashed_bad_counts_error_or_timings_fail(self):
        for change in ("calls", "error", "slow", "samples", "throughput", "backend", "gpu"):
            result = fake_result(self.evidence)
            report = result["report"]
            timing = report["timings"]["128"]
            if change == "calls":
                timing["op_calls_including_warmup"] -= 1
            elif change == "error":
                report["correctness"]["127"]["logits"]["passed"] = False
            elif change == "slow":
                timing["prefill"]["speedup"] = 2
            elif change == "samples":
                timing["rmsnorm"]["native"]["samples_ms"].pop()
            elif change == "throughput":
                timing["prefill"]["native"]["tokens_per_second"] = 1
            elif change == "backend":
                report["backend"] = "cpu_reference"
            else:
                report["hardware"]["name"] = "RTX 5090"
            result["report_sha256"] = hashlib.sha256(
                json.dumps(report, sort_keys=True).encode()
            ).hexdigest()
            with self.subTest(change=change), self.assertRaises(ValueError):
                mini.verify_result(self.evidence, result, "1234")

    def enter_open_policy(self):
        # Replay the pre-acceptance state only inside the simulated lifecycle.
        grant = replace(MINIMIND, closed=False, reconciled_markers=())
        mock_policy = patch.object(controller, "MINIMIND", grant)
        mock_policy.start()
        self.addCleanup(mock_policy.stop)

    def test_one_create_and_accepted_slowdown_only_after_independent_cleanup(self):
        self.enter_open_policy()
        controller.save("preflight.json", self.evidence)
        api = Mock()
        pod = {}

        def call(path, method="GET", body=None):
            if method == "POST":
                self.assertEqual((body["gpu"]["id"], body["gpu"]["count"]), (mini.TARGET, 1))
                self.assertEqual(body["gpu"]["minCudaVersion"], "12.8")
                self.assertNotIn("GH_TOKEN", body["env"])
                self.assertNotIn("RUNPOD_API_KEY", body["env"])
                pod.update(**body, id="mock1", cost=1.5, dataCenterId="TEST-1")
            elif method == "DELETE":
                self.assertEqual(path, "/pods/mock1")
                pod.clear()
            return dict(pod)

        api.call.side_effect = call
        api.listing.side_effect = lambda *args: [dict(pod)] if pod else []
        start = MINIMIND.expires - 5000
        with (
            patch.object(controller, "authorization_guard"),
            patch.object(controller, "preflight", return_value=self.evidence),
            patch.object(controller, "request", return_value=fake_result(self.evidence)),
            patch.object(mini, "deliver_inputs"),
            patch.object(time, "sleep"),
            patch.object(time, "time", return_value=start),
            patch("builtins.print"),
        ):
            controller.launch(api, suite="minimind")
            self.assertFalse(pod)
            self.assertEqual(api.listing.call_count, 9)
            self.assertEqual(
                json.loads((self.out / "acceptance.json").read_text())["status"], "cleanup_pending"
            )
            controller.OUT = self.root / "recovery"
            with (
                patch.dict(
                    os.environ,
                    {"FAAC_CLEANUP_OBSERVER_RUN_ID": "9876", "FAAC_ORIGIN_RUN_ATTEMPT": "1"},
                ),
                patch.object(time, "time", return_value=start + 150),
            ):
                controller.cleanup(api, suite="minimind")
                with patch.dict(os.environ, {"GITHUB_RUN_ID": "9876"}):
                    mini.finalize(self.out, "1234", self.head)
            accepted = json.loads((controller.OUT / "minimind-acceptance.json").read_text())
            self.assertEqual(accepted["speedups"]["512"]["prefill_speedup"], 0.5)
            self.assertEqual(accepted["independent_cleanup"]["consecutive_absent_checks"], 8)
            with self.assertRaises(ValueError):
                mini.finalize(self.out, "1234", self.head)
