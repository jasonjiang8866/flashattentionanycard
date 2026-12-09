"""Synthetic CPU source/target fixtures, never real cross-GPU performance evidence."""

import copy
import csv
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bo_kernel_tuner.configs.search_spaces import grid_configs
from bo_kernel_tuner.tuner.hardware import Hardware
from runpod import cross_gpu as c
from runpod import diagnose_transfer
from runpod.tests import test_m1_verification as fixtures
from runpod.tests.test_m1_verification import sha, timing, write
from runpod.verify_paid import verify_archive

SOURCE_HW = Hardware(
    "SYNTHETIC-SOURCE", (8, 9), 128, 24 * 1024**3, 101376, uuid="source-test"
).to_dict()
TARGET_HW = Hardware(
    "SYNTHETIC-TARGET", (12, 0), 170, 32 * 1024**3, 101376, uuid="target-test"
).to_dict()


@unittest.skipUnless(importlib.util.find_spec("optuna"), "Cross-GPU verification requires Optuna")
class CrossGPUArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.source = self.fixture(SOURCE_HW)
        for item in self.source.plan:
            result = c.read(self.source.output / item["path"] / "result.json")
            params = list(grid_configs(result["metadata"]["search_space"]))[:3]
            for trial in result["trials"]:
                trial["params"] = params[trial["number"] % 3]
            self.save(self.source, item, result)
        self.source_archive = self.source.archive()
        record = c.read(c.RECORD)
        record["archive"]["sha256"] = sha(self.source_archive)
        record["original"]["manifest"] = c.read(self.source.output / "manifest.json")
        record["original"]["allocation"]["gpu"] = SOURCE_HW["name"]
        path = self.out / "synthetic-record.json"
        write(path, record)
        patcher = patch.object(c, "RECORD", path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.prepared = self.out / "prepared"
        self.contract = c.prepare(
            self.source_archive,
            self.prepared,
            target_gpu=TARGET_HW["name"],
            target_capability=TARGET_HW["capability"],
        )
        self.target = self.fixture(TARGET_HW, transfer=True)
        manifest = c.read(self.target.output / "manifest.json")
        manifest["sources"] = self.contract["sources"]
        write(self.target.output / "manifest.json", manifest)
        from bo_kernel_tuner.configs.search_spaces import Workload, search_space
        from bo_kernel_tuner.tuner.hardware import prune_reason
        from bo_kernel_tuner.tuner.transfer import load_warm_start

        self.queues = {}
        for case in self.target.config["cases"]:
            w = Workload(**case["workload"])
            self.queues[case["id"]] = load_warm_start(
                self.source.output / "cases" / case["id"] / "tpe-seed-0/result.json",
                w,
                search_space(w.kernel, case["profile"]),
                3,
                Hardware(**TARGET_HW),
                lambda p, w=w: prune_reason(Hardware(**TARGET_HW), w.kernel, p, w.n),
            )
        for item in self.target.plan:
            result = c.read(self.target.output / item["path"] / "result.json")
            queue, provenance = self.queues[item["case"]["id"]]
            for trial in result["trials"]:
                trial["attrs"]["elapsed_s"] = 3.0 * (trial["number"] + 1)
            warm = item["label"] == "tpe_warm"
            result["metadata"].update(
                requested_budget=item["case"]["trials"],
                time_budget_s=None,
                trial_timeout_s=60,
                startup_trials=item["case"]["startup_trials"],
                heuristic_smem=False,
                transfer=provenance if warm else None,
            )
            if warm:
                for rank, params in enumerate(queue):
                    result["trials"][rank]["params"] = params
                    result["trials"][rank]["attrs"]["warm_start_rank"] = rank
            self.save(self.target, item, result)

    def fixture(self, hardware, transfer=False):
        f = fixtures.ArchiveTests()
        f.suite, f.hardware_data, f.with_transfer = "pilot", hardware, transfer
        f.setUp()
        self.addCleanup(f.doCleanups)
        return f

    def save(self, f, item, result):
        folder = f.output / item["path"]
        complete = [t for t in result["trials"] if t["state"] == "COMPLETE"]
        result["best"] = min(complete, key=lambda t: t["value"])
        result["successful_evaluations"] = len(complete)
        write(folder / "result.json", result)
        write(
            folder / "receipt.json",
            {name: sha(folder / name) for name in ("result.json", "trials.csv", "study.sqlite3")},
        )
        confirmation = f.output / "confirmations" / item["path"]
        (confirmation / "source-result.json").write_bytes((folder / "result.json").read_bytes())
        report = c.read(confirmation / "confirmation.json")
        report.update(
            source_sha256=sha(folder / "result.json"),
            selected_params=result["best"]["params"],
            search_best_ms=result["best"]["value"],
        )
        write(confirmation / "confirmation.json", report)
        f.receipt(confirmation)

    def verify(self):
        archive = self.target.archive()
        contract = self.prepared / "contract.json"
        return c.verify_transfer(
            self.source_archive,
            archive,
            contract,
            contract_sha256=sha(contract),
            target_sha256=sha(archive),
        )

    def study(self, label="tpe_warm"):
        item = next(item for item in self.target.plan if item["label"] == label)
        return item, c.read(self.target.output / item["path"] / "result.json")

    def baseline(self):
        rows = []
        for item in self.target.plan:
            report = c.read(
                self.target.output / "confirmations" / item["path"] / "confirmation.json"
            )
            rows.append(
                {
                    "case": item["case"]["id"],
                    "method": item["label"],
                    "seed": item["seed"],
                    "baseline": report["baseline"],
                    "search_best_ms": report["search_best_ms"],
                    **{k: v for k, v in report["summary"].items() if k != "paired_speedups"},
                }
            )
        with (self.target.output / "baseline-summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def change_target_identity(self, *, hardware=None, versions=None):
        manifest_path = self.target.output / "manifest.json"
        manifest = c.read(manifest_path)
        hardware = hardware or manifest["hardware"]
        versions = versions or manifest["versions"]
        manifest.update(hardware=hardware, versions=versions)
        write(manifest_path, manifest)
        for item in self.target.plan:
            result = c.read(self.target.output / item["path"] / "result.json")
            result["metadata"]["hardware"] = hardware
            result["metadata"]["environment"]["versions"] = versions
            self.save(self.target, item, result)
            folder = self.target.output / "confirmations" / item["path"]
            report = c.read(folder / "confirmation.json")
            report["hardware"] = hardware
            report["environment"]["versions"] = versions
            for pair in report["pairs"]:
                pair["hardware"] = hardware
            write(folder / "confirmation.json", report)
            self.target.receipt(folder)

    def test_diagnostics_cli_reads_the_pinned_contract_and_both_archives(self):
        target = self.target.archive()
        contract = self.prepared / "contract.json"
        artifact = self.out / "original.zip"
        with zipfile.ZipFile(artifact, "w") as archive:
            archive.write(self.source_archive, "source/pilot.tar.gz")
            archive.write(target, "transfer.tar.gz")
            archive.write(contract, "transfer-contract.json")
        receipt = {
            "contract_sha256": sha(contract),
            "source_archive_sha256": sha(self.source_archive),
            "target_archive_sha256": sha(target),
        }
        record = {
            "artifacts": {
                "result": {"sha256": sha(artifact), "size_bytes": artifact.stat().st_size}
            },
            "independent_acceptance": receipt,
        }
        record_path = self.out / "transfer-record.json"
        write(record_path, record)
        with patch.object(diagnose_transfer, "RECORD", record_path):
            with redirect_stdout(io.StringIO()) as output:
                diagnose_transfer.main([str(artifact)])
            rows = list(csv.DictReader(io.StringIO(output.getvalue())))
            self.assertEqual(len(rows), self.contract["counts"]["target_search_attempts"])
            self.assertEqual(sum(bool(r["confirmed_ms"]) for r in rows), 16)
            self.assertEqual(sum(bool(r["queue_rank"]) for r in rows), 12)
            with redirect_stdout(io.StringIO()) as output:
                diagnose_transfer.main([str(artifact), "--format", "markdown"])
            self.assertIn("Hits in warm seed 1", output.getvalue())
            receipt["target_archive_sha256"] = "0" * 64
            write(record_path, record)
            with self.assertRaisesRegex(ValueError, "target: SHA-256"):
                diagnose_transfer.diagnose(artifact)

    def test_cross_gpu_identity_rejected_even_when_all_internal_bindings_match(self):
        original = {p: p.read_bytes() for p in self.target.output.rglob("*") if p.is_file()}
        for change in (
            {"hardware": {**TARGET_HW, "capability": SOURCE_HW["capability"]}},
            {"hardware": {**TARGET_HW, "uuid": SOURCE_HW["uuid"]}},
            {"versions": {"torch": "2.9.0+cu128", "triton": "3.5.0", "optuna": "wrong"}},
        ):
            with self.subTest(change=change):
                for path, data in original.items():
                    path.write_bytes(data)
                self.change_target_identity(**change)
                with self.assertRaisesRegex(ValueError, "architecture/UUID/software"):
                    self.verify()

    def test_target_legality_can_reduce_queue_but_cannot_leave_zero_candidates(self):
        constrained = {**TARGET_HW, "max_threads_per_block": 128}
        self.change_target_identity(hardware=constrained)
        from bo_kernel_tuner.configs.search_spaces import Workload, search_space
        from bo_kernel_tuner.tuner.hardware import prune_reason
        from bo_kernel_tuner.tuner.transfer import load_warm_start

        for item in self.target.plan:
            if item["label"] != "tpe_warm":
                continue
            case = item["case"]
            w = Workload(**case["workload"])
            queue, provenance = load_warm_start(
                self.source.output / "cases" / case["id"] / "tpe-seed-0/result.json",
                w,
                search_space(w.kernel, case["profile"]),
                3,
                Hardware(**constrained),
                lambda p: prune_reason(Hardware(**constrained), w.kernel, p, w.n),
            )
            result = c.read(self.target.output / item["path"] / "result.json")
            result["metadata"]["transfer"] = provenance
            for trial in result["trials"]:
                trial["attrs"].pop("warm_start_rank", None)
                trial["params"] = queue[0]
            for rank, params in enumerate(queue):
                result["trials"][rank]["params"] = params
                result["trials"][rank]["attrs"]["warm_start_rank"] = rank
            self.save(self.target, item, result)
        report = self.verify()
        self.assertEqual(report["enqueued_by_case"]["rmsnorm_fp16"], 1)
        self.change_target_identity(hardware={**TARGET_HW, "max_threads_per_block": 32})
        with self.assertRaisesRegex(ValueError, "No legal source"):
            self.verify()

    def test_full_transfer_has_equal_budgets_and_explicit_acceptance_boundary(self):
        report = self.verify()
        self.assertEqual(
            (report["studies"], report["search_attempts"], report["paired_workers"]), (16, 288, 96)
        )
        self.assertEqual(report["enqueued_by_case"], {"gemm_fp16": 3, "rmsnorm_fp16": 3})
        self.assertEqual(report["trial_states"], {"COMPLETE": 288, "FAIL": 0, "PRUNED": 0})
        self.assertEqual(report["status"], "artifact_evidence_verified")
        self.assertFalse(report["paid_execution_accepted"])
        self.assertFalse(self.contract["launch_authorized"])
        self.assertEqual(self.contract["counts"]["source_plus_target_search_attempts"], 504)
        self.assertEqual(self.contract["counts"]["source_plus_target_paired_workers"], 168)
        self.assertEqual(
            self.contract["budget"]["project_cumulative_estimate"]["prior_seconds"], 1530
        )
        self.assertEqual(len(report["comparisons"]), 4)
        with self.assertRaisesRegex(RuntimeError, "study plan"):
            verify_archive(self.target.archive(), suite="pilot")

    def test_rehashed_warm_queue_and_provenance_tampering_rejected(self):
        item, original = self.study()
        mutations = [
            lambda r: r["metadata"]["transfer"].update(source_sha256="0" * 64),
            lambda r: r["metadata"]["transfer"].update(enqueued=2),
            lambda r: r["trials"][0]["attrs"].update(warm_start_rank=1),
            lambda r: r["trials"][0]["attrs"].update(warm_start_rank=False),
            lambda r: r["trials"][0].update(params=r["trials"][1]["params"]),
            lambda r: r["trials"][3]["attrs"].update(warm_start_rank=3),
            lambda r: r["metadata"].update(startup_trials=1),
            lambda r: r["metadata"].update(heuristic_smem=True),
        ]
        for change in mutations:
            with self.subTest(change=mutations.index(change)):
                result = copy.deepcopy(original)
                change(result)
                self.save(self.target, item, result)
                with self.assertRaises((RuntimeError, ValueError)):
                    self.verify()

    def test_cold_study_cannot_hide_warm_parameters(self):
        item, result = self.study("tpe")
        result["trials"][0]["attrs"]["warm_start_rank"] = 0
        self.save(self.target, item, result)
        with self.assertRaisesRegex(ValueError, "Unexpected warm rank"):
            self.verify()

    def test_failed_and_pruned_attempts_and_negative_transfer_are_preserved(self):
        item, result = self.study()
        for trial, state in zip(result["trials"][-2:], ("FAIL", "PRUNED")):
            trial.update(state=state, value=None)
        self.save(self.target, item, result)
        folder = self.target.output / "confirmations" / item["path"]
        report = c.read(folder / "confirmation.json")
        for pair in report["pairs"]:
            pair["candidate"] = timing("triton", "fp16", 3.0, 15)
        report["summary"] = self.target.c.summarize(report["pairs"])
        write(folder / "confirmation.json", report)
        (folder / "pairs.csv").write_text(self.target.c.pairs_csv(report["pairs"]))
        self.target.receipt(folder)
        self.baseline()
        checked = self.verify()
        self.assertEqual(checked["trial_states"], {"COMPLETE": 286, "FAIL": 1, "PRUNED": 1})
        comparison = next(
            r
            for r in checked["comparisons"]
            if r["case"] == item["case"]["id"] and r["seed"] == item["seed"]
        )
        self.assertTrue(comparison["warm_regressed"])
        self.assertEqual(comparison["cold_over_warm_confirmed_ratio"], 2 / 3)

    def test_manifest_source_substitution_and_short_target_are_rejected(self):
        path = self.target.output / "manifest.json"
        original = path.read_bytes()
        manifest = c.read(path)
        manifest["sources"]["gemm_fp16"]["source_seed"] = 1
        write(path, manifest)
        with self.assertRaisesRegex(RuntimeError, "provenance"):
            self.verify()
        path.write_bytes(original)
        item, result = self.study()
        result["trials"].pop()
        result["attempts"] -= 1
        self.save(self.target, item, result)
        with self.assertRaisesRegex(RuntimeError, "equal attempt budget"):
            self.verify()

    def test_contract_cannot_relax_protocol_even_if_rehashed(self):
        path = self.prepared / "contract.json"
        contract = c.read(path)
        contract["top_k"] = 5
        write(path, contract)
        with self.assertRaisesRegex(ValueError, "fixed reviewed"):
            self.verify()

    def test_sha_mismatch_rejected_and_prepare_never_overwrites(self):
        contract = self.prepared / "contract.json"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            c.verify_transfer(
                self.source_archive,
                self.target.archive(),
                contract,
                contract_sha256="0" * 64,
                target_sha256="0" * 64,
            )
        with self.assertRaisesRegex(ValueError, "already exists"):
            c.prepare(
                self.source_archive,
                self.prepared,
                target_gpu=TARGET_HW["name"],
                target_capability=[12, 0],
            )
        invalid = self.out / "invalid.tar.gz"
        invalid.write_bytes(b"not an archive")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            c.prepare(
                invalid, self.out / "bad", target_gpu=TARGET_HW["name"], target_capability=[12, 0]
            )
        self.assertFalse((self.out / "bad").exists())

    def test_preparation_is_deterministic_and_preserves_source_receipts(self):
        second = self.out / "second"
        with (
            patch("runpod.provider.request", side_effect=AssertionError("network forbidden")),
            redirect_stdout(io.StringIO()) as out,
        ):
            c.main(
                [
                    "prepare",
                    str(self.source_archive),
                    "--target-gpu",
                    TARGET_HW["name"],
                    "--target-capability",
                    "12",
                    "0",
                    "--output",
                    str(second),
                ]
            )
        self.assertFalse(json.loads(out.getvalue())["launch_authorized"])
        for path in self.prepared.rglob("*"):
            if path.is_file():
                relative = path.relative_to(self.prepared)
                self.assertEqual(path.read_bytes(), (second / relative).read_bytes())
        for case in self.contract["sources"]:
            path = Path("cases") / case / "tpe-seed-0/result.json"
            self.assertEqual(
                (second / "source" / path).read_bytes(), (self.source.output / path).read_bytes()
            )
        for cap, name in (([8, 9], TARGET_HW["name"]), ([12, 0], SOURCE_HW["name"])):
            with self.assertRaisesRegex(ValueError, "different target"):
                c.prepare(
                    self.source_archive,
                    self.out / "invalid",
                    target_gpu=name,
                    target_capability=cap,
                )
        for rate in (float("nan"), float("inf"), -1, 0, True, 1.51):
            with self.assertRaises(ValueError):
                c.prepare(
                    self.source_archive,
                    self.out / "invalid",
                    target_gpu=TARGET_HW["name"],
                    target_capability=[12, 0],
                    rate=rate,
                )


class HardwareIdentityTests(unittest.TestCase):
    def test_reject_unknown_identity_and_invalid_properties(self):
        for update in (
            {"uuid": "unknown"},
            {"uuid": ""},
            {"capability": [True, 0]},
            {"sm_count": 0},
            {"device": -1},
            {"total_memory": float("inf")},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                c.hardware({**TARGET_HW, **update})
        self.assertEqual(c.hardware(TARGET_HW).to_dict(), TARGET_HW)


if __name__ == "__main__":
    unittest.main()
