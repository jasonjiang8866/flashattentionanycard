import itertools
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from bo_kernel_tuner.configs.search_spaces import Workload, grid_configs, search_space
from bo_kernel_tuner.tuner.hardware import prune_reason
from runpod import plan_initialization as init


class InitializationPlanTests(unittest.TestCase):
    def test_frozen_schedule_has_balanced_orders_and_equal_budgets(self):
        plan = init.read(init.FROZEN)
        cases, blocks = plan["cases"], plan["blocks"]
        self.assertEqual(set(cases), {"gemm_fp16", "rmsnorm_fp16"})
        self.assertEqual(len(blocks), 12)
        self.assertEqual(set(init.SEEDS), set(range(2, 8)))
        self.assertFalse(plan["launch_authorized"])
        self.assertEqual(
            plan["counts"], {"studies": 36, "target_attempts": 648, "confirmation_pairs": 216}
        )
        self.assertEqual(plan["confirmation_pairs_per_study"], 6)
        hw = init.hardware(init.read(init.TARGET_RECORD)["manifest"]["hardware"])
        legal = {}
        for name, case in cases.items():
            workload = Workload(**case["workload"])
            space = search_space(workload.kernel, case["profile"])
            legal[name] = [
                p
                for p in grid_configs(space)
                if not prune_reason(hw, workload.kernel, p, workload.n)
            ]
            self.assertEqual(len(legal[name]), case["legal_configurations"])
            same_case = [b for b in blocks if b["case"] == name]
            self.assertEqual([b["seed"] for b in same_case], list(init.SEEDS))
            self.assertCountEqual(
                [tuple(b["arm_order"]) for b in same_case], itertools.permutations(init.ARMS)
            )
            for queue in [case["source_queue"]] + [b["random_queue"] for b in same_case]:
                self.assertEqual(len(queue), 3)
                self.assertEqual(len({json.dumps(p, sort_keys=True) for p in queue}), 3)
                self.assertTrue(all(p in legal[name] for p in queue))
        self.assertEqual(init.schedule(cases, legal), blocks)
        self.assertEqual(Counter(b["case"] for b in blocks[::2]), {name: 3 for name in cases})
        for b in blocks:
            expected = (24, 6) if b["case"] == "gemm_fp16" else (12, 3)
            c = cases[b["case"]]
            self.assertEqual((c["trials"], c["startup_trials"]), expected)

    def test_unrelated_archive_rejected_before_planning(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "pilot.tar.gz"
            archive.write_bytes(b"unrelated source")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                init.build_plan(archive)


if __name__ == "__main__":
    unittest.main()
