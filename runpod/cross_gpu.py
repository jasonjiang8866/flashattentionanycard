"""Prepare and verify one cross-architecture pilot on CPU; never launch paid compute."""

import argparse
import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from bo_kernel_tuner.configs.search_spaces import Workload, search_space, validate_params
from bo_kernel_tuner.tuner.hardware import Hardware, prune_reason
from bo_kernel_tuner.tuner.worker import MEASUREMENT_PROTOCOL, PRECISION_POLICY
from runpod.launch import load_config, make_plan, sha256
from runpod.paid_smoke import MAX_RATE, quote
from runpod.provider import IMAGE
from runpod.verify_paid import ROOT, _verified_archive, verified_archive

SOURCE_SEED = 0
TOP_K = 3
RECORD = ROOT / "runpod/evidence/pilot-20261129-record.json"


def read(path):
    return json.loads(Path(path).read_text())


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def pinned(path, expected):
    if sha256(Path(path)) != expected:
        raise ValueError("Archive or contract SHA-256 differs from the trusted record")


def hardware(data):
    """Reject missing/unknown identity and malformed properties before checking transfer."""
    try:
        h = Hardware(**data)
    except (TypeError, KeyError) as exc:
        raise ValueError("Incomplete GPU hardware metadata") from exc
    if (
        not isinstance(h.name, str)
        or not h.name.strip()
        or not isinstance(h.uuid, str)
        or h.uuid.strip().lower() in {"", "unknown"}
        or not isinstance(h.capability, (list, tuple))
        or len(h.capability) != 2
        or any(type(x) is not int or x < 0 for x in h.capability)
        or h.capability[0] < 8
        or any(
            type(x) is not int or x <= 0
            for x in (
                h.sm_count,
                h.total_memory,
                h.shared_memory_per_block,
                h.max_threads_per_block,
                h.warp_size,
            )
        )
        or type(h.device) is not int
        or h.device < 0
        or h.max_threads_per_block < h.warp_size
    ):
        raise ValueError("Invalid GPU hardware identity/properties")
    return h


@contextmanager
def source_evidence(archive):
    record = read(RECORD)
    if record["status"] != "accepted" or not record["authorization_closed"]:
        raise ValueError("Source acceptance has not been reconciled")
    pinned(archive, record["archive"]["sha256"])
    with verified_archive(
        archive, suite="pilot", expected_gpu=record["original"]["allocation"]["gpu"]
    ) as (output, _):
        manifest = read(output / "manifest.json")
        if manifest != record["original"]["manifest"]:
            raise ValueError("Source manifest differs from the accepted record")
        hardware(manifest["hardware"])
        yield output, record


def reviewed_design(archive):
    from runpod.initialization_runner import DESIGN_SHA256
    from runpod.plan_initialization import FROZEN, build_plan

    pinned(FROZEN, DESIGN_SHA256)
    design = build_plan(archive)
    if encode(design) != FROZEN.read_bytes():
        raise ValueError("Source does not reproduce the frozen initialization plan")
    return design


def build_contract(output, record, *, target_gpu, target_capability, rate=MAX_RATE, design=None):
    manifest = read(output / "manifest.json")
    capability = list(target_capability)
    if (
        not isinstance(target_gpu, str)
        or not target_gpu.strip()
        or len(capability) != 2
        or any(type(x) is not int or x < 0 for x in capability)
        or capability[0] < 8
        or capability == manifest["hardware"]["capability"]
        or target_gpu == manifest["hardware"]["name"]
    ):
        raise ValueError("Declare a different target GPU model and compute capability")
    if design is not None:
        from runpod.initialization_runner import studies

        if (
            design["target_gpu"] != target_gpu
            or design["target_capability"] != capability
            or design["image"] != IMAGE
            or design["source_archive_sha256"] != record["archive"]["sha256"]
        ):
            raise ValueError("Initialization target, source or image changed")
        plan = studies(design, load_config("pilot"))
    else:
        plan = make_plan(load_config("pilot"), with_transfer=True)
    sources = {}
    for case in manifest["config"]["cases"]:
        path = output / "cases" / case["id"] / f"tpe-seed-{SOURCE_SEED}" / "result.json"
        result = read(path)
        if result["metadata"]["method"] != "tpe" or result["metadata"]["seed"] != SOURCE_SEED:
            raise ValueError("Source must use the predeclared TPE seed")
        sources[case["id"]] = {
            "sha256": sha256(path),
            "source_seed": SOURCE_SEED,
            "top_k": TOP_K,
        }
    pilot_cost = quote(rate, suite="pilot")
    cost = quote(rate, suite="transfer")
    ledger = record["reconciliation"]
    if (
        pilot_cost["prior_seconds"] != ledger["reserved_pilot_seconds"]
        or pilot_cost["prior_spend_reserve_usd"] != ledger["reserved_cumulative_usd"]
    ):
        raise ValueError("Planning ledger no longer matches the accepted source record")
    contract = {
        "schema_version": 1,
        "protocol": "cross_architecture_pilot_v1",
        "status": "prepared_not_run",
        "launch_authorized": False,
        "image": IMAGE,
        "source": {
            "archive_sha256": record["archive"]["sha256"],
            "hardware": manifest["hardware"],
            "source_revision": manifest["source_revision"],
            "run_url": record["run_url"],
            "incremental_estimate_usd": ledger["incremental_usd"],
            "intent_to_independent_absence_s": ledger["elapsed_billing_bound_s"],
        },
        "target": {"gpu": target_gpu, "capability": capability, "hardware_verified": False},
        "source_seed": SOURCE_SEED,
        "top_k": TOP_K,
        "sources": sources,
        "config": manifest["config"],
        "target_plan": plan,
        "counts": {
            "target_studies": len(plan),
            "target_search_attempts": sum(item["case"]["trials"] for item in plan),
            "target_confirmations": len(plan),
            "target_paired_workers": len(plan) * 6,
            "source_plus_target_studies": 12 + len(plan),
            "source_plus_target_search_attempts": 216
            + sum(item["case"]["trials"] for item in plan),
            "source_plus_target_paired_workers": 72 + len(plan) * 6,
            "target_worker_timeout_sum_s": (
                sum(item["case"]["trials"] for item in plan) + len(plan) * 6
            )
            * 60,
        },
        "budget": {
            "basis": "hypothetical_quote_not_live_price_or_new_authorization",
            "source_reused": True,
            "source_rerun_included": False,
            "project_cumulative_estimate": cost,
            "target_incremental_estimate_usd": cost["planned_total_usd"]
            - cost["prior_spend_reserve_usd"],
            "note": "Includes the source and prior project reserve; no automatic retry. A future paid controller must enforce fresh quote, authorization, deadlines and independent cleanup.",
        },
        "interpretation": [
            "Primary descriptive comparison: cold TPE / warm TPE frozen-winner confirmation median on the same target GPU, reported separately for each seed.",
            "All four target methods receive identical attempt budgets; queued candidates, failures, pruning and duplicates consume attempts.",
            "Source ranks only initialize target parameters; source latency observations are never imported.",
            "Fewer than three legal distinct source candidates is allowed and recorded; zero is rejected.",
            "Two target seeds and one source seed are exploratory; no cross-seed confidence interval or general transfer claim.",
            "Source cost and wall time are reported separately and included in project accounting, not amortized away.",
        ],
    }
    if design is not None:
        contract.update(
            design=design,
            protocol=design["protocol"],
            interpretation=[
                design["primary_comparison"],
                design["secondary_comparison"],
                "Each ratio uses independent held-out candidate medians. Below one favors the numerator.",
                "Summarize the six seed ratios separately by workload. No generalization beyond these cases.",
            ],
        )
    return contract


def prepare(archive, output, *, target_gpu, target_capability, rate=MAX_RATE):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Output already exists; refusing to overwrite")
    with source_evidence(archive) as (source, record):
        contract = build_contract(
            source, record, target_gpu=target_gpu, target_capability=target_capability, rate=rate
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary) / "prepared"
            stage.mkdir()
            for case in contract["sources"]:
                relative = Path("cases") / case / f"tpe-seed-{SOURCE_SEED}"
                destination = stage / "source" / relative
                destination.mkdir(parents=True)
                for name in ("result.json", "trials.csv", "study.sqlite3", "receipt.json"):
                    shutil.copyfile(source / relative / name, destination / name)
            (stage / "contract.json").write_bytes(encode(contract))
            stage.rename(output)
    return contract


def verify_target_study(item, result, candidates, provenance, versions):
    case = item["case"]
    warm = item["label"] in {"tpe_warm", "source_top3", "random_legal3"}
    meta = result["metadata"]
    expected = {
        "requested_budget": case["trials"],
        "time_budget_s": None,
        "trial_timeout_s": 60,
        "startup_trials": case["startup_trials"],
        "heuristic_smem": False,
        "precision_policy": PRECISION_POLICY,
        "protocol": "cold_compile_per_candidate;" + MEASUREMENT_PROTOCOL,
        "transfer": provenance if warm else None,
    }
    if (
        any(meta.get(k) != v for k, v in expected.items())
        or meta.get("environment", {}).get("versions") != versions
    ):
        raise ValueError("Target study protocol/transfer provenance mismatch")
    space = search_space(case["workload"]["kernel"], case["profile"])
    target_hardware = hardware(meta["hardware"])
    for trial in result["trials"]:
        if trial["state"] not in {"COMPLETE", "FAIL", "PRUNED"}:
            raise ValueError("Target trials must all be terminal")
        if not validate_params(trial["params"], space) or any(
            type(v) is not int for v in trial["params"].values()
        ):
            raise ValueError("Target trial parameters are outside the fixed domain")
        if trial["state"] == "COMPLETE" and prune_reason(
            target_hardware, case["workload"]["kernel"], trial["params"], case["workload"]["n"]
        ):
            raise ValueError("Successful target trial violates static hardware legality")
        rank = trial["number"]
        queued = warm and rank < len(candidates)
        if queued:
            if (
                type(trial["attrs"].get("warm_start_rank")) is not int
                or trial["attrs"]["warm_start_rank"] != rank
                or trial["params"] != candidates[rank]
            ):
                raise ValueError("Warm queue order/parameters differ from ranked source candidates")
        elif "warm_start_rank" in trial["attrs"]:
            raise ValueError("Unexpected warm rank on a cold or nonqueued target trial")


def pilot_comparisons(contract, reports):
    comparisons = []
    for case in contract["config"]["cases"]:
        for seed in contract["config"]["seeds"]:
            cold = reports[(case["id"], seed, "tpe")]
            warm = reports[(case["id"], seed, "tpe_warm")]
            cold_ms = cold["summary"]["candidate_median_ms"]
            warm_ms = warm["summary"]["candidate_median_ms"]
            comparisons.append(
                {
                    "case": case["id"],
                    "seed": seed,
                    "cold_confirmed_ms": cold_ms,
                    "warm_confirmed_ms": warm_ms,
                    "cold_over_warm_confirmed_ratio": cold_ms / warm_ms,
                    "warm_regressed": warm_ms > cold_ms,
                    "scope": "descriptive ratio of independent confirmation medians; not paired cold/warm CI",
                }
            )
    return comparisons


def verify_transfer(
    source_archive,
    target_archive,
    contract_path,
    *,
    contract_sha256,
    target_sha256,
    initialization=False,
):
    # Explicit expected hashes bind verification to the reviewed contract and retrieved artifact.
    pinned(contract_path, contract_sha256)
    contract = read(contract_path)
    pinned(target_archive, target_sha256)
    design = reviewed_design(source_archive) if initialization else None
    with source_evidence(source_archive) as (source, record):
        expected = build_contract(
            source,
            record,
            target_gpu=contract["target"]["gpu"],
            target_capability=contract["target"]["capability"],
            rate=contract["budget"]["project_cumulative_estimate"]["gpu_hourly_usd"],
            design=design,
        )
        if contract != expected:
            raise ValueError("Contract differs from the fixed reviewed pilot protocol")
        with _verified_archive(
            target_archive,
            suite="pilot",
            expected_gpu=contract["target"]["gpu"],
            transfer_sources=contract["sources"],
            design=design,
        ) as (target, counts):
            manifest = read(target / "manifest.json")
            target_hardware = hardware(manifest["hardware"])
            if (
                list(target_hardware.capability) != contract["target"]["capability"]
                or target_hardware.uuid == contract["source"]["hardware"]["uuid"]
                or manifest["versions"] != read(source / "manifest.json")["versions"]
            ):
                raise ValueError(
                    "Target architecture/UUID/software does not match the cross-GPU contract"
                )
            from bo_kernel_tuner.tuner.transfer import load_warm_start

            queues = {}
            for case in contract["config"]["cases"]:
                workload = Workload(**case["workload"])
                queues[case["id"]] = load_warm_start(
                    source / "cases" / case["id"] / f"tpe-seed-{SOURCE_SEED}" / "result.json",
                    workload,
                    search_space(workload.kernel, case["profile"]),
                    TOP_K,
                    target_hardware,
                    lambda params, w=workload: prune_reason(target_hardware, w.kernel, params, w.n),
                )
            trials, reports, diagnostics = [], {}, {}
            if initialization:
                from runpod.initialization_analysis import comparisons as compare_initialization
                from runpod.initialization_analysis import coverage
                from runpod.initialization_runner import initialization as queue_for_arm

                if manifest["versions"]["optuna"] != design["optuna"]:
                    raise ValueError("Unexpected Optuna version")
            for item in contract["target_plan"]:
                result = read(target / item["path"] / "result.json")
                if initialization:
                    candidates, provenance = queue_for_arm(item, queues, target_hardware)
                    diagnostics[item["path"]] = coverage(result["trials"])
                else:
                    candidates, provenance = queues[item["case"]["id"]]
                verify_target_study(item, result, candidates, provenance, manifest["versions"])
                trials.extend(result["trials"])
                reports[(item["case"]["id"], item["seed"], item["label"])] = read(
                    target / "confirmations" / item["path"] / "confirmation.json"
                )
            return {
                "schema_version": 1,
                "status": "artifact_evidence_verified",
                "paid_execution_accepted": False,
                "lifecycle_and_actual_cost": "not_verified_by_archive_checker",
                "contract_sha256": contract_sha256,
                "source_archive_sha256": contract["source"]["archive_sha256"],
                "target_archive_sha256": target_sha256,
                "source_hardware": contract["source"]["hardware"],
                "target_hardware": manifest["hardware"],
                "studies": len(contract["target_plan"]),
                "search_attempts": len(trials),
                **counts,
                "trial_states": {
                    state: sum(t["state"] == state for t in trials)
                    for state in ("COMPLETE", "FAIL", "PRUNED")
                },
                **(
                    {
                        **compare_initialization(design, reports),
                        "protocol": design["protocol"],
                        "design_sha256": manifest["design_sha256"],
                        "versions": manifest["versions"],
                        "queued_attempts": sum("warm_start_rank" in t["attrs"] for t in trials),
                        "diagnostics": diagnostics,
                    }
                    if initialization
                    else {
                        "enqueued_by_case": {case: len(queue[0]) for case, queue in queues.items()},
                        "comparisons": pilot_comparisons(contract, reports),
                    }
                ),
                "budget_plan": contract["budget"],
                "interpretation": contract["interpretation"],
            }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prepare_parser = commands.add_parser("prepare", help="Verify source and write a CPU-only plan")
    prepare_parser.add_argument("source_archive", type=Path)
    prepare_parser.add_argument("--target-gpu", required=True)
    prepare_parser.add_argument("--target-capability", type=int, nargs=2, required=True)
    prepare_parser.add_argument("--hypothetical-gpu-rate", type=float, default=MAX_RATE)
    prepare_parser.add_argument("--output", type=Path, required=True)
    verify_parser = commands.add_parser(
        "verify", help="Verify source/target evidence, not billing or cleanup"
    )
    verify_parser.add_argument("source_archive", type=Path)
    verify_parser.add_argument("target_archive", type=Path)
    verify_parser.add_argument("--contract", type=Path, required=True)
    verify_parser.add_argument("--contract-sha256", required=True)
    verify_parser.add_argument("--target-sha256", required=True)
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        contract = prepare(
            args.source_archive,
            args.output,
            target_gpu=args.target_gpu,
            target_capability=args.target_capability,
            rate=args.hypothetical_gpu_rate,
        )
        print(
            json.dumps(
                {
                    "contract_sha256": hashlib.sha256(encode(contract)).hexdigest(),
                    **contract["counts"],
                    "launch_authorized": False,
                }
            )
        )
    else:
        print(
            encode(
                verify_transfer(
                    args.source_archive,
                    args.target_archive,
                    args.contract,
                    contract_sha256=args.contract_sha256,
                    target_sha256=args.target_sha256,
                )
            ).decode(),
            end="",
        )


if __name__ == "__main__":
    main()
