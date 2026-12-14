"""CPU replay and repeat diagnostics for the December 13 initialization study."""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
import zipfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from bo_kernel_tuner.configs.search_spaces import Workload, grid_configs, search_space
from bo_kernel_tuner.tuner.hardware import prune_reason
from runpod import cross_gpu, initialization_runner, launch
from runpod.initialization_analysis import coverage
from runpod.plan_initialization import EVIDENCE, FROZEN
from runpod.verify_paid import _verified_archive

RECORD = EVIDENCE / "initialization-20261213-record.json"
TRIALS = EVIDENCE / "initialization-20261213-trials.csv"
TRIALS_SHA256 = "6dbaf837ef0a5a6507b85e0497c3b2a01cac8302c14dd3ce42562f5e7636e285"
PARAMS = tuple(dict.fromkeys([*search_space("gemm"), *search_space("rmsnorm")]))


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def identity(item):
    return dict(case=item["case"]["id"], seed=item["seed"], arm=item["label"])


def project(archive, record):
    """Rebuild the small replay input from the original, hash-pinned, measurement ZIP."""
    artifact = record["artifacts"]["original"]
    receipt = record["provisional_measurements"]
    with archive.open("rb") as stream:
        raw = stream.read(artifact["size_bytes"] + 1)
    if len(raw) != artifact["size_bytes"] or hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
        raise ValueError("Original result ZIP differs from the recorded artifact")
    rows = []
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(raw)) as z:
        if json.loads(z.read("acceptance.json")) != receipt:
            raise ValueError("Provisional receipt mismatch")
        for name, digest in (
            ("transfer-contract.json", "contract_sha256"),
            ("source/pilot.tar.gz", "source_archive_sha256"),
            ("transfer.tar.gz", "target_archive_sha256"),
        ):
            dst = Path(tmp) / Path(name).name
            dst.write_bytes(z.read(name))
            cross_gpu.pinned(dst, receipt[digest])
        design = cross_gpu.reviewed_design(Path(tmp) / "pilot.tar.gz")
        contract = cross_gpu.read(Path(tmp) / "transfer-contract.json")
        plan = initialization_runner.studies(design, launch.load_config("pilot"))
        if contract["design"] != design or contract["target_plan"] != plan:
            raise ValueError("Unexpected target design")
        with _verified_archive(
            Path(tmp) / "transfer.tar.gz",
            suite="pilot",
            expected_gpu=design["target_gpu"],
            transfer_sources=contract["sources"],
            design=design,
        ) as (root, counts):
            if any(receipt[key] != val for key, val in counts.items()):
                raise ValueError("Confirmation counts differ from the receipt")
            for item in plan:
                study = cross_gpu.read(root / item["path"] / "result.json")
                seen = set()
                for trial in study["trials"]:
                    key = tuple(trial["params"].get(k) for k in PARAMS)
                    if trial["state"] != "COMPLETE" or trial["attrs"]["duplicate"] is not (
                        key in seen
                    ):
                        raise ValueError("Expected complete trials with consistent repeat flags")
                    seen.add(key)
                    rows.append(
                        {
                            **identity(item),
                            "attempt": trial["number"] + 1,
                            **dict(zip(PARAMS, key, strict=True)),
                            "latency_ms": trial["value"],
                            "evaluation_s": trial["attrs"]["evaluation_wall_s"],
                        }
                    )
    return as_csv(rows)


def load_trials(raw, plan):
    reader = csv.DictReader(io.StringIO(raw.decode()))
    for item in plan:
        trials = []
        for index in range(item["case"]["trials"]):
            row = next(reader, None)
            if (
                not row
                or int(row["attempt"]) != index + 1
                or any(row[k] != str(v) for k, v in identity(item).items())
            ):
                raise ValueError("Missing, reordered or mislabeled trial")
            params = {k: int(row[k]) for k in PARAMS if row[k]}
            value, seconds = float(row["latency_ms"]), float(row["evaluation_s"])
            if not all(math.isfinite(v) and v > 0 for v in (value, seconds)):
                raise ValueError("Invalid measurement")
            trials.append(dict(params=params, value=value, state="COMPLETE", seconds=seconds))
        yield item, trials
    if next(reader, None) is not None:
        raise ValueError("Extra trials")


def replay(item, trials, space):
    """Ask before telling. Abort on the first divergence, even if the winner would agree."""
    import optuna

    from bo_kernel_tuner.tuner.engine import sampler_for

    sampler = sampler_for("tpe", space, item["seed"], item["case"]["startup_trials"])
    study = optuna.create_study(direction="minimize", sampler=sampler)
    for params in item["queue"]:
        study.enqueue_trial(params)
    for attempt, recorded in enumerate(trials, 1):
        trial = study.ask()
        proposal = {k: trial.suggest_categorical(k, values) for k, values in space.items()}
        if proposal != recorded["params"]:
            raise ValueError(f"{item['path']} proposal mismatch at attempt {attempt}")
        study.tell(trial, recorded["value"])


def point(params):
    """Use all categorical dimensions. Mapping order must not change identity."""
    return tuple(sorted(params.items()))


def distance(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def pairs(point):
    return set(combinations(point, 2))


def alternatives(legal, prefix, duplicate):
    """Score only the legal, unseen choices immediately before one repeated proposal."""
    if duplicate not in prefix or not prefix <= legal:
        raise ValueError("Expected an observed duplicate and a legal prefix")
    unseen = legal - prefix
    if not unseen:
        return {}
    nearest = {p: distance(duplicate, p) for p in unseen}
    separation = {p: min(distance(old, p) for old in prefix) for p in unseen}
    near, far = min(nearest.values()), max(separation.values())
    return {
        "uniform": unseen,
        "nearest": {p for p, d in nearest.items() if d == near},
        "maximin": {p for p, d in separation.items() if d == far},
    }


def first_repeat_scores(legal, prefix, duplicate, references):
    """Uniform ties. Reference points are labels applied only after selection."""
    pools = alternatives(legal, prefix, duplicate)
    covered = set().union(*(pairs(p) for p in prefix))
    for policy, pool in pools.items():
        yield {
            "policy": policy,
            "options": len(pool),
            "new_pairs_sum": sum(len(pairs(p) - covered) for p in pool),
            "reference_options": len(pool & references) if references else None,
        }


def trace(item, trials, legal, references):
    first = {}
    repeats = []
    updates = 0
    best = math.inf
    choices = []
    interactions = set()
    checkpoints = {}
    winner = min(range(len(trials)), key=lambda i: trials[i]["value"])
    for i, trial in enumerate(trials):
        key = point(trial["params"])
        if key not in legal:
            raise ValueError("Configuration outside the legal target domain")
        if key in first:
            if not repeats:
                choices = list(first_repeat_scores(legal, set(first), key, references))
            repeats.append(i)
            updates += trial["value"] < best
        else:
            first[key] = i
            interactions.update(pairs(key))
        best = min(best, trial["value"])
        if i + 1 in (3, 6):
            checkpoints[f"pairs_at_{i + 1}"] = len(interactions)
    first_best = min(first.values(), key=lambda i: trials[i]["value"])
    summary = {
        **identity(item),
        "attempts": len(trials),
        "pairs_at_3": checkpoints.get("pairs_at_3"),
        "pairs_at_6": checkpoints.get("pairs_at_6"),
        "pairs_final": len(interactions),
        "distinct": len(first),
        "repeats": len(repeats),
        "first_repeat": repeats[0] + 1 if repeats else None,
        "startup_repeats": sum(i < item["case"]["startup_trials"] for i in repeats),
        "repeat_improvements": updates,
        "winner": winner + 1,
        "first_only_winner": first_best + 1,
        "winner_is_repeat": winner in repeats,
        "winner_changed": trials[winner]["params"] != trials[first_best]["params"],
        "evaluation_s": math.fsum(t["seconds"] for t in trials),
        "repeat_evaluation_s": math.fsum(trials[i]["seconds"] for i in repeats),
    }
    return summary, choices


def aggregate(rows, choices):
    totals = {
        field: sum(row[field] for row in rows)
        for field in (
            "attempts",
            "distinct",
            "repeats",
            "startup_repeats",
            "repeat_improvements",
            "winner_is_repeat",
            "winner_changed",
        )
    }
    for field in ("evaluation_s", "repeat_evaluation_s"):
        totals[field] = round(math.fsum(row[field] for row in rows), 6)
    totals["studies"] = len(rows)
    totals["mean_pairs_by_arm"] = {
        arm: {
            k: round(mean(r[k] for r in rows if r["arm"] == arm), 6)
            for k in ("pairs_at_3", "pairs_at_6", "pairs_final")
        }
        for arm in sorted({r["arm"] for r in rows})
    }
    totals["first_repeat"] = {}
    for policy in sorted({r["policy"] for r in choices}):
        subset = [r for r in choices if r["policy"] == policy]
        totals["first_repeat"][policy] = {
            "studies": len(subset),
            "expected_new_pairs": round(mean(r["new_pairs_sum"] / r["options"] for r in subset), 6),
            "reference_probability": round(
                mean(r["reference_options"] / r["options"] for r in subset), 9
            )
            if subset[0]["reference_options"] is not None
            else None,
        }
    return totals


def diagnose(raw, record):
    import optuna

    cross_gpu.pinned(FROZEN, initialization_runner.DESIGN_SHA256)
    design = cross_gpu.read(FROZEN)
    if optuna.__version__ != design["optuna"]:
        raise ValueError("Replay requires Optuna " + design["optuna"])
    if hashlib.sha256(raw).hexdigest() != TRIALS_SHA256:
        raise ValueError("Trial projection SHA-256 mismatch")
    receipt = record["provisional_measurements"]
    if (
        receipt["paid_execution_accepted"] is not False
        or receipt["design_sha256"] != initialization_runner.DESIGN_SHA256
    ):
        raise ValueError("Unexpected receipt for the recovered run")
    plan = initialization_runner.studies(design, launch.load_config("pilot"))
    hw = cross_gpu.hardware(receipt["target_hardware"])
    studies, decisions = [], []
    historical = record["exploratory_gemm_hits"]
    refs = {point(historical[k]) for k in ("previous_cold_seed1", "previous_grid_seed0")}
    seen = defaultdict(set)
    domains = {}
    for name, case in design["cases"].items():
        w = Workload(**case["workload"])
        space = search_space(w.kernel, case["profile"])
        legal = {
            point(p) for p in grid_configs(space) if prune_reason(hw, w.kernel, p, w.n) is None
        }
        if len(legal) != design["cases"][name]["legal_configurations"]:
            raise ValueError("Legal domain changed")
        domains[name] = space, legal
    for item, trials in load_trials(raw, plan):
        name = item["case"]["id"]
        space, legal = domains[name]
        if coverage(trials) != receipt["diagnostics"][item["path"]]:
            raise ValueError("Trial trace differs from the measurement record")
        replay(item, trials, space)
        row, choices = trace(item, trials, legal, refs if name == "gemm_fp16" else set())
        studies.append(row)
        decisions.extend(
            {**identity(item), "attempt": row["first_repeat"], **choice} for choice in choices
        )
        seen[name].update(point(t["params"]) for t in trials)
    summary = {
        "original_run_id": record["original_run_id"],
        "paid_execution_accepted": False,
        "trials_sha256": TRIALS_SHA256,
        "proposals_matched": sum(r["attempts"] for r in studies),
        "workloads": {
            name: {
                "legal": spec["legal_configurations"],
                "possible_pairs": len(set().union(*(pairs(p) for p in domains[name][1]))),
                "observed": len(seen[name]),
                **aggregate(
                    [s for s in studies if s["case"] == name],
                    [d for d in decisions if d["case"] == name],
                ),
            }
            for name, spec in design["cases"].items()
        },
    }
    return {
        "studies": as_csv(studies),
        "decisions": as_csv(decisions),
        "summary": cross_gpu.encode(summary),
    }


def main():
    import optuna

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="rebuild the input from the original Actions ZIP"
    )
    parser.add_argument(
        "--format", choices=("summary", "studies", "decisions", "trials"), default="summary"
    )
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    record = cross_gpu.read(RECORD)
    raw = project(args.archive, record) if args.archive else TRIALS.read_bytes()
    outputs = diagnose(raw, record)
    sys.stdout.buffer.write(raw if args.format == "trials" else outputs[args.format])


if __name__ == "__main__":
    main()
