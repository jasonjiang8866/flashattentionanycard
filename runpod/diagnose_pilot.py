"""Rebuild exploratory pilot diagnostics from a hash-pinned, verified archive on CPU."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from bo_kernel_tuner.configs.search_spaces import grid_size
from runpod.verify_paid import verified_archive

TARGET_FACTOR = 1.05
LIMITS = [
    "One GPU/session and two search seeds; no general TPE or transfer conclusion.",
    "Duplicate configurations consume attempts and are independently remeasured.",
    "Coverage counts unique attempted configurations, including failed/pruned trials.",
    "The target is the observed case-cohort best times 1.05, chosen post hoc; hits are exploratory.",
    "Missing target hits remain null (right-censored); failed/pruned attempts remain counted.",
    "Paired speedup is the median of baseline/candidate pair ratios; below 1 means regression.",
    "Pair intervals describe one frozen winner/device/session, not cross-seed uncertainty.",
]


def read(path):
    return json.loads(path.read_text())


def finite_nonnegative(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise RuntimeError(f"Invalid {label}")
    return value


def study_diagnostics(item, result, confirmation, target):
    """Inputs must already have passed archive/study/confirmation verification."""
    seen, successful = set(), set()
    states = {"COMPLETE": 0, "FAIL": 0, "PRUNED": 0}
    elapsed = finite_nonnegative(result.get("elapsed_s"), "study elapsed time")
    previous, duplicates, hit = 0, 0, None
    space = result["metadata"]["search_space"]
    for trial in result["trials"]:
        params, attrs, state = trial["params"], trial["attrs"], trial["state"]
        if state not in states:
            raise RuntimeError("Nonterminal or unknown trial state")
        if set(params) != set(space) or any(
            type(params[k]) is not int or params[k] not in choices for k, choices in space.items()
        ):
            raise RuntimeError("Trial parameters outside the search space")
        key = json.dumps(params, sort_keys=True)
        duplicate = key in seen
        if attrs.get("duplicate") is not duplicate:
            raise RuntimeError("Duplicate flag disagrees with trial history")
        duplicates += duplicate
        seen.add(key)
        states[state] += 1
        end = finite_nonnegative(attrs.get("elapsed_s"), "trial elapsed time")
        wall = finite_nonnegative(attrs.get("evaluation_wall_s"), "trial wall time")
        if not previous <= end <= elapsed or wall > end - previous + 1e-6:
            raise RuntimeError("Inconsistent search timeline")
        previous = end
        if state == "COMPLETE":
            successful.add(key)
            if hit is None and trial["value"] <= target:
                hit = {"attempt": trial["number"] + 1, "elapsed_s": end}
    if result.get("unique_successful_configs") != len(successful):
        raise RuntimeError("Unique successful configuration count mismatch")
    best = min((t for t in result["trials"] if t["state"] == "COMPLETE"), key=lambda t: t["value"])
    # The archive verifier has recomputed this summary from every held-out raw sample.
    summary = confirmation["summary"]
    search_ms, confirmed_ms = best["value"], summary["candidate_median_ms"]
    speedup = summary["median_paired_speedup"]
    return {
        "case": item["case"]["id"],
        "method": item["label"],
        "seed": item["seed"],
        "attempts": len(result["trials"]),
        "successful": states["COMPLETE"],
        "failed": states["FAIL"],
        "pruned": states["PRUNED"],
        "duplicate_attempts": duplicates,
        "unique_attempted_configs": len(seen),
        "unique_successful_configs": len(successful),
        "search_space_size": grid_size(space),
        "attempted_coverage_fraction": len(seen) / grid_size(space),
        "search_elapsed_s": elapsed,
        "best_trial_number": best["number"],
        "best_params": best["params"],
        "search_best_ms": search_ms,
        "candidate_median_ms": confirmed_ms,
        "baseline": confirmation["baseline"],
        "baseline_median_ms": summary["baseline_median_ms"],
        "median_paired_speedup": speedup,
        "ci95_low": summary["ci95_low"],
        "ci95_high": summary["ci95_high"],
        "confirmation_to_search_ratio": confirmed_ms / search_ms,
        "confirmation_delta_percent": (confirmed_ms / search_ms - 1) * 100,
        "regressed_vs_torch": speedup < 1,
        "exploratory_target_ms": target,
        "target_hit_attempt": hit["attempt"] if hit else None,
        "target_hit_elapsed_s": hit["elapsed_s"] if hit else None,
        "target_right_censored": hit is None,
    }


def diagnose_archive(archive, *, expected_sha256, expected_gpu=None):
    archive = Path(archive)
    with archive.open("rb") as f:
        digest = hashlib.sha256()
        while block := f.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise RuntimeError("Archive SHA-256 does not match the trusted expected hash")
    with verified_archive(archive, suite="pilot", expected_gpu=expected_gpu) as (output, counts):
        manifest, plan = read(output / "manifest.json"), read(output / "plan.json")
        studies = [(item, read(output / item["path"] / "result.json")) for item in plan]
        targets = {
            case["id"]: min(
                trial["value"]
                for item, result in studies
                if item["case"]["id"] == case["id"]
                for trial in result["trials"]
                if trial["state"] == "COMPLETE"
            )
            * TARGET_FACTOR
            for case in manifest["config"]["cases"]
        }
        rows = [
            study_diagnostics(
                item,
                result,
                read(output / "confirmations" / item["path"] / "confirmation.json"),
                targets[item["case"]["id"]],
            )
            for item, result in studies
        ]
        rows.sort(key=lambda row: (row["case"], row["method"], row["seed"]))
        cases = []
        for case in manifest["config"]["cases"]:
            group = [row for row in rows if row["case"] == case["id"]]
            winners = {json.dumps(row["best_params"], sort_keys=True) for row in group}
            cases.append(
                {
                    "case": case["id"],
                    "workload": case["workload"],
                    "observed_target_ms": targets[case["id"]],
                    "target_hits": sum(not row["target_right_censored"] for row in group),
                    "studies": len(group),
                    "all_winners_same_params": len(winners) == 1,
                    "common_winner_params": group[0]["best_params"] if len(winners) == 1 else None,
                }
            )
        return {
            "schema_version": 1,
            "archive_sha256": digest.hexdigest(),
            "source_revision": manifest["source_revision"],
            "code_fingerprint": manifest["code_fingerprint"],
            "hardware": manifest["hardware"],
            "versions": manifest["versions"],
            "acceptance": {"archive_verified": True, "studies": len(rows), **counts},
            "totals": {
                **{
                    key: sum(row[key] for row in rows)
                    for key in (
                        "attempts",
                        "successful",
                        "failed",
                        "pruned",
                        "duplicate_attempts",
                        "unique_attempted_configs",
                        "unique_successful_configs",
                    )
                },
                "regressed_studies": sum(row["regressed_vs_torch"] for row in rows),
            },
            "unique_count_scope": "sum of within-study unique counts, not a pooled unique count",
            "target_factor": TARGET_FACTOR,
            "limitations": LIMITS,
            "cases": cases,
            "studies": rows,
        }


def render(report):
    """Deterministic bytes: no generation timestamp, local paths or external services."""
    rows = report["studies"]
    table = io.StringIO(newline="")
    columns = ["case", "method", "seed"] + sorted(set(rows[0]) - {"case", "method", "seed"})
    writer = csv.DictWriter(table, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(
        {**row, "best_params": json.dumps(row["best_params"], sort_keys=True)} for row in rows
    )
    lines = [
        "# Verified pilot diagnostics",
        "",
        f"Archive SHA-256: `{report['archive_sha256']}`.",
        "",
        "Rebuilt from verified trial records and raw-sample-verified confirmation summaries.",
        "",
        "| Case | Method | Seed | Attempts | Duplicates | Unique / domain | Search ms | Confirm ms | Paired speedup | Target attempt |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        hit = row["target_hit_attempt"] if not row["target_right_censored"] else "miss"
        lines.append(
            f"| {row['case']} | {row['method']} | {row['seed']} | {row['attempts']} | "
            f"{row['duplicate_attempts']} | {row['unique_attempted_configs']} / {row['search_space_size']} | "
            f"{row['search_best_ms']:.6f} | {row['candidate_median_ms']:.6f} | "
            f"{row['median_paired_speedup']:.6f} | {hit} |"
        )
    lines += ["", *[f"- {limit}" for limit in report["limitations"]], ""]
    return {
        "diagnostics.json": (
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode(),
        "diagnostics.csv": table.getvalue().encode(),
        "diagnostics.md": "\n".join(lines).encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--expected-gpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists; refusing to overwrite")
    report = diagnose_archive(
        args.archive, expected_sha256=args.expected_sha256, expected_gpu=args.expected_gpu
    )
    files = render(report)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (args.output / name).write_bytes(data)
    print(json.dumps(report["totals"], sort_keys=True))


if __name__ == "__main__":
    main()
