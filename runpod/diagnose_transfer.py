"""Rebuild RTX 5090 search coverage from the accepted transfer result ZIP, on CPU."""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent / "evidence"
RECORD = EVIDENCE / "transfer-20261205-record.json"


def checked(data, digest, label):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{label}: SHA-256 differs from the accepted record")
    return data


def member(archive, relative):
    with archive.extractfile(f"faac-pilot/{relative}") as stream:
        return json.load(stream)


def config(trial):
    return json.dumps(trial["params"], sort_keys=True, separators=(",", ":"))


def ranked_configs(trials):
    """Distinct successful configs ordered by fastest measurement, then trial number."""
    ranked = {}
    complete = (t for t in trials if t["state"] == "COMPLETE")
    for trial in sorted(complete, key=lambda t: (t["value"], t["number"])):
        key = config(trial)
        if key not in ranked:
            ranked[key] = (len(ranked) + 1, trial["number"], trial["value"])
    return ranked


def study_rows(item, result, confirmation, source):
    trials = result["trials"]
    winner = result["best"]
    if (
        len(trials) != item["case"]["trials"]
        or confirmation["selected_params"] != winner["params"]
        or confirmation["search_best_ms"] != winner["value"]
    ):
        raise ValueError("Trial budget or frozen winner disagrees with the accepted study")
    target = ranked_configs(trials)
    first, first_ms, best = {}, {}, None
    previous_elapsed = 0
    startup = result["metadata"]["startup_trials"] if item["label"] in {"tpe", "tpe_warm"} else None
    confirmed = confirmation["summary"]["candidate_median_ms"]
    for number, trial in enumerate(trials):
        if trial["number"] != number:
            raise ValueError("Expected contiguous trials in recorded order")
        key = config(trial)
        first.setdefault(key, number)
        value = trial["value"] if trial["state"] == "COMPLETE" else None
        if value is not None:
            first_ms.setdefault(key, value)
            best = value if best is None else min(value, best)
        elapsed = trial["attrs"]["elapsed_s"]
        if not math.isfinite(elapsed) or elapsed < previous_elapsed or elapsed <= 0:
            raise ValueError("Invalid cumulative search clock")
        previous_elapsed = elapsed
        winner_match = trial["params"] == winner["params"]
        source_rank, source_trial, source_ms = source.get(key, (None, None, None))
        queue_index = trial["attrs"].get("warm_start_rank")
        yield {
            "case": item["case"]["id"],
            "method": item["label"],
            "seed": item["seed"],
            "trial": number,
            "state": trial["state"],
            "params": key,
            "first_trial": first[key],
            "source_rank": source_rank,
            "source_trial": source_trial,
            "source_best_ms": source_ms,
            "queue_rank": queue_index + 1 if queue_index is not None else None,
            "target_rank": target[key][0] if key in target else None,
            "search_ms": value,
            "best_so_far_ms": best,
            "attempt": number + 1,
            "elapsed_s": elapsed,
            "unique_so_far": len(first),
            "startup_trials": startup,
            "repeat_delta_vs_first_measured_ms": (
                value - first_ms[key]
                if value is not None
                and first[key] != number
                and trials[first[key]]["state"] == "COMPLETE"
                else None
            ),
            "confirmation_minus_this_search_ms": (
                confirmed - value if winner_match and value is not None else None
            ),
            "confirmed_ms": (
                confirmation["summary"]["candidate_median_ms"]
                if number == winner["number"]
                else None
            ),
        }


def diagnose(result_zip):
    record = json.loads(RECORD.read_text())
    receipt = record["independent_acceptance"]
    artifact = record["artifacts"]["result"]
    with result_zip.open("rb") as stream:
        raw = checked(stream.read(artifact["size_bytes"] + 1), artifact["sha256"], "result ZIP")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        contract = json.loads(
            checked(z.read("transfer-contract.json"), receipt["contract_sha256"], "contract")
        )
        source = checked(z.read("source/pilot.tar.gz"), receipt["source_archive_sha256"], "source")
        target = checked(z.read("transfer.tar.gz"), receipt["target_archive_sha256"], "target")

    rows = []
    with tarfile.open(fileobj=io.BytesIO(source), mode="r:gz") as archive:
        rankings = {}
        for case, spec in contract["sources"].items():
            path = f"cases/{case}/tpe-seed-{spec['source_seed']}/result.json"
            rankings[case] = ranked_configs(member(archive, path)["trials"])
    with tarfile.open(fileobj=io.BytesIO(target), mode="r:gz") as archive:
        for item in contract["target_plan"]:
            path = item["path"]
            result = member(archive, f"{path}/result.json")
            confirmation = member(archive, f"confirmations/{path}/confirmation.json")
            rows.extend(study_rows(item, result, confirmation, rankings[item["case"]["id"]]))
    return rows


def summaries(rows):
    studies = defaultdict(list)
    for row in rows:
        studies[row["case"], row["seed"], row["method"]].append(row)
    items = []
    for (case, seed, method), study in sorted(studies.items()):
        (winner,) = [r for r in study if r["confirmed_ms"] is not None]
        queue = [r for r in study if r["queue_rank"] is not None]
        startup = study[0]["startup_trials"]
        # The pinned pilot had only completed trials. Count completed startup
        # observations, without treating a failed search as an observation.
        observed, queued_startup = 0, 0
        for r in study:
            if r["state"] in ("COMPLETE", "PRUNED"):
                if startup is not None and observed < startup and r["queue_rank"] is not None:
                    queued_startup += 1
                observed += 1
        items.append(
            {
                "case": case,
                "seed": seed,
                "method": method,
                "attempts": len(study),
                "unique_configs": study[-1]["unique_so_far"],
                "last_trial_elapsed_s": study[-1]["elapsed_s"],
                "startup_trials": startup,
                "queued_startup_observations": queued_startup,
                "winner_attempt": winner["attempt"],
                "winner_elapsed_s": winner["elapsed_s"],
                "winner_search_ms": winner["search_ms"],
                "winner_confirmed_ms": winner["confirmed_ms"],
                "winner_confirm_minus_search_pct": 100
                * (winner["confirmed_ms"] / winner["search_ms"] - 1),
                "queue": [
                    {
                        k: r[k]
                        for k in (
                            "attempt",
                            "params",
                            "source_rank",
                            "source_best_ms",
                            "target_rank",
                            "search_ms",
                        )
                    }
                    for r in queue
                ],
                "repeats": [
                    {
                        k: r[k]
                        for k in (
                            "attempt",
                            "first_trial",
                            "params",
                            "search_ms",
                            "repeat_delta_vs_first_measured_ms",
                            "confirmation_minus_this_search_ms",
                        )
                    }
                    for r in study
                    if r["first_trial"] != r["trial"]
                ],
            }
        )
    return items


def plot(rows, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 12), layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.subplots(4, 3, squeeze=False)
    groups = sorted({(r["case"], r["seed"]) for r in rows})
    colors = {"grid": "#86631b", "random": "#73808e", "tpe": "#167390", "tpe_warm": "#b44432"}
    axes = (
        ("attempt", "best_so_far_ms", "Attempt", "Best observed (ms)"),
        ("elapsed_s", "best_so_far_ms", "Cumulative search time (s)", "Best observed (ms)"),
        ("attempt", "unique_so_far", "Attempt", "Distinct configurations"),
    )
    for panel, (case, seed) in zip(panels, groups):
        for ax, (x, y, xlabel, ylabel) in zip(panel, axes):
            for method, color in colors.items():
                study = [
                    r for r in rows if (r["case"], r["seed"], r["method"]) == (case, seed, method)
                ]
                ax.step(
                    [r[x] for r in study],
                    [r[y] for r in study],
                    where="post",
                    color=color,
                    label=method,
                    linewidth=1.6,
                    linestyle="--" if method in {"grid", "tpe_warm"} else "-",
                )
            ax.set(
                xlabel=xlabel, ylabel=ylabel, title=f"{case.split('_')[0].upper()} · seed {seed}"
            )
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.grid(alpha=0.16)
    panels[0, 0].legend(fontsize=8)
    fig.savefig(path, dpi=130)


def markdown(rows):
    studies = defaultdict(list)
    for row in rows:
        studies[(row["case"], row["seed"], row["method"])].append(row)
    lines = [
        "# RTX 5090 search coverage",
        "",
        "Trials use the zero-based numbers in the original logs. Each trial consumes one attempt.",
        "The two hit columns list every warm trial with the frozen winner’s exact parameters",
        "for the same workload. A dash in a hit column means zero matches. Source rank refers",
        "to the 4090 cold TPE seed 0 study. A dash there means no completed source match.",
        "",
        "| Workload | Seed | Method | Attempts | Unique | Winner trial | Search (ms) | "
        "Confirmed (ms) | Source rank | Hits in warm seed 0 | Hits in warm seed 1 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for (case, seed, method), study in sorted(studies.items()):
        winner = next(r for r in study if r["confirmed_ms"] is not None)
        unique = sum(r["first_trial"] == r["trial"] for r in study)
        hits = []
        for warm_seed in (0, 1):
            warm = studies[case, warm_seed, "tpe_warm"]
            trials = [str(r["trial"]) for r in warm if r["params"] == winner["params"]]
            hits.append(", ".join(trials) or "—")
        lines.append(
            f"| {case} | {seed} | {method} | {len(study)} | {unique} | {winner['trial']} "
            f"| {winner['search_ms']:.9f} | {winner['confirmed_ms']:.9f} "
            f"| {winner['source_rank'] or '—'} | {hits[0]} | {hits[1]} |"
        )
    lines.extend(
        [
            "",
            "## Queued RTX 4090 candidates on the RTX 5090",
            "",
            "Ranks start at 1. Each distinct configuration is ranked by its fastest completed",
            "trial within that study, breaking ties by trial number. The source study is cold",
            "TPE seed 0. Target rank uses the full warm study, including later repeats.",
            "Target time below is the observation at the queued trial itself.",
            "",
            "| Workload | Warm seed | Queue rank | Source rank | Source best (ms) | "
            "Target trial | Target search (ms) | Target rank |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        if r["queue_rank"] is not None:
            lines.append(
                f"| {r['case']} | {r['seed']} | {r['queue_rank']} | {r['source_rank']} "
                f"| {r['source_best_ms']:.9f} | {r['trial']} | {r['search_ms']:.9f} "
                f"| {r['target_rank']} |"
            )
    lines.extend(
        [
            "",
            "The [trial CSV](transfer-20261205-trials.csv) gives full parameter dictionaries,",
            "first trial per configuration, source matches, ranks and best search time so far.",
            "An empty source rank means the fixed source study has no completed matching trial.",
            "Only the selected trial carries the independent frozen-winner median.",
            "See the [interpretation and reproduction steps](../TRANSFER_ACCEPTANCE.md#search-coverage).",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_zip", type=Path, help="original artifact 15923537790")
    parser.add_argument("--format", choices=("csv", "markdown", "json"), default="csv")
    parser.add_argument("--plot", type=Path, help="write the all-study convergence figure")
    args = parser.parse_args(argv)
    rows = diagnose(args.result_zip)
    if args.plot:
        plot(rows, args.plot)
    if args.format == "json":
        print(json.dumps(summaries(rows), indent=2, allow_nan=False))
    elif args.format == "markdown":
        sys.stdout.write(markdown(rows))
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
