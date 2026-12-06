"""Rebuild RTX 5090 search coverage from the accepted transfer result ZIP, on CPU."""

import argparse
import csv
import hashlib
import io
import json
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
    first, best = {}, None
    for number, trial in enumerate(trials):
        if trial["number"] != number:
            raise ValueError("Expected contiguous trials in recorded order")
        key = config(trial)
        first.setdefault(key, number)
        value = trial["value"] if trial["state"] == "COMPLETE" else None
        if value is not None and (best is None or value < best):
            best = value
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
    parser.add_argument("--format", choices=("csv", "markdown"), default="csv")
    args = parser.parse_args(argv)
    rows = diagnose(args.result_zip)
    if args.format == "markdown":
        sys.stdout.write(markdown(rows))
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
