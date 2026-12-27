"""Reconstruct selections, frozen traffic and paired results from original request rows."""

import hashlib
from fractions import Fraction
from itertools import islice

from .contract import (
    PLAN,
    PROFILES,
    SELECT,
    canonical,
    confirmation_windows,
    digest,
    manifest,
    parse,
    search_windows,
)
from .scoring import GUARD, decide, fraction, score_window, select

FILES = ("manifest.json", "freeze.json", "requests.jsonl", "quality.json")


def checksums(root):
    lines = []
    for name in FILES:
        sha = hashlib.sha256()
        with (root / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(chunk)
        lines.append(f"{sha.hexdigest()}  {name}\n")
    return "".join(lines)


def quality_failures(record):
    """Synthetic aggregate gate inputs only. Real model outputs are outside P0."""
    q = PLAN["quality"]
    n = q["teacher_forced_sequences"] * q["teacher_forced_positions_per_sequence"]
    tasks = sum(q["greedy_tasks"].values())
    failures = {arm: [] for arm in "AB"}
    if type(record) is not dict or record.keys() != {"development", "confirmation"}:
        raise ValueError("missing quality stage")
    for stage, checks in record.items():
        if type(checks) is not dict or checks.keys() != {"stock_repeat", "candidate"}:
            raise ValueError("missing quality comparison")
        for role, counts in checks.items():
            arm = "A" if role == "stock_repeat" else "B"
            label = f"{stage}/{role}"
            fields = {
                "positions",
                "top1_matches",
                "nll_delta_micronats",
                "tasks",
                "stock_correct",
                "correct",
                "load_stock_correct",
                "load_correct",
                "isolation_errors",
                "kernel_errors",
            }
            if (
                type(counts) is not dict
                or counts.keys() != fields
                or any(type(v) is not int for v in counts.values())
                or counts["positions"] != n
                or counts["tasks"] != tasks
                or not 0 <= counts["top1_matches"] <= n
                or any(not 0 <= counts[k] <= tasks for k in counts if k.endswith("correct"))
                or min(counts["isolation_errors"], counts["kernel_errors"]) < 0
            ):
                raise ValueError("invalid quality counts")
            if (
                Fraction(counts["top1_matches"], n) < fraction(q["top1_agreement_min"])
                or Fraction(counts["nll_delta_micronats"], n * 1_000_000)
                > fraction(q["mean_nll_increase_max_nats"])
                or counts["isolation_errors"]
                or counts["kernel_errors"]
            ):
                failures[arm].append(f"{label} numerical or isolation failure")
            for load in ("", "load_"):
                a, b = counts[load + "stock_correct"], counts[load + "correct"]
                if a < q["minimum_correct_each_arm"]:
                    failures["A"].append(f"{label} {load}stock tasks")
                if b < q["minimum_correct_each_arm"] or a - b > q["max_net_correct_loss"]:
                    failures[arm].append(f"{label} {load}tasks")
    return failures


def evaluate(source, lock, quality, manifest_sha):
    """Consume each expected window once. The freeze callback runs before any holdout."""
    windows = {}
    search = {}
    confirmation = {}
    problems = quality_failures(quality)
    observations = hashlib.sha256()

    def recorded(w, warmup, rate):
        for row in source(w, warmup, rate):
            if w.phase in ("screen", "refine"):
                observations.update(canonical(row) + b"\n")
            yield row

    def measure(w, rate=None):
        warm = score_window(w, recorded(w, True, rate), warmup=True, rate=rate)
        if not warm.percentiles:
            raise ValueError(f"{w.key}: warmup error")
        result = score_window(w, recorded(w, False, rate), rate=rate)
        if "error" in result.failures:
            raise ValueError(f"{w.key}: infrastructure error")
        windows[w.key] = result.report()
        return result

    profiles = dict.fromkeys("AB", range(len(PROFILES)))
    for phase in ("screen", "refine"):
        for w in search_windows(phase, profiles):
            search[w] = measure(w)
        selected = {arm: select(search, phase, arm) for arm in "AB"}
        if phase == "screen":
            profiles = selected
    stock = search[selected["A"]]
    rate = fraction(GUARD["fraction_of_A_refine_completed_rps"]) * stock.rps
    winners = {arm: (w.profile, w.concurrency) for arm, w in selected.items()}
    frozen = {
        "synthetic": True,
        "manifest_sha256": manifest_sha,
        "search_sha256": digest(list(windows.items())),
        "search_requests_sha256": observations.hexdigest(),
        "winners": {
            arm: {"profile": p, "settings": PROFILES[p], "concurrency": c}
            for arm, (p, c) in winners.items()
        },
        "guard_rps": str(rate),
    }
    lock(frozen)
    for w in confirmation_windows(winners):
        confirmation[w.seed, w.arm, w.phase] = measure(w, rate if w.phase == "guard" else None)
    return {
        "synthetic": True,
        "gpu_measurements": 0,
        "freeze_sha256": digest(frozen),
        "frozen": frozen,
        "decision": decide(confirmation, problems),
        "window_count": len(windows),
        "requests_including_warmup": sum(
            v["requests"] + SELECT["warmup_requests_per_window"] for v in windows.values()
        ),
        "windows": windows,
    }


def replay(root, expected_freeze=None):
    if (root / "SHA256SUMS").read_text(encoding="ascii") != checksums(root):
        raise ValueError("input checksum mismatch")
    meta = parse((root / "manifest.json").read_bytes())
    if canonical(meta) != canonical(manifest()):
        raise ValueError("wrong fixture manifest or split hashes")
    frozen = parse((root / "freeze.json").read_bytes())
    quality = parse((root / "quality.json").read_bytes())

    def verify(actual):
        if canonical(frozen) != canonical(actual) or (
            expected_freeze is not None and digest(actual) != expected_freeze
        ):
            raise ValueError("freeze differs from the reconstructed search or external pin")

    with (root / "requests.jsonl").open("rb") as stream:

        def read(w, warmup, rate):
            return (parse(raw) for raw in islice(stream, w.count(warmup)))

        result = evaluate(read, verify, quality, digest(meta))
        if stream.read(1):
            raise ValueError("extra request records after the last pair")
        return result
