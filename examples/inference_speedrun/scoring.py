"""Score raw, ordered client events. Use exact arithmetic until JSON presentation."""

import heapq
import math
import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from statistics import median

from .contract import CONFIRM, PLAN, PRIMARY, digest, prompts

MS = 1_000_000
SECOND = 1000 * MS
SLO = PLAN["slo"]
GUARD = CONFIRM["guard"]
SELECT_COUNT = PLAN["selection"]["refine"]["profiles"]
FIELDS = {
    "window",
    "request_id",
    "prompt_sha256",
    "output_sha256",
    "release_ns",
    "send_ns",
    "frames",
    "done_ns",
    "finish",
    "attempt",
}


def fraction(x):
    return Fraction(str(x))


def percentile(values, percent):
    if not values or not 0 < percent <= 100:
        raise ValueError("nearest rank requires samples and a valid percentile")
    return sorted(values)[math.ceil(fraction(percent) * len(values) / 100) - 1]


def clock(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("missing or invalid monotonic timestamp")
    return value


def measure(row):
    """Return per-request metrics in ns, or a declared failure. Never interpolate frames."""
    a, sent, done = (clock(row[k]) for k in ("release_ns", "send_ns", "done_ns"))
    if not a <= sent <= done or type(row["frames"]) is not list:
        raise ValueError("invalid dispatch or completion")
    first = last = None
    previous = sent
    output = []
    gap = 0
    for frame in row["frames"]:
        if type(frame) is not list or len(frame) != 2:
            raise ValueError("malformed frame")
        timestamp, ids = frame
        if not previous <= clock(timestamp) <= done:
            raise ValueError("reversed frame clock")
        previous = timestamp
        if type(ids) is not list or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("invalid delta IDs")
        if not ids:  # Metadata has a clock, but cannot reset the token gap.
            continue
        if first is None:
            first = timestamp
        else:
            gap = max(gap, timestamp - last)
        last = timestamp
        output.extend(ids)
    count = len(output)
    if digest(output) != row["output_sha256"]:
        raise ValueError("output token digest mismatch")
    if row["finish"] not in ("length", "timeout", "oom", "error", "truncated"):
        raise ValueError("missing terminal marker or unknown finish")
    if done - a >= PLAN["timed_request"]["timeout_s"] * SECOND:
        return "timeout"
    if row["finish"] != "length":
        return row["finish"]
    if count != PRIMARY["output"] or first == last:
        raise ValueError("wrong output count or buffered stream")
    return {
        "ttft": first - a,
        "tpot": Fraction(last - first, count - 1),
        "gap": gap,
        "e2e": done - a,
        "flush": done - last,
        "dispatch": sent - a,
    }


@dataclass(frozen=True)
class Result:
    n: int
    qualified: int
    elapsed: int
    percentiles: dict
    failures: dict

    @property
    def rps(self):
        return Fraction(self.n * SECOND, self.elapsed)

    @property
    def goodput(self):
        return Fraction(self.qualified * PRIMARY["output"] * SECOND, self.elapsed)

    def report(self):
        result = {
            "requests": self.n,
            "qualified": self.qualified,
            "elapsed_ns": self.elapsed,
            "failures": self.failures,
            "eligible": not self.failures,
        }
        if self.percentiles:
            result.update(
                completed_rps=float(self.rps),
                raw_output_tps=float(self.rps * PRIMARY["output"]),
                qualified_output_tps=float(self.goodput),
                latency_ms={
                    k: {f"p{p}": float(x / MS) for p, x in v.items()}
                    for k, v in self.percentiles.items()
                },
            )
        return result


def window_failures(qualified, n, stats, guard):
    failures = {}
    if Fraction(qualified, n) < fraction(SLO["joint_pass_fraction_min"]):
        failures["joint_slo"] = 1
    if stats["gap"][99] > SLO["p99_per_request_max_gap_ms_max"] * MS:
        failures["stall"] = 1
    if guard and stats["dispatch"][99] > GUARD["max_p99_client_lateness_ms"] * MS:
        failures["dispatch"] = 1
    return failures


def score_window(window, rows, *, warmup=False, rate=None):
    """Validate release order and count each scheduled request exactly once."""
    if (window.phase == "guard") != (rate is not None) or (
        rate is not None and (type(rate) not in (int, Fraction) or rate <= 0)
    ):
        raise ValueError("wrong arrival mode or nonpositive rate")
    n = window.count(warmup)
    if window.concurrency <= 0 or n <= 0:
        raise ValueError("empty window or concurrency")
    pending = []
    metrics = []
    failures = Counter()
    qualified = 0
    end = 0
    for index, ((request_id, prompt_sha), row) in enumerate(
        zip(prompts(window, warmup), rows, strict=True)
    ):
        if (
            type(row) is not dict
            or row.keys() != FIELDS
            or row["window"] != window.key
            or row["request_id"] != request_id
            or row["prompt_sha256"] != prompt_sha
            or type(row["attempt"]) is not int
            or row["attempt"] != 1
        ):
            raise ValueError(f"{window.key} request {index}: invalid identity, prompt or retry")
        if rate is None:
            release = 0 if index < window.concurrency else heapq.heappop(pending)
        else:
            release = round(Fraction(index * SECOND) / rate)
        if row["release_ns"] != release:
            raise ValueError(f"{window.key} request {index}: wrong scheduled release")
        try:
            sample = measure(row)
        except ValueError as error:
            raise ValueError(f"{window.key} request {index}: {error}") from error
        end = max(end, row["done_ns"])
        if rate is None:
            heapq.heappush(pending, row["done_ns"])
        if isinstance(sample, str):
            failures[sample] += 1
        else:
            metrics.append(sample)
            qualified += (
                sample["ttft"] <= SLO["ttft_ms_max"] * MS
                and sample["tpot"] <= SLO["tpot_ms_max"] * MS
            )
    if end <= 0:
        raise ValueError("nonpositive elapsed window")
    if failures:
        return Result(n, qualified, end, {}, dict(failures))
    stats = {
        k: {p: percentile([m[k] for m in metrics], p) for p in (50, 95, 99)} for k in metrics[0]
    }
    failures = window_failures(qualified, n, stats, rate is not None)
    return Result(n, qualified, end, stats, failures)


def select(table, phase, arm):
    """Choose the best eligible point per profile, then apply the same ordering across profiles."""
    best = {}
    for w, result in table.items():
        if w.phase != phase or w.arm != arm or result.failures:
            continue
        key = (-result.goodput, result.percentiles["ttft"][95], w.concurrency, w.profile)
        if w.profile not in best or key < best[w.profile][0]:
            best[w.profile] = key, w
    # A poor SLO screen may recover at C=4. A control with no completed
    # window cannot establish that auto actually worked.
    auto_ran = any(
        w.phase == phase and w.arm == arm and w.profile == 0 and r.percentiles
        for w, r in table.items()
    )
    if (
        not auto_ran
        or len(best.keys() - {0}) < SELECT_COUNT - 1
        or (phase == "refine" and 0 not in best)
    ):
        raise ValueError(f"{phase} {arm}: insufficient eligible profiles or broken auto")
    ranked = [w for _, w in sorted(best.values())]
    if phase == "screen":
        return [0, *sorted([w.profile for w in ranked if w.profile != 0][: SELECT_COUNT - 1])]
    winner = ranked[0]
    grid = PLAN["selection"]["refine"]["concurrency"]
    if winner.concurrency in (min(grid), max(grid)):
        raise ValueError(f"{arm}: unbracketed winner")
    return winner


def describe(ratios):
    if len(ratios) != len(CONFIRM["pairs"]) or any(
        type(r) is not Fraction or r <= 0 for r in ratios
    ):
        raise ValueError("need all six positive paired ratios")
    spec = CONFIRM["bootstrap"]
    rng = random.Random(spec["seed"])
    n = len(ratios)
    draws = [median([ratios[rng.randrange(n)] for _ in range(n)]) for _ in range(spec["resamples"])]
    middle = median(ratios)
    checks = []
    for x in PLAN["score"]["milestones"]:
        threshold = fraction(x)
        votes = [r >= threshold for r in ratios]
        checks.append(
            {
                "milestone": x,
                "median_pass": middle >= threshold,
                "hits": sum(votes),
                "pair_pass": votes,
                "reached": middle >= threshold
                and sum(votes) >= PLAN["score"]["minimum_pairs_at_milestone"],
            }
        )
    passed = [c["milestone"] for c in checks if c["reached"]]
    return {
        "median": float(middle),
        "ratios_exact": [str(x) for x in ratios],
        "milestone_checks": checks,
        "target_reached": PLAN["score"]["target"] in passed,
        "median_exact": str(middle),
        "range": [float(min(ratios)), float(max(ratios))],
        "ratios": [float(x) for x in ratios],
        "by_order": {
            order: [
                float(r)
                for pair, r in zip(CONFIRM["pairs"], ratios, strict=True)
                if pair["order"] == order
            ]
            for order in ("AB", "BA")
        },
        "descriptive_ci95": [float(percentile(draws, p)) for p in spec["percentiles"]],
        "milestones_reached": passed,
    }


def decide(table, quality_failures):
    """Missing data is invalid. A bad reference takes priority over a candidate miss."""
    expected = [
        (pair["seed"], arm, phase)
        for pair in CONFIRM["pairs"]
        for arm in pair["order"]
        for phase in ("capacity", "guard")
    ]
    if list(table) != expected:
        raise ValueError("incomplete or reordered confirmation")
    problems = {arm: list(quality_failures[arm]) for arm in "AB"}
    for (seed, arm, phase), result in table.items():
        # Defend this entry point even when called without the raw replay CLI.
        if (
            type(result.n) is not int
            or result.n != CONFIRM[phase]["requests"]
            or type(result.elapsed) is not int
            or result.elapsed <= 0
            or type(result.qualified) is not int
            or not 0 <= result.qualified <= result.n
        ):
            raise ValueError(f"{seed}/{arm}/{phase}: invalid window totals")
        failures = result.failures or window_failures(
            result.qualified, result.n, result.percentiles, phase == "guard"
        )
        if failures:
            problems[arm].append(f"{seed}/{phase}: {','.join(failures)}")
    stock = []
    for pair in CONFIRM["pairs"]:
        seed = pair["seed"]
        stock.append(table[seed, "A", "capacity"].goodput)
        a, b = (table[seed, arm, "guard"] for arm in "AB")
        if not a.failures and not b.failures:
            for metric in ("ttft", "tpot"):
                limit = (
                    fraction(GUARD["p95_limit_factor_vs_A"]) * a.percentiles[metric][95]
                    + GUARD[f"additional_{metric}_ms"] * MS
                )
                if b.percentiles[metric][95] > limit:
                    problems["B"].append(f"{seed}/guard: p95 {metric}")
    center = median(stock)
    mad = median([abs(g - center) for g in stock])
    if center <= 0 or mad > fraction(CONFIRM["baseline_max_mad_over_median"]) * center:
        problems["A"].append("unstable or zero reference")
    if any(problems.values()):
        return {"status": "unscored" if problems["A"] else "miss", "failures": problems}
    ratios = [
        table[p["seed"], "B", "capacity"].goodput / g
        for p, g in zip(CONFIRM["pairs"], stock, strict=True)
    ]
    return {
        "status": "synthetic_only",
        "stock_mad_over_median": float(mad / center),
        **describe(ratios),
    }
