"""Descriptive comparisons from complete, independently verified confirmation sets."""

import json
from statistics import median

from runpod.plan_initialization import ARMS, SEEDS


def coverage(trials):
    seen, trace, best = set(), [], None
    for trial in trials:
        seen.add(json.dumps(trial["params"], sort_keys=True))
        if trial["state"] == "COMPLETE":
            value = trial["value"]
            best = value if best is None else min(best, value)
        trace.append(best)
    return {
        "distinct_configurations": len(seen),
        "repeated_attempts": len(trials) - len(seen),
        "best_so_far_ms": trace,
    }


def comparisons(design, reports):
    expected = {(name, seed, arm) for name in design["cases"] for seed in SEEDS for arm in ARMS}
    if set(reports) != expected:
        raise ValueError("Incomplete initialization comparisons")
    rows, medians = [], {}
    for name in design["cases"]:
        ratios = []
        for seed in SEEDS:
            times = {
                arm: reports[name, seed, arm]["summary"]["candidate_median_ms"] for arm in ARMS
            }
            ratios.append(
                {
                    "source_over_random": times["source_top3"] / times["random_legal3"],
                    "source_over_cold": times["source_top3"] / times["cold"],
                    "random_over_cold": times["random_legal3"] / times["cold"],
                }
            )
            rows.append({"case": name, "seed": seed, "confirmed_ms": times, **ratios[-1]})
        medians[name] = {k: median(r[k] for r in ratios) for k in ratios[0]}
    return {"comparisons": rows, "six_seed_median_ratios": medians}
