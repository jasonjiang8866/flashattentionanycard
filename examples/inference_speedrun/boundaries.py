"""Generate deterministic near-boundary counterexamples with the real scoring path."""

from dataclasses import replace
from fractions import Fraction

from .contract import CONFIRM, PLAN, PRIMARY, Window, confirmation_windows, prompts
from .fixture import rows, stream
from .scoring import MS, SECOND, decide, describe, score_window

CAP = Window("capacity", 801, "A", 1, 8, CONFIRM["capacity"]["requests"])


def capacity_rows(*, late=0, slow=0, stalls=0, error=None):
    """TTFT and TPOT misses are disjoint. A stall changes neither endpoint."""
    span = (PRIMARY["output"] - 1) * 40 * MS
    duration = 6 * SECOND
    for i, (rid, sha) in enumerate(prompts(CAP, False)):
        release = i // CAP.concurrency * duration
        first = 500 * MS + int(i < late)
        width = span + int(late <= i < late + slow)
        row = stream(rid, sha, CAP, release, duration, first)
        frames = row["frames"][1:-1]
        for j, frame in enumerate(frames):
            frame[0] = release + first + j * width // (len(frames) - 1)
        # 200 ms at the threshold, or one ns over it. Metadata cannot hide the gap.
        frames[1][0] = frames[0][0] + 200 * MS + int(i < stalls)
        row["frames"].insert(2, [frames[0][0] + 100 * MS, []])
        row["frames"][-1][0] = frames[-1][0] + MS
        if error and i == CAP.requests - 1:
            row["finish"] = error
        yield row


def confirmation_table():
    table = {}
    for w in confirmation_windows({"A": (1, 8), "B": (4, 16)}):
        rate = Fraction(256, 125) if w.phase == "guard" else None
        table[w.seed, w.arm, w.phase] = score_window(w, rows(w, rate=rate), rate=rate)
    return table


def exercise():
    windows = []
    for name, kwargs, qualified, expected in [
        ("inclusive", {}, 256, {}),
        ("ttft_plus_ns", {"late": 13}, 243, {"joint_slo": 1}),
        ("decode_span_plus_ns", {"slow": 13}, 243, {"joint_slo": 1}),
        ("joint_243", {"late": 6, "slow": 7}, 243, {"joint_slo": 1}),
        ("joint_244", {"late": 6, "slow": 6}, 244, {}),
        ("two_stalls", {"stalls": 2}, 256, {}),
        ("three_stalls", {"stalls": 3}, 256, {"stall": 1}),
        *((x, {"error": x}, 255, {x: 1}) for x in ("error", "timeout", "oom", "truncated")),
    ]:
        r = score_window(CAP, capacity_rows(**kwargs))
        windows.append(
            dict(
                case=name,
                parameters=kwargs,
                expected_failures=expected,
                matched=r.qualified == qualified and r.failures == expected,
                **r.report(),
            )
        )
    target = Fraction(str(PLAN["score"]["target"]))
    below = Fraction("3.569999")
    pairs = []
    for name, values, expected in [
        ("exact_six", [target] * 6, True),
        ("five_hits", [target] * 5 + [below], True),
        ("four_hits", [target] * 4 + [below] * 2, False),
        ("rounded_only", [below] * 6, False),
        ("float_alias", [target - Fraction(1, 10**20)] * 6, False),
        ("five_present", [target] * 5, None),
    ]:
        if expected is None:
            try:
                describe(values)
            except ValueError as exc:
                pairs.append(dict(case=name, status="invalid", reason=str(exc), matched=True))
                continue
        decision = describe(values)
        pairs.append(dict(case=name, matched=decision["target_reached"] is expected, **decision))

    table = confirmation_table()
    gates = []
    for name, key, expected in [
        ("missing_guard", (806, "A", "guard"), "invalid"),
        ("missing_pair", None, "invalid"),
        ("stock_timeout", (805, "A", "capacity"), "unscored"),
        ("candidate_timeout", (805, "B", "capacity"), "miss"),
        ("candidate_guard", (806, "B", "guard"), "miss"),
    ]:
        changed = table.copy()
        if key is None:
            changed = {k: v for k, v in changed.items() if k[0] != 806}
        elif expected == "invalid":
            changed.pop(key)
        else:
            changed[key] = replace(changed[key], failures={"timeout": 1})
        try:
            decision = decide(changed, {"A": [], "B": []})
        except ValueError as exc:
            decision = dict(status="invalid", reason=str(exc))
        matched = decision["status"] == expected and not (
            {"median", "ratios", "median_exact", "ratios_exact"} & decision.keys()
        )
        gates.append(dict(case=name, matched=matched, **decision))
    return dict(
        synthetic=True,
        gpu_measurements=0,
        windows=windows,
        pairs=pairs,
        gates=gates,
        all_expected=all(c["matched"] for c in windows + pairs + gates),
    )
