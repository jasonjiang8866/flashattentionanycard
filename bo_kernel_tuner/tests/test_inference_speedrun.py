"""CPU-only tests. Every timeline and quality input here is synthetic."""

import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction

import pytest

from examples.inference_speedrun import contract, fixture, replay, scoring
from examples.inference_speedrun.contract import Window
from examples.inference_speedrun.scoring import MS, SECOND, decide, measure, score_window

A = Window("capacity", 801, "A", 1, 8, 256)
B = replace(A, arm="B", profile=4, concurrency=16)
ONE = Window("refine", 402, "A", 1, 8, 1)
OK = {"A": [], "B": []}


def test_contract_matches_proposed_protocol():
    p = contract.read_plan()
    assert p["execution"] == "none" and p["status"] == "proposed"
    assert contract.PRIMARY == {"input": 512, "output": 128}
    assert len(contract.PROFILES) == 7
    assert [pair["order"] for pair in contract.CONFIRM["pairs"]] == [
        "AB",
        "BA",
        "BA",
        "AB",
        "AB",
        "BA",
    ]
    assert [pair["seed"] for pair in contract.CONFIRM["pairs"]] == list(range(801, 807))
    assert p["platform"]["count"] == 1
    assert p["score"]["milestones"] == [1.5, 2, 3.57]
    assert p["score"]["minimum_pairs_at_milestone"] == 5
    assert contract.CONFIRM["bootstrap"] == dict(
        unit="pair", resamples=10000, seed=357, percentiles=[2.5, 97.5]
    )
    assert p["slo"] == dict(
        ttft_ms_max=500,
        tpot_ms_max=40,
        joint_pass_fraction_min=0.95,
        p99_per_request_max_gap_ms_max=200,
        errors_allowed=0,
        quantile="nearest_rank",
    )


@pytest.mark.parametrize("mutation", ["order", "seed", "type", "extra", "threshold", "backend"])
def test_reject_rule_changes(tmp_path, mutation):
    p = contract.read_plan()
    pairs = p["confirmation"]["pairs"]
    if mutation == "order":
        pairs[0]["order"] = "BA"
    elif mutation == "seed":
        pairs[0]["seed"] = 401
    elif mutation == "type":
        p["platform"]["count"] = True
    elif mutation == "threshold":
        p["slo"]["joint_pass_fraction_min"] = 0.94
    elif mutation == "backend":
        p["platform"]["kv_dtype_resolved"] = "fp8"
    else:
        p["score"]["allow_partial"] = True
    path = tmp_path / "plan.json"
    path.write_bytes(contract.canonical(p))
    with pytest.raises(ValueError, match="plan"):
        contract.read_plan(path)


@pytest.mark.parametrize("raw", ['{"arm":"A","arm":"B"}', "[NaN]", "[Infinity]"])
def test_strict_json(raw):
    with pytest.raises(ValueError):
        contract.parse(raw)


def test_prompt_fairness_and_isolation():
    prompts = lambda w, warm=False: list(contract.prompts(w, warm))
    assert prompts(A) == prompts(B)
    assert prompts(ONE) == prompts(replace(ONE, arm="B", profile=4))
    assert prompts(ONE) != prompts(replace(ONE, concurrency=12))
    groups = [
        prompts(A),
        prompts(A, True),
        prompts(replace(A, seed=802)),
        prompts(replace(A, phase="guard")),
        prompts(ONE),
    ]
    assert sum(map(len, groups)) == len({sha for rows in groups for _, sha in rows})
    for length in (128, 512, 2048):
        ids = contract.prompt_ids("diagnostic/303", 0, length)
        assert len(ids) == length and all(32 <= x <= 126 for x in ids)
    with pytest.raises(ValueError):
        contract.prompt_ids("overlong", 0, 1)


def test_metadata_coalescing_no_fake_gaps_and_final_flush():
    row = next(fixture.rows(ONE))
    tokens = [i for _, chunk in row["frames"] for i in chunk]
    row["frames"] = [
        [MS, []],
        [200 * MS, tokens[:100]],
        [300 * MS, []],
        [410 * MS, tokens[100:]],
        [450 * MS, []],
    ]
    row["done_ns"] = 500 * MS
    assert measure(row) == dict(
        ttft=200 * MS,
        tpot=Fraction(210 * MS, 127),
        gap=210 * MS,
        e2e=500 * MS,
        dispatch=MS,
        flush=90 * MS,
    )
    result = score_window(ONE, [row])
    assert result.failures == {"stall": 1}
    assert result.rps == 2 and result.goodput == 256


@pytest.mark.parametrize(
    "ttft,tpot_span,qualified",
    [
        (500 * MS, 127 * 40 * MS, 1),
        (500 * MS + 1, 127 * 40 * MS, 0),
        (500 * MS, 127 * 40 * MS + 1, 0),
    ],
)
def test_exact_slo_includes_dispatch(ttft, tpot_span, qualified):
    row = next(fixture.rows(ONE))
    for i, frame in enumerate(row["frames"][1:-1]):
        frame[0] = ttft + tpot_span * i // 31
    row["frames"][-1][0] = row["done_ns"] = ttft + tpot_span + MS
    result = score_window(ONE, [row])
    assert result.qualified == qualified
    assert bool(result.failures) == (not qualified)


@pytest.mark.parametrize("count,passes", [(243, False), (244, True)])
def test_joint_pass_fraction(count, passes):
    data = list(fixture.rows(A))
    for row in data[: 256 - count]:
        # Keep all the token times increasing, even for a deliberately late start.
        for frame in row["frames"][1:4]:
            frame[0] = max(frame[0], row["release_ns"] + 501 * MS)
    result = score_window(A, data)
    assert result.qualified == count and (not result.failures) == passes
    assert result.goodput == Fraction(count * 128, 100)
    assert result.report()["raw_output_tps"] == 327.68


def test_documented_example_and_nearest_rank():
    a, b = (score_window(w, fixture.rows(w)) for w in (A, B))
    assert (a.qualified, b.qualified) == (250, 248)
    assert (a.elapsed, b.elapsed) == (100 * SECOND, 50 * SECOND)
    assert (a.goodput, b.goodput) == (320, Fraction("634.88"))
    assert b.goodput / a.goodput == Fraction("1.984")
    assert scoring.percentile(list(range(1, 257)), 99) == 254
    assert scoring.percentile(list(range(1, 129)), 95) == 122
    with pytest.raises(ValueError):
        scoring.percentile([], 99)


@pytest.mark.parametrize(
    "change",
    [
        "terminal",
        "finish",
        "arm",
        "prompt",
        "id",
        "duplicate",
        "retry",
        "bool",
        "negative",
        "metadata_clock",
        "backwards",
        "buffered",
        "delta",
        "token",
        "late_release",
        "missing",
        "extra",
    ],
)
def test_corrupt_records_fail_closed(change):
    w = replace(ONE, requests=2)
    rows = list(fixture.rows(w))
    row = rows[-1]
    if change == "terminal":
        row["done_ns"] = None
    elif change == "finish":
        row["finish"] = None
    elif change == "arm":
        row["window"] = replace(w, arm="B").key
    elif change == "prompt":
        row["prompt_sha256"] = "0" * 64
    elif change == "id":
        row["request_id"] = "unknown"
    elif change == "duplicate":
        rows[-1] = rows[0]
    elif change == "retry":
        row["attempt"] = 2
    elif change == "bool":
        row["send_ns"] = True
    elif change == "negative":
        row["frames"][1][1][0] = -1
    elif change == "metadata_clock":
        row["frames"][-1][0] = 0
    elif change == "backwards":
        row["frames"][3][0] = row["frames"][1][0] - 1
    elif change == "buffered":
        row["frames"] = [[100 * MS, [i for _, ids in row["frames"] for i in ids]]]
    elif change == "delta":
        row["frames"][1][1].pop()
        row["output_sha256"] = contract.digest([i for _, ids in row["frames"] for i in ids])
    elif change == "token":
        row["frames"][1][1][0] ^= 1
    elif change == "late_release":
        row["release_ns"] = 1
    elif change == "missing":
        rows.pop()
    else:
        rows.append(row)
    with pytest.raises(ValueError):
        score_window(w, rows)


def test_closed_loop_reuses_earliest_slot_and_waits_for_drain():
    w = replace(ONE, requests=3, concurrency=2)
    data = list(fixture.rows(w))
    data[0]["done_ns"] = 9 * SECOND
    result = score_window(w, data)
    assert result.elapsed == 9 * SECOND and result.goodput == Fraction(3 * 128, 9)
    data[-1]["release_ns"] += 1
    with pytest.raises(ValueError, match="release"):
        score_window(w, data)


@pytest.mark.parametrize("outcome", ["oom", "error", "truncated", "timeout"])
def test_zero_errors_and_timeout_includes_final_flush(outcome):
    row = next(fixture.rows(ONE))
    if outcome == "timeout":
        row["done_ns"] = 30 * SECOND - 1
        assert not score_window(ONE, [row]).failures
        row["done_ns"] += 1
    else:
        row["finish"] = outcome
    result = score_window(ONE, [row])
    assert result.failures == {outcome: 1} and "qualified_output_tps" not in result.report()


def test_guard_dispatch_lag_and_schedule():
    w = replace(A, phase="guard", requests=128)
    rate = Fraction(256, 125)
    data = list(fixture.rows(w, rate=rate))
    for i, row in enumerate(data):
        row["send_ns"] = row["frames"][0][0] = row["release_ns"] + 5 * MS + (i == 0)
    assert not score_window(w, data, rate=rate).failures
    data[1]["send_ns"] += 1
    data[1]["frames"][0][0] += 1
    assert score_window(w, data, rate=rate).failures == {"dispatch": 1}
    with pytest.raises(ValueError, match="scheduled release"):
        score_window(w, data, rate=rate * 2)
    with pytest.raises(ValueError, match="rate"):
        score_window(w, data, rate=0)


def test_selection_tie_breakers_and_unbracketed_or_missing_points():
    sample = score_window(ONE, fixture.rows(ONE))
    w0, w1, w2 = (replace(ONE, profile=i) for i in range(3))
    data = {w2: sample, w1: sample, w0: sample}
    assert scoring.select(data, "refine", "A") == w0
    data[w0] = replace(sample, percentiles={"ttft": {95: 301 * MS}})
    assert scoring.select(data, "refine", "A") == w1
    data[w1] = replace(sample, failures={"oom": 1})
    with pytest.raises(ValueError, match="insufficient"):
        scoring.select(data, "refine", "A")
    data[replace(w1, concurrency=4)] = sample
    with pytest.raises(ValueError, match="unbracketed"):
        scoring.select(data, "refine", "A")


def confirmation():
    sample = score_window(ONE, fixture.rows(ONE))
    return {
        (w.seed, w.arm, w.phase): replace(sample, n=w.requests, qualified=w.requests)
        for w in contract.confirmation_windows({"A": (1, 8), "B": (4, 16)})
    }


def test_no_partial_scores_replacements_or_reordered_arms():
    table = confirmation()
    first = next(iter(table))
    value = table.pop(first)
    with pytest.raises(ValueError, match="incomplete"):
        decide(table, OK)
    table[first] = value
    with pytest.raises(ValueError, match="reordered"):
        decide(table, OK)
    for arm, status in (("B", "miss"), ("A", "unscored")):
        table = confirmation()
        table[806, arm, "capacity"] = replace(value, failures={"timeout": 1}, qualified=0)
        decision = decide(table, OK)
        assert (
            decision["status"] == status and "median" not in decision and "ratios" not in decision
        )


@pytest.mark.parametrize("metric,offset", [("ttft", 2), ("tpot", 1)])
def test_relative_latency_gate_at_one_ns(metric, offset):
    table = confirmation()
    key = (802, "B", "guard")
    sample = table[key]
    stats = dict(sample.percentiles)
    limit = stats[metric][95] * Fraction("1.05") + offset * MS
    stats[metric] = {95: limit}
    table[key] = replace(sample, percentiles=stats)
    assert decide(table, OK)["status"] == "synthetic_only"
    stats[metric][95] += 1
    assert decide(table, OK)["status"] == "miss"


def test_baseline_mad_and_zero_denominator():
    table = confirmation()
    for seed in (801, 802, 803):
        key = (seed, "A", "capacity")
        table[key] = replace(table[key], elapsed=9 * SECOND)
    assert decide(table, OK)["status"] == "unscored"
    for key, value in table.items():
        table[key] = replace(value, qualified=0)
    assert decide(table, OK)["status"] == "unscored"


def test_milestones_require_both_unrounded_median_and_five_pairs():
    target = Fraction(357, 100)
    below = target - Fraction(1, 10**20)
    for values, hit in (
        ([target] * 5 + [below], True),
        ([target] * 4 + [below] * 2, False),
        ([below] * 6, False),
    ):
        decision = scoring.describe(values)
        assert (3.57 in decision["milestones_reached"]) == hit
    with pytest.raises(ValueError):
        scoring.describe([target] * 5)


def test_quality_boundaries_and_stock_priority():
    record = fixture.quality_fixture()
    counts = record["confirmation"]["candidate"]
    counts.update(top1_matches=2028, nll_delta_micronats=20_480_000, correct=116, stock_correct=117)
    assert replay.quality_failures(record) == OK
    for key, bad in (
        ("top1_matches", 2027),
        ("nll_delta_micronats", 20_480_001),
        ("correct", 115),
        ("stock_correct", 118),
        ("isolation_errors", 1),
        ("load_correct", 118),
        ("kernel_errors", 1),
    ):
        old = counts[key]
        counts[key] = bad
        assert decide(confirmation(), replay.quality_failures(record))["status"] == "miss"
        counts[key] = old
    record["development"]["stock_repeat"]["kernel_errors"] = 1
    assert decide(confirmation(), replay.quality_failures(record))["status"] == "unscored"
    counts["positions"] = True
    with pytest.raises(ValueError, match="quality"):
        replay.quality_failures(record)


def test_stdlib_cli_full_schedule_and_freeze_reconstruction(tmp_path):
    root = tmp_path / "fixture"
    command = [sys.executable, "-S", "-m", "examples.inference_speedrun"]

    def run(*args, expect=0):
        result = subprocess.run([*command, *args], capture_output=True, text=True)
        assert result.returncode == expect, result.stderr
        if expect == 0:
            return json.loads(result.stdout)
        assert not result.stdout
        return result.stderr

    assert run("plan")["unique_prompts"] == 5984
    generated = run("fixture", root)
    run("fixture", root, expect=2)
    result = run("replay", root, "--expect-freeze", generated["freeze_sha256"])
    # The first report predates the extra decision fields. Keep all of its
    # observations tied to the same raw replay as the expanded report.
    archive = contract.PLAN_PATH.with_name("FAAC-Inference-P0.html").read_text(encoding="utf-8")
    embedded = archive.split('<script id="source" type="application/json">')[1].split("</script>")[
        0
    ]
    original = json.loads(embedded)
    snapshot = {k: v for k, v in result.items() if k != "decision"}
    snapshot["decision"] = {
        k: v
        for k, v in result["decision"].items()
        if k not in {"ratios_exact", "milestone_checks", "target_reached"}
    }
    assert original == snapshot
    windows = result.pop("windows")
    assert result == generated and result["synthetic"] and result["gpu_measurements"] == 0
    assert len(windows) == result["window_count"] == 108
    assert result["requests_including_warmup"] == 17856
    assert sum(w["requests"] for w in windows.values()) == 12672
    assert result["frozen"]["guard_rps"] == "256/125"
    assert windows[A.key]["qualified_output_tps"] == 320
    assert windows[B.key]["qualified_output_tps"] == 634.88
    decision = result["decision"]
    assert decision["median_exact"] == "248/125" and decision["milestones_reached"] == [1.5]
    assert decision["descriptive_ci95"] == pytest.approx([1.922596153846154, 2.049726775956284])
    assert all(len(order) == 3 for order in decision["by_order"].values())
    frozen = root / "freeze.json"
    record = json.loads(frozen.read_bytes())
    record["winners"]["A"]["concurrency"] = 16
    frozen.write_bytes(contract.canonical(record))
    assert "checksum" in run("replay", root, expect=2)
    (root / "SHA256SUMS").write_text(replay.checksums(root))
    assert "freeze differs" in run("replay", root, expect=2)


def test_screen_preserves_auto_and_breaks_exact_ties_before_sorting_profiles():
    sample = score_window(ONE, fixture.rows(ONE))
    controls = [Window("screen", 401, "A", profile, 16, 64) for profile in range(7)]
    table = dict.fromkeys(controls, sample)
    table[controls[0]] = replace(sample, failures={"joint_slo": 1})
    table[replace(controls[5], concurrency=8)] = sample
    # Profile 5 wins at lower C, then profile 1 wins a tie on profile order.
    assert scoring.select(table, "screen", "A") == [0, 1, 5]
    table[controls[0]] = replace(sample, percentiles={}, failures={"oom": 1})
    with pytest.raises(ValueError, match="broken auto"):
        scoring.select(table, "screen", "A")


def test_frame_stall_threshold_and_tail_rank():
    data = list(fixture.rows(A))
    for row in data[:3]:
        # A metadata frame inside the pause must not mask it.
        start = row["frames"][1][0]
        for frame in row["frames"][2:4]:
            frame[0] = start + 200 * MS
        row["frames"].insert(2, [start + 100 * MS, []])
    assert not score_window(A, data).failures
    for i, row in enumerate(data[:3]):
        for frame in row["frames"][3:5]:
            frame[0] += 1
        assert bool(score_window(A, data).failures) == (i == 2)


def test_mad_boundary():
    table = confirmation()
    for key in table:
        if key[1:] == ("A", "capacity"):
            # Equal counts over 11 s and 9 s yield MAD / median = 10%.
            table[key] = replace(table[key], elapsed=(11 if key[0] <= 803 else 9) * SECOND)
    assert decide(table, OK)["stock_mad_over_median"] == 0.1
    for seed in range(801, 804):
        key = (seed, "A", "capacity")
        table[key] = replace(table[key], elapsed=11 * SECOND + 1)
    assert decide(table, OK)["status"] == "unscored"


@pytest.mark.parametrize("value", ["3.56999999999999999999", "1e999", "1e-999"])
def test_lossy_json_cannot_alias_a_frozen_threshold(value):
    with pytest.raises(ValueError, match="lossy"):
        contract.parse(value)


@pytest.mark.parametrize(
    "phase,change",
    [
        ("guard", dict(n=127, qualified=127)),
        ("capacity", dict(n=1, qualified=1)),
        ("capacity", dict(n=255, qualified=255)),
        ("capacity", dict(qualified=257)),
        ("capacity", dict(qualified=True)),
        ("guard", dict(elapsed=0)),
    ],
)
def test_decide_rejects_short_or_invalid_aggregates(phase, change):
    table = confirmation()
    key = 806, "B", phase
    table[key] = replace(table[key], **change)
    with pytest.raises(ValueError, match="invalid window totals"):
        decide(table, OK)


@pytest.mark.parametrize("phase,q", [("capacity", 243), ("guard", 121)])
def test_aggregate_cannot_hide_joint_miss(phase, q):
    table = confirmation()
    key = 805, "B", phase
    table[key] = replace(table[key], qualified=q)
    result = decide(table, OK)
    assert result == {"status": "miss", "failures": {"A": [], "B": [f"805/{phase}: joint_slo"]}}


@pytest.mark.parametrize("misses,expected", [(6, True), (7, False)])
def test_disjoint_marginal_passes(misses, expected):
    from examples.inference_speedrun.boundaries import capacity_rows

    rows = list(capacity_rows(late=6, slow=misses))
    samples = list(map(measure, rows))
    assert sum(x["ttft"] <= 500 * MS for x in samples) == 250
    assert sum(x["tpot"] <= 40 * MS for x in samples) == 256 - misses
    result = score_window(A, rows)
    assert result.qualified == 250 - misses
    assert (not result.failures) == expected


@pytest.mark.parametrize("hits", [4, 5, 6])
def test_raw_to_target_with_one_ns_slower_candidate(hits):
    # A takes 32 waves and B takes 16. One extra ns per B wave is a miss.
    table = {}
    for w in contract.confirmation_windows({"A": (1, 8), "B": (4, 16)}):
        if w.phase == "guard":
            rate = Fraction(256, 125)
            r = score_window(w, fixture.rows(w, rate=rate), rate=rate)
        else:
            duration = 3570 * MS if w.arm == "A" else 2000 * MS + int(w.seed >= 801 + hits)
            rows = (
                fixture.stream(rid, sha, w, i // w.concurrency * duration, duration, 300 * MS)
                for i, (rid, sha) in enumerate(contract.prompts(w, False))
            )
            r = score_window(w, rows)
        table[w.seed, w.arm, w.phase] = r
    result = decide(table, OK)
    assert result["median_exact"] == "357/100"
    assert all(round(r, 2) == 3.57 for r in result["ratios"])
    assert result["milestone_checks"][-1]["hits"] == hits
    assert result["target_reached"] == (hits >= 5)


def test_float_alias_has_exact_machine_readable_explanation():
    below = Fraction("3.56999999999999999999")
    result = scoring.describe([below] * 6)
    assert result["median"] == 3.57 and not result["target_reached"]
    assert result["ratios_exact"] == [str(below)] * 6
    assert result["milestone_checks"][-1]["hits"] == 0


def test_boundaries_cli():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "examples.inference_speedrun", "boundaries"],
        check=True,
        capture_output=True,
        text=True,
    )
    cases = json.loads(result.stdout)
    assert cases["all_expected"] and cases["synthetic"] and cases["gpu_measurements"] == 0
    assert [len(cases[k]) for k in ("windows", "pairs", "gates")] == [11, 6, 5]
    for gate in cases["gates"]:
        assert not ({"median", "ratios", "milestone_checks", "target_reached"} & gate.keys())
