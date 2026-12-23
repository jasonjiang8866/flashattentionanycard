"""CPU-only FA1 protocol tests. Fabricated workers never produce GPU evidence."""

import json
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, replace
from itertools import permutations
from pathlib import Path

import pytest

from bo_kernel_tuner.configs.search_spaces import Workload
from bo_kernel_tuner.tuner import attention as fa
from bo_kernel_tuner.tuner import engine, worker
from bo_kernel_tuner.tuner.hardware import Hardware
from runpod import attention as pilot
from runpod import launch, paid_attention, paid_smoke, provider
from runpod.paid_policy import ATTENTION


def test_grid_dry_run_without_dependencies():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "runpod.attention", "--dry-run"],
        cwd=launch.ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(result.stdout)
    assert plan["method"] == "grid" and plan["seed"] == 0
    assert [case["id"] for case in plan["cases"]] == [
        "s2048_d64",
        "s512_d128",
        "s512_d64",
        "s2048_d128",
    ]
    assert [case["counts"]["attempt"] for case in plan["cases"]] == [30, 36, 30, 36]
    assert (plan["raw_points"], plan["static_prunes"], plan["max_candidate_workers"]) == (
        216,
        84,
        132,
    )
    assert plan["measurement"] == dict(warmup=10, repeats=15, batch=16, validation_seeds=2)
    assert plan["triplets"] == 24 and plan["gpu_tests"] == 30
    assert plan["fixed"] == dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2)
    assert [r["order"] for r in plan["confirmation"]] == ["ABC", "CBA", "BCA", "ACB", "CAB", "BAC"]
    assert {tuple(o) for o in fa.ORDERS} == set(permutations("ABC"))
    assert [s for r in plan["confirmation"] for s in r["seeds"]] == list(range(19, 31))


@pytest.fixture(scope="module")
def test_xml():
    # Use actual collected IDs so moving or renaming the tests cannot silently pass.
    collection = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-m", "gpu", "--collect-only", pilot.GPU_TEST],
        cwd=launch.ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    suite = ET.Element("testsuite")
    for line in collection.stdout.splitlines():
        if line.startswith(pilot.GPU_TEST + "::"):
            ET.SubElement(
                suite,
                "testcase",
                name=line.split("::")[-1],
                classname="bo_kernel_tuner.tests.test_flash_attn_fwd",
            )
    assert len(suite) == 30
    return ET.tostring(suite)


def test_wrong_test_identity_or_skip(tmp_path, test_xml):
    path = tmp_path / "gpu-tests.xml"
    cases = ET.fromstring(test_xml)
    cases[-1].set("name", cases[0].get("name"))
    ET.ElementTree(cases).write(path)
    with pytest.raises(ValueError, match="exactly once"):
        pilot.validate_tests(path)
    cases = ET.fromstring(test_xml)
    ET.SubElement(cases[-1], "skipped")
    ET.ElementTree(cases).write(path)
    with pytest.raises(RuntimeError, match="skips"):
        pilot.validate_tests(path)


def timing(ms, impl="triton"):
    return dict(
        worker.sample_statistics([ms] * 15),
        protocol=worker.MEASUREMENT_PROTOCOL,
        precision_policy=worker.PRECISION_POLICY,
        implementation=impl,
        status="ok",
        compiled_shared_bytes=1024 if impl == "triton" else None,
        validation=[dict(atol=0.02, rtol=0.01, max_abs_error=0.0001)] * 2,
    )


@pytest.fixture
def attached(monkeypatch, test_xml, request):
    cuda_device = getattr(request, "param", 1)
    hw = Hardware(
        "NVIDIA GeForce RTX 4090",
        (8, 9),
        128,
        24 * 1024**3,
        101376,
        uuid="synthetic",
        device=cuda_device,
    )
    monkeypatch.setattr(launch, "gpu_preflight", lambda device: hw)
    monkeypatch.setattr(Hardware, "detect", lambda device: hw)
    monkeypatch.setattr(
        engine, "environment", lambda: dict(versions=pilot.VERSIONS, synthetic=True)
    )

    def fake_tests(command, log, env):
        assert command[-2] == pilot.GPU_TEST
        assert env["BO_TEST_CUDA_DEVICE"] == str(hw.device) and env["BO_TEST_CUDA_UUID"] == hw.uuid
        Path(command[-1].split("=", 1)[1]).write_bytes(test_xml)

    monkeypatch.setattr(launch, "run_logged", fake_tests)
    return hw


WINNER = dict(fa.FIXED, BLOCK_N=32)


def synthetic_grid(folder, monkeypatch, attached):
    calls = Counter()

    def measure(spec):
        calls["arms"] += 1
        if spec["implementation"] == "torch":
            assert spec["params"] is None
            return timing(1.25, worker.BASELINES[fa.KERNEL])
        return timing(2.0 if spec["params"] == fa.FIXED else 1.0)

    monkeypatch.setattr(worker, "evaluate", measure)
    monkeypatch.setattr(
        fa,
        "_profile_flash",
        lambda spec: dict(
            operators=["aten::_scaled_dot_product_flash_attention"],
            kernels=["void pytorch_flash::flash_fwd_kernel<...>"],
        ),
    )

    def fake_worker(w, hw, p, measurement, timeout, logs, i, *, order=None):
        assert hw == attached and timeout == fa.TIMEOUT and measurement == fa.TIMING
        if order is None:
            calls["candidates"] += 1
            assert w.data_seed == 17
            if p["num_warps"] == 8:
                raise engine.EvaluationFailure("synthetic resource failure")
            return timing(1.0 if p == WINNER else 2.0)
        calls["triplets"] += 1
        assert p == WINNER and w.data_seed == 19 + 2 * i
        spec = dict(
            workload=asdict(w),
            params=p,
            device=hw.device,
            order=order,
            measurement=asdict(measurement),
        )
        return dict(fa.evaluate_triplet(spec), status="ok")

    monkeypatch.setattr(engine, "isolated_evaluate", fake_worker)
    summary = pilot.execute(folder, attached.device)
    assert calls == dict(candidates=132, triplets=24, arms=72)
    return summary


def test_full_grid_archive_and_replay(tmp_path, monkeypatch, attached):
    folder = tmp_path / "synthetic"
    summary = synthetic_grid(folder, monkeypatch, attached)
    assert summary["repeat_primary"] and len(summary["cases"]) == 4
    for case in summary["cases"].values():
        assert case["winner"] == WINNER and case["counts"]["FAIL"] in (15, 18)
        assert sum(case["counts"].values()) == 54
        assert case["median_fixed_over_tuned"] == 2.0 and case["wins_vs_fixed"] == 6
        assert case["median_flash_over_tuned"] == 1.25 and case["wins_vs_flash"] == 6
    with tarfile.open(tmp_path / "synthetic.tar.gz") as tar:
        assert "synthetic/checksums.json" in tar.getnames()
        assert len([f for f in tar.getnames() if "/triplet-" in f]) == 24
    assert pilot.verify(folder) == summary
    with pytest.raises(ValueError, match="Output exists"):
        pilot.execute(folder, 1)

    path = folder / "s2048_d64"
    source = pilot.read(path / "result.json")

    def validate(raw):
        return fa.validate_grid(
            json.dumps(raw), Workload(fa.KERNEL), attached.to_dict(), pilot.VERSIONS
        )

    trial = next(t for t in source["trials"] if t["params"] == fa.FIXED)
    trial["attrs"]["measurement"]["samples_ms"][0] = 0.5
    with pytest.raises(ValueError, match="measurement"):
        validate(source)
    source = pilot.read(path / "result.json")
    next(t for t in source["trials"] if t["state"] == "PRUNED")["attrs"]["prune_reason"] = "wrong"
    with pytest.raises(ValueError, match="static exclusion"):
        validate(source)
    source = pilot.read(path / "result.json")
    source["trials"][1] = dict(source["trials"][0], number=1)
    with pytest.raises(ValueError):
        validate(source)
    source = pilot.read(path / "result.json")
    source["metadata"]["method"] = "tpe"
    with pytest.raises(ValueError, match="protocol"):
        validate(source)
    data = pilot.read(path / "triplet-0.json")
    data["arms"]["C"]["timing"]["samples_ms"][0] = 1.24
    launch.write_json(path / "triplet-0.json", data)
    with pytest.raises(ValueError, match="Archive contents"):
        pilot.verify(folder)
    with pytest.raises(ValueError, match="measurement"):
        pilot.rebuild(folder)


def test_incomplete_run_has_no_summary(tmp_path, monkeypatch, attached):
    def fail(*args):
        raise engine.EvaluationFailure("simulated timeout")

    monkeypatch.setattr(pilot, "run_case", fail)
    with pytest.raises(engine.EvaluationFailure):
        pilot.execute(tmp_path / "stopped", 1)
    assert not (tmp_path / "stopped/summary.json").exists()
    assert (tmp_path / "stopped.tar.gz").is_file()
    with pytest.raises(ValueError, match="Incomplete"):
        pilot.verify(tmp_path / "stopped")


def records(hw, winner):
    rows = []
    for i, order in enumerate(fa.ORDERS):
        params = dict(A=fa.FIXED, B=winner, C=None)
        # Median of paired ratios (2) differs from ratio of medians (1).
        times = dict(
            A=[1.0, 2.0, 3.0, 4.0, 10.0, 12.0][i], B=[3.0, 4.0, 1.0, 2.0, 5.0, 6.0][i], C=2.0
        )
        arms = {
            key: dict(
                params=params[key],
                timing=timing(times[key], worker.BASELINES[fa.KERNEL] if key == "C" else "triton"),
            )
            for key in order
        }
        rows.append(
            dict(
                arms=arms,
                order=order,
                protocol=fa.PROTOCOL,
                hardware=hw.to_dict(),
                workload=Workload(fa.KERNEL, data_seed=19 + 2 * i).signature(),
                status="ok",
            )
        )
    rows[-1]["flash_dispatch"] = dict(
        operators=["aten::_scaled_dot_product_flash_attention"],
        kernels=["void pytorch_flash::flash_fwd_splitkv_kernel<...>"],
    )
    return rows


def test_paired_ratios_and_identical_control(hardware):
    for winner, ratio, wins in ((WINNER, 2.0, 4), (fa.FIXED, 1.0, 0)):
        summary = fa.summarize(
            records(hardware, winner), Workload(fa.KERNEL), winner, hardware.to_dict()
        )
        assert summary["median_fixed_over_tuned"] == ratio
        assert summary["wins_vs_fixed"] == wins and summary["same_config"] == (winner == fa.FIXED)
        assert len(summary["triplet_ms"]) == 6


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.pop(),
        lambda r: r[0]["arms"].pop("C"),
        lambda r: r.reverse(),
        lambda r: r[2]["workload"].update(data_seed=17),
        lambda r: r[3]["hardware"].update(uuid="replaced"),
        lambda r: r[4]["arms"]["A"].update(params=WINNER),
        lambda r: r[1]["arms"]["B"].update(params=fa.FIXED),
        lambda r: r[0]["arms"]["C"]["timing"].update(implementation="math"),
        lambda r: r[1]["arms"]["B"]["timing"].update(compiled_shared_bytes=999999),
        lambda r: r[2]["arms"]["A"]["timing"]["samples_ms"].pop(),
        lambda r: r[-1]["flash_dispatch"].update(
            operators=["aten::_scaled_dot_product_attention_math"]
        ),
        lambda r: r[-1]["flash_dispatch"].update(kernels=[]),
    ],
)
def test_reject_changed_triplet(hardware, change):
    data = records(hardware, WINNER)
    change(data)
    with pytest.raises(ValueError):
        fa.summarize(data, Workload(fa.KERNEL), WINNER, hardware.to_dict())


def test_worker_refuses_search_data_or_changed_measurement():
    cfg = dict(workload=Workload(fa.KERNEL).signature(), order="ABC", measurement=asdict(fa.TIMING))
    with pytest.raises(ValueError):
        fa.evaluate_triplet(cfg)
    cfg.update(
        workload=Workload(fa.KERNEL, data_seed=19).signature(),
        measurement=asdict(replace(fa.TIMING, batch=1)),
    )
    with pytest.raises(ValueError):
        fa.evaluate_triplet(cfg)


@pytest.mark.parametrize("attached", [0], indirect=True)
def test_paid_attention_replay_and_cleanup(tmp_path, monkeypatch, attached):
    # Exercise the real archive, public projection, replay and both receipt checks.
    run = "123"
    folder = tmp_path / ("faac-attention-" + run)
    summary = synthetic_grid(folder, monkeypatch, attached)
    head = pilot.read(folder / "manifest.json")["source_revision"]
    original = tmp_path / "original"
    original.mkdir()
    observer = tmp_path / "observer"
    observer.mkdir()
    archive = original / "attention.tar.gz"
    shutil.move(folder.with_suffix(".tar.gz"), archive)
    monkeypatch.setattr(paid_smoke, "OUT", original)
    monkeypatch.setattr(paid_smoke, "git", lambda *args: head)
    started = ATTENTION.expires - 8000
    monkeypatch.setattr(paid_attention.time, "time", lambda: started + 500)
    cost = paid_smoke.quote(0.69, suite="attention")
    config = launch.sha256(paid_attention.CONFIG)
    name = ATTENTION.authorization + "-" + run
    evidence = dict(
        controller_sha=head,
        config_sha256=config,
        image_source_sha=head,
        publication_run_id="45",
        image=paid_attention.IMAGE + "@sha256:" + "a" * 64,
        worker_sha256=launch.sha256(paid_attention.WORKER),
        gpu=paid_attention.TARGET,
        regions=["test"],
        plan=fa.plan(),
        status="preflight_passed",
        cost=cost,
        budget={"comparison_passed": True},
    )
    state = dict(
        run_id=run,
        name=name,
        started_epoch=started,
        deadline_epoch=started + cost["work_seconds"],
        cost=cost,
        controller_sha=head,
        config_sha256=config,
        pod_id="private-pod",
    )
    result = dict(
        status="accepted",
        source_sha=head,
        controller_sha=head,
        run_id=run,
        config_sha256=config,
        archive=dict(size=archive.stat().st_size, sha256=launch.sha256(archive)),
    )
    paid_smoke.save(
        "allocation.json",
        dict(
            id=state["pod_id"],
            observed_hourly_usd=0.69,
            data_center="test",
            gpu=paid_attention.TARGET,
        ),
    )
    paid_smoke.save("preflight.json", evidence)
    with pytest.raises(ValueError, match="worker"):
        paid_attention.verify_download(evidence, dict(result, run_id="124"), state=state)
    paid_attention.verify_download(evidence, result, state=state)
    pending = pilot.read(original / "acceptance.json")
    assert pending["status"] == "cleanup_pending" and pending["summary"] == summary
    public = original / "measurements.json"
    assert not any(
        s in public.read_text() for s in ("synthetic", "private-pod", "uuid", "hostname")
    )
    assert paid_attention.replay(pilot.read(public)) == summary
    base = dict(
        name=name,
        origin_run_id=run,
        origin_run_attempt="1",
        observer_run_id=run,
        observer_run_attempt="1",
        status="verified_absent",
        checked_epoch=started + 600,
        consecutive_absent_checks=8,
        creation_confirmed=True,
    )
    paid_smoke.save("cleanup.json", base)
    monkeypatch.setattr(paid_smoke, "OUT", observer)
    monkeypatch.setattr(paid_attention.time, "time", lambda: started + 4000)
    for key, value in dict(
        ORIGIN_RUN_ID=run,
        ORIGIN_HEAD_SHA=head,
        ORIGIN_CONCLUSION="success",
        GITHUB_RUN_ID="987",
        GITHUB_RUN_ATTEMPT="1",
        GITHUB_REPOSITORY=provider.REPOSITORY,
    ).items():
        monkeypatch.setenv(key, value)
    independent = dict(
        base, checked_epoch=started + 800, observer_run_id="987", creation_confirmed=False
    )
    accepted = observer / "attention-acceptance.json"
    paid_smoke.save("cleanup.json", independent)
    paid_attention.finalize(original)
    assert pilot.read(accepted)["summary"] == summary
    assert pilot.read(accepted)["elapsed_billing_bound_s"] == 800
    for change in (
        dict(observer_run_id=run),
        dict(checked_epoch=started + 599),
        dict(checked_epoch=started + 3601),
        dict(consecutive_absent_checks=7),
        dict(status="unknown"),
        dict(origin_run_attempt="2"),
    ):
        paid_smoke.save("cleanup.json", dict(independent, **change))
        with pytest.raises(ValueError):
            paid_attention.finalize(original)
        assert not accepted.exists()
    paid_smoke.save("cleanup.json", independent)
    data = pilot.read(public)
    data["cases"]["s2048_d64"]["triplets"][0]["arms"]["B"]["timing"]["samples_ms"][2] = 42.0
    with pytest.raises(ValueError, match="measurement"):
        paid_attention.replay(data)
    public.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="measurements"):
        paid_attention.finalize(original)
    assert not accepted.exists()
