"""Stage pinned MiniMind inputs and verify the one-shot 4090 result on CPU."""

import argparse
import base64
import hashlib
import json
import os
import re
import time
import zlib
from pathlib import Path
from zipfile import ZipFile

from bo_kernel_tuner.tuner.worker import sample_statistics
from runpod import paid_smoke as controller
from runpod.launch import sha256
from runpod.minimind_worker import TARGET, TRACE_FILES
from runpod.provider import IMAGE, SOURCE, finite
from runpod.transfer_safety import receipt_window, work_verified

STAGE = controller.ROOT / "minimind-input"
CHUNK = 48 * 1024 * 1024
MODEL_SHA = "333fd29bf3b25009542fad58a304b00a214fbadc0a379b669e1130e68d1cae53"
WEIGHTS_SHA = "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"
PLAN = {
    "suite": "minimind",
    "gpu": TARGET,
    "batch": 1,
    "lengths": [128, 512],
    "check_lengths": [127, 128, 512],
    "warmup": 10,
    "repeats": 30,
    "op_inner": 32,
    "seed": 42,
    "weights_sha256": WEIGHTS_SHA,
    "model_sha256": MODEL_SHA,
}
WORKERS = {
    "faac_base_worker.py": "paid_worker.py",
    "faac_receiver.py": "transfer_worker.py",
    "minimind_worker.py": "minimind_worker.py",
}


def trace_sources():
    return {name: sha256(controller.ROOT / "examples" / name) for name in TRACE_FILES}


def stage():
    model = STAGE / "model_minimind.py"
    weights = STAGE / "full_sft_768.pth"
    if sha256(model) != MODEL_SHA or sha256(weights) != WEIGHTS_SHA:
        raise ValueError("Pinned MiniMind model or weights differ")
    wheels = sorted(STAGE.glob("*.whl"))
    if not any(p.name.startswith("transformers-4.57.6-") for p in wheels):
        raise ValueError("Missing Transformers wheel")
    bundle = STAGE / "input.zip"
    runner = controller.ROOT / "examples/minimind_prefill.py"
    sources = trace_sources() if controller.trace_mode() else {}
    runners = [runner.parent / name for name in sources] or [runner]
    with ZipFile(bundle, "w") as archive:
        for path in [*runners, model, weights, *wheels]:
            archive.write(path, path.name)
    parts = {}
    with bundle.open("rb") as stream:
        while data := stream.read(CHUNK):
            label = f"part{len(parts)}"
            (STAGE / label).write_bytes(data)
            parts[label] = [len(data), hashlib.sha256(data).hexdigest()]
    if len(parts) > 6:
        raise ValueError("MiniMind input bundle too large")
    manifest = {
        "trace_sources": sources,
        "parts": parts,
        "config_sha256": sha256(bundle),
        "runner_sha256": sha256(runner),
        "wheels": {p.name: sha256(p) for p in wheels},
    }
    (STAGE / "inputs.json").write_text(json.dumps(manifest))


def provenance(head):
    manifest = json.loads((STAGE / "inputs.json").read_text())
    if manifest["trace_sources"] != (trace_sources() if controller.trace_mode() else {}):
        raise ValueError("Diagnostic sources changed after staging")
    if manifest["runner_sha256"] != sha256(controller.ROOT / "examples/minimind_prefill.py"):
        raise ValueError("Runner changed after staging")
    return {
        **manifest,
        "controller_sha": head,
        "image_source_sha": SOURCE,
        "image": IMAGE,
        "suite": "minimind",
        "worker_sha256": {
            name: sha256(controller.ROOT / "runpod" / name) for name in WORKERS.values()
        },
    }


def bound_parts(evidence):
    paths = {}
    combined = hashlib.sha256()
    for i, (label, (size, digest)) in enumerate(sorted(evidence["parts"].items())):
        if label != f"part{i}" or i >= 6 or not 0 < size <= CHUNK:
            raise ValueError("Unexpected input chunk")
        path = STAGE / label
        if path.stat().st_size != size or sha256(path) != digest:
            raise ValueError("MiniMind input chunk changed")
        combined.update(path.read_bytes())
        paths[label] = path
    if not paths or combined.hexdigest() != evidence["config_sha256"]:
        raise ValueError("MiniMind input binding mismatch")
    return paths


def worker_payload(evidence):
    bound_parts(evidence)
    sources = {}
    for filename, name in WORKERS.items():
        data = (controller.ROOT / "runpod" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != evidence["worker_sha256"][name]:
            raise ValueError("Worker changed after preflight")
        sources[filename] = data.decode()
    encoded = base64.b64encode(zlib.compress(json.dumps(sources).encode())).decode()
    # Start a real script so the bounded child can import the injected modules.
    code = f"""import base64,json,os,sys,zlib
from pathlib import Path
folder = Path('/tmp/faac-minimind-worker')
folder.mkdir()
for name, source in json.loads(zlib.decompress(base64.b64decode({encoded!r}))).items():
    (folder / name).write_text(source)
os.execv(sys.executable, [sys.executable, '-u', str(folder / 'minimind_worker.py')])
"""
    env = {"FAAC_PARTS": json.dumps(evidence["parts"])}
    if controller.trace_mode():
        if evidence["trace_sources"] != trace_sources():
            raise ValueError("Diagnostic sources changed before launch")
        env["FAAC_MINIMIND_TRACE"] = "1"
    return code, env


def deliver_inputs(url, token, deadline):
    from runpod.paid_transfer import deliver_files

    evidence = json.loads((controller.OUT / "preflight.json").read_text())
    deliver_files(url, token, deadline, bound_parts(evidence))


def check_error(item, atol, rtol):
    if (
        item["passed"] is not True
        or item["atol"] != atol
        or item["rtol"] != rtol
        or not finite(item["max_abs"])
        or not finite(item["mean_abs"])
        or item["mean_abs"] > item["max_abs"]
    ):
        raise ValueError("Numerical gate failed")


def check_timings(item, tokens=None):
    medians = []
    for arm in ("native", "triton"):
        stats = item[arm]
        samples = stats["samples_ms"]
        if len(samples) != PLAN["repeats"]:
            raise ValueError("Timing sample count mismatch")
        expected = sample_statistics(samples)
        median = expected["latency_ms"]
        if tokens:
            expected["tokens_per_second"] = tokens * 1000 / median
        if stats != expected:
            raise ValueError("Timing summary mismatch")
        medians.append(median)
    native, triton = medians
    ratio = native / triton
    if (
        item["speedup"] != ratio
        or item["latency_change_pct"] != (triton / native - 1) * 100
        or (tokens and item["tokens_per_second_change_pct"] != (ratio - 1) * 100)
    ):
        raise ValueError("Relative change mismatch")
    return ratio


def verify_result(evidence, result, run_id):
    if result.get("status") != "accepted":
        raise ValueError(
            "MiniMind worker failed, inspect result.json for phase and numerical errors"
        )
    report = result["report"]
    digest = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if (
        result["run_id"] != run_id
        or result["report_sha256"] != digest
        or result["source_sha"] != SOURCE
        or result["controller_sha"] != evidence["controller_sha"]
        or result["config_sha256"] != evidence["config_sha256"]
        or type(result["gpu_tests"]) is not int
        or result["gpu_tests"] < 25
    ):
        raise ValueError("MiniMind worker binding mismatch")
    expected = {
        "faanycard_revision": evidence["controller_sha"],
        "minimind_revision": "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98",
        "weights": {
            "source": "jingyaogong/minimind-3-pytorch/full_sft_768.pth",
            "revision": "edba70ec15e06bc4280fbb96ac3383d73a7eab91",
            "sha256": WEIGHTS_SHA,
        },
        "parameters": 63912192,
        "device": "cuda",
        "backend": "triton",
        "cuda_status": "passed",
        "torch": "2.9.0+cu128",
        "triton": "3.5.0",
        "cuda": "12.8",
        "transformers": "4.57.6",
        "dtype": "torch.float16",
        "batch": 1,
        "input_seed": 42,
        "replaced_norms": 16,
        "kernel_params": {"ROWS_PER_CTA": 4, "num_warps": 4, "BLOCK": 1024},
        "protocol": {
            "timer": "synchronized eager wall time, alternating AB/BA",
            "warmup_per_arm": 10,
            "repeats_per_arm": 30,
            "op_calls_per_sample": 32,
            "prefills_per_sample": 1,
        },
    }
    gpu = report["hardware"]
    if (
        any(report.get(k) != v for k, v in expected.items())
        or report["passed"] is not True
        or report["use_cache"] is not False
        or report["logits_to_keep"] != 0
        or gpu["name"] != TARGET
        or gpu["capability"] != [8, 9]
        or not gpu["uuid"]
        or gpu["uuid"] == "unknown"
        or not gpu["driver_version"]
        or set(report["correctness"]) != {"127", "128", "512"}
        or set(report["timings"]) != {"128", "512"}
    ):
        raise ValueError("MiniMind hardware, inputs or protocol mismatch")
    names = {
        f"model.layers.{i}.{n}"
        for i in range(8)
        for n in ("input_layernorm", "post_attention_layernorm")
    }
    if report["eps"] != dict.fromkeys(names, 1e-6):
        raise ValueError("Unexpected decoder eps")
    for length, checks in report["correctness"].items():
        if (
            checks["passed"] is not True
            or checks["logits_shape"] != [1, int(length), 6400]
            or checks["calls_by_layer"] != dict.fromkeys(names, 1)
            or set(checks["layers"]) != names
        ):
            raise ValueError("Incomplete norm or logits coverage")
        check_error(checks["logits"], 0.05, 0.01)
        for layer in checks["layers"].values():
            check_error(layer, 0.002, 0.002)
    summary = {}
    for length, timing in report["timings"].items():
        if timing["op_calls_including_warmup"] != 970 or timing[
            "prefill_calls_including_warmup"
        ] != dict.fromkeys(names, 40):
            raise ValueError("Timing calls mismatch")
        summary[length] = {
            "rmsnorm_speedup": check_timings(timing["rmsnorm"]),
            "prefill_speedup": check_timings(timing["prefill"], int(length)),
        }
    return {"report_sha256": digest, "speedups": summary}


def verify_execution(evidence, result, run_id, directory):
    summary = verify_result(evidence, result, run_id)
    if controller.trace_mode():
        from runpod.minimind_trace_check import verify_traces

        if evidence["trace_sources"] != trace_sources():
            raise ValueError("Diagnostic source mismatch")
        summary["diagnostics"] = verify_traces(result, directory / "minimind.tar.gz", check_timings)
    return summary


def verify_download(evidence, result, *, state):
    summary = verify_execution(evidence, result, state["run_id"], controller.OUT)
    now = time.time()
    work_verified(state["started_epoch"], state["deadline_epoch"], now)
    controller.save(
        "acceptance.json", {**summary, "status": "cleanup_pending", "verified_epoch": now}
    )


def finalize(origin, run_id, head):
    controller.save("minimind-acceptance.json", {"status": "unverified"})

    def read(name):
        return json.loads((origin / (name + ".json")).read_text())

    state, evidence, allocation = read("provision"), read("preflight"), read("allocation")
    original, pending = read("cleanup"), read("acceptance")
    independent = json.loads((controller.OUT / "cleanup.json").read_text())
    cost = controller.quote(state["cost"]["gpu_hourly_usd"], suite="minimind")
    limits = controller.policy("minimind")
    name = limits.authorization + "-" + run_id
    if (
        controller.git("rev-parse", "HEAD") != head
        or evidence["controller_sha"] != head
        or state["controller_sha"] != head
        or state["config_sha256"] != evidence["config_sha256"]
        or evidence["worker_sha256"]
        != {name: sha256(controller.ROOT / "runpod" / name) for name in WORKERS.values()}
        or state["name"] != name
        or state["run_id"] != run_id
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", state["pod_id"] or "")
        or state["pod_id"] != allocation["id"]
        or allocation["gpu"] != TARGET
        or allocation["data_center"] not in evidence["regions"]
        or not finite(allocation["observed_hourly_usd"], 0.001)
        or allocation["observed_hourly_usd"] > cost["gpu_hourly_usd"] + controller.DISK_HOURLY
        or evidence["gpu"] != TARGET
        or evidence["image"] != IMAGE
        or evidence["image_source_sha"] != SOURCE
        or evidence["plan"] != controller.workload_plan("minimind")
        or evidence["status"] != "preflight_passed"
        or evidence["runner_sha256"] != sha256(controller.ROOT / "examples/minimind_prefill.py")
        or evidence["cost"] != cost
        or state["cost"] != cost
        or state["deadline_epoch"] != state["started_epoch"] + cost["work_seconds"]
    ):
        raise ValueError("MiniMind allocation mismatch")
    for check in [original, independent]:
        if (
            check["name"] != name
            or check["status"] != "verified_absent"
            or check["consecutive_absent_checks"] < 8
            or check["checked_epoch"] > time.time() + 300
        ):
            raise ValueError("Missing independent absence")
    receipt_window(
        state,
        pending,
        original,
        independent,
        run_id=run_id,
        observer_run_id=os.environ["GITHUB_RUN_ID"],
        observer_run_attempt=os.environ["GITHUB_RUN_ATTEMPT"],
        limits=limits,
    )
    elapsed = independent["checked_epoch"] - state["started_epoch"]
    estimate = elapsed * (cost["gpu_hourly_usd"] + controller.DISK_HOURLY) / 3600
    if (
        elapsed + limits.prior_seconds > limits.total_seconds
        or estimate + limits.prior_usd > limits.approved_usd
    ):
        raise ValueError("Budget exceeded")
    summary = verify_execution(evidence, read("result"), run_id, origin)
    if pending != {
        **summary,
        "status": "cleanup_pending",
        "verified_epoch": pending["verified_epoch"],
    }:
        raise ValueError("Original acceptance differs")
    accepted = {
        **summary,
        "status": "accepted",
        "run_id": run_id,
        "controller_sha": head,
        "incremental_estimate_usd": estimate,
        "elapsed_seconds": elapsed,
        "original_cleanup": original,
        "independent_cleanup": independent,
    }
    controller.save("minimind-acceptance.json", accepted)
    print(json.dumps(accepted))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stage", "finalize"])
    args = parser.parse_args()
    if args.mode == "stage":
        stage()
    else:
        finalize(
            Path("original-minimind"), os.environ["ORIGIN_RUN_ID"], os.environ["ORIGIN_HEAD_SHA"]
        )
