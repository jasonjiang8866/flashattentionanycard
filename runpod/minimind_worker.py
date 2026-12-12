"""One offline MiniMind execution in the pinned GPU image. No provider credentials."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from zipfile import ZipFile

if __name__ == "__main__":
    import faac_base_worker as base
    import faac_receiver as receiver
else:
    from runpod import paid_worker as base
    from runpod import transfer_worker as receiver

TARGET = "NVIDIA GeForce RTX 4090"


class Handler(receiver.Handler):
    labels = set()

    def spec(self, label):
        size, digest = PARTS[label]
        return receiver.INPUT / label, size, digest


def unpack(parts, folder, destination, expected):
    destination.mkdir()
    bundle = destination / "input.zip"
    with bundle.open("xb") as output:
        for label, (size, digest) in sorted(parts.items()):
            part = folder / label
            if part.stat().st_size != size or base.digest(part) != digest:
                raise ValueError("MiniMind input chunk changed")
            with part.open("rb") as stream:
                shutil.copyfileobj(stream, output)
    if base.digest(bundle) != expected:
        raise ValueError("MiniMind input bundle changed")
    # Only the reviewed, hash-bound source files and wheels are installed.
    with ZipFile(bundle) as archive:
        for item in archive.infolist():
            name = item.filename
            if name not in {
                "model_minimind.py",
                "minimind_prefill.py",
                "full_sft_768.pth",
            } and not name.endswith(".whl"):
                raise ValueError("Unexpected input")
            if Path(name).name != name:
                raise ValueError("Unexpected input path")
            with archive.open(item) as source, (destination / name).open("xb") as target:
                shutil.copyfileobj(source, target)
    (destination / "model").mkdir()
    (destination / "model_minimind.py").rename(destination / "model/model_minimind.py")


def execute(folder):
    # Run the GPU tests and the benchmark in the same pinned environment.
    sys.path.insert(0, str(base.ROOT))
    from runpod.launch import gpu_preflight, gpu_tests

    (folder / "phase").write_text("device")
    hardware = gpu_preflight(0)
    if hardware.name != TARGET or list(hardware.capability) != [8, 9]:
        raise RuntimeError("Wrong GPU")
    (folder / "phase").write_text("gpu_tests")
    count = gpu_tests(folder, 0)
    (folder / "phase").write_text("offline_install")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--find-links",
            str(folder),
            "transformers==4.57.6",
        ],
        check=True,
    )
    (folder / "phase").write_text("prefill")
    sys.path.insert(0, str(folder))
    import minimind_prefill as runner

    argv = [
        "minimind_prefill",
        "--device",
        "cuda",
        "--minimind",
        str(folder),
        "--checkpoint",
        str(folder / "full_sft_768.pth"),
        "--output",
        str(folder / "report.json"),
    ]
    sys.argv = argv
    code = runner.main()
    report = json.loads((folder / "report.json").read_text())
    if (
        report["hardware"]["uuid"] != hardware.uuid
        or not hardware.uuid
        or hardware.uuid == "unknown"
    ):
        raise RuntimeError("GPU identity changed")
    # The example came through the verified bundle, outside the image's Git tree.
    report["faanycard_revision"] = os.environ["FAAC_CONTROLLER_SHA"]
    (folder / "evidence.json").write_text(
        json.dumps({"report": report, "gpu_tests": count}, allow_nan=False)
    )
    return code


def work():
    result = {
        "status": "rejected",
        "source_sha": os.environ["FAAC_SOURCE_SHA"],
        "controller_sha": os.environ["FAAC_CONTROLLER_SHA"],
        "config_sha256": os.environ["FAAC_CONFIG_SHA"],
        "run_id": os.environ["FAAC_RUN_ID"],
    }
    deadline = float(os.environ["FAAC_DEADLINE"])
    folder = Path("/tmp/faac-minimind")
    try:
        result["phase"] = "inputs"
        if (base.ROOT / "SOURCE_REVISION").read_text().strip() != result["source_sha"]:
            raise ValueError("Unexpected image revision")
        if not receiver.READY.wait(max(0, deadline - time.time())):
            raise TimeoutError
        unpack(PARTS, receiver.INPUT, folder, result["config_sha256"])
        result["phase"] = "gpu_checks_and_prefill"
        base.RESULT["phase"] = "gpu_correctness"
        # Bind all descendants, including pytest and pip, to the worker deadline.
        remaining = deadline - time.time()
        if remaining < 60:
            raise TimeoutError
        with (folder / "worker.log").open("w") as log:
            child = subprocess.Popen(
                [sys.executable, __file__, "execute", str(folder)],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                raise
        if (folder / "phase").is_file():
            result["phase"] = (folder / "phase").read_text()
        path = folder / "evidence.json"
        if path.exists():
            result.update(json.loads(path.read_text()))
            result["report_sha256"] = hashlib.sha256(
                json.dumps(result["report"], sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            if code == 0:
                result.update(status="accepted", phase="complete")
    except Exception as exc:
        result["error_type"] = type(exc).__name__
    finally:
        base.RESULT = result


if __name__ == "__main__":
    if sys.argv[1:2] == ["execute"]:
        raise SystemExit(execute(Path(sys.argv[2])))
    base.TOKEN = os.environ.pop("FAAC_RESULT_TOKEN")
    PARTS = json.loads(os.environ["FAAC_PARTS"])
    if not base.TOKEN or not 1 <= len(PARTS) <= 6:
        raise ValueError("Invalid worker inputs")
    Handler.labels = set(PARTS)
    base.RESULT["phase"] = "source_delivery"
    threading.Thread(target=work, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8888), Handler).serve_forever()
