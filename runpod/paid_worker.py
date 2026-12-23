"""Injected into the pinned image; no RunPod or GitHub account credentials."""

import base64
import hashlib
import hmac
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/opt/bo-kernel-tuner")
SUITE = "smoke"
OUTPUT = Path("/tmp/faac-smoke")
ARCHIVE = OUTPUT.with_suffix(".tar.gz")
RESULT = {"status": "running"}
TOKEN = ""
CONFIRM_REPETITIONS = 6
SOURCE_RUN = None
EXPECTED_SOURCES = {}
INITIALIZATION_PLAN = None
INITIALIZATION_DRIVER = None


def suite_command():
    if SUITE == "attention":
        return [sys.executable, "-m", "runpod.attention", "--run", str(OUTPUT)]
    if INITIALIZATION_PLAN is not None:
        # Use -c to keep the pinned checkout first on the import path.
        return [
            sys.executable,
            "-c",
            "import runpy,sys;runpy.run_path(sys.argv.pop(1),run_name='__main__')",
            str(INITIALIZATION_DRIVER),
            str(INITIALIZATION_DRIVER.parent / "contract"),
            str(SOURCE_RUN),
            str(OUTPUT),
        ]
    command = [
        sys.executable,
        "-m",
        "runpod.launch",
        SUITE,
        "--output",
        str(OUTPUT),
        "--confirm-repetitions",
        str(CONFIRM_REPETITIONS),
    ]
    if SOURCE_RUN is not None:
        command += ["--source-run", str(SOURCE_RUN), "--source-seed", "0", "--top-k", "3"]
    return command


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def progress():
    """Only allowlisted counters/phase leave the running worker, never raw logs."""
    result = dict(RESULT)
    if result.get("status") != "running":
        return result
    result["phase"] = (
        "source_delivery" if result.get("phase") == "source_delivery" else "worker_startup"
    )
    if SUITE == "attention":
        result.update(
            phase="gpu_correctness" if not (OUTPUT / "gpu-tests.xml").is_file() else "analysis",
            completed_studies=len(list(OUTPUT.glob("s*_d*/winner.json"))),
            completed_confirmations=len(list(OUTPUT.glob("s*_d*/triplet-*.json"))),
        )
        return result
    try:
        state = json.loads((OUTPUT / "status.json").read_text())
        if not isinstance(state, dict):
            return result
        phase = state.get("phase", "")
        if isinstance(phase, str) and (
            phase in {"preflight", "gpu_correctness", "analysis", "complete"}
            or re.fullmatch(
                r"(?:confirmations/)?cases/[a-z0-9_]+/(?:grid|random|tpe|tpe_warm|cold|source_top3|random_legal3)-seed-[0-9]+",
                phase,
            )
        ):
            result["phase"] = phase
        for key in ("completed_studies", "completed_confirmations", "gpu_test_count"):
            value = state.get(key)
            if type(value) is int and 0 <= value <= 1000:
                result[key] = value
    except (OSError, ValueError, TypeError):
        pass  # A status file may be between atomic writes during startup/exit.
    return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + TOKEN):
            self.send_error(403)
            return
        if self.path == "/result":
            data = json.dumps(progress(), allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/archive" and RESULT.get("archive"):
            self.send_response(200)
            self.send_header("Content-Length", str(ARCHIVE.stat().st_size))
            self.end_headers()
            with ARCHIVE.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    self.wfile.write(block)
        else:
            self.send_error(404)


def wait_for_suite(child, deadline):
    """Subtract process startup from the same absolute worker cutoff."""
    remaining = max(0.0, deadline - time.time())
    code = child.wait(timeout=remaining)
    if time.time() > deadline:
        # wait(0) can return success for a child that already exited late.
        raise subprocess.TimeoutExpired(child.args, remaining)
    return code


def work(prepare=None):
    global RESULT
    source = os.environ["FAAC_SOURCE_SHA"]
    config_hash = os.environ["FAAC_CONFIG_SHA"]
    result = {
        "status": "rejected",
        "source_sha": source,
        "config_sha256": config_hash,
        "controller_sha": os.environ["FAAC_CONTROLLER_SHA"],
    }
    child = None
    try:
        if (ROOT / "SOURCE_REVISION").read_text().strip() != source:
            raise RuntimeError("image_revision_mismatch")
        config_file = (
            "runpod/attention.py" if SUITE == "attention" else f"runpod/configs/{SUITE}.json"
        )
        if digest(ROOT / config_file) != config_hash:
            raise RuntimeError("configuration_mismatch")
        if prepare is not None:
            result.update(prepare())
        deadline = float(os.environ["FAAC_DEADLINE"])
        if deadline - time.time() < 60:
            raise RuntimeError("startup_consumed_budget")
        # Exclusive marker prevents container restarts from rerunning the experiment.
        with Path("/tmp/faac-attempt-started").open("x") as f:
            f.write(source)
        environment = {
            k: v
            for k, v in os.environ.items()
            if k not in {"FAAC_RESULT_TOKEN", "RUNPOD_API_KEY", "GH_TOKEN", "GITHUB_TOKEN"}
        }
        with Path("/tmp/faac-suite.log").open("w") as log:
            child = subprocess.Popen(
                suite_command(),
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = wait_for_suite(child, deadline)
            except subprocess.TimeoutExpired:
                result["status"] = "partial"
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                raise RuntimeError("wall_time_limit") from None
        if code:
            raise RuntimeError("suite_failed")
        sys.path.insert(0, str(ROOT))
        if SUITE == "attention":
            from runpod.attention import verify

            verify(OUTPUT)
            result.update(status="accepted", run_id=os.environ["FAAC_RUN_ID"])
            return
        from bo_kernel_tuner.tuner.confirmation import verify_confirmation
        from bo_kernel_tuner.tuner.hardware import Hardware
        from runpod.launch import (
            expected_metadata,
            load_config,
            make_plan,
            validate_junit,
            verify_study,
        )

        manifest = json.loads((OUTPUT / "manifest.json").read_text())
        config = load_config(SUITE)
        if (
            manifest["source_revision"] != source
            or manifest["config"] != config
            or manifest.get("confirmation_repetitions") != CONFIRM_REPETITIONS
            or manifest.get("sources") != EXPECTED_SOURCES
        ):
            raise RuntimeError("manifest_mismatch")
        hardware = Hardware(**manifest["hardware"])
        plan = INITIALIZATION_PLAN or make_plan(config, with_transfer=SOURCE_RUN is not None)
        if json.loads((OUTPUT / "plan.json").read_text()) != plan:
            raise RuntimeError("study_plan_mismatch")
        for item in plan:
            study = {**item, "label": "tpe"} if INITIALIZATION_PLAN else item
            verify_study(OUTPUT / item["path"], expected_metadata(study, config, hardware))
            folder = OUTPUT / "confirmations" / item["path"]
            summary = verify_confirmation(folder)
            if (folder / "source-result.json").read_bytes() != (
                OUTPUT / item["path"] / "result.json"
            ).read_bytes() or summary["paired_repetitions"] != CONFIRM_REPETITIONS:
                raise RuntimeError("confirmation_mismatch")
        tests = validate_junit(OUTPUT / "gpu-tests.xml")
        state = json.loads((OUTPUT / "status.json").read_text())
        if (
            state["status"] != "complete"
            or not state["gpu_validation_passed"]
            or state["completed_studies"] != len(plan)
            or state.get("completed_confirmations") != len(plan)
        ):
            raise RuntimeError("incomplete_studies")
        result.update(
            status="accepted",
            studies=len(plan),
            confirmations=len(plan),
            paired_workers=len(plan) * CONFIRM_REPETITIONS,
            gpu_tests=tests,
            hardware=manifest["hardware"],
            versions=manifest["versions"],
        )
    except Exception as exc:
        # Fixed exception type only; paths, tokens and raw environment never returned.
        result["error_type"] = type(exc).__name__
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        if ARCHIVE.is_file() and 0 < ARCHIVE.stat().st_size <= 64 * 1024 * 1024:
            result["archive"] = {"size": ARCHIVE.stat().st_size, "sha256": digest(ARCHIVE)}
            if ARCHIVE.stat().st_size <= 128 * 1024:
                result["archive_inline_base64"] = base64.b64encode(ARCHIVE.read_bytes()).decode()
        # Keep failure diagnostics even if the separate binary download endpoint fails.
        status_file = OUTPUT / "status.json"
        if status_file.is_file():
            status = json.loads(status_file.read_text())
            result["suite_status"] = {
                key: status[key]
                for key in (
                    "status",
                    "phase",
                    "error",
                    "gpu_test_count",
                    "completed_studies",
                    "completed_confirmations",
                )
                if key in status
            }
        timing = OUTPUT.with_suffix(".timing.json")
        if timing.is_file():
            result["timing"] = json.loads(timing.read_text())
        RESULT = result


def main():
    global TOKEN, SUITE, OUTPUT, ARCHIVE
    SUITE = os.environ.get("FAAC_SUITE", "smoke")
    if SUITE not in {"smoke", "pilot", "attention"}:
        raise ValueError("Unsupported paid suite")
    OUTPUT = Path("/tmp/faac-" + SUITE)
    if SUITE == "attention":
        run_id = os.environ["FAAC_RUN_ID"]
        if not re.fullmatch("[0-9]+", run_id):
            raise ValueError("Invalid attention run ID")
        OUTPUT = Path("/tmp/faac-attention-" + run_id)
    ARCHIVE = OUTPUT.with_suffix(".tar.gz")
    TOKEN = os.environ.pop("FAAC_RESULT_TOKEN")
    server = ThreadingHTTPServer(("0.0.0.0", 8888), Handler)
    threading.Thread(target=work, daemon=True).start()
    # Controller deletes the Pod. Exiting alone does not prove billing stopped.
    server.serve_forever()


if __name__ == "__main__":
    main()
