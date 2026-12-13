"""Injected upload receiver; executes the unchanged pinned-image pilot once with source ranks."""

import hashlib
import hmac
import json
import os
import re
import sys
import tarfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

if "faac_base_worker" in sys.modules:
    base = sys.modules["faac_base_worker"]
else:
    from runpod import paid_worker as base  # CPU tests; production injects this exact module.

TARGET_GPU = "NVIDIA GeForce RTX 5090"
TARGET_CAPABILITY = [12, 0]
INPUT = Path("/tmp/faac-transfer-input")
READY = threading.Event()
LOCK = threading.Lock()
RECEIVED = set()


def input_spec(label):
    prefix = "FAAC_SOURCE_ARCHIVE" if label == "source" else "FAAC_CONTRACT"
    size, digest = int(os.environ[prefix + "_BYTES"]), os.environ[prefix + "_SHA"]
    limit = 64 * 1024 * 1024 if label == "source" else 128 * 1024
    if not 0 < size <= limit or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid transfer input binding")
    return INPUT / label, size, digest


class Handler(base.Handler):
    labels = {"source", "contract"}

    def spec(self, label):
        return input_spec(label)

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + base.TOKEN):
            self.send_error(403)
            return
        if self.path not in {"/" + label for label in self.labels}:
            self.send_error(404)
            return
        label = self.path[1:]
        try:
            path, size, digest = self.spec(label)
            if self.headers.get("Transfer-Encoding") or self.headers.get_all("Content-Length") != [
                str(size)
            ]:
                raise ValueError("Input length mismatch")
            self.connection.settimeout(30)
            # Serialize writes to avoid a retried upload replacing a file during verification.
            with LOCK:
                INPUT.mkdir(exist_ok=True)
                temporary = path.with_suffix(".partial")
                try:
                    hasher, remaining = hashlib.sha256(), size
                    with temporary.open("wb") as stream:
                        while remaining:
                            block = self.rfile.read(min(remaining, 1024 * 1024))
                            if not block:
                                raise ValueError("Truncated input")
                            stream.write(block)
                            hasher.update(block)
                            remaining -= len(block)
                    if hasher.hexdigest() != digest:
                        raise ValueError("Input digest mismatch")
                    if label not in RECEIVED:
                        temporary.replace(path)
                        RECEIVED.add(label)
                    if RECEIVED == self.labels:
                        READY.set()
                finally:
                    temporary.unlink(missing_ok=True)
            self.send_response(204)
            self.end_headers()
        except (OSError, ValueError, KeyError):
            self.send_error(400)


def extract_source(archive, destination):
    destination.mkdir()  # Never merge into stale or partially extracted evidence.
    seen, size = set(), 0
    with tarfile.open(archive, "r:gz") as tar:
        for i, member in enumerate(tar):
            name = PurePosixPath(member.name)
            canonical = name.as_posix()
            if (
                i > 2000
                or name.is_absolute()
                or ".." in name.parts
                or not name.parts
                or canonical != member.name.rstrip("/")
                or name.parts[0] != "faac-pilot"
                or canonical in seen
                or not (member.isdir() or member.isfile())
            ):
                raise ValueError("Unsafe source archive")
            seen.add(canonical)
            size += member.size
            if size > 256 * 1024 * 1024:
                raise ValueError("Expanded source exceeds limit")
            if member.isfile():
                target = destination / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open("wb") as output:
                    while block := source.read(1024 * 1024):
                        output.write(block)
    return destination / "faac-pilot"


def prepare():
    base.RESULT["phase"] = "source_delivery"
    remaining = float(os.environ["FAAC_DEADLINE"]) - time.time()
    if remaining <= 0 or not READY.wait(remaining):
        raise RuntimeError("Source delivery deadline")
    for label in ("source", "contract"):
        path, size, digest = input_spec(label)
        if path.stat().st_size != size or base.digest(path) != digest:
            raise ValueError("Transferred evidence changed")
    contract = json.loads((INPUT / "contract").read_text())
    sys.path.insert(0, str(base.ROOT))
    from runpod.launch import gpu_preflight, load_config, make_plan, source_candidates

    config = load_config("pilot")
    protocol = "cross_architecture_pilot_v1"
    plan = make_plan(config, with_transfer=True)
    if base.INITIALIZATION_DRIVER is not None:
        import runpy

        protocol = "transfer_initialization_v1"
        driver = base.INITIALIZATION_DRIVER
        if base.digest(driver) != os.environ["FAAC_INITIALIZATION_RUNNER_SHA"]:
            raise ValueError("Injected initialization driver changed")
        plan = runpy.run_path(str(driver))["studies"](contract["design"], config)
        base.INITIALIZATION_PLAN = plan
    if (
        contract.get("protocol") != protocol
        or contract.get("source_seed") != 0
        or contract.get("top_k") != 3
        or contract.get("config") != config
        or contract.get("target_plan") != plan
        or contract["source"]["archive_sha256"] != os.environ["FAAC_SOURCE_ARCHIVE_SHA"]
        or contract["source"]["source_revision"] != os.environ["FAAC_SOURCE_SHA"]
        or contract["target"]
        != {"gpu": TARGET_GPU, "capability": TARGET_CAPABILITY, "hardware_verified": False}
    ):
        raise ValueError("Transfer contract scope mismatch")
    hardware = gpu_preflight(0)
    if (
        hardware.name != TARGET_GPU
        or list(hardware.capability) != TARGET_CAPABILITY
        or not hardware.uuid
        or hardware.uuid.lower() == "unknown"
        or hardware.uuid == contract["source"]["hardware"]["uuid"]
    ):
        raise ValueError("Allocated hardware is not the reviewed different architecture")
    source = extract_source(INPUT / "source", INPUT / "extracted")
    _, sources = source_candidates(
        SimpleNamespace(source_run=source, source_seed=0, top_k=3), config, hardware
    )
    if sources != contract["sources"]:
        raise ValueError("Transferred source studies differ from contract")
    base.SOURCE_RUN, base.EXPECTED_SOURCES = source, sources
    return {
        "source_archive_sha256": os.environ["FAAC_SOURCE_ARCHIVE_SHA"],
        "contract_sha256": os.environ["FAAC_CONTRACT_SHA"],
    }


def main():
    base.SUITE = "pilot"
    base.OUTPUT = Path("/tmp/faac-pilot")
    base.ARCHIVE = base.OUTPUT.with_suffix(".tar.gz")
    base.TOKEN = os.environ.pop("FAAC_RESULT_TOKEN")
    if not base.TOKEN:
        raise ValueError("Missing transfer token")
    for label in ("source", "contract"):
        input_spec(label)
    threading.Thread(target=base.work, args=(prepare,), daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8888), Handler).serve_forever()


if __name__ == "__main__":
    main()
