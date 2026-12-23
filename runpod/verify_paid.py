"""Independently validate downloaded CUDA evidence on the CPU Actions runner."""

import hashlib
import json
import tarfile
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from bo_kernel_tuner.configs.search_spaces import Workload, grid_size, search_space
from bo_kernel_tuner.tuner.worker import Measurement
from runpod.launch import load_config, make_plan, validate_junit, verify_study
from runpod.provider import SOURCE
from runpod.verify_m1 import verify_confirmations

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def unpack_results(archive, archive_root):
    """Verify a bounded single-root result archive before any experiment-specific replay."""
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)
        seen, size = set(), 0
        with tarfile.open(archive, "r:gz") as tar:
            for i, member in enumerate(tar):
                name = PurePosixPath(member.name)
                if (
                    i > 2000
                    or name.is_absolute()
                    or ".." in name.parts
                    or not name.parts
                    or name.as_posix() != member.name.rstrip("/")
                    or name.parts[0] != archive_root
                    or member.name in seen
                    or not (member.isdir() or member.isfile())
                ):
                    raise RuntimeError("Unsafe result archive")
                seen.add(member.name)
                size += member.size
                if size > 256 * 1024 * 1024:
                    raise RuntimeError("Expanded archive exceeds limit")
                if member.isfile():
                    target = destination / member.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, target.open("wb") as f:
                        while block := source.read(1024 * 1024):
                            f.write(block)
        output = destination / archive_root
        checksums = json.loads((output / "checksums.json").read_text())
        actual = {
            str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.rglob("*")
            if p.is_file() and p.name != "checksums.json"
        }
        if not actual or actual != checksums:
            raise RuntimeError("Result member checksum mismatch")
        yield output


@contextmanager
def _verified_archive(
    archive, *, suite="smoke", expected_gpu=None, transfer_sources=None, design=None
):
    """Shared structural gates; transfer callers must additionally verify warm provenance."""
    if suite not in {"smoke", "pilot"}:
        raise ValueError("Unsupported paid suite")
    if transfer_sources is not None and (suite != "pilot" or not transfer_sources):
        raise ValueError("Transfer verification requires pilot source bindings")
    archive_root = "faac-" + suite
    with unpack_results(archive, archive_root) as output:
        config = load_config(suite)
        if design is not None:
            from runpod.initialization_runner import DESIGN_SHA256, studies

            if transfer_sources is None:
                raise ValueError("Initialization requires the verified transfer source")
            plan = studies(design, config)
        else:
            plan = make_plan(config, with_transfer=transfer_sources is not None)
        if json.loads((output / "plan.json").read_text()) != plan:
            raise RuntimeError("Unexpected study plan")
        state = json.loads((output / "status.json").read_text())
        if (
            state.get("status") != "complete"
            or state.get("gpu_validation_passed") is not True
            or state.get("gpu_tests_passed") is not True
            or state.get("completed_studies") != len(plan)
        ):
            raise RuntimeError("Incomplete GPU results")
        gpu_tests = validate_junit(output / "gpu-tests.xml")
        manifest = json.loads((output / "manifest.json").read_text())
        fingerprint = hashlib.sha256()
        code_root = ROOT / "bo_kernel_tuner"
        for sub in ("kernels", "configs", "tuner"):
            for path in sorted((code_root / sub).glob("*.py")):
                fingerprint.update(str(path.relative_to(code_root)).encode())
                fingerprint.update(path.read_bytes())
        if (
            manifest.get("source_revision") != SOURCE
            or (
                design is not None
                and (
                    manifest.get("design_sha256") != DESIGN_SHA256
                    or state.get("gpu_test_count") != gpu_tests
                )
            )
            or manifest.get("config") != config
            or manifest.get("sources") != (transfer_sources if transfer_sources is not None else {})
            or manifest.get("code_fingerprint") != fingerprint.hexdigest()
            or manifest.get("runner_hash")
            != hashlib.sha256((ROOT / "runpod/launch.py").read_bytes()).hexdigest()
        ):
            raise RuntimeError("Workload provenance mismatch")
        if expected_gpu is not None and manifest.get("hardware", {}).get("name") != expected_gpu:
            raise RuntimeError("Archive GPU does not match allocated GPU")
        expected_studies = {output / item["path"] / "result.json" for item in plan}
        if set((output / "cases").rglob("result.json")) != expected_studies:
            raise RuntimeError("Unexpected search study set")
        versions = manifest.get("versions", {})
        if versions.get("torch") != "2.9.0+cu128" or versions.get("triton") != "3.5.0":
            raise RuntimeError("Unexpected CUDA software versions")
        for item in plan:
            case = item["case"]
            w = Workload(**case["workload"])
            space = search_space(w.kernel, case["profile"])
            expected = {
                "workload": w.signature(),
                "hardware": manifest["hardware"],
                "search_space": space,
                "method": "tpe"
                if design is not None or item["label"] == "tpe_warm"
                else item["label"],
                "seed": item["seed"],
                "budget": min(case["trials"], grid_size(space)),
                "measurement": asdict(Measurement(**config["measurement"])),
                "code_fingerprint": fingerprint.hexdigest(),
            }
            verify_study(output / item["path"], expected)
            if suite == "pilot":
                result = json.loads((output / item["path"] / "result.json").read_text())
                if result["attempts"] != expected["budget"] or [
                    t["number"] for t in result["trials"]
                ] != list(range(expected["budget"])):
                    raise RuntimeError("Pilot did not consume the declared equal attempt budget")
        confirmation_counts = verify_confirmations(output, plan, manifest, state)
        if design is not None:
            # Arm-specific comparisons replace the historical four-method figures.
            yield output, {**confirmation_counts, "gpu_tests": gpu_tests}
            return
        for case in config["cases"]:
            folder = output / "figures" / case["id"]
            for name in (
                "convergence.pdf",
                "tuning_time.pdf",
                "parameter_shift.pdf",
                "summary.csv",
                "paired_comparisons.csv",
            ):
                files = list(folder.rglob(name))
                if not files or any(not p.stat().st_size for p in files):
                    raise RuntimeError("Missing report")
        yield output, confirmation_counts


@contextmanager
def verified_archive(archive, *, suite="smoke", expected_gpu=None):
    """Cold-only public gate; a transfer archive cannot satisfy paid cold acceptance."""
    with _verified_archive(archive, suite=suite, expected_gpu=expected_gpu) as result:
        yield result


def verify_archive(archive, *, suite="smoke", expected_gpu=None):
    with verified_archive(archive, suite=suite, expected_gpu=expected_gpu) as (_, counts):
        return counts


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--suite", choices=("smoke", "pilot"), default="smoke")
    args = parser.parse_args()
    print(json.dumps(verify_archive(args.archive, suite=args.suite)))


if __name__ == "__main__":
    main()
