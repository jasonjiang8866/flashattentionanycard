"""Pinned Qwen3 inputs for the unscored stock pilot. No model or network access."""

import hashlib
from pathlib import Path

from .contract import PLAN, PLAN_SHA256, PRIMARY, Window, digest, parse

PLATFORM = PLAN["platform"]
PILOT = PLAN["unscored"]["pilot"]
MANIFEST = Path(__file__).with_name("qwen3-8b.json")
FILES = parse(MANIFEST.read_bytes())
SCHEMA = "faac_stock_pilot_loopback_v1"
SHARDS = {name for name in FILES["files"] if name.endswith(".safetensors")}
WINDOWS = tuple(
    Window("pilot", PILOT["seed"], "A", 0, c, PILOT["requests"]) for c in PILOT["concurrency"]
)


def prompt(request_id):
    """Sixteen synthetic telemetry records. Each record has exactly 32 Qwen3 IDs.

    A tiny fixed vocabulary makes the same token stream available in offline CI.
    verify_snapshot checks every whole prompt against the upstream fast tokenizer.
    """
    sites = (("north", 10200), ("south", 9806), ("east", 10984), ("west", 9710))
    source = hashlib.shake_256(request_id.encode("ascii")).digest(16 * 20)
    text, ids = [], []
    for start in range(0, len(source), 20):
        site, site_id = sites[source[start] % len(sites)]
        numbers = [x % 10 for x in source[start + 1 : start + 20]]
        unit, zone, temp, speed, pressure = (
            numbers[:6],
            numbers[6:9],
            numbers[9:12],
            numbers[12:16],
            numbers[16:],
        )
        digits = "".join(map(str, numbers))
        text.append(
            f"Unit {digits[:6]} site {site} zone {digits[6:9]} temperature {digits[9:12]} "
            f"speed {digits[12:16]} pressure {digits[16:]}\n"
        )
        # 220 is a space, 198 a newline and the ten decimal digits start at ID 15.
        for prefix, value in (
            ([4562], unit),
            ([2747, site_id, 10143], zone),
            ([9315], temp),
            ([4628], speed),
            ([7262], pressure),
        ):
            ids.extend([*prefix, 220, *(15 + digit for digit in value)])
        ids.append(198)
    return "".join(text), ids


def inputs(window, warmup):
    if window not in WINDOWS:
        raise ValueError("only the four stock pilot loads are permitted")
    split = f"pilot/{PILOT['seed']}/primary/c{window.concurrency}"
    if warmup:
        split = f"warmup/{PLAN['selection']['seed_warmup']}/{split}"
    for i in range(window.count(warmup)):
        request_id = f"{split}/{i}"
        text, ids = prompt(request_id)
        yield request_id, text, ids


def plan(tokenizer=None):
    if (
        FILES["revision"] != PLATFORM["weights_and_tokenizer_revision"]
        or FILES["model"] != PLATFORM["model"]
        or len(SHARDS) != 5
    ):
        raise ValueError("snapshot does not match the planned model")
    seen = set()
    splits = {}
    for window in WINDOWS:
        for warmup in (True, False):
            ordered = []
            for request_id, text, ids in inputs(window, warmup):
                fingerprint = digest(ids)
                if len(ids) != PRIMARY["input"] or fingerprint in seen:
                    raise ValueError("wrong length or duplicate pilot prompt")
                if tokenizer is not None:
                    encoded = tokenizer.encode(text, add_special_tokens=False)
                    if (
                        encoded.ids != ids
                        or any(encoded.special_tokens_mask)
                        or tokenizer.decode(ids) != text
                    ):
                        raise ValueError("tokenizer does not reproduce the frozen pilot input")
                seen.add(fingerprint)
                ordered.append((request_id, fingerprint))
            splits[ordered[0][0].rsplit("/", 1)[0]] = digest(ordered)
    kv = 2 * PLATFORM["layers"] * PLATFORM["kv_heads"] * PLATFORM["head_dim"] * 2
    return {
        "schema": SCHEMA,
        "scored": False,
        "gpu_measurements": 0,
        "plan_sha256": PLAN_SHA256,
        "model_manifest_sha256": digest(FILES),
        "model_revision": FILES["revision"],
        "requests": len(seen),
        "input_tokens": len(seen) * PRIMARY["input"],
        "expected_output_tokens": len(seen) * PRIMARY["output"],
        "splits": splits,
        "expected_shard_bytes": sum(FILES["files"][name]["bytes"] for name in SHARDS),
        "raw_kv_bytes_per_token": kv,
        "raw_kv_bytes_if_resident": {
            str(c): c * kv * (PRIMARY["input"] + PRIMARY["output"]) for c in PILOT["concurrency"]
        },
    }


def verify_file(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"missing file or wrong size: {path.name}")
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != spec["sha256"]:
        raise ValueError(f"wrong SHA-256: {path.name}")


def verify_snapshot(root, weights):
    """Hash local bytes before loading the tokenizer. Never invoke model code."""
    for name, spec in FILES["files"].items():
        if weights or name not in SHARDS:
            verify_file(root / name, spec)
    if weights and {p.name for p in root.glob("*.safetensors")} != SHARDS:
        raise ValueError("unexpected shard set")
    index = parse((root / "model.safetensors.index.json").read_bytes())
    if set(index["weight_map"].values()) != SHARDS:
        raise ValueError("wrong shard index")
    from tokenizers import Tokenizer, __version__

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    return {
        **plan(tokenizer),
        "tokenizers_version": __version__,
        "tokenizer_checked": True,
        "weight_shards_checked": len(SHARDS) if weights else 0,
        "weight_tensor_bytes_from_index": index["metadata"]["total_size"],
    }
