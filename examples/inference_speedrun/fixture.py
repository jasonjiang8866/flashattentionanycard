"""Deterministic fake streams. No inference, sockets, GPU or wall-clock sleeps."""

import hashlib
from fractions import Fraction

from .contract import PLAN, PRIMARY, canonical, digest, manifest, prompts
from .replay import checksums, evaluate
from .scoring import MS, SECOND


def stream(request_id, prompt_sha, window, release, duration, ttft):
    # Deliberately include metadata and multi-ID frames, including a final flush.
    tokens = list(hashlib.shake_256(request_id.encode()).digest(PRIMARY["output"]))
    first, last = release + ttft, release + duration - 5 * MS
    frames = [[release + MS, []]]
    for i in range(32):
        frames.append([first + (last - first) * i // 31, tokens[4 * i : 4 * i + 4]])
    frames.append([last + MS, []])
    return {
        "window": window.key,
        "request_id": request_id,
        "prompt_sha256": prompt_sha,
        "output_sha256": digest(tokens),
        "release_ns": release,
        "send_ns": release + MS,
        "frames": frames,
        "done_ns": release + duration,
        "finish": "length",
        "attempt": 1,
    }


def rows(w, warmup=False, rate=None):
    # Known optima at C=8 and C=16, with synthetic SLO misses above each.
    target, preferred = (8, 1) if w.arm == "A" else (16, 4)
    duration = (3125 + ((w.profile - preferred) % 7) * 60) * MS
    misses = 0
    if w.phase == "capacity" and not warmup:
        misses = 6 if w.arm == "A" else 8
        if w.arm == "B":
            duration += (0, -125, 125, 75, -75, 0)[w.seed - 801] * MS
    for i, (request_id, sha) in enumerate(prompts(w, warmup)):
        if rate is None:
            release = (i // w.concurrency) * duration
        else:
            release = round(Fraction(i * SECOND, 1) / rate)
        late = i < misses or (rate is None and w.concurrency > target)
        yield stream(request_id, sha, w, release, duration, (501 if late else 300) * MS)


def quality_fixture():
    spec = PLAN["quality"]
    n = spec["teacher_forced_sequences"] * spec["teacher_forced_positions_per_sequence"]
    return {
        stage: {
            role: dict(
                positions=n,
                top1_matches=n,
                nll_delta_micronats=0,
                tasks=128,
                stock_correct=120,
                correct=120,
                load_stock_correct=120,
                load_correct=120,
                isolation_errors=0,
                kernel_errors=0,
            )
            for role in ("stock_repeat", "candidate")
        }
        for stage in ("development", "confirmation")
    }


def create(root):
    root.mkdir(parents=True, exist_ok=False)
    meta = manifest()
    quality = quality_fixture()
    (root / "manifest.json").write_bytes(canonical(meta))
    (root / "quality.json").write_bytes(canonical(quality))

    with (root / "requests.jsonl").open("xb") as output:

        def generate(w, warmup, rate):
            for row in rows(w, warmup, rate):
                output.write(canonical(row) + b"\n")
                yield row

        def freeze(record):
            output.flush()
            (root / "freeze.json").write_bytes(canonical(record))

        result = evaluate(generate, freeze, quality, digest(meta))
    (root / "SHA256SUMS").write_text(checksums(root), encoding="ascii")
    return result
