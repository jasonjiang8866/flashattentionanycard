"""Frozen v1 parameters and reproducible, synthetic-only prompt splits."""

import hashlib
import itertools
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

PLAN_PATH = Path(__file__).resolve().parents[1] / "inference-speedrun-4090-v1.json"
PLAN_SHA256 = "fe1f8afcbe3d8f12464ca1e24f1bed5fcd3594b6c6686a31616695ce58ee27a7"
SCHEMA = "faac_cpu_fixture_v1"
GENERATOR = "ascii-shake256-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def parse(raw):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON number {value}")

    def exact_decimal(value):
        # Reject values which would silently alias a frozen JSON threshold.
        parsed = float(value)
        if Decimal(str(parsed)) != Decimal(value):
            raise ValueError("lossy JSON number")
        return parsed

    return json.loads(
        raw, object_pairs_hook=unique, parse_constant=invalid, parse_float=exact_decimal
    )


def read_plan(path=PLAN_PATH):
    plan = parse(path.read_bytes())
    # A new knob, type or threshold needs a new version and fresh holdouts.
    if digest(plan) != PLAN_SHA256:
        raise ValueError("unexpected speedrun plan, expected the exact proposed v1 contract")
    return plan


PLAN = read_plan()
SELECT = PLAN["selection"]
CONFIRM = PLAN["confirmation"]
PRIMARY = PLAN["workloads"]["primary"]
PRODUCT = SELECT["profile_product"]
PROFILES = [
    ("auto", "auto"),
    *itertools.product(PRODUCT["max_num_seqs"], PRODUCT["max_num_batched_tokens"]),
]


@dataclass(frozen=True)
class Window:
    phase: str
    seed: int
    arm: str
    profile: int
    concurrency: int
    requests: int
    slot: int = 0

    @property
    def key(self):
        return f"{self.phase}/{self.seed}/{self.arm}/{self.profile}/{self.concurrency}"

    def split(self, warmup):
        # Holdouts share prompts across A and B even when the locked C differs.
        key = f"primary/{self.phase}/{self.seed}"
        if self.phase in ("screen", "refine"):
            key += f"/c{self.concurrency}"
        if warmup:
            key = f"warmup/{SELECT['seed_warmup']}/{key}/slot{self.slot}"
        return key

    def count(self, warmup):
        return SELECT["warmup_requests_per_window"] if warmup else self.requests


def search_windows(phase, profiles):
    spec = SELECT[phase]
    for slot in range(spec["profiles"]):
        for arm in "AB" if slot % 2 == 0 else "BA":
            for c in spec["concurrency"]:
                yield Window(
                    phase, spec["seed"], arm, profiles[arm][slot], c, spec["requests"], slot
                )


def confirmation_windows(winners):
    for pair in CONFIRM["pairs"]:
        for arm in pair["order"]:
            for phase in ("capacity", "guard"):
                profile, c = winners[arm]
                yield Window(phase, pair["seed"], arm, profile, c, CONFIRM[phase]["requests"])


def prompt_ids(split, index, length):
    """Printable ASCII fixture tokenizer. No padding, BOS, EOS or model downloads."""
    label = f"{GENERATOR}/{split}/{index}/".encode("ascii")
    if type(index) is not int or index < 0 or type(length) is not int or len(label) >= length:
        raise ValueError("invalid prompt index or length")
    suffix = hashlib.shake_256(label).hexdigest(length).encode("ascii")
    return list((label + suffix)[:length])


def prompts(window, warmup):
    if window.phase == "pilot":
        from .pilot_inputs import inputs

        for request_id, _, ids in inputs(window, warmup):
            yield request_id, digest(ids)
        return
    split = window.split(warmup)
    for index in range(window.count(warmup)):
        ids = prompt_ids(split, index, PRIMARY["input"])
        yield f"{split}/{index}", hashlib.sha256(bytes(ids)).hexdigest()


def manifest():
    # Number all slots before search. Neither profile choice nor confirmation C
    # influences the prompt corpus, so placeholder settings suffice here.
    grid = dict.fromkeys("AB", range(len(PROFILES)))
    windows = itertools.chain(
        search_windows("screen", grid),
        search_windows("refine", grid),
        confirmation_windows(dict.fromkeys("AB", (0, 1))),
    )
    splits = {}
    seen = set()
    for window in windows:
        for warmup in (True, False):
            key = window.split(warmup)
            if key in splits:
                continue
            rows = list(prompts(window, warmup))
            for _, fingerprint in rows:
                if fingerprint in seen:
                    raise ValueError("duplicate prompt")
                seen.add(fingerprint)
            splits[key] = {"count": len(rows), "sha256": digest(rows)}
    return {
        "schema": SCHEMA,
        "synthetic": True,
        "protocol": PLAN["protocol"],
        "plan_sha256": PLAN_SHA256,
        "generator": GENERATOR,
        "clock": "relative_ns",
        "profiles": PROFILES,
        "splits": splits,
    }
