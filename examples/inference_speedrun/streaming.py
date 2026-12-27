"""Narrow streaming completions contract for the unscored, single-sequence pilot."""

from .contract import PLAN, PRIMARY, canonical, digest, parse
from .scoring import SECOND, clock

MODEL = PLAN["platform"]["model"]
REQUEST = PLAN["timed_request"]
TOKENIZER_SIZE = 151669  # Includes Qwen3 added tokens, excludes padded logits.
TIMEOUT_NS = REQUEST["timeout_s"] * SECOND


def completion_body(ids):
    if len(ids) != PRIMARY["input"] or any(
        type(i) is not int or not 0 <= i < TOKENIZER_SIZE for i in ids
    ):
        raise ValueError("invalid raw prompt IDs")
    fields = (
        "temperature",
        "n",
        "stream",
        "stream_interval",
        "return_token_ids",
        "add_special_tokens",
        "ignore_eos",
    )
    return canonical(
        {
            "model": MODEL,
            "prompt": ids,
            "max_tokens": PRIMARY["output"],
            "stream_options": {"include_usage": True},
            **{k: REQUEST[k] for k in fields},
        }
    )


def events(response, now, release):
    """Read vLLM's single data line per event. HTTP reads can split a line anywhere."""
    if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
        raise ValueError("expected a successful SSE response")
    pending = None
    total = 0
    previous = release
    while True:
        line = response.readline(65537)
        received = clock(now())
        if received < previous:
            raise ValueError("reversed client clock")
        previous = received
        if received - release >= TIMEOUT_NS:
            raise TimeoutError("pilot deadline exceeded")
        if not line:
            if pending is not None:
                raise ValueError("incomplete SSE event")
            return
        total += len(line)
        if len(line) > 65536 or total > 2**20 or not line.endswith(b"\n"):
            raise ValueError("oversized or incomplete SSE line")
        line = line.removesuffix(b"\n").removesuffix(b"\r")
        if line.startswith(b":"):
            continue
        if not line:
            if pending is not None:
                yield received, pending
                pending = None
        elif line.startswith(b"data:") and pending is None:
            pending = line[5:].strip()
        else:
            raise ValueError("unexpected SSE framing")


def receive(response, ids, now, release):
    """Validate identity, generated ID deltas, terminal reason, usage and final marker."""
    stream_id = None
    frames, output = [], []
    finished = usage = done = False
    for stamp, raw in events(response, now, release):
        if done:
            raise ValueError("event after DONE")
        if raw == b"[DONE]":
            if not usage:
                raise ValueError("DONE before length and usage")
            done = True
            continue
        event = parse(raw)
        if (
            type(event) is not dict
            or "error" in event
            or event.get("model") != MODEL
            or type(event.get("id")) is not str
            or not event["id"]
            or type(event.get("choices")) is not list
        ):
            raise ValueError("server error or wrong completion envelope")
        if stream_id is None:
            stream_id = event["id"]
        if event["id"] != stream_id:
            raise ValueError("mixed completion streams")
        choices = event["choices"]
        if not choices:
            counts = event.get("usage")
            expected = {
                "prompt_tokens": len(ids),
                "completion_tokens": len(output),
                "total_tokens": len(ids) + len(output),
            }
            if (
                not finished
                or usage
                or type(counts) is not dict
                or any(
                    type(counts.get(k)) is not int or counts[k] != v for k, v in expected.items()
                )
            ):
                raise ValueError("unexpected or inconsistent usage")
            usage = True
            frames.append([stamp, []])
            continue
        if (
            finished
            or len(choices) != 1
            or type(choices[0]) is not dict
            or type(choices[0].get("index")) is not int
            or choices[0]["index"] != 0
        ):
            raise ValueError("unexpected choice after finish or wrong sequence")
        choice = choices[0]
        echoed = choice.get("prompt_token_ids")
        if (not frames and canonical(echoed) != canonical(ids)) or (frames and echoed is not None):
            raise ValueError("missing, changed or repeated prompt IDs")
        delta = choice.get("token_ids")
        if (
            type(delta) is not list
            or any(type(i) is not int or not 0 <= i < TOKENIZER_SIZE for i in delta)
            or len(output) + len(delta) > PRIMARY["output"]
        ):
            raise ValueError("invalid token delta")
        frames.append([stamp, delta])
        output.extend(delta)
        if choice.get("finish_reason") is not None:
            if choice["finish_reason"] != "length" or len(output) != PRIMARY["output"]:
                raise ValueError("truncated or failed completion")
            finished = True
    if not done:
        raise ValueError("missing DONE")
    return frames, digest(output)
