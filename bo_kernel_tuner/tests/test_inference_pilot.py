"""No GPU, third-party tokenizer, model files or external endpoint in CI."""

import io
import json
import subprocess
import sys
from email.message import Message
from itertools import count

import pytest

from examples.inference_speedrun import pilot, pilot_inputs, streaming
from examples.inference_speedrun.contract import canonical, digest
from examples.inference_speedrun.scoring import SECOND

IDS = next(pilot_inputs.inputs(pilot_inputs.WINDOWS[0], False))[2]


class Response(io.BytesIO):
    status = 200

    def __init__(self, payload):
        super().__init__(payload)
        self.headers = Message()
        self.headers["Content-Type"] = "text/event-stream; charset=utf-8"


def read(data):
    return streaming.receive(Response(data), IDS, count().__next__, 0)


def test_known_tokenizer_corpus_and_pilot_budget():
    plan = pilot_inputs.plan()
    assert digest(plan) == "6fe9651ea7908b7fe87100c562f0cf63029304edfb29800f6ea61460c841731d"
    assert len(plan["splits"]) == 8 and plan["requests"] == 320
    assert (plan["input_tokens"], plan["expected_output_tokens"]) == (163840, 40960)
    assert plan["raw_kv_bytes_per_token"] == 147456
    assert plan["raw_kv_bytes_if_resident"]["32"] == 3019898880
    assert not plan["scored"] and plan["gpu_measurements"] == 0
    assert len(pilot_inputs.SHARDS) == 5
    assert max(IDS) < 151643 and 0 not in IDS


def test_reject_wrong_snapshot_and_prompt(tmp_path):
    source = tmp_path / "test"
    source.write_bytes(b"test")
    with pytest.raises(ValueError, match="SHA-256"):
        pilot_inputs.verify_file(source, {"bytes": 4, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="missing"):
        pilot_inputs.verify_snapshot(tmp_path, True)
    with pytest.raises(ValueError, match="prompt"):
        streaming.completion_body(IDS[:-1])


def test_body_and_stream_deltas():
    assert json.loads(streaming.completion_body(IDS)) == {
        "model": "Qwen/Qwen3-8B",
        "prompt": IDS,
        "n": 1,
        "temperature": 0,
        "max_tokens": 128,
        "stream": True,
        "stream_interval": 1,
        "return_token_ids": True,
        "ignore_eos": True,
        "add_special_tokens": False,
        "stream_options": {"include_usage": True},
    }
    stream = b": keepalive\r\n\r\n" + b"".join(pilot.fake_stream(IDS))
    frames, sha = read(stream)
    assert [len(ids) for _, ids in frames] == [4] * 32 + [0]
    assert [i for _, ids in frames for i in ids] == pilot.fake_ids(IDS)
    assert sha == digest(pilot.fake_ids(IDS))


@pytest.mark.parametrize(
    "change",
    [
        "error",
        "model",
        "mixed",
        "index",
        "choices",
        "prompt",
        "echo",
        "token",
        "token_type",
        "overflow",
        "missing_id",
        "early_stop",
        "short",
        "no_finish",
        "no_usage",
        "usage",
        "no_done",
        "extra",
        "partial",
        "multiline",
        "huge",
        "duplicate_key",
    ],
)
def test_corrupt_sse_never_yields_a_finished_request(change):
    raw = list(pilot.fake_stream(IDS))
    events = [json.loads(chunk[6:]) for chunk in raw[:-1]]
    first, second, last = (events[i]["choices"][0] for i in (0, 1, -2))
    if change == "error":
        events[0]["error"] = "simulated"
    elif change == "model":
        events[0]["model"] = "other"
    elif change == "mixed":
        events[1]["id"] = "other"
    elif change == "index":
        second["index"] = True
    elif change == "choices":
        events[0]["choices"].append(first)
    elif change == "prompt":
        first["prompt_token_ids"][0] += 1
    elif change == "echo":
        second["prompt_token_ids"] = IDS
    elif change == "token":
        second["token_ids"][0] = 151669
    elif change == "token_type":
        first["token_ids"][0] = True
    elif change == "overflow":
        last["token_ids"].append(15)
    elif change == "missing_id":
        del second["token_ids"]
    elif change == "early_stop":
        second["finish_reason"] = "stop"
    elif change == "short":
        last["token_ids"].pop()
    elif change == "no_finish":
        last["finish_reason"] = None
    elif change == "no_usage":
        events.pop()
    elif change == "usage":
        events[-1]["usage"]["completion_tokens"] = 127
    payload = b"".join(b"data: " + canonical(event) + b"\n\n" for event in events)
    if change != "no_done":
        payload += raw[-1]
    if change == "extra":
        payload += raw[-1]
    elif change == "partial":
        payload = payload[:-1]
    elif change == "multiline":
        payload = b"data: {}\n" + payload
    elif change == "huge":
        payload = b":" + b"x" * 65536 + b"\n" + payload
    elif change == "duplicate_key":
        payload = payload.replace(b'{"choices":', b'{"choices":[],"choices":', 1)
    with pytest.raises(ValueError):
        read(payload)


def test_deadline_and_transport_errors():
    payload = b"".join(pilot.fake_stream(IDS))
    with pytest.raises(TimeoutError):
        streaming.receive(Response(payload), IDS, lambda: 30 * SECOND, 0)
    with pytest.raises(ValueError, match="reversed"):
        streaming.receive(Response(payload), IDS, iter([4, 3]).__next__, 0)
    bad = Response(payload)
    bad.status = 503
    with pytest.raises(ValueError, match="SSE response"):
        streaming.receive(bad, IDS, lambda: 1, 0)


def test_real_loopback_and_untrusted_raw_replay(tmp_path):
    root = tmp_path / "trace"
    cmd = [sys.executable, "-S", "-m", "examples.inference_speedrun.pilot"]
    completed = subprocess.run(
        [*cmd, "loopback", str(root)], capture_output=True, text=True, check=True, timeout=90
    )
    result = json.loads(completed.stdout)
    assert result == pilot.replay(root)
    assert result["source"] == "synthetic_cpu_loopback" and result["scored"] is False
    assert result["gpu_measurements"] == 0 and "decision" not in result
    assert [v["requests"] for v in result["diagnostics"].values()] == [32] * 4
    stream = root / "requests.jsonl"
    lines = stream.read_bytes().splitlines(keepends=True)
    assert len(lines) == 320
    row = json.loads(lines[0])
    row["frames"][0][1][0] += 1
    row["output_sha256"] = digest([i for _, ids in row["frames"] for i in ids])
    lines[0] = canonical(row) + b"\n"
    stream.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="wrong synthetic response"):
        pilot.replay(root)
    stream.write_bytes(b"".join(lines[1:]))
    with pytest.raises(ValueError, match="invalid identity"):
        pilot.replay(root)
    with pytest.raises(FileExistsError):
        pilot.rehearse(root)
