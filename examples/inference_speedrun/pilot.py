"""Exercise the stock pilot client against its own CPU loopback server. No live target."""

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path

from .contract import PRIMARY, canonical, digest, parse
from .pilot_inputs import WINDOWS, inputs, plan, verify_snapshot
from .scoring import SECOND, score_window
from .streaming import MODEL, REQUEST, TIMEOUT_NS, completion_body, receive

LOCAL = "127.0.0.1"


def fake_ids(ids):
    return list(hashlib.shake_256(canonical(ids)).digest(PRIMARY["output"]))


def fake_stream(ids):
    """Simulate grouped deltas and a separate usage event, including a metadata-only frame."""
    output = fake_ids(ids)
    base = {"id": f"cpu-{digest(ids)}", "model": MODEL, "object": "text_completion"}
    for i in range(0, len(output), 4):
        choice = {
            "index": 0,
            "text": "test",
            "token_ids": output[i : i + 4],
            "finish_reason": "length" if i + 4 == len(output) else None,
        }
        if i == 0:
            choice["prompt_token_ids"] = ids
        yield b"data: " + canonical({**base, "choices": [choice]}) + b"\n\n"
    usage = {
        "prompt_tokens": len(ids),
        "completion_tokens": len(output),
        "total_tokens": len(ids) + len(output),
    }
    yield b"data: " + canonical({**base, "choices": [], "usage": usage}) + b"\r\n\r\n"
    yield b"data: [DONE]\n\n"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # No addresses or request bodies in diagnostics.

    def do_POST(self):
        if (
            self.path != REQUEST["endpoint"]
            or self.headers.get("Content-Type") != "application/json"
        ):
            self.send_error(400)
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or len(length) > 5:
            self.send_error(400)
            return
        length = int(length)
        if not 0 < length <= 16384:
            self.send_error(400)
            return
        raw = self.rfile.read(length)
        try:
            ids = parse(raw)["prompt"]
            if raw != completion_body(ids):
                raise ValueError("wrong pilot payload")
        except (ValueError, TypeError, KeyError):
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()
        for event in fake_stream(ids):
            self.wfile.write(event)


class Loopback(ThreadingHTTPServer):
    request_queue_size = 64


def collect(port, window, warmup):
    """One worker per slot. Stamp completion and assign its replacement atomically."""
    requests = [
        (rid, ids, completion_body(ids), digest(ids)) for rid, _, ids in inputs(window, warmup)
    ]
    rows = [None] * len(requests)
    lock = threading.Lock()
    next_index = window.concurrency
    # Do not charge thread startup to later slots in the first wave.
    origin = None

    def start():
        nonlocal origin
        origin = time.monotonic_ns()

    ready = threading.Barrier(window.concurrency, action=start, timeout=REQUEST["timeout_s"])

    def now():
        return time.monotonic_ns() - origin

    def slot(index):
        nonlocal next_index
        ready.wait()
        release = 0
        while index < len(requests):
            rid, ids, body, prompt_sha = requests[index]
            sent = now()
            remaining = TIMEOUT_NS - (sent - release)
            if remaining <= 0:
                raise TimeoutError("missed dispatch deadline")
            conn = HTTPConnection(LOCAL, port, timeout=remaining / SECOND)
            try:
                conn.request(
                    "POST", REQUEST["endpoint"], body, {"Content-Type": "application/json"}
                )
                with conn.getresponse() as response:
                    frames, sha = receive(response, ids, now, release)
            finally:
                conn.close()
            with lock:
                done = now()
                rows[index] = {
                    "window": window.key,
                    "request_id": rid,
                    "prompt_sha256": prompt_sha,
                    "output_sha256": sha,
                    "release_ns": release,
                    "send_ns": sent,
                    "frames": frames,
                    "done_ns": done,
                    "finish": "length",
                    "attempt": 1,
                }
                index, release = next_index, done
                next_index += 1

    with ThreadPoolExecutor(max_workers=window.concurrency) as pool:
        list(pool.map(slot, range(window.concurrency)))
    return rows


def rehearse(root):
    root.mkdir(parents=True, exist_ok=False)
    meta = plan()
    (root / "plan.json").write_bytes(canonical(meta))
    sha = hashlib.sha256()
    with Loopback((LOCAL, 0), Handler) as server, (root / "requests.jsonl").open("xb") as stream:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for window in WINDOWS:
                for warmup in (True, False):
                    for row in collect(server.server_port, window, warmup):
                        raw = canonical(row) + b"\n"
                        stream.write(raw)
                        sha.update(raw)
        finally:
            server.shutdown()
            thread.join()
    (root / "requests.sha256").write_text(sha.hexdigest(), encoding="ascii")
    return replay(root)


def replay(root):
    meta = plan()
    if canonical(meta) != (root / "plan.json").read_bytes():
        raise ValueError("wrong pilot plan")
    sha = hashlib.sha256()
    reports = {}
    with (root / "requests.jsonl").open("rb") as stream:
        for window in WINDOWS:
            for warmup in (True, False):
                rows = []
                for raw in islice(stream, window.count(warmup)):
                    sha.update(raw)
                    rows.append(parse(raw))
                result = score_window(window, rows, warmup=warmup)
                if not result.percentiles:
                    raise ValueError("incomplete loopback stream or timeout")
                for row, (_, _, ids) in zip(rows, inputs(window, warmup), strict=True):
                    if row["output_sha256"] != digest(fake_ids(ids)):
                        raise ValueError("wrong synthetic response")
                if not warmup:
                    reports[window.key] = result.report()
        if stream.read(1) or sha.hexdigest() != (root / "requests.sha256").read_text(
            encoding="ascii"
        ):
            raise ValueError("extra records or checksum mismatch")
    return {
        "source": "synthetic_cpu_loopback",
        "scored": False,
        "gpu_measurements": 0,
        "plan_sha256": digest(meta),
        "requests_sha256": sha.hexdigest(),
        "requests_including_warmup": meta["requests"],
        "measured_requests": sum(w.requests for w in WINDOWS),
        "diagnostics": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="print frozen splits and raw KV requirements")
    check = commands.add_parser(
        "check", help="verify local snapshot metadata and all tokenizer inputs"
    )
    check.add_argument("root", type=Path)
    check.add_argument(
        "--weights", action="store_true", help="also hash all five local model shards"
    )
    commands.add_parser(
        "loopback", help="generate simulated responses in a new directory"
    ).add_argument("root", type=Path)
    commands.add_parser("replay", help="verify local CPU loopback rows").add_argument(
        "root", type=Path
    )
    args = parser.parse_args()
    try:
        if args.command == "plan":
            result = plan()
        elif args.command == "check":
            result = verify_snapshot(args.root, args.weights)
        elif args.command == "loopback":
            result = rehearse(args.root)
        else:
            result = replay(args.root)
    except (OSError, HTTPException, ValueError, ImportError, threading.BrokenBarrierError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
