"""Print paired MiniMind measurements from a CUDA report or the archived 4090 record."""

import argparse
import json
from pathlib import Path
from statistics import median

ARMS = ("native", "triton")


def order_summary(wall):
    pairs = list(zip(wall["native"]["samples_ms"], wall["triton"]["samples_ms"], strict=True))
    return {
        name: {
            "pairs": len(rows),
            "triton_wins": sum(n > t for n, t in rows),
            "median_saved_us": median((n - t) * 1000 for n, t in rows),
        }
        for name, rows in (("native_first", pairs[::2]), ("triton_first", pairs[1::2]))
    }


def summary(report):
    if "result" in report:
        report = report["result"]["report"]
    diag = report.get("diagnostics", {})
    if report.get("passed") is not True or report.get("cuda_status") != "passed":
        raise ValueError(diag.get("trace_error", "Expected a passing CUDA report"))
    yield f"{report['hardware']['name']}, B={report['batch']}, native -> Triton"
    yield "Times in us per operation or prefill. Paired savings use native minus Triton."
    for length, eager in report["timings"].items():
        by_workload = diag.get("measurements", {}).get(length, {})
        for workload in ("rmsnorm", "prefill"):
            for mode, row in by_workload.get(workload, {"eager": {}}).items():
                wall = eager[workload] if mode == "eager" else row["wall"]
                native, triton = (1000 * median(wall[arm]["samples_ms"]) for arm in ARMS)
                text = (
                    f"S={length} {workload} {mode}  p50 {native:.2f} -> {triton:.2f}"
                    f"  {native / triton:.4f}x"
                )
                if workload == "prefill":
                    scale = report["batch"] * int(length) * 1e6
                    text += f"  {scale / native:,.0f} -> {scale / triton:,.0f} tokens/s"
                yield text
                yield "  " + "  ".join(
                    f"{order} {s['median_saved_us']:+.2f} ({s['triton_wins']}/{s['pairs']} wins)"
                    for order, s in order_summary(wall).items()
                )
                if not row:
                    continue
                for key in ("host_submit", "stream_span"):
                    a, b = (1000 * median(row[key][arm]["samples_ms"]) for arm in ARMS)
                    yield f"  {key} p50 {a:.2f} -> {b:.2f}"
                for arm, sample in row.get("traces", {}).items():
                    host = sample["host"]["exclusive_us"]
                    gpu = sample["device"]
                    units = row["units_per_sample"]
                    yield (
                        f"  traced {arm}: Python {host['python'] / units:.2f},"
                        f" ATen {host['aten'] / units:.2f}, launch {host['launch'] / units:.2f},"
                        f" sync {host['sync'] / units:.2f}, kernel busy {gpu['kernel_busy_us'] / units:.2f},"
                        f" gaps {gpu['between_kernels_us'] / units:.2f}"
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print("\n".join(summary(json.loads(args.report.read_bytes()))))
