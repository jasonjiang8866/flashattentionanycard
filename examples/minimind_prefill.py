"""Compare native MiniMind-3 prefill with 16 decoder RMSNorm replacements."""

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import torch
from torch import nn

from bo_kernel_tuner.tuner.hardware import Hardware
from bo_kernel_tuner.tuner.worker import sample_statistics

SOURCE_REV = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
MODEL_SHA256 = "333fd29bf3b25009542fad58a304b00a214fbadc0a379b669e1130e68d1cae53"
WEIGHTS_REV = "edba70ec15e06bc4280fbb96ac3383d73a7eab91"
WEIGHTS_SHA256 = "5b8c49f6c9d965092e651cafeeaeb8705558632b3fd4ac8ab319cbc5a3cbc4a0"
NORM_NAMES = ("input_layernorm", "post_attention_layernorm")
PARAMS = {"ROWS_PER_CTA": 4, "num_warps": 4}


def verify_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}, expected {expected}")


def load_model(source, checkpoint, seed):
    path = source / "model/model_minimind.py"
    verify_file(path, MODEL_SHA256)
    spec = importlib.util.spec_from_file_location("model_minimind", path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    torch.manual_seed(seed)
    model = upstream.MiniMindForCausalLM(upstream.MiniMindConfig())
    weights = {"source": "seeded initialization", "seed": seed}
    if checkpoint is not None:
        verify_file(checkpoint, WEIGHTS_SHA256)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        weights = {
            "source": "jingyaogong/minimind-3-pytorch/full_sft_768.pth",
            "revision": WEIGHTS_REV,
            "sha256": WEIGHTS_SHA256,
        }
    return model.eval(), weights


class DecoderRMSNorm(nn.Module):
    def __init__(self, original, launch):
        super().__init__()
        self.weight = original.weight
        self.eps = original.eps
        self.launch = launch
        self.calls = 0

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.weight.numel():
            raise ValueError("Expected [batch, sequence, hidden] matching the norm weight")
        flat = x.contiguous().view(-1, x.shape[-1])
        out = torch.empty_like(flat)
        self.launch(flat, self.weight, out, PARAMS, epsilon=self.eps)
        self.calls += 1
        return out.view_as(x)


def cpu_reference(x, weight, out, params, epsilon):
    """Explicit CPU wiring oracle. Its calls never count as Triton launches."""
    if x.device.type != "cpu":
        raise ValueError("CPU reference requires CPU tensors")
    xf = x.float()
    out.copy_((xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + epsilon)) * weight)


def decoder_norms(model):
    return {
        f"model.layers.{i}.{attr}": getattr(layer, attr)
        for i, layer in enumerate(model.model.layers)
        for attr in NORM_NAMES
    }


def install_candidate(model, launch):
    for layer in model.model.layers:
        for name in NORM_NAMES:
            setattr(layer, name, DecoderRMSNorm(getattr(layer, name), launch))
    return decoder_norms(model)


def compare(actual, reference, atol, rtol):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("Output shape or dtype differs from upstream")
    a, b = actual.float(), reference.float()
    delta = (a - b).abs()
    finite = bool(torch.isfinite(delta).all())
    return {
        "max_abs": delta.max().item() if finite else None,
        "mean_abs": delta.mean().item() if finite else None,
        "atol": atol,
        "rtol": rtol,
        "passed": finite and bool((delta <= atol + rtol * b.abs()).all()),
    }


def prefill(model, tokens):
    return model(tokens, use_cache=False, logits_to_keep=0).logits


def check_shape(native, candidate, norms, tokens):
    originals = decoder_norms(native)
    layers = {}
    activation = []
    before = {name: norm.calls for name, norm in norms.items()}
    cpu = tokens.device.type == "cpu"

    def hook(name):
        def check(module, inputs, output):
            # Isolate this norm's error on exactly the activation it consumed.
            layers[name] = compare(
                output, originals[name](inputs[0]), 0 if cpu else 0.002, 0 if cpu else 0.002
            )
            if name == "model.layers.0.input_layernorm":
                activation.append(inputs[0].clone())

        return check

    expected = prefill(native, tokens)
    with ExitStack() as stack:
        for name, norm in norms.items():
            stack.callback(norm.register_forward_hook(hook(name)).remove)
        logits = prefill(candidate, tokens)
    if logits.shape != (*tokens.shape, native.config.vocab_size):
        raise RuntimeError("Expected full-vocabulary logits at every input position")
    counts = {name: norm.calls - before[name] for name, norm in norms.items()}
    if set(layers) != set(norms) or any(n != 1 for n in counts.values()):
        raise RuntimeError(f"Incomplete decoder norm execution: {counts}")
    logit_error = compare(logits, expected, 0 if cpu else 0.05, 0 if cpu else 0.01)
    return {
        "layers": layers,
        "logits": logit_error,
        "logits_shape": list(logits.shape),
        "calls_by_layer": counts,
        "passed": logit_error["passed"] and all(m["passed"] for m in layers.values()),
    }, activation[0]


def paired_stats(samples, tokens=None):
    stats = {name: sample_statistics(values) for name, values in samples.items()}
    baseline, experiment = (stats[name]["latency_ms"] for name in ("native", "triton"))
    if tokens is not None:
        for entry in stats.values():
            entry["tokens_per_second"] = tokens * 1000 / entry["latency_ms"]
        stats["tokens_per_second_change_pct"] = (baseline / experiment - 1) * 100
    stats.update(
        speedup=baseline / experiment, latency_change_pct=(experiment / baseline - 1) * 100
    )
    return stats


def paired_times(native, candidate, warmup, repeats, inner, tokens, *, units=None):
    # One graph replay can contain a whole batch of isolated operations.
    units = inner if units is None else units
    calls = (("native", native), ("triton", candidate))
    samples = {key: [] for key, _ in calls}
    for _ in range(warmup):
        for _, call in calls:
            call()
    torch.cuda.synchronize()
    for i in range(repeats):
        for name, call in calls if i % 2 == 0 else calls[::-1]:
            start = perf_counter_ns()
            for _ in range(inner):
                call()
            torch.cuda.synchronize()
            samples[name].append((perf_counter_ns() - start) / (units * 1e6))
    return paired_stats(samples, tokens)


def bench_shape(native, candidate, norms, tokens, activation, args):
    first = "model.layers.0.input_layernorm"
    original = native.model.layers[0].input_layernorm
    before = norms[first].calls
    op = paired_times(
        lambda: original(activation),
        lambda: norms[first](activation),
        args.warmup,
        args.repeats,
        args.op_inner,
        None,
    )
    op_calls = norms[first].calls - before
    if op_calls != args.warmup + args.repeats * args.op_inner:
        raise RuntimeError("RMSNorm timing missed a Triton call")
    before = {name: norm.calls for name, norm in norms.items()}
    model = paired_times(
        lambda: prefill(native, tokens),
        lambda: prefill(candidate, tokens),
        args.warmup,
        args.repeats,
        1,
        tokens.numel(),
    )
    counts = {name: norm.calls - before[name] for name, norm in norms.items()}
    if any(n != args.warmup + args.repeats for n in counts.values()):
        raise RuntimeError(f"Prefill timing missed a decoder norm call: {counts}")
    return {
        "rmsnorm": op,
        "prefill": model,
        "op_calls_including_warmup": op_calls,
        "prefill_calls_including_warmup": counts,
    }


@torch.inference_mode()
def run(args):
    cuda = args.device == "cuda"
    device = torch.device(args.device)
    hardware = None
    if cuda:
        hardware = Hardware.detect().to_dict()
        torch.cuda.set_device(hardware["device"])
        if os.getenv("TRITON_INTERPRET", "0") != "0":
            raise ValueError("CUDA comparison requires compiled Triton kernels")
        from torch.utils.collect_env import get_nvidia_driver_version
        from torch.utils.collect_env import run as run_env_command

        from bo_kernel_tuner.kernels.rmsnorm import launch

        hardware["driver_version"] = get_nvidia_driver_version(run_env_command)
    else:
        launch = cpu_reference
    dtype = torch.float16 if cuda else torch.float32
    native, weights = load_model(args.minimind, args.checkpoint, args.seed)
    native.to(device=device, dtype=dtype)
    candidate = copy.deepcopy(native)
    norms = install_candidate(candidate, launch)
    candidate.eval()
    if len(norms) != 16 or native.config.hidden_size != 768 or native.config.use_moe:
        raise RuntimeError("Expected MiniMind-3 Dense with 8 decoder blocks and hidden size 768")
    source_rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True, capture_output=True
    )
    report = {
        "faanycard_revision": source_rev.stdout.strip() or None,
        "minimind_revision": SOURCE_REV,
        "weights": weights,
        "parameters": sum(p.numel() for p in native.parameters()),
        "backend": "triton" if cuda else "cpu_reference",
        "device": args.device,
        "hardware": hardware,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "cuda": torch.version.cuda,
        "triton": version("triton") if cuda else None,
        "dtype": str(dtype),
        "input_seed": args.seed,
        "batch": args.batch,
        "replaced_norms": len(norms),
        "eps": {name: m.eps for name, m in norms.items()},
        "kernel_params": {**PARAMS, "BLOCK": 1024},
        "logits_to_keep": 0,
        "use_cache": False,
        "correctness": {},
        "timings": {},
        "cuda_status": "pending",
    }
    # Gate every requested shape and an odd tail before collecting any timing.
    inputs = {}
    for length in dict.fromkeys([127, *args.lengths]):
        generator = torch.Generator().manual_seed(args.seed)
        ids = torch.randint(native.config.vocab_size, (args.batch, length), generator=generator).to(
            device
        )
        checks, activation = check_shape(native, candidate, norms, ids)
        report["correctness"][length] = checks
        inputs[length] = (ids, activation)
    report["passed"] = all(item["passed"] for item in report["correctness"].values())
    if cuda and report["passed"] and args.diagnostics:
        from examples import minimind_diagnostics as diagnostics

        plans, checks = diagnostics.prepare(native, candidate, norms, inputs, args)
        report["diagnostics"] = {"checks": checks}
        report["passed"] = all(check["passed"] for check in checks.values())
    if cuda and report["passed"]:
        report["protocol"] = {
            "timer": "synchronized eager wall time, alternating AB/BA",
            "warmup_per_arm": args.warmup,
            "repeats_per_arm": args.repeats,
            "op_calls_per_sample": args.op_inner,
            "prefills_per_sample": 1,
        }
        for length in args.lengths:
            report["timings"][length] = bench_shape(native, candidate, norms, *inputs[length], args)
        if args.diagnostics:
            diagnostics.measure(plans, norms, report, args)
        report["cuda_status"] = "passed" if report["passed"] else "failed"
    elif cuda:
        report["cuda_status"] = "failed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimind", type=Path, required=True, help="Pinned upstream checkout")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path, help="Pinned upstream full_sft_768.pth")
    weights.add_argument("--seeded-weights", action="store_true", help="Explicit random-weight run")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--op-inner", type=int, default=32)
    parser.add_argument(
        "--diagnostics", action="store_true", help="Also compare static eager and CUDA Graph replay"
    )
    parser.add_argument(
        "--trace-dir", type=Path, help="Enable diagnostics and export separate CPU/CUDA traces"
    )
    parser.add_argument("--output", type=Path, help="Write JSON here (stdout by default)")
    args = parser.parse_args()
    if min(args.batch, args.warmup, args.op_inner, *args.lengths) < 1 or args.repeats < 3:
        parser.error("Sizes and warmup must be positive, repeats must be at least 3")
    if max(args.lengths) > 32768 or len(set(args.lengths)) != len(args.lengths):
        parser.error("Supply distinct sequence lengths up to 32768")
    args.diagnostics = args.diagnostics or args.trace_dir is not None
    if args.diagnostics and (args.device != "cuda" or args.repeats % 2):
        parser.error("Diagnostics require --device cuda and an even number of paired repeats")
    if args.trace_dir is not None:
        if args.trace_dir.exists() and (
            not args.trace_dir.is_dir() or any(args.trace_dir.iterdir())
        ):
            parser.error("Use a new or empty trace directory for each run")
        if args.output and args.output.resolve().is_relative_to(args.trace_dir.resolve()):
            parser.error("Write --output outside the trace directory")
    report = run(args)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    else:
        print(payload)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
