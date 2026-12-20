"""Offline code-generation inventory for FP16 causal attention. No GPU execution."""

import argparse
import hashlib
import io
import json

from bo_kernel_tuner.configs.search_spaces import attention_prune_reason, grid_configs, search_space


def compile_tile(arch, length, dim, params, *, aligned):
    """Build a cubin for a specific input and pointer alignment without importing torch."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from bo_kernel_tuner.kernels.flash_attn_fwd import _flash_attn_fwd

    source = ASTSource(
        _flash_attn_fwd,
        signature={key: "*fp16" for key in ("Q", "K", "V", "OUT")},
        constexprs=dict(S=length, D=dim, BLOCK_M=params["BLOCK_M"], BLOCK_N=params["BLOCK_N"]),
        attrs={(i,): [["tt.divisibility", 16]] for i in range(4)} if aligned else {},
    )
    options = {k: params[k] for k in ("num_warps", "num_stages")}
    return triton.compile(source, target=GPUTarget("cuda", arch, 32), options=options)


def instruction_digest(cubin):
    """Hash the actual entry point without directory names or timestamps in DWARF."""
    from elftools.elf.elffile import ELFFile

    section = ELFFile(io.BytesIO(cubin)).get_section_by_name(".text._flash_attn_fwd")
    if section is None or not section.data_size:
        raise ValueError("Missing attention instruction section")
    return hashlib.sha256(section.data()).hexdigest()


def main():
    import triton

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", type=int, choices=[80, 86, 89, 120], required=True)
    parser.add_argument("--shared-limit", type=int, help="Optional device limit in bytes per block")
    parser.add_argument(
        "--hash-instructions",
        action="store_true",
        help="Also hash the kernel's executable section (requires pyelftools)",
    )
    args = parser.parse_args()
    if args.shared_limit is not None and args.shared_limit < 1:
        parser.error("shared-limit must be positive")

    errors = 0
    for length, dim in ((2048, 64), (512, 128), (512, 64), (2048, 128)):
        for p in grid_configs(search_space("flash_attn_fwd")):
            row = dict(
                arch=args.arch,
                triton=triton.__version__,
                pointer_alignment=16,
                seq_len=length,
                head_dim=dim,
                params=p,
                shared_limit=args.shared_limit,
            )
            reason = attention_prune_reason(p, dim)
            if reason:
                row["state"] = reason
            else:
                try:
                    obj = compile_tile(args.arch, length, dim, p, aligned=True)
                    cubin = obj.asm["cubin"]
                    if not cubin:
                        raise ValueError("empty cubin")
                    shared = obj.metadata.shared
                    row.update(
                        state="compiled",
                        shared_bytes=shared,
                        cubin_sha256=hashlib.sha256(cubin).hexdigest(),
                    )
                    if args.hash_instructions:
                        row["text_sha256"] = instruction_digest(cubin)
                    if args.shared_limit is not None:
                        row["over_shared_limit"] = shared > args.shared_limit
                except Exception as exc:
                    row.update(state="compile_failed", error=str(exc))
                    errors += 1
            print(json.dumps(row, sort_keys=True), flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
