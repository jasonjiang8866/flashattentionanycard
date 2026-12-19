"""One categorical domain shared by Grid, Random, and multivariate TPE."""

from dataclasses import asdict, dataclass
from itertools import product
from math import prod

SPACE_VERSION = 1
KERNELS = ("gemm", "rmsnorm", "moe_grouped_gemm", "flash_attn_fwd")
ATTENTION_FIELDS = ("model_batch", "q_heads", "kv_heads", "seq_len", "head_dim", "layout", "causal")


@dataclass(frozen=True)
class Workload:
    kernel: str = "gemm"
    m: int = 1024
    n: int = 1024
    k: int = 1024
    dtype: str = "fp16"
    expert_tokens: tuple[int, ...] = (64, 128, 256, 512)
    epsilon: float = 1e-6
    data_seed: int = 17
    model_batch: int = 1
    q_heads: int = 8
    kv_heads: int = 8
    seq_len: int = 2048
    head_dim: int = 64
    layout: str = "BHSD_contiguous"
    causal: bool = True

    def __post_init__(self):
        if self.kernel not in KERNELS or self.dtype not in ("fp16", "bf16"):
            raise ValueError("Unknown kernel or dtype")
        if min(self.m, self.n, self.k) <= 0 or not 0 < self.epsilon < 1:
            raise ValueError("Dimensions and epsilon must be positive; epsilon < 1")
        if not self.expert_tokens or min(self.expert_tokens) < 0 or sum(self.expert_tokens) <= 0:
            raise ValueError("Experts require nonnegative token counts and a positive total")
        if self.data_seed < 0:
            raise ValueError("data_seed must be nonnegative")
        if self.kernel == "flash_attn_fwd":
            dims = (self.model_batch, self.q_heads, self.kv_heads, self.seq_len, self.head_dim)
            if any(type(x) is not int or x < 1 for x in dims):
                raise ValueError("Attention dimensions must be positive integers")
            if self.head_dim not in (64, 128) or self.q_heads != self.kv_heads:
                raise ValueError("Require head_dim 64/128 and equal Q and KV head counts")
            if self.layout != "BHSD_contiguous" or self.causal is not True or self.dtype != "fp16":
                raise ValueError(
                    "Only causal FP16 attention with BHSD_contiguous layout is supported"
                )

    @property
    def resource_columns(self):
        """The width used for legality checks is D for attention and N otherwise."""
        return self.head_dim if self.kernel == "flash_attn_fwd" else self.n

    def signature(self):
        """Only semantically relevant fields enter transfer compatibility."""
        d = asdict(self)
        if self.kernel == "flash_attn_fwd":
            return {k: d[k] for k in ("kernel", "dtype", "data_seed", *ATTENTION_FIELDS)}
        for key in ATTENTION_FIELDS:
            d.pop(key)
        if self.kernel == "rmsnorm":
            for key in ("k", "expert_tokens"):
                d.pop(key)
        else:
            d.pop("epsilon")
            if self.kernel == "gemm":
                d.pop("expert_tokens")
            else:
                d.pop("m")
                d["expert_tokens"] = list(self.expert_tokens)
        return d


def search_space(kernel: str, profile: str = "full") -> dict[str, list[int]]:
    if kernel not in KERNELS or profile not in ("full", "smoke"):
        raise ValueError("Unknown kernel or profile")
    if kernel == "flash_attn_fwd":
        return {
            "BLOCK_M": [32, 64, 128] if profile == "full" else [32, 64],
            "BLOCK_N": [32, 64, 128] if profile == "full" else [32],
            "num_warps": [4, 8] if profile == "full" else [4],
            "num_stages": [2, 3, 4] if profile == "full" else [2],
        }
    if kernel == "rmsnorm":
        return {
            "ROWS_PER_CTA": [1, 2, 4, 8] if profile == "full" else [1, 2],
            "num_warps": [4, 8, 16] if profile == "full" else [4, 8],
        }
    space = {
        "BLOCK_M": [16, 32, 64, 128],
        "BLOCK_N": [32, 64, 128],
        "BLOCK_K": [32, 64],
        "num_warps": [4, 8],
        "num_stages": [2, 3, 4],
    }
    if profile == "smoke":
        space = {
            "BLOCK_M": [16, 32],
            "BLOCK_N": [32],
            "BLOCK_K": [32],
            "num_warps": [4],
            "num_stages": [2],
        }
    if kernel == "gemm":
        space["GROUP_M"] = [1, 4, 8] if profile == "full" else [1, 4]
    else:
        space["CTA_MULTIPLIER"] = [1, 2, 4] if profile == "full" else [1, 2]
    return space


def grid_size(space):
    return prod(len(v) for v in space.values())


def grid_configs(space):
    return (dict(zip(space, values)) for values in product(*space.values()))


def validate_params(params, space):
    return set(params) == set(space) and all(
        type(params[k]) is int and params[k] in choices for k, choices in space.items()
    )


def attention_prune_reason(params, head_dim):
    """Implementation constraints for the two causal regions, in audit order."""
    if head_dim not in (64, 128):
        raise ValueError("Attention resource checks require head_dim 64 or 128")
    if params["BLOCK_N"] > head_dim:
        return "prune_bn_gt_d"
    if params["BLOCK_N"] > params["BLOCK_M"]:
        return "prune_bn_gt_bm"
    return None
