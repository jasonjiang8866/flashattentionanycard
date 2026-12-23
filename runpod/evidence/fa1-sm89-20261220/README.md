# FA1 offline evidence for sm89 · 20 December 2026

The PR #43 image check and the independent local compilation agree on all 216 grid points.
All 132 compiled pairs have identical `.text._flash_attn_fwd` SHA-256 values and shared memory sizes.
The 132 whole-cubin digests differ. Whole files include build-specific debug data.
The records contain digests only. Comparing them cannot establish CUDA correctness, latency or throughput.

| Sequence | Head dim | Compiled | N > D | Remaining N > M | Above 101,376 B | Fixed bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 64 | 30 | 18 | 6 | 0 | 24,576 |
| 512 | 128 | 36 | 0 | 18 | 8 | 57,344 |
| 512 | 64 | 30 | 18 | 6 | 0 | 24,576 |
| 2048 | 128 | 36 | 0 | 18 | 8 | 57,344 |

The 16 flagged rows are included in the compiled count. The limit comes from a previous RTX 4090 pilot.
All four fixed controls fit. Actual device limits and the 30 CUDA tests still require separate validation.
The image job reported 29 passes for the CPU interpreter and deselected the 30 CUDA cases.
The retained names cover 26 tail cases, two invariance cases and one worker case.
The original JUnit file and compiled binaries were outside the artifact.

## Provenance

| Input | Immutable reference or run ID |
| --- | --- |
| PR head and local comparison source | `65ef02258486feb758513b07b1b59a0f1286b597` |
| Main used by CI | `09cbc9b0a781f4103ae083cbe0fe62e7ff4c0391` |
| Tested merge | `d09b858faaa626b8e2360d3c16dd9f1295cf0999` |
| CPU workflow | `50592798212` |
| Image validation workflow | `50592798161` (publication jobs skipped) |
| Actions artifact | `17352058435`, 13,408 bytes, expires 2027-01-03T06:52:56Z |
| Original ZIP SHA-256 | `96991f30d5491a12f431110561619562626fab7b7dad0f6f317e6fdb5e542422` |
| Original JSON SHA-256 | `5ba50dbb4b594923c918c32babe0b0eb9ed305cebaeb8b0978497d4979258a94` |
| Independent JSONL SHA-256 | `9835a23f673c55460d5ef3f2dc5ad6fd60c1d7f53daa96a53b77ecb210080557` |

[Image record](fa1-offline.json) preserves the plan, versions, test identities, summary and all rows.
One line per inventory item keeps diffs readable. Restoring the original indentation recovers the exact JSON.
[Local record](local-sm89.jsonl) preserves the independent compiler output byte for byte.
Both records use Triton 3.5.0, 16-byte pointer alignment and the default line information.
Only reviewed technical fields and public provenance are included. Logs and runner metadata are omitted.

## Replay without a GPU

Use Python 3.10+ on Linux from the repository root with the PR #43 validators.
The checks compare recorded digests. For a fresh build, see the [compiler instructions](../../../examples/FLASH_ATTN.md#image-validation-before-gpu-use).

```bash
(cd runpod/evidence/fa1-sm89-20261220 && sha256sum -c SHA256SUMS) &&
python -S - <<'PY'
import hashlib
import json
from pathlib import Path
from runpod import attention, attention_image

root = Path("runpod/evidence/fa1-sm89-20261220")
ci = json.loads((root / "fa1-offline.json").read_bytes())
local = [json.loads(x) for x in (root / "local-sm89.jsonl").read_bytes().splitlines()]
original = (json.dumps(ci, indent=2, allow_nan=False) + "\n").encode()
if hashlib.sha256(original).hexdigest() != "5ba50dbb4b594923c918c32babe0b0eb9ed305cebaeb8b0978497d4979258a94":
    raise ValueError("Image record changed")
if ci["cuda_executed"] is not False or ci["interpreter_tests"] != sorted(attention._case_names("interpreter")):
    raise ValueError("Mode or test identities changed")
for rows in (ci["inventory"], local):
    if attention_image.check_inventory(ci["plan"], rows) != ci["summary"]:
        raise ValueError("Inventory summary changed")
differences = 0
for i, (a, b) in enumerate(zip(ci["inventory"], local, strict=True), 1):
    if a["state"] == "compiled":
        differences += a.pop("cubin_sha256") != b.pop("cubin_sha256")
    if a != b:
        raise ValueError(f"Inventory mismatch at row {i}")
if differences != 132:
    raise ValueError("Unexpected whole-file comparison")
print("216 grid points, 132 matching instruction hashes, 29 interpreter identities")
PY
```
