"""Immutable limits for a single reviewed paid experiment; no runtime overrides."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class PaidPolicy:
    suite: str
    authorization: str
    expires: int
    approved_usd: float
    prior_usd: float
    unallocated_usd: float
    total_seconds: int
    prior_seconds: int
    max_work_seconds: int
    cleanup_seconds: int
    transfer_seconds: int
    min_work_seconds: int
    reconciled_markers: tuple[tuple[str, int], ...] = ()
    closed: bool = False

    @property
    def marker(self):
        return "runpod-authorization-" + self.authorization


# User approved US$10 / 500 minutes on 2026-11-28, including the old $0.41 reserve.
# Accepted run 46254063829 / recovery 46256159141: 1529.236261 seconds from create
# intent to independent absence, $0.380589686 incremental GPU + ephemeral disk.
# Reserve $0.80 cumulatively and round pilot time upward to 1530 seconds.
# Exact artifact hashes and original records: evidence/pilot-20261129-record.json.
# Accounting closes this accepted one-off experiment; it does not enable a retry.
PILOT = PaidPolicy(
    suite="pilot",
    authorization="faac-pilot-20261128-usd10-500m",
    expires=1796428800,  # 2026-12-05 00:00 UTC
    approved_usd=10,
    prior_usd=0.80,
    unallocated_usd=1,
    total_seconds=500 * 60,
    prior_seconds=1530,
    max_work_seconds=120 * 60,
    cleanup_seconds=10 * 60,
    transfer_seconds=180,
    min_work_seconds=30 * 60,
    reconciled_markers=(("46254063829", 15306953689),),
    closed=True,
)

# User approved merge and this paid experiment on 2026-12-05 (SGT): one RTX 5090
# target run using the accepted 4090 source. Same cumulative $10 / 500-minute cap,
# including $0.80 / 1530 seconds already reserved. No source rerun or automatic retry.
# Accepted run 47496660836 / independent recovery 47498826912 consumed this grant.
# Incremental estimate $0.580382543; cumulative $1.380382543 / 3026.739563 seconds.
# Close admission after acceptance. Preserve the original $0.80 / 1530-second
# input ledger so the accepted contract remains reproducible. A future grant must
# carry forward at least $1.39 / 3027 seconds; remaining headroom is not permission.
# Exact original artifact pins and receipt: evidence/transfer-20261205-record.json.
TRANSFER = replace(
    PILOT,
    suite="transfer",
    authorization="faac-transfer-20261203-usd10-500m",
    expires=1796601600,  # 2026-12-07 00:00 UTC
    reconciled_markers=(("47496660836", 15923096632),),
    closed=True,
)

# MiniMind run 49107275541 / independent acceptance 49107992153 on 2026-12-13.
# Close this grant and preserve the original quote inputs. Elapsed 475.651 s
# through independent absence, incremental estimate $0.118378 (GPU + disk).
# See evidence/minimind-20261213-record.json for both receipts and raw samples.
MINIMIND = PaidPolicy(
    suite="minimind",
    authorization="faac-minimind-20261212-4090",
    expires=1799625600,  # 2027-01-11 UTC, inside the marker retention window
    approved_usd=10,
    prior_usd=1.39,
    unallocated_usd=1,
    total_seconds=1000 * 60,
    prior_seconds=3027,
    max_work_seconds=30 * 60,
    cleanup_seconds=10 * 60,
    transfer_seconds=120,
    min_work_seconds=10 * 60,
    reconciled_markers=(("49107275541", 16673666386),),
    closed=True,
)

# Run 49439121855 consumed the separate 2026-12-15 RTX 4090 grant.
# Independent run 49440381930 accepted 20 traces and verified absence.
# Keep the original quote for replay (528.830 s, estimated $0.131613).
MINIMIND_TRACE = PaidPolicy(
    suite="minimind",
    authorization="faac-mmtrace-20261215-4090",
    expires=1797465600,  # 2026-12-17 00:00 UTC
    approved_usd=1,
    prior_usd=0,
    unallocated_usd=0.20,
    total_seconds=40 * 60,
    prior_seconds=0,
    max_work_seconds=20 * 60,
    cleanup_seconds=10 * 60,
    transfer_seconds=180,
    min_work_seconds=10 * 60,
    reconciled_markers=(("49439121855", 16832577644),),
    closed=True,
)

# Approved 2026-12-13 SGT for one RTX 5090 initialization run only.
# US$4 and 130 min incremental, including temporary disk and 10 min cleanup.
# Run 49108313235 consumed this grant. Keep its original quote inputs for replay.
INITIALIZATION = replace(
    TRANSFER,
    authorization="faac-init-20261213-5090",
    expires=1797292800,  # 2026-12-15 00:00 UTC
    prior_usd=1.39,
    prior_seconds=3027,
    approved_usd=5.39,
    total_seconds=3027 + 130 * 60,
    unallocated_usd=0.50,
    reconciled_markers=(("49108313235", 16673946149),),
    closed=True,
)

# First FA1 run. Manual main dispatch only. Keep the marker longer than this window.
# A controller limit is not permission to rent a GPU.
ATTENTION = PaidPolicy(
    suite="attention",
    authorization="faac-fa1-20261223-4090",
    expires=1798675200,  # 2026-12-31 00:00 UTC
    approved_usd=1,
    prior_usd=0,
    unallocated_usd=0.08,
    total_seconds=3600,
    prior_seconds=0,
    max_work_seconds=3000,
    cleanup_seconds=600,
    transfer_seconds=150,
    min_work_seconds=1800,
)
