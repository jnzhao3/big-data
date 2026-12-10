# First driver revision (archived)

These files ran the Opus experiments until about 22:20 EST on 2026-11-19 and are superseded by
`../hosted.py` (profile-driven installers), `../opus.py` (one CLI) and `../analysis.py` (offline checks and reports).
They are kept unchanged for provenance; `SHA256SUMS` lists their hashes.

Runs produced through these files (episode driver `run_opus.py`, matcher `server_shim.py`, batch `batch_opus.py`):
the Clark write-back pilot and P1 Clark, McDermott, Wang, Huang, Cao, Vasaikar and the first Krug attempt; all ten
M6 runs (P2); the thirteen retained E2 runs (P3); the probes in `../../probes/`. Everything later ran through
`opus.py`. An equivalence test (the same E2 case through both drivers) produced identical conditions, condition_id,
labels, call counts and request sha256.

| Old file | Replaced by |
|---|---|
| run_opus.py, server_shim.py, batch_opus.py, relabel.py | hosted.install_run / install_matcher / install_batch / relabel; `opus.py episode`, `matcher`, `batch` |
| e1_opus.py, e7_opus.py | hosted.install_e1 / install_e7; `opus.py e1`, `e7` |
| initial_magneto_opus.py, audit_writeback_opus.py | `opus.py initial-magneto`, `audit-writeback` |
| probe_isolation.py, pilot_clark_check.py, queue_estimate.py, attribution.py | `opus.py probe`, `check-pilot`, `estimate`, `attribution` |
