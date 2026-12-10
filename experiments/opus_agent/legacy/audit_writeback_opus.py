"""Opus version of experiments/codex_agent/audit_writeback.py (module imported unchanged; no model calls).

audit_writeback imports result_for from batch; batch_opus.install() relabels it to accept transport claude_cli first.
Writes <opus_runs>/writeback_v1/writeback_audit/cases.csv and summary.json.
Usage: ~/venvs/harmonize/bin/python -Bs audit_writeback_opus.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
sys.path[:0] = [str(HERE)]

import batch_opus  # noqa: E402

batch_opus.install()
import audit_writeback  # noqa: E402

if __name__ == "__main__":
    sys.argv[1:] = ["--root", str(OPUS_ROOT / "writeback_v1")]
    raise SystemExit(audit_writeback.main())
