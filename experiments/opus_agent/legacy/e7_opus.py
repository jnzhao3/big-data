"""E7 for the Opus historical-flow runs: audit (audit.py) and G3 / "why?" follow-ups (followup.py), unchanged code.

Only labels and transport change (relabel.py asserts every literal it replaces):
  * audit.study_audit reads runs whose header exp is "opus" instead of "codex";
  * the E7 loaders get the system label "Opus" instead of "Codex";
  * follow-up child runs use exp "opus_e7", the "why?" call records transport claude_cli, and a Claude context-limit
    error (marker context_length_exceeded) is classified like Codex's input_too_large;
  * model calls go through claude_backend.generate (run_opus.install), and every child run gets claude_calls.jsonl.
The frozen Codex E7 folder stays refused (audit.PRIOR_ROOT points at codex_runs_2026-11-19 again).
Usage:
  ~/venvs/harmonize/bin/python -Bs e7_opus.py audit --raw <opus_runs>/batch --out <opus_runs>/e7
  ~/venvs/harmonize/bin/python -Bs e7_opus.py followup --raw <opus_runs>/batch --out <opus_runs>/e7 [--arm G3]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
sys.path[:0] = [str(HERE)]

import batch_opus  # noqa: E402

batch_opus.install(historical=True)
import run_opus  # noqa: E402

run_opus.install()
import claude_backend  # noqa: E402
from relabel import relabel  # noqa: E402

import audit  # noqa: E402  (imports the relabelled batch.result_for)
import followup  # noqa: E402

audit.PRIOR_ROOT = batch_opus.CODEX_PRIOR_ROOT
relabel(audit, "study_audit", [('events[0].get("exp") != "codex"', 'events[0].get("exp") != "opus"', 1)])
relabel(audit, "checked_run", [('label, "Codex",', 'label, "Opus",', 1)])
relabel(audit, "intervention_tables", [('probe["label"], "Codex")', 'probe["label"], "Opus")', 1)])
relabel(followup, "why", [('transport="codex_cli"', 'transport="claude_cli"', 1)])
relabel(followup, "g3", [('"Codex"', '"Opus"', 2)])
relabel(followup, "intervene", [('"codex_e7"', '"opus_e7"', 2)])
relabel(followup, "preserve_partial", [('any("input_too_large" in e["error"] for e in failures)',
                                        'any("input_too_large" in e["error"] or "context_length_exceeded" in e["error"]'
                                        ' for e in failures)', 1)])
followup.study_audit = audit.study_audit


class OpusRunLog(followup.RunLog):
    @classmethod
    def create(cls, root, exp, *args, **kwargs):
        log = super().create(root, exp, *args, **kwargs)
        claude_backend.CALL_LOG = log.run_dir / "claude_calls.jsonl"
        return log


followup.RunLog = OpusRunLog


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("audit", "followup"):
        raise SystemExit(__doc__)
    action = sys.argv.pop(1)
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1]).resolve()
    if not out.is_relative_to(OPUS_ROOT.resolve()):
        raise SystemExit(f"--out must be inside {OPUS_ROOT}")
    if action == "audit":
        summary, _ = audit.study_audit(Path(argv[argv.index("--raw") + 1]).resolve(), out)
        print(json.dumps(summary, indent=2, default=str)[:20000])
    else:
        followup.main()


if __name__ == "__main__":
    main()
