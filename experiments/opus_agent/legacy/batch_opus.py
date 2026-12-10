"""Plan, run and resume the Opus counterpart of the Codex batches (experiments/codex_agent/batch.py).

batch.py is imported unchanged; only transport, labels and locations are redirected:
  * each episode runs opus_driver/run_opus.py instead of run.py (same arguments);
  * result_for accepts transport claude_cli instead of codex_cli (its source is rewritten at import time, with
    exactly one literal replaced and asserted, and executed in batch's own namespace);
  * the guarded Codex Clark pilot is not used: Clark (e4-n1-clark-z1) runs as an ordinary case;
  * defaults: --model claude-opus-5-5, --output <opus_runs>/writeback_v1/batch, prior root <opus_runs>.
With --historical (first argument after the action is not needed; the flag may appear anywhere) the same batch runs
the superseded "historical" agent flow, like the Codex archive in codex_runs_2026-11-19/batch: run.py gets
--workflow historical, results are accepted with workflow="historical", the default output is <opus_runs>/batch
(marker workflow.json = historical) and standalone Magneto cases are imported from the Opus writeback batch.
Usage: same actions and options as batch.py, e.g.
  ~/venvs/harmonize/bin/python -Bs batch_opus.py run --scope primary --jobs 1
  ~/venvs/harmonize/bin/python -Bs batch_opus.py run --historical --scope one-pass --case-id e4-n1-clark-z1 ...
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(HERE), str(CODEX_AGENT), str(REPO)]

import batch  # noqa: E402

MODEL = "claude-opus-5-5"
TRANSPORT = "claude_cli"
DRIVER = HERE / "run_opus.py"
HISTORICAL_OUTPUT = OPUS_ROOT / "batch"
CODEX_PRIOR_ROOT = batch.PRIOR_ROOT


def install(historical=False):
    if historical:
        batch.WORKFLOW = "historical"
    batch.PRIOR_ROOT = OPUS_ROOT
    batch.DEFAULT_OUTPUT = HISTORICAL_OUTPUT if historical else OPUS_ROOT / batch.WORKFLOW / "batch"
    batch.GUARDED_PILOT = OPUS_ROOT / "writeback_v1" / "no-guarded-pilot"  # never exists
    if batch.GUARDED_PILOT.exists():
        raise SystemExit(f"{batch.GUARDED_PILOT} must not exist")
    source = inspect.getsource(batch.result_for)
    if source.count('"codex_cli"') != 1:
        raise SystemExit("batch.result_for changed; refusing to relabel it")
    batch.OPUS_TRANSPORT = TRANSPORT
    # Executed after WORKFLOW is set, so the default workflow argument is the selected flow.
    exec(compile(source.replace('"codex_cli"', "OPUS_TRANSPORT"), batch.__file__, "exec"), batch.__dict__)
    batch.ONE_PASS_DESIGN = {**batch.ONE_PASS_DESIGN, "standalone": batch.ONE_PASS_DESIGN["standalone"].replace(
        "Codex reranker", "Opus reranker")}
    original_command = batch.command

    def command(args, case, runs):
        cmd = original_command(args, case, runs)
        if Path(cmd[2]).name != "run.py":
            raise SystemExit(f"Unexpected episode command {cmd[:3]}")
        cmd[2] = str(DRIVER)
        return cmd

    batch.command = command
    if historical:
        original_check = batch.check_output

        def check_output(root, *, create=False):
            marker = root / "workflow.json"
            if create and not marker.exists() and not (root / "cases").exists():
                root.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps({"workflow": "historical", "standalone": "imported from "
                                              "writeback_v1/batch when present"}, indent=2) + "\n")
            return original_check(root, create=create)

        batch.check_output = check_output
    return batch


def main():
    argv = sys.argv[1:]
    historical = "--historical" in argv
    argv = [a for a in argv if a != "--historical"]
    if "--model" not in argv:
        argv += ["--model", MODEL]
    if "--import-standalone" not in argv:
        argv += ["--import-standalone", str(OPUS_ROOT / ("writeback_v1/batch" if historical else "batch"))]
    if argv[argv.index("--model") + 1] != MODEL:
        raise SystemExit(f"This driver runs {MODEL} only")
    sys.argv[1:] = argv
    install(historical).main()


if __name__ == "__main__":
    main()
