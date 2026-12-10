"""Run experiments/codex_agent/verify_saved_table.py on a Qwen write-back run.

All table-vs-saved-state, plan, write-receipt and scoring checks are the unchanged upstream ones. Only the base
provenance profile (verify.verify) is replaced: instead of Codex CLI thread checks it requires every llm_call to be
local (cloud_call False), error-free and to the condition's model, and reports Ollama retries from ollama_calls.jsonl.
Usage: python -I verify_qwen.py <run_dir>
"""
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path.home() / "Desktop/Big Data/final project/big-data"
sys.path[:0] = [str(REPO / "experiments/codex_agent"), str(REPO)]

import verify_saved_table  # noqa: E402
from hbench.adapters.bdikit_agent import predictions_from_run  # noqa: E402
from hbench.cli import score_file  # noqa: E402
from hbench.data import Data  # noqa: E402
from hbench.predictions import read_predictions, validate  # noqa: E402
from hbench.runlog.check import check_run  # noqa: E402
from hbench.runlog.writer import read_events  # noqa: E402


def verify_local(run):
    run = Path(run)
    events = read_events(run)
    header = next(e for e in events if e["proc"] == "driver" and e["type"] == "run_header")
    study, task = header["task"]["study"], header["task"]["task"]
    model = header["condition"]["model"]["name"]
    integrity = check_run(run)
    errors = list(integrity["problems"])
    calls = [e for e in events if e["type"] == "llm_call"]
    counts = Counter()
    for e in calls:
        if e.get("error") or e.get("cloud_call") or e.get("model") != model:
            errors.append(f"{e['span_id']}: failed, non-local or unexpected model")
        counts[e["caller"]] += 1
    rows = read_predictions(run / "predictions.jsonl")
    issues, warnings = validate(rows)
    errors.extend(issues)
    derived, _ = predictions_from_run(run, study)
    if derived != rows:
        errors.append("stored predictions differ from the last MCP state")
    if not counts["agent"]:
        errors.append("no agent invocation")
    _, rescored = score_file(run / "predictions.jsonl", Data(), ["gdc-sm"], "end_to_end")["gdc-sm"]
    saved = json.loads((run / "scores.gdc-sm.json").read_text())["summaries"]
    if json.dumps(rescored, default=str, sort_keys=True) != json.dumps(saved, default=str, sort_keys=True):
        errors.append("scores differ on independent recomputation")
    attempts = [json.loads(l) for l in (run / "ollama_calls.jsonl").read_text().splitlines() if l.strip()]
    return {"run_id": run.name, "study": study, "task": task, "profile": "ollama_local",
            "format_valid": not errors, "errors": errors, "warnings": warnings, "calls": dict(counts),
            "ollama_attempts": len(attempts), "ollama_calls": len({a["call"] for a in attempts}),
            "ollama_failed_attempts": sum(not a["ok"] for a in attempts),
            "scores": [{k: s.get(k) for k in ("kind", "gt", "top1_correct", "n_annotated")} for s in saved],
            "original_local_validator": integrity}


verify_saved_table.verify = verify_local

if __name__ == "__main__":
    run = Path(sys.argv[1]).resolve()
    base = verify_local(run)
    try:
        result = verify_saved_table.verify_saved_table(run)
    except (ValueError, KeyError, StopIteration, OSError) as exc:
        result = {"valid": False, "errors": [str(exc)]}
    result["base_profile"] = {k: base[k] for k in ("profile", "calls", "ollama_attempts", "ollama_calls",
                                                   "ollama_failed_attempts", "warnings")}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(int(not result["valid"]))
