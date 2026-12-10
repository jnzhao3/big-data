"""Validate hosted session provenance, original predictions and scores after an episode."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from codex_backend import is_context_limit
from hbench.adapters.bdikit_agent import predictions_from_run
from hbench.cli import score_file
from hbench.data import Data
from hbench.predictions import read_predictions, validate
from hbench.runlog.check import check_run
from hbench.runlog.writer import BlobStore, read_events


def verify(run):
    events = read_events(run)
    blobs = BlobStore(run.parent / "_blobs")
    header = next(e for e in events if e["proc"] == "driver" and e["type"] == "run_header")
    study, task = header["task"]["study"], header["task"]["task"]
    calls = [e for e in events if e["type"] == "llm_call"]
    integrity = check_run(run)
    # Retain the local-only validator's complete report. The hosted profile expects exactly this warning.
    expected = f"{len(calls)} llm_call(s) went to a non-local api_base: {[e['span_id'] for e in calls][:5]}"
    errors = [p for p in integrity["problems"] if p != expected]
    end = next(e for e in events if e["proc"] == "driver" and e["type"] == "run_end")
    observed_limits = []
    threads, counts, usage = set(), Counter(), Counter()
    for e in calls:
        if (end.get("outcome") == "context_limit" and e.get("caller") == "agent"
                and e.get("model") == header["condition"]["model"]["name"] and is_context_limit(e.get("error"))):
            observed_limits.append(e["span_id"])
            continue
        if e.get("error") or not e.get("cloud_call") or e.get("model") != header["condition"]["model"]["name"]:
            errors.append(f"{e['span_id']}: failed or unexpected provider/model")
            continue
        response = blobs.get(e["response_raw"])
        meta = response.get("metadata", {})
        thread = meta.get("thread_id")
        if not thread or thread in threads or meta.get("model_requested") != e.get("model"):
            errors.append(f"{e['span_id']}: missing, duplicate or inconsistent Codex invocation")
        threads.add(thread)
        counts[e["caller"]] += 1
        usage.update(meta.get("usage") or {})
    if end.get("outcome") == "context_limit" and not observed_limits:
        errors.append("context_limit outcome lacks an observed provider size error")
    pred = run / "predictions.jsonl"
    rows = read_predictions(pred)
    issues, warnings = validate(rows)
    errors.extend(issues)
    if task != "magneto":
        derived, _ = predictions_from_run(run, study)
        if derived != rows:
            errors.append("stored predictions differ from the last MCP state")
    if task in ("sm", "magneto", "sm_vm") and not any(r["kind"] == "sm" for r in rows):
        warnings.append("no schema predictions were saved")
    if task in ("vm_pairs", "sm_vm") and not any(r["kind"] == "vm" for r in rows):
        warnings.append("no value predictions were saved")
    if not counts["agent"] and task != "magneto":
        errors.append("no hosted agent invocation")
    if not calls:
        errors.append("no hosted inference")
    mode = "oracle" if task == "vm_pairs" else "end_to_end"
    _, rescored = score_file(pred, Data(), ["gdc-sm"], mode)["gdc-sm"]
    saved = json.loads((run / "scores.gdc-sm.json").read_text())["summaries"]
    if json.dumps(rescored, default=str, sort_keys=True) != json.dumps(saved, default=str, sort_keys=True):
        errors.append("scores differ on independent recomputation")
    return {"run_id": run.name, "study": study, "task": task, "profile": "codex_cli",
            "format_valid": not errors, "errors": errors, "warnings": warnings, "calls": dict(counts),
            "terminal_context_limits": observed_limits, "distinct_codex_sessions": len(threads), "usage": dict(usage), "prediction_rows": len(rows),
            "scores": [{k: s.get(k) for k in ("kind", "gt", "top1_correct", "n_annotated")} for s in saved],
            "original_local_validator": integrity, "ollama_engine_audit": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = verify(args.run.resolve())
    print(json.dumps(result, indent=2))
    raise SystemExit(int(not result["format_valid"]))
