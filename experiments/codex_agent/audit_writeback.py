"""Audit completed writeback runs offline using their registered case paths and immutable run logs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path

from batch import DEFAULT_OUTPUT, WORKFLOW, check_output, observation_status, read, result_for
from verify_writeback import BlobStore, native_writes, read_events

TASKS = {"sm", "vm_pairs", "sm_vm"}
METRICS = ("schema_saved", "schema_displayed", "schema_matching", "value_saved", "value_displayed", "value_matching",
           "raw_model_plans", "native_writes", "native_verified", "native_failed", "native_unverified",
           "review_writes", "writeback_writes", "model_calls_after_writeback")


def inspect(state, row):
    run = Path(state["run_dir"]).resolve()
    accepted = result_for(run, state["case"], state["model"], adopt=state.get("adopted", False))
    if not accepted or accepted["status"] != "complete" or accepted["outcome"] != "final_table":
        raise ValueError("Registered run does not meet the completed writeback case conditions")
    verdict = accepted["table_verification"]
    if row["task"] == "sm":
        tables = {"schema": {"saved": verdict["saved_rows"], "displayed": verdict["displayed_rows"],
                             "matching_rows": verdict["matching_rows"]}}
        raw_spans = [verdict["plan_response_span"]]
        after = verdict["model_calls_after_plan"]
    else:
        tables, raw_spans = verdict["tables"], verdict["plan_response_spans"]
        after = verdict["model_calls_after_writeback"]
    events = read_events(run)
    by_id = {e["span_id"]: e for e in events}
    blobs = BlobStore(run.parent / "_blobs")
    plans = []
    for span in raw_spans:
        event = by_id[span]
        raw = blobs.get(event["response_raw"])
        plans.append({"span": span, "caller": event["caller"], "response_raw": event["response_raw"],
                      "content": raw["message"]["content"]})
    boundary = by_id[raw_spans[0]]["ts_ns"]
    writes = native_writes(events, blobs, {e["span_id"]: e for e in events if e["type"] == "state_snapshot"})
    for item in writes:
        receipt = by_id[item["receipt"]]
        item.update(tool=receipt["tool"], args=receipt["args"],
                    phase="review" if receipt["ts_ns"] < boundary else "writeback")
    counts = Counter(w["status"] for w in writes)
    plan_writes = [w for w in writes if w["phase"] == "writeback"]
    claimed_verified = verdict.get("verified_writes", verdict.get("updates_succeeded"))
    if sum(w["status"] == "verified" for w in plan_writes) != claimed_verified:
        raise ValueError("The number of verified post-plan write receipts differs from the per-run audit")
    for kind, values in tables.items():
        row.update({f"{kind}_saved": values["saved"], f"{kind}_displayed": values["displayed"],
                    f"{kind}_matching": values["matching_rows"]})
    row.update(audit_status="verified", protocol=accepted.get("pilot_protocol", WORKFLOW), snapshot=verdict["snapshot"],
               same_as_saved=all(t["saved"] == t["displayed"] == t["matching_rows"] for t in tables.values()),
               raw_model_plans=len(plans), native_writes=len(writes), native_verified=counts["verified"],
               native_failed=counts["failed"], native_unverified=counts["unverified"], review_writes=len(writes)-len(plan_writes),
               writeback_writes=len(plan_writes), model_calls_after_writeback=after,
               raw_response_spans=",".join(raw_spans), write_plan=str(run / "write_plan.json"))
    return {"raw_model_submissions": plans, "native_write_receipts": writes, "tables": tables,
            "pre_write_plan": str(run / "write_plan.json"), "raw_claims": str(run / "claims_raw.md") if
            (run / "claims_raw.md").is_file() else None, "render_input": str(run / "saved_result.json"),
            "displayed_table": str(run / "claims.md"), "run_verification": verdict}


def audit(root):
    batch = root / "batch"
    if not (batch / "workflow.json").is_file():
        raise ValueError(f"Missing guarded batch marker at {batch}")
    check_output(batch)
    rows, details, used = [], {}, set()
    for path in sorted((batch / "cases").glob("*/state.json")):
        state = read(path)
        case = state["case"]
        task = case["settings"]["task"]
        if task not in TASKS:
            continue
        status = observation_status(state)
        row = {"case": case["id"], "study": case["settings"]["study"], "task": task, "batch_status": status,
               "audit_status": "partial" if status == "partial" else "unaudited", "outcome": state.get("outcome"),
               "adopted": state.get("adopted", False), "run_dir": state.get("run_dir")}
        rows.append(row)
        if status != "complete":
            continue
        try:
            if path.parent.name != case["id"] or state.get("workflow") != WORKFLOW:
                raise ValueError("Unexpected case identity or workflow")
            run = Path(state["run_dir"]).resolve()
            if run in used:
                raise ValueError(f"Run already claimed by another case: {run}")
            used.add(run)
            details[case["id"]] = inspect(state, row)
        except (OSError, ValueError, TypeError, KeyError, StopIteration, AssertionError, RuntimeError) as error:
            row.update(audit_status="failed", error=str(error) or type(error).__name__)
    if not rows:
        raise ValueError("No registered writeback agent cases")
    verified = [r for r in rows if r["audit_status"] == "verified"]
    summary = {"workflow": WORKFLOW, "observed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "population": "Registered schema, oracle-value and end-to-end agent cases. Only completed final tables enter totals.",
               "measurement": "Matching rows measure the deterministic display against native saved state. Raw model submissions and native write receipts are recorded independently; this table comparison does not estimate model faithfulness.",
               "root": str(root), "batch_status": dict(Counter(r["batch_status"] for r in rows)),
               "audit_status": dict(Counter(r["audit_status"] for r in rows)),
               "totals_verified_cases": {k: sum(r.get(k, 0) for r in verified) for k in METRICS},
               "cases": rows, "evidence": details}
    return summary


def write(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT.parent, help="Guarded result root containing batch/")
    parser.add_argument("--out", type=Path, help="Audit directory (default: ROOT/writeback_audit)")
    args = parser.parse_args()
    root = args.root.resolve()
    report = audit(root)
    out = args.out or root / "writeback_audit"
    out.mkdir(exist_ok=True, parents=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in report["cases"] for key in row)))
    writer.writeheader()
    writer.writerows(report["cases"])
    write(out / "cases.csv", stream.getvalue())
    write(out / "summary.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("observed_at_utc", "audit_status", "totals_verified_cases")}, indent=2))
    return int(report["audit_status"].get("failed", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
