"""Independently compare the saved SM/VM result, displayed table and native write receipts."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from hbench.adapters.bdikit_agent import last_snapshot, predictions_from_run
from hbench.predictions import read_predictions
from hbench.runlog.writer import BlobStore, is_blob_ref, read_events

HEADERS = {
    ("Source Attribute", "Target Attribute"): ("schema", ("source_attribute", "target_attribute")),
    ("Source Attribute", "Target Attribute", "Source Value", "Target Value"):
        ("value", ("source_attribute", "target_attribute", "source_value", "target_value")),
}


def _parse(text):
    sections, inside = {}, None
    for line in text.splitlines():
        if line.startswith("### "):
            title = line[4:]
            inside = {"Schema matches": "schema", "Value matches": "value"}.get(title)
            if inside is None or inside in sections:
                raise ValueError(f"Unknown or duplicate rendered section: {title}")
            sections[inside] = []
        elif line.startswith("|"):
            cells = tuple(c.strip() for c in line.strip()[1:-1].split("|"))
            if cells in HEADERS:
                if HEADERS[cells][0] != inside:
                    raise ValueError("Display headers do not match the saved mapping type")
            elif not all(c and set(c) == {"-"} for c in cells):
                if inside is None:
                    raise ValueError("Table row outside a mapping section")
                sections[inside].append(tuple(None if x == "—" else html.unescape(x.replace("<br>", "\n")) for x in cells))
        elif line.strip() not in ("", "No saved matches."):
            raise ValueError("Unexpected content in saved-state table")
    return sections


def _submitted_plans(events, blobs, reports, run, errors):
    intents = [e for e in events if e.get("kind") == "writeback_intent"]
    saved = json.loads((run / "write_plan.json").read_text())
    calls = [e for e in events if e["type"] == "llm_call" and
             e.get("caller") in ("agent", "write_plan_repair") and not e.get("error")]
    if not isinstance(saved, list) or len(saved) != len(intents) or len(reports) != len(intents):
        errors.append("The saved plans, native-write intents and reports have different counts")
        return []
    spans = []
    for plan, intent, report in zip(saved, intents, reports):
        submitted = intent["proposed"]
        if is_blob_ref(submitted):
            submitted = blobs.get(submitted)
        if plan != submitted or report.get("parent_id") != intent["span_id"]:
            errors.append("Saved plan or report differs from its recorded native-write intent")
        call = next((c for c in reversed(calls) if c["ts_ns"] < intent["ts_ns"]), None)
        if not call or call["span_id"] in spans:
            errors.append("No unique hosted-model reply submitted this write plan")
            continue
        spans.append(call["span_id"])
        msg = blobs.get(call["response_raw"])["message"]
        raw = msg.get("content")
        if msg.get("tool_calls") or not isinstance(raw, str):
            errors.append("Pre-write model reply has no final JSON content")
            continue
        raw = raw.strip()
        if raw.startswith(("```json\n", "```\n")) and raw.endswith("\n```"):
            raw = raw.split("\n", 1)[1].rsplit("\n", 1)[0]
        if json.loads(raw) != plan:
            errors.append("Saved plan differs from its actual hosted-model reply")
    return spans


def native_writes(events, blobs, snapshots, *, before=float("inf")):
    """Check each native update against its own post-call snapshot."""
    outcomes = []
    for event in events:
        if (event["type"] != "tool_call" or event.get("side") != "server" or event["ts_ns"] >= before
                or event.get("tool") not in ("update_schema_matching", "update_value_matching")):
            continue
        kind = "schema" if event["tool"] == "update_schema_matching" else "value"
        fields = next(f for k, f in HEADERS.values() if k == kind)
        args = event["args"]
        result = {"kind": kind, "receipt": event["span_id"], "snapshot": event.get("state_after"),
                  "key": [args.get(c) for c in fields[:-1]], "target": args.get("new_" + fields[-1])}
        outcomes.append(result)
        if event.get("error"):
            result.update(status="failed", error=event["error"])
            continue
        snap = snapshots.get(event.get("state_after"), {})
        ref = snap.get(f"{kind}_matching_results")
        affected = [r for r in blobs.get(ref) if [r[c] for c in fields[:-1]] == result["key"]] if ref else []
        result["status"] = ("verified" if affected and all(r[fields[-1]] == result["target"]
                            and r["similarity"] == args.get("new_similarity") for r in affected) else "unverified")
    return outcomes


def verify_writeback(run):
    run = Path(run)
    events = read_events(run)
    blobs = BlobStore(run.parent / "_blobs")
    header = next(e for e in events if e["type"] == "run_header" and e["proc"] == "driver")
    task, study = header["task"]["task"], header["task"]["study"]
    if task == "sm":
        from verify_saved_table import verify_saved_table
        return verify_saved_table(run)
    if task not in ("vm_pairs", "sm_vm"):
        raise ValueError(f"Unsupported task {task!r}")
    snap = last_snapshot(events)
    if snap is None:
        raise ValueError("No MCP state snapshot")
    errors = []
    expected = {}
    for kind, columns in HEADERS.values():
        if kind == "schema" and task == "vm_pairs":
            continue
        ref = snap[f"{kind}_matching_results"]
        if ref is None:
            errors.append(f"No saved {kind} mapping")
        rows = blobs.get(ref) if ref else []
        # Preserve distinct keys and use the last state row for a duplicate.
        mapping = {}
        for row in rows:
            key = tuple(row[c] for c in columns[:-1])
            mapping[key] = {c: row[c] for c in columns}
        expected[kind] = list(mapping.values())
    payload = json.loads((run / "saved_result.json").read_text())
    if payload != expected:
        errors.append("saved_result.json differs from the final native SM/VM snapshot")
    display = _parse((run / "claims.md").read_text())
    if set(expected) != set(display):
        errors.append("Displayed mapping sections differ from the task")
    counts = {}
    display_matches = set(expected) == set(display)
    for kind, rows in expected.items():
        columns = next(c for k, c in HEADERS.values() if k == kind)
        raw = [tuple(str(r[c]) if r[c] is not None else None for c in columns) for r in rows]
        seen = display.get(kind, [])
        counts[kind] = {"saved": len(raw), "displayed": len(seen), "matching_rows":
                        sum(1 for r, s in zip(raw, seen) if r == s)}
        if raw != seen:
            errors.append(f"Displayed {kind} mapping differs from the native state")
            display_matches = False
    predicted, _ = predictions_from_run(run, study)
    if read_predictions(run / "predictions.jsonl") != predicted:
        errors.append("Exported predictions disagree with the project's native snapshot adapter")
    reports = [e for e in events if e["type"] == "note" and e.get("kind") == "writeback_result"]
    plan_spans = _submitted_plans(events, blobs, reports, run, errors)
    receipt_by_snapshot = {e.get("state_after"): e for e in events if e["type"] == "tool_call" and e.get("side") == "server"}
    snap_by_span = {e["span_id"]: e for e in events if e["type"] == "state_snapshot"}
    boundary = next((e["ts_ns"] for e in events if e.get("kind") == "writeback_intent"), float("inf"))
    review_writes = native_writes(events, blobs, snap_by_span, before=boundary)
    saved, rejected = 0, []
    final_report = {}
    for event in reports:
        final_report = blobs.get(event["report"]) if is_blob_ref(event["report"]) else event["report"]
        for op in final_report["operations"]:
            if op["status"] == "saved":
                saved += 1
                receipt = receipt_by_snapshot.get(op.get("snapshot_span"), {})
                if (receipt.get("error") or receipt.get("args") != op["native_args"]
                        or receipt.get("tool") != f"update_{op['kind']}_matching"):
                    errors.append(f"Missing matching successful native receipt for {op.get('key')}")
                    continue
                kind = op["kind"]
                s = snap_by_span[receipt["state_after"]]
                fields = next(c for k, c in HEADERS.values() if k == kind)
                affected = [r for r in blobs.get(s[f"{kind}_matching_results"]) if [r[c] for c in fields[:-1]] == op["key"]]
                if not affected or any(r[fields[-1]] != op["target"] for r in affected):
                    errors.append(f"Native receipt snapshot lacks the proposed target for {op.get('key')}")
            elif op["status"] not in {"noop", "duplicate"}:
                rejected.append({"kind": op["kind"], "key": op.get("key"), "status": op["status"]})
    if not reports or not final_report.get("ok"):
        errors.append("Final write plan has unverified or rejected intents")
    after_plan = sum(e["type"] == "llm_call" and e["ts_ns"] > reports[-1]["ts_ns"] for e in events) if reports else None
    if after_plan:
        errors.append("A model generated output after final write verification")
    return {"run_id": run.name, "valid": not errors, "errors": errors, "snapshot": snap["span_id"],
            "display_matches_native_state": display_matches, "final_proposal_verified": bool(final_report.get("ok")),
            "tables": counts, "verified_writes": saved, "review_writes": review_writes, "rejected_or_unverified": rejected,
            "plan_response_spans": plan_spans, "model_calls_after_writeback": after_plan}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    try:
        result = verify_writeback(parser.parse_args().run.resolve())
    except (ValueError, KeyError, OSError, StopIteration) as exc:
        result = {"valid": False, "errors": [str(exc)]}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    raise SystemExit(0 if result["valid"] else 1)
