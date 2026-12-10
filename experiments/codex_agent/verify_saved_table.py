"""Independently check the displayed schema table against BDI-Kit's saved MCP state."""

import argparse
from collections import Counter
import json
from pathlib import Path

from markdown_it import MarkdownIt

from verify import verify
from hbench.data import Data
from hbench.runlog.writer import BlobStore, read_events, sha256_json


def displayed_rows(markdown):
    tokens = MarkdownIt("commonmark").enable("table").parse(markdown)
    if sum(t.type == "table_open" for t in tokens) != 1:
        raise ValueError("Expected one rendered schema table")
    rows, row = [], None
    for token in tokens:
        if token.type == "tr_open":
            row = []
        elif token.type == "inline" and row is not None:
            parts = []
            for child in token.children:
                if child.type in {"text", "code_inline"}:
                    parts.append(child.content)
                elif child.type == "html_inline" and child.content == "<br>":
                    parts.append("\n")
                else:
                    raise ValueError(f"Unexpected markup in table cell {token.content!r}")
            row.append("".join(parts))
        elif token.type == "tr_close":
            rows.append(row)
            row = None
    if not rows or rows[0] != ["Source Attribute", "Target Attribute"]:
        raise ValueError("Unexpected final table header")
    return [(source, None if target == "—" else target) for source, target in rows[1:]]


def indexed(rows, label):
    mapping = {}
    for source, target in rows:
        if source in mapping:
            raise ValueError(f"Duplicate source {source!r} in {label}")
        mapping[source] = target
    return mapping


def submitted_plan(events, blobs, saved_plan):
    """Locate the actual model submission before the first write or, for a no-op, rendering."""
    accepted = [e for e in events if e.get("kind") == "write_plan_accepted"]
    if len(accepted) > 1:
        raise ValueError("Multiple accepted write plans in a single run")
    boundary = next(e for e in events if e.get("kind") == "saved_result"
                    or (e.get("kind") == "tool_start" and e.get("tool") == "update_schema_matching"))
    call = next(e for e in reversed(events) if e["type"] == "llm_call"
                and e.get("caller") in {"agent", "write_plan_repair"} and e["ts_ns"] < boundary["ts_ns"])
    message = blobs.get(call["response_raw"])["message"]
    if message.get("tool_calls") or not isinstance(message.get("content"), str):
        raise ValueError("The last pre-write model call did not submit a write plan")
    text = message["content"].strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("\n```"):
        text = text.split("\n", 1)[1].rsplit("\n", 1)[0]
    raw_rows = json.loads(text)["rows"]
    modeled = indexed(((r["source"], (r["target"] or None, r["similarity"])) for r in raw_rows), "model output")
    frozen = indexed(((r["source"], (r["target"], r["similarity"])) for r in saved_plan), "saved plan")
    if modeled != frozen:
        raise ValueError("The saved write plan differs from the actual model submission")
    if accepted:
        event = accepted[0]
        if not call["ts_ns"] < event["ts_ns"] <= boundary["ts_ns"] or event["plan_sha256"] != sha256_json(saved_plan):
            raise ValueError("Accepted plan event has an inconsistent timestamp or digest")
    return call, ("model_response_and_acceptance_event" if accepted else "model_response")


def verify_saved_table(run):
    run = Path(run).resolve()
    base = verify(run)
    errors = list(base["errors"])
    if base["task"] != "sm":
        raise ValueError("This verifier expects a schema matching episode")
    data = Data()
    columns = data.source_columns(base["study"])
    events = read_events(run)
    blobs = BlobStore(run.parent / "_blobs")
    snaps = [e for e in events if e["type"] == "state_snapshot" and e["proc"] == "mcp"]
    if not snaps:
        raise ValueError("No MCP state snapshot")
    final = snaps[-1]

    def snapshot_mapping(snap):
        rows = blobs.get(snap["schema_matching_results"])
        return indexed(((r["source_attribute"], r["target_attribute"] or None) for r in rows), "MCP state")

    saved = snapshot_mapping(final)
    shown = indexed(displayed_rows((run / "claims.md").read_text()), "final table")
    for label, mapping in (("MCP state", saved), ("final table", shown)):
        missing = sorted(set(columns) - mapping.keys())
        extra = sorted(mapping.keys() - set(columns))
        if missing or extra:
            errors.append(f"{label} source coverage: missing={missing}, extra={extra}")
    differences = [{"source": c, "displayed": shown[c], "saved": saved[c]}
                   for c in columns if c in shown and c in saved and shown[c] != saved[c]]
    if differences:
        errors.append("Rendered targets differ from persisted MCP targets")

    plan = json.loads((run / "write_plan.json").read_text())["rows"]
    proposed = indexed(((r["source"], r["target"]) for r in plan), "write plan")
    if proposed != saved:
        errors.append("The persisted state does not match the requested mapping")
    payload = (run / "saved_result.json").read_bytes()
    renderer = json.loads(payload)
    if set(renderer) != {"rows"} or any(set(r) != {"source", "target"} for r in renderer["rows"]):
        errors.append("Final renderer received information beyond source and target")
    if indexed(((r["source"], r["target"]) for r in renderer["rows"]), "renderer input") != saved:
        errors.append("Renderer input differs from saved MCP state")

    gold = data.sm_gold(base["study"])
    annotated = [c for c in columns if c in gold]
    correct = sum((shown.get(c) or "").casefold() in gold[c] for c in annotated)
    score = next(s for s in base["scores"] if s["kind"] == "sm")
    if (correct, len(annotated)) != (score["top1_correct"], score["n_annotated"]):
        errors.append("Scored table differs from exported prediction score")
    tool_calls = [e for e in events if e["type"] == "tool_call" and e.get("side") == "server"]
    writes = [e for e in tool_calls if e["tool"] == "update_schema_matching"]
    updates = Counter("error" if e.get("error") else "succeeded" for e in writes)
    audit = json.loads((run / "writeback.json").read_text())
    submission, plan_evidence = submitted_plan(events, blobs, plan)
    plan_time = submission["ts_ns"]
    initial = next(s for s in reversed(snaps) if s["ts_ns"] < plan_time)
    before = snapshot_mapping(initial)
    requested = {r["source"]: (r["target"], r["similarity"]) for r in plan
                 if r["source"] not in before or before[r["source"]] != r["target"]}
    receipts = indexed(((e["args"]["source_attribute"],
                         (e["args"]["new_target_attribute"] or None, e["args"]["new_similarity"]))
                        for e in writes if not e.get("error")), "successful update calls")
    if receipts != requested or updates["error"]:
        errors.append("Server write receipts differ from the changes requested by the plan")
    if (audit["initial_snapshot"] != initial["span_id"] or audit["final_snapshot"] != final["span_id"]
            or audit["final_input_bytes"] != len(payload)):
        errors.append("Writeback audit reports a different snapshot or renderer input size")
    calls_after_plan = sum(e["type"] == "llm_call" and e["ts_ns"] > plan_time for e in events)
    if calls_after_plan or any(e["ts_ns"] < plan_time for e in writes):
        errors.append("The write or model-call history violates the saved-table protocol")
    return {
        "run_id": run.name, "study": base["study"], "valid": not errors,
        "errors": errors, "snapshot": final["span_id"],
        "source_rows": len(columns), "displayed_rows": len(shown), "saved_rows": len(saved),
        "matching_rows": sum(c in shown and c in saved and shown[c] == saved[c] for c in columns),
        "differences": differences, "displayed_correct": correct,
        "saved_correct": score["top1_correct"], "annotated": len(annotated),
        "plan_evidence": plan_evidence, "plan_response_span": submission["span_id"],
        "proposed_updates": len(requested), "changed_sources": list(requested),
        "updates_succeeded": updates["succeeded"], "updates_failed": updates["error"],
        "renderer_input_bytes": len(payload), "model_calls_after_plan": calls_after_plan,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = verify_saved_table(args.run)
    except (ValueError, KeyError, StopIteration, OSError) as exc:
        result = {"valid": False, "errors": [str(exc)]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(int(not result["valid"]))
