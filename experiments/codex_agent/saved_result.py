"""Commit a schema review through BDI-Kit, then render its persisted snapshot."""
from __future__ import annotations

import json
import math

import pandas as pd

from hbench.adapters.bdikit_agent import last_snapshot
from hbench.data import Data
from hbench.runlog.writer import read_events, sha256_json


REVIEW_INSTRUCTIONS = """
For this schema-matching task, first initialize the saved mapping with match_schema.
Use the available review tools to investigate the matches. At the end, submit your
complete intended mapping as exactly one JSON object with a rows array. Each row
has source (the exact source column name), target (one exact GDC attribute name
or JSON null for no match), and similarity (your numeric confidence from 0 to 1;
use 0 for no match). Include every source column exactly once, including unchanged
matches. The driver executes your write plan through update_schema_matching,
verifies it against the saved state, and builds the user-facing table. Finish
your review with the JSON write plan. The driver handles the final Markdown.
""".strip()


class PlanError(ValueError):
    """The agent may correct this error before the driver attempts any writes."""


def parse_plan(text, sources, targets):
    text = text.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("\n```"):
        text = text.split("\n", 1)[1].rsplit("\n", 1)[0]
    try:
        plan = json.loads(text)
    except ValueError as exc:
        raise PlanError(f"Invalid JSON: {exc}") from exc
    if not isinstance(plan, dict) or not isinstance(plan.get("rows"), list):
        raise PlanError("Expected a JSON object containing a rows array.")
    by_source = {}
    for row in plan["rows"]:
        if not isinstance(row, dict) or not {"source", "target", "similarity"} <= row.keys():
            raise PlanError("Each row needs source, target, and similarity.")
        source, target, score = row["source"], row["target"], row["similarity"]
        if not isinstance(source, str) or source not in sources or source in by_source:
            raise PlanError(f"Unknown or duplicate source: {str(source)[:200]!r}.")
        if target == "":
            target = None
        if target is not None and (not isinstance(target, str) or target not in targets):
            raise PlanError(f"Unknown GDC target for {source!r}: {str(target)[:200]!r}. "
                            "Use an exact GDC name or null.")
        if type(score) not in (float, int) or not 0 <= score <= 1 or not math.isfinite(score):
            raise PlanError(f"Invalid similarity for {source!r}; expected a number from 0 to 1.")
        if target is None and score != 0:
            raise PlanError(f"Use 0 similarity for unmatched source {source!r}.")
        by_source[source] = {"source": source, "target": target, "similarity": score}
    missing = [s for s in sources if s not in by_source]
    if missing:
        raise PlanError(f"Missing {len(missing)} source columns, including {missing[:5]}.")
    return [by_source[s] for s in sources]


def _snapshot(log, sources):
    snap = last_snapshot(read_events(log.run_dir))
    if not snap or snap.get("schema_matching_results") is None:
        raise RuntimeError("BDI-Kit has no saved schema mapping. The review must run match_schema.")
    rows = log.blobs.get(snap["schema_matching_results"])
    by_source = {}
    for row in rows:
        source = row["source_attribute"]
        if source in by_source:
            raise RuntimeError(f"Duplicate source in saved top-1 mapping: {source!r}.")
        by_source[source] = row["target_attribute"] or None
    if set(by_source) != set(sources):
        raise RuntimeError("Saved schema mapping and input CSV have different source columns.")
    return snap, {s: by_source[s] for s in sources}


def repair_messages(log, source_path, plan_text, error):
    """Only for formatting/validation errors. Keep previews and full tool history out."""
    sources = list(pd.read_csv(source_path, nrows=0).columns)
    _, saved = _snapshot(log, sources)
    payload = {"error": str(error)[:1600], "current_saved_mapping": saved,
               "previous_draft": plan_text[:60000]}
    return [{"role": "system", "content": REVIEW_INSTRUCTIONS + "\nFormat the corrected write plan now."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]


def render_table(rows):
    """Render only the source/target readback; this step makes zero model calls."""
    def cell(name):
        if name is None:
            return "—"
        return name.replace("\\", "\\\\").replace("|", "\\|").replace("\r\n", "\n").replace("\n", "<br>")

    lines = ["| Source Attribute | Target Attribute |", "|---|---|"]
    lines.extend(f"| {cell(row['source'])} | {cell(row['target'])} |" for row in rows)
    return "\n".join(lines) + "\n"


async def finalize(session, log, source_path, plan_text):
    """Validate the entire plan, apply changed targets, and verify a fresh server readback."""
    sources = list(pd.read_csv(source_path, nrows=0).columns)
    plan = parse_plan(plan_text, sources, set(Data().target_columns))
    initial, saved = _snapshot(log, sources)
    log.write_file("write_plan.json", json.dumps({"rows": plan}, ensure_ascii=False, indent=2))
    changes = [row for row in plan if saved[row["source"]] != row["target"]]
    log.emit("note", kind="write_plan_accepted", initial_snapshot=initial["span_id"],
             plan_sha256=sha256_json(plan), n_requested_updates=len(changes))
    successful = []
    for row in changes:
        args = {"source_attribute": row["source"], "new_target_attribute": row["target"] or "",
                "new_similarity": row["similarity"]}
        reply = await session.call_tool("update_schema_matching", args)
        if reply.isError:
            raise RuntimeError(f"BDI-Kit rejected write for {row['source']!r}: {reply.content!s:.500}")
        successful.append(row["source"])
    latest, readback = _snapshot(log, sources)
    mismatches = [row["source"] for row in plan if readback[row["source"]] != row["target"]]
    if mismatches:
        raise RuntimeError(f"Write plan and saved BDI-Kit mapping differ for {mismatches!r}.")
    rows = [{"source": s, "target": t} for s, t in readback.items()]
    renderer_input = json.dumps({"rows": rows}, ensure_ascii=False, separators=(",", ":"))
    log.write_file("saved_result.json", renderer_input)
    table = render_table(rows)
    audit = {"initial_snapshot": initial["span_id"], "final_snapshot": latest["span_id"],
             "n_sources": len(rows), "n_requested_updates": len(changes),
             "n_successful_updates": len(successful), "updated_sources": successful,
             "mismatch_rows": len(mismatches), "final_input_file": "saved_result.json",
             "final_input_bytes": len(renderer_input.encode("utf-8")), "final_llm_calls": 0,
             "saved_state_sha256": latest["schema_matching_results_sha256"],
             "plan_sha256": sha256_json(plan)}
    log.write_file("writeback.json", json.dumps(audit, ensure_ascii=False, indent=2))
    log.emit("note", kind="saved_result", **audit)
    return table, audit
