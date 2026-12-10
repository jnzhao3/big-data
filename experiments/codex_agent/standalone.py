"""Run E2's one-tool protocol against an initialized Codex-backed BDI-Kit MCP session."""

from __future__ import annotations

import json
import time

import pandas as pd

from hbench.adapters.bdikit import from_bdikit_schema_df
from hbench.runlog.writer import read_events, sha256_json


async def standalone(session, log, source, study, top_k=None, *, columns=None):
    """Return (hbench predictions, provenance). Pass the frozen plan's attributes for a subset.

    source is always the complete staged CSV. As in E2, match_schema uses default
    arguments. A rank request selects its columns after BDI-Kit reads the full CSV.
    """
    ranked = top_k is not None or columns is not None
    tool = "rank_schema_matches" if ranked else "match_schema"
    args = {"source_dataset_path": str(source)}
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        args["top_k"] = top_k
    if columns is not None:
        if not isinstance(columns, (list, tuple)) or not columns or not all(isinstance(c, str) for c in columns):
            raise ValueError("columns must be a nonempty sequence of names")
        if len(columns) != len(set(columns)):
            raise ValueError("columns contains duplicates")
        args["attributes"] = list(columns)
    args_hash = sha256_json(args)
    start = log.emit("note", kind="tool_request", tool=tool, args=args, args_sha256=args_hash)
    t0 = time.monotonic()
    response = await session.call_tool(tool, args)
    elapsed = round(time.monotonic() - t0, 3)
    blocks = [b.text for b in response.content if b.type == "text"]
    rows, error = None, None
    if response.isError:
        error = "\n".join(blocks) or "MCP returned an error"
    else:
        try:
            structured = getattr(response, "structuredContent", None)
            if isinstance(structured, dict) and isinstance(structured.get("result"), list):
                rows = structured["result"]
            else:
                parts = [json.loads(text) for text in blocks]
                rows = parts[0] if len(parts) == 1 and isinstance(parts[0], list) else parts
            if not all(isinstance(row, dict) and "source_attribute" in row and "target_attribute" in row
                       and "similarity" in row for row in rows):
                raise ValueError("unexpected BDI-Kit row format")
        except (ValueError, TypeError) as exc:
            rows, error = None, str(exc)
    span = log.emit("tool_call", parent_id=start, side="client", tool=tool, args=args, args_sha256=args_hash,
                    is_error=bool(error), duration_s=elapsed, result_rows=None if rows is None else len(rows),
                    result_sha256=None if rows is None else sha256_json(rows), error=error)
    result = {"args": args, "is_error": bool(error), "rows": rows, "error_text": error}
    log.write_file("result.json", json.dumps(result, ensure_ascii=False, indent=1))
    if error:
        raise RuntimeError(f"{tool} failed: {error}")

    frame = pd.DataFrame(rows, columns=["source_attribute", "target_attribute", "similarity"])
    records = from_bdikit_schema_df(frame, log.run_id, study, output_type="ranked" if ranked else "top1")
    # The adapter's '*' is for methods shown the full schema. Magneto's LLM sees its
    # retrieved candidates only. Recover that list from each actual reranker request.
    candidates = {}
    for event in read_events(log.run_dir):
        if event.get("caller") != f"tool:{tool}/magneto_ft_llm" or event.get("error"):
            continue
        messages = event.get("messages") or []
        if not messages:
            continue
        content = log.blobs.get(messages[-1]).get("content", "")
        _, found, actual = content.rpartition("Candidate Column: Column: ")
        source_column, _, targets = actual.partition(", Sample values: [")
        _, header, target_block = targets.partition("]\n\nTarget Schemas:\n")
        if found and header:
            names = [line[8:].partition(", Sample values: [")[0] for line in target_block.splitlines()
                     if line.startswith("Column: ") and ", Sample values: [" in line]
            if names:
                candidates[source_column] = (names, event["span_id"])
    for record in records:
        names, llm_span = candidates.get(record["source_column"], (None, None))
        record["shown"] = names
        record["evidence"] = {"span_id": span, "source": "mcp_tool_result", "reranker_span_id": llm_span}
    return records, {"tool": tool, "tool_span": span, "result_rows": len(rows), "sm_records": len(records)}
