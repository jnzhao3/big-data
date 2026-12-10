"""Score the first successful two-candidate Magneto call in each primary episode, offline."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

from batch import CLARK_PRIMARY, DEFAULT_OUTPUT, GUARDED_PILOT, PRIOR_ROOT, hosted_state, observation_status, queue
from hbench.adapters.bdikit import from_bdikit_schema_df

from hbench.data import Data
from hbench.runlog.writer import BlobStore, is_blob_ref, sha256_json
from hbench.score_sm import score_sm

import csv
import io
import os

REPO = Path(__file__).resolve().parents[2]


def atomic_text(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def csv_read(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as infile:
        return list(csv.DictReader(infile))


sys.path.insert(0, str(PRIOR_ROOT.parent / "e2_analysis_2026-11-15"))
sys.path.insert(1, str(REPO / "analysis/report_2026_12/e2_analysis_2026-11-15"))  # copy in this repo
from extract_magneto import parse_prompt


def lookup(run, tool, study):
    """Bind each successful internal inference to the specific server call's start span."""
    file = run / "events.mcp.jsonl"
    if not file.is_file():
        return None
    with file.open(encoding="utf-8") as log:
        events = [json.loads(line) for line in log if line.endswith("\n")]
    event = next((e for e in events if e["type"] == "tool_call" and e.get("side") == "server"
                  and e["tool"] == tool and not e.get("error") and not e.get("is_error")), None)
    if event is None:
        return None
    if event["method"] != "magneto_ft_llm":
        raise ValueError(f"Unexpected matcher in {run}")
    blobs = BlobStore(run.parent / "_blobs")
    prompts = defaultdict(list)
    caller = f"tool:{tool}/magneto_ft_llm"
    for e in events:
        if e["type"] != "llm_call" or e.get("parent_id") != event["start_span"] or e.get("error"):
            continue
        if e["caller"] != caller:
            raise ValueError(f"Unexpected reranker caller in {run}")
        messages = [blobs.get(m) for m in e["messages"]]
        column, _, candidates = parse_prompt(messages[-1]["content"])
        if not column or len(candidates) != 2:
            raise ValueError(f"Unverified two-candidate prompt in {run}/{e['span_id']}")
        prompts[column].append({"hash": sha256_json(messages), "span": e["span_id"],
                                "targets": [name for name, _ in candidates]})
    raw = event["result"]
    raw = blobs.get(raw) if is_blob_ref(raw) else raw
    if sha256_json(raw) != event["result_sha256"]:
        raise ValueError(f"Returned tool table does not match its logged SHA-256 in {run}")
    if len(raw) != event["result_rows"] or {r["source_attribute"] for r in raw} != set(prompts):
        raise ValueError(f"Returned source columns disagree with traced reranker prompts in {run}")
    recs = from_bdikit_schema_df(pd.DataFrame(raw), run.name, study, output_type="ranked" if tool.startswith("rank") else "top1")
    return event, prompts, recs


def locate(case, base):
    state = hosted_state(base, case)
    if state.get("run_dir"):
        return Path(state["run_dir"])
    if case["id"] == CLARK_PRIMARY:
        return GUARDED_PILOT
    dirs = sorted((base / "cases" / case["id"] / "runs").glob("codex-*"))
    return dirs[-1] if dirs else None


def standalone_inputs(cases, base):
    evidence = defaultdict(list)
    for c in cases:
        s = c["settings"]
        if ("e2" not in c["groups"] or s["row_order"] is not None or s["top_k"] not in (None, 2)
                or hosted_state(base, c).get("status") != "complete"):
            continue
        run = locate(c, base)
        tool = "rank_schema_matches" if s["top_k"] == 2 else "match_schema"
        match = lookup(run, tool, s["study"])
        if match is None:
            raise ValueError(f"Completed standalone case has no successful tool return in {run}")
        event, prompts, recs = match
        for r in recs:
            col = r["source_column"]
            evidence[s["study"], col].append({
                "run_id": run.name, "tool": tool, "tool_span": event["span_id"],
                "prompt_hash": prompts[col][-1]["hash"], "top1": next(iter(r["targets"]), None),
            })
    return evidence


def final_scores(case, base, gold):
    state = hosted_state(base, case)
    if observation_status(state) != "complete" or not state.get("verified"):
        return None
    run = Path(state["run_dir"])
    selected = case["settings"].get("columns")
    table = {r["source_column"]: r for r in csv_read(run / "items.gdc-sm.csv")
             if r["kind"] == "sm" and r["study"] == case["settings"]["study"]
             and (selected is None or r["source_column"] in selected)}
    if {k for k, v in table.items() if v["annotated"] == "True"} != set(gold):
        raise ValueError(f"Validated stage disagrees with the annotated comparison set in {run}")
    return run.name, table


def build(base, raw):
    cases = queue(raw)
    standalone = standalone_inputs(cases, base)
    m6 = {c["settings"]["study"]: c for c in cases if "m6" in c["groups"]}
    published_file = PRIOR_ROOT.parent / "e2_analysis_2026-11-15/e2results/out/e2_magneto_columns.csv"
    published = {(r["study"], r["source_column"]): r for r in csv_read(published_file)
                 if r["model"] == "qwen3.8-27b-bdikit-nb1024" and r["annotated"] == "True"}
    data = Data(REPO / "datasets")
    studies, items = [], []
    for c in [c for c in cases if "primary" in c["groups"]]:
        study = c["settings"]["study"]
        run = locate(c, base)
        gold = {k: v for (s, k), v in published.items() if s == study}
        summ = {"study": study, "baseline": "first_successful_agent_match_schema", "row_order": "original",
                "reranker_k": 2, "expected_annotated": len(gold), "qwen_e2_t0_correct": sum(r["T0_correct"] == "True" for r in gold.values()),
                "codex_agent_run": run.name if run else None, "qwen_agent_run": c["reference"],
                "status": "awaiting_first_match_schema"}
        studies.append(summ)
        match = lookup(run, "match_schema", study) if run else None
        if not match:
            continue
        evt, prompts, recs = match
        original_evt, orig_prompts, orig_recs = lookup(raw / c["reference"], "match_schema", study)
        original = {r["source_column"]: next(iter(r["targets"]), None) for r in orig_recs}
        columns = data.source_columns(study)
        if set(prompts) != set(columns) or len(recs) != len(columns) or set(orig_prompts) != set(columns):
            raise ValueError(f"Incomplete initial full-table matching on {study}")
        frame, _ = score_sm(recs, data, study, "gdc-sm")
        if set(frame[frame.annotated].source_column) != set(gold):
            raise ValueError(f"Qwen and Codex annotated column populations differ for {study}")
        stages = {"agent_final": final_scores(c, base, gold), "m6": final_scores(m6[study], base, gold)}
        local = []
        for r in frame.itertuples(index=False):
            col = r.source_column
            prompt = prompts[col][-1]
            if any(x["hash"] != prompt["hash"] for x in prompts[col]):
                raise ValueError(f"Inconsistent retried prompts on {study}/{col}")
            target = None if r.pred == "NONE" else r.pred
            baseline = gold.get(col, {})
            if baseline and (original[col] or "").casefold() != baseline["T0_top1"].casefold():
                raise ValueError(f"Published Qwen T=0 baseline disagrees with its initial state on {study}/{col}")
            comparisons = standalone[study, col]
            row = {"study": study, "source_column": col, "annotated": r.annotated, "gdc_sm_gold": r.gold,
                   "codex_initial_top1": target, "codex_correct": bool(r.correct) if r.annotated else None,
                   "qwen_initial_top1": original[col], "qwen_e2_t0_correct": baseline.get("T0_correct"),
                   "codex_run": run.name, "server_span": evt["span_id"], "reranker_span": prompt["span"],
                   "caller": "tool:match_schema/magneto_ft_llm", "prompt_sha256": prompt["hash"],
                   "shown": json.dumps(prompt["targets"], ensure_ascii=False),
                   "qwen_reference_run": c["reference"], "qwen_server_span": original_evt["span_id"],
                   "qwen_messages_identical": prompt["hash"] == orig_prompts[col][-1]["hash"],
                   "standalone_comparisons": json.dumps(comparisons, ensure_ascii=False),
                   "standalone_prompt_checks": len(comparisons),
                   "standalone_identical_messages": sum(x["prompt_hash"] == prompt["hash"] for x in comparisons),
                   "standalone_same_top1": sum(x["prompt_hash"] == prompt["hash"] and x["top1"] == target for x in comparisons)}
            for label, stage in stages.items():
                row.update({f"{label}_run": stage[0] if stage else None,
                            f"{label}_top1": None, f"{label}_correct": None, f"k2_to_{label}": None})
                if stage and col in stage[1]:
                    other = stage[1][col]
                    row[f"{label}_top1"] = other["pred"]
                    if r.annotated:
                        correct = other["correct"] == "True"
                        row[f"{label}_correct"] = correct
                        row[f"k2_to_{label}"] = ("right" if r.correct else "wrong") + "_to_" + ("right" if correct else "wrong")
            local.append(row)
        items.extend(local)
        summ.update(status="verified_initial_tool_result", matched_source_columns=len(local), covered_annotated=len(gold),
                    codex_initial_top1_correct=sum(bool(r["codex_correct"]) for r in local), tool_span=evt["span_id"],
                    tool_result_sha256=evt["result_sha256"], qwen_initial_result_sha256=original_evt["result_sha256"],
                    reranker_calls=evt["llm_calls"], verified_two_candidate_columns=len(prompts),
                    identical_qwen_prompt_columns=sum(r["qwen_messages_identical"] for r in local),
                    standalone_columns_compared=sum(bool(r["standalone_prompt_checks"]) for r in local),
                    standalone_prompt_checks=sum(r["standalone_prompt_checks"] for r in local),
                    standalone_identical_messages=sum(r["standalone_identical_messages"] for r in local),
                    standalone_same_top1=sum(r["standalone_same_top1"] for r in local))
        for label, stage in stages.items():
            summ.update({f"{label}_run": stage[0] if stage else None, f"{label}_annotated": len(gold) if stage else None,
                         f"{label}_correct": sum(bool(r[f"{label}_correct"]) for r in local) if stage else None})
            for transition in ("wrong_to_right", "right_to_wrong"):
                summ[f"k2_to_{label}_{transition}"] = sum(r[f"k2_to_{label}"] == transition for r in local) if stage else None
    if sum(r["expected_annotated"] for r in studies) != 165 or sum(r["qwen_e2_t0_correct"] for r in studies) != 125:
        raise ValueError("Published 10-study E2 baseline changed")
    return studies, items


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--raw-dir", type=Path, default=Path.home() / "hbench_raw")
    a = p.parse_args()
    studies, items = build(a.batch.resolve(), a.raw_dir.resolve())
    csv_write(a.batch.parent / "e2_k2_agent_initial.csv", studies)
    csv_write(a.batch.parent / "e2_k2_agent_initial_items.csv", items)
    complete = [s for s in studies if s["status"] == "verified_initial_tool_result"]
    summary = {"studies": len(complete), "annotated": sum(s["covered_annotated"] for s in complete),
               "codex_k2": sum(s["codex_initial_top1_correct"] for s in complete),
               "qwen_e2_t0": sum(s["qwen_e2_t0_correct"] for s in complete)}
    for stage in ("agent_final", "m6"):
        paired = [s for s in complete if s[f"{stage}_annotated"] is not None]
        summary[stage] = {"studies": len(paired), "annotated": sum(s[f"{stage}_annotated"] for s in paired),
                          "paired_k2": sum(s["codex_initial_top1_correct"] for s in paired),
                          "correct": sum(s[f"{stage}_correct"] for s in paired),
                          "wrong_to_right": sum(s[f"k2_to_{stage}_wrong_to_right"] for s in paired),
                          "right_to_wrong": sum(s[f"k2_to_{stage}_right_to_wrong"] for s in paired)}
    print(json.dumps(summary))
