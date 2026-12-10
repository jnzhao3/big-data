"""Opus version of experiments/codex_agent/initial_magneto.py (no model calls; the module is imported unchanged).

Scores the first successful two-candidate Magneto call (first match_schema) in each Opus primary episode, cross-checks
its reranker prompts against the Qwen reference run and the Opus standalone E2 runs, and pairs it with the agent's
final saved mapping and the Opus M6 k=10 run. Only labels change: run folders are found by the batch state or as
opus-*, and every output column named codex_* is written as opus_*.
Writes <opus_runs>/writeback_v1/e2_k2_agent_initial.csv and e2_k2_agent_initial_items.csv.
Usage: ~/venvs/harmonize/bin/python -Bs initial_magneto_opus.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
sys.path[:0] = [str(HERE)]

import batch_opus  # noqa: E402

batch_opus.install()
import initial_magneto as im  # noqa: E402

BASE = OPUS_ROOT / "writeback_v1/batch"
RAW = Path.home() / "hbench_raw"


def locate(case, base):
    state = im.hosted_state(base, case)
    if state.get("run_dir"):
        return Path(state["run_dir"])
    dirs = sorted((base / "cases" / case["id"] / "runs").glob("opus-*"))
    return dirs[-1] if dirs else None


def rename(row):
    return {k.replace("codex", "opus"): v for k, v in row.items()}


def main():
    im.locate = locate
    studies, items = im.build(BASE.resolve(), RAW.resolve())
    studies, items = [rename(r) for r in studies], [rename(r) for r in items]
    im.csv_write(BASE.parent / "e2_k2_agent_initial.csv", studies)
    im.csv_write(BASE.parent / "e2_k2_agent_initial_items.csv", items)
    complete = [s for s in studies if s["status"] == "verified_initial_tool_result"]
    summary = {"studies": len(complete), "annotated": sum(s["covered_annotated"] for s in complete),
               "opus_k2": sum(s["opus_initial_top1_correct"] for s in complete),
               "qwen_e2_t0": sum(s["qwen_e2_t0_correct"] for s in complete),
               "identical_qwen_prompt_columns": sum(s["identical_qwen_prompt_columns"] for s in complete),
               "matched_source_columns": sum(s["matched_source_columns"] for s in complete)}
    for stage in ("agent_final", "m6"):
        paired = [s for s in complete if s[f"{stage}_annotated"] is not None]
        summary[stage] = {"studies": len(paired), "annotated": sum(s[f"{stage}_annotated"] for s in paired),
                          "paired_k2": sum(s["opus_initial_top1_correct"] for s in paired),
                          "correct": sum(s[f"{stage}_correct"] for s in paired),
                          "wrong_to_right": sum(s[f"k2_to_{stage}_wrong_to_right"] for s in paired),
                          "right_to_wrong": sum(s[f"k2_to_{stage}_right_to_wrong"] for s in paired)}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
