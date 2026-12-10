"""Verify, score and compare the Opus Clark write-back pilot (no model calls).

Runs verify.py, verify_writeback.py and verify_saved_table.py on the Opus run, recomputes the first-pass (first
match_schema) and saved scores from raw events, compares the first match_schema reranker prompts with the Codex pilot
by sha256 (initial_magneto.lookup), compares run-header prompt hashes and the first agent request sha256, and sums
calls, wall time, tokens, API-equivalent cost, rejected calls and quota readings from claude_calls.jsonl.
The per-column summary mirrors docs/clark_writeback_2026-11-19/qwen_driver/compare_clark.py (re-implemented here so
that nothing is imported from a protected folder). Writes into <opus_runs>/writeback_v1/pilot_clark/.
Usage: ~/venvs/harmonize/bin/python -Bs pilot_clark_check.py [opus_run_dir]
"""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(HERE), str(CODEX_AGENT), str(REPO)]

import batch_opus  # noqa: E402

batch_opus.install()
from initial_magneto import lookup  # noqa: E402
from verify import verify  # noqa: E402
from verify_saved_table import verify_saved_table  # noqa: E402
from verify_writeback import verify_writeback  # noqa: E402
from hbench.data import Data  # noqa: E402
from hbench.runlog.writer import BlobStore, read_events  # noqa: E402
from hbench.score_sm import score_sm  # noqa: E402

DOCS = OPUS_ROOT.parent
CODEX_RUN = DOCS / "clark_writeback_2026-11-19/codex-bdikit_agent_gpt_6.2_sol_r1-clark-20261119T141819Z-f2d9"
QWEN_NEW = Path.home() / "hbench_raw/qwenwb-bdikit_agent_qwen3.8_27b_bdikit_nb1024_T0.0_s1_r1-clark-20261119T143526Z-8fac"
QWEN_OLD = Path.home() / "hbench_raw/e3-bdikit_agent_qwen3.8_27b_bdikit_nb1024_T0.0_s1_r1-clark-20261113T050045Z-7dde"
CASE = OPUS_ROOT / "writeback_v1/batch/cases/e4-n1-clark-z1"
OUT = OPUS_ROOT / "writeback_v1/pilot_clark"


def load(value, blobs):
    if isinstance(value, dict) and "blob" in value:
        return blobs.get(value)
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def summarize(run, gold):
    events = read_events(run)
    blobs = BlobStore(run.parent / "_blobs")
    snaps = {e["span_id"]: e for e in events if e["type"] == "state_snapshot" and e["proc"] == "mcp"}
    calls = [e for e in events if e["type"] == "tool_call" and e.get("side") == "server"]

    def mapping(snap):
        return {r["source_attribute"]: r["target_attribute"] or None
                for r in blobs.get(snap["schema_matching_results"])}

    first_match = next(e for e in calls if e["tool"] == "match_schema")
    initial = mapping(snaps[first_match["state_after"]])
    saved = mapping(list(snaps.values())[-1])
    ranked, rank_k = {}, []
    for e in calls:
        if e["tool"] != "rank_schema_matches" or e.get("error"):
            continue
        args = load(e["args"], blobs)
        rank_k.append(args.get("top_k"))
        by_src = {}
        for row in load(e["result"], blobs):
            by_src.setdefault(row["source_attribute"], []).append(row)
        for src, rows in by_src.items():
            targets = [r["target_attribute"] for r in sorted(rows, key=lambda r: -r["similarity"])]
            g = gold.get(src, set())
            pos = next((i + 1 for i, t in enumerate(targets) if (t or "").casefold() in g), None)
            ranked[src] = {"n": len(targets), "gold_rank": pos, "top": targets[:3]}
    previewed = set()
    for e in calls:
        if e["tool"] == "preview_domain" and not e.get("error"):
            args = load(e["args"], blobs)
            if args.get("dataset_path") != "gdc":
                previewed.add(args.get("attribute"))
    updates = [load(e["args"], blobs) for e in calls if e["tool"] == "update_schema_matching" and not e.get("error")]
    return {"initial": initial, "saved": saved, "ranked": ranked, "rank_top_k": rank_k, "previewed": previewed,
            "updates": updates, "tool_calls": len(calls)}


def ok(target, g):
    return None if not g else (target or "").casefold() in g


def opus_run():
    if len(sys.argv) > 1:
        return Path(sys.argv[1]).resolve()
    state = json.loads((CASE / "state.json").read_text())
    if state.get("run_dir"):
        return Path(state["run_dir"])
    return sorted((CASE / "runs").glob("opus-*"))[-1]


def header(run):
    return next(e for e in read_events(run) if e["proc"] == "driver" and e["type"] == "run_header")


def first_agent_request_sha(run):
    blobs = BlobStore(run.parent / "_blobs")
    call = next(e for e in read_events(run) if e["type"] == "llm_call" and e.get("caller") == "agent")
    return blobs.get(call["response_raw"])["metadata"]["request_sha256"]


def claude_calls(run):
    rows = [json.loads(line) for line in (run / "claude_calls.jsonl").read_text().splitlines() if line.strip()]
    ok_rows = [r for r in rows if r.get("ok")]
    usage = {k: sum(r["usage"][k] for r in ok_rows) for k in
             ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    util = [((r.get("rate_limit") or {}).get("unifiedWindows") or {}).get("seven_day", {}).get("utilization")
            for r in ok_rows]
    util = [u for u in util if u is not None]
    return {"calls": len(rows), "accepted": len(ok_rows), "rejected_or_failed": len(rows) - len(ok_rows),
            "failures": [r.get("error") for r in rows if not r.get("ok")],
            "agent_side_calls": sum(r["tools"] for r in rows), "tool_less_calls": sum(not r["tools"] for r in rows),
            "usage": usage, "input_tokens_total": sum(r["input_tokens_total"] for r in ok_rows),
            "thinking_tokens": sum(r.get("thinking_tokens") or 0 for r in ok_rows),
            "api_equivalent_cost_usd": round(sum(r["total_cost_usd"] or 0 for r in ok_rows), 4),
            "fence_stripped": sum(bool(r.get("fence_stripped")) for r in ok_rows),
            "api_retries": sum(r.get("api_retries") or 0 for r in ok_rows),
            "models_observed": sorted({m for r in ok_rows for m in r["models_observed"]}),
            "seven_day_utilization_first_last": [util[0], util[-1]] if util else None,
            "call_wall_s": round(sum(r["elapsed_seconds"] for r in rows), 1)}


def main():
    run = opus_run()
    OUT.mkdir(parents=True, exist_ok=True)
    data = Data()
    study = "clark"
    gold = data.sm_gold(study)
    columns = data.source_columns(study)
    checks = {"verify": verify(run), "verify_writeback": verify_writeback(run),
              "verify_saved_table": verify_saved_table(run)}
    for name, result in checks.items():
        (OUT / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    runs = {"opus": summarize(run, gold), "codex": summarize(CODEX_RUN, gold), "qwen_new": summarize(QWEN_NEW, gold),
            "qwen_old": summarize(QWEN_OLD, gold)}
    rows = []
    for c in columns:
        g = gold.get(c, set())
        row = {"source_column": c, "annotated": bool(g), "gold": "|".join(sorted(g)) if g else ""}
        for name, s in runs.items():
            rk = s["ranked"].get(c)
            row.update({f"{name}_initial": s["initial"].get(c) or "",
                        f"{name}_initial_correct": ok(s["initial"].get(c), g),
                        f"{name}_saved": s["saved"].get(c) or "", f"{name}_saved_correct": ok(s["saved"].get(c), g),
                        f"{name}_ranked": rk is not None,
                        f"{name}_gold_rank_in_candidates": "" if rk is None or rk["gold_rank"] is None
                        else rk["gold_rank"], f"{name}_n_candidates": "" if rk is None else rk["n"],
                        f"{name}_previewed": c in s["previewed"]})
        rows.append(row)
    # First match_schema reranker prompts (Magneto, k=2) by sha256, Opus vs Codex vs Qwen (new flow).
    prompt = {}
    for name, path in (("opus", run), ("codex", CODEX_RUN), ("qwen_new", QWEN_NEW)):
        event, prompts, recs = lookup(path, "match_schema", study)
        frame, _ = score_sm(recs, data, study, "gdc-sm")
        prompt[name] = {"prompts": {col: [p["hash"] for p in plist] for col, plist in prompts.items()},
                        "first_pass_correct": int(frame[frame.annotated].correct.sum()),
                        "annotated": int(frame.annotated.sum()), "reranker_calls": event["llm_calls"],
                        "tool_span": event["span_id"]}
    for row in rows:
        c = row["source_column"]
        hashes = {name: prompt[name]["prompts"].get(c, []) for name in prompt}
        row["opus_reranker_prompt_sha256"] = (hashes["opus"] or [""])[-1]
        row["codex_reranker_prompt_sha256"] = (hashes["codex"] or [""])[-1]
        row["reranker_prompt_identical_opus_codex"] = bool(hashes["opus"]) and set(hashes["opus"]) == set(hashes["codex"])
        row["reranker_prompt_identical_opus_qwen"] = bool(hashes["opus"]) and set(hashes["opus"]) == set(hashes["qwen_new"])
    with (OUT / "clark_per_column.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    h_opus, h_codex = header(run), header(CODEX_RUN)
    timing = json.loads((run / "timing.json").read_text())
    scores = json.loads((run / "scores.gdc-sm.json").read_text())["summaries"]
    summary = {"opus_run": str(run), "codex_run": str(CODEX_RUN), "qwen_new_run": str(QWEN_NEW),
               "checks_valid": {k: v.get("format_valid", v.get("valid")) for k, v in checks.items()},
               "check_errors": {k: v.get("errors") for k, v in checks.items()},
               "scores_file": scores,
               "prompt_hashes_equal": {k: h_opus["prompts"].get(k) == h_codex["prompts"].get(k)
                                       for k in sorted(set(h_opus["prompts"]) | set(h_codex["prompts"]))},
               "first_agent_request_sha256": {"opus": first_agent_request_sha(run),
                                              "codex": first_agent_request_sha(CODEX_RUN)},
               "first_match_schema": {name: {k: v for k, v in p.items() if k != "prompts"}
                                      for name, p in prompt.items()},
               "reranker_prompt_columns_identical_opus_codex": sum(r["reranker_prompt_identical_opus_codex"]
                                                                   for r in rows),
               "reranker_prompt_columns_identical_opus_qwen": sum(r["reranker_prompt_identical_opus_qwen"]
                                                                  for r in rows),
               "n_source_columns": len(rows), "timing": {k: timing.get(k) for k in
                                                          ("total_wall_s", "agent_wall_s", "mcp_startup_s")},
               "claude_calls": claude_calls(run)}
    for name, s in runs.items():
        summary[name] = {"initial_correct": sum(bool(r[f"{name}_initial_correct"]) for r in rows),
                         "saved_correct": sum(bool(r[f"{name}_saved_correct"]) for r in rows),
                         "annotated": sum(r["annotated"] for r in rows), "n_updates": len(s["updates"]),
                         "server_tool_calls": s["tool_calls"], "ranked_columns": sorted(s["ranked"]),
                         "rank_top_k_args": s["rank_top_k"], "previewed_source_columns": sorted(s["previewed"])}
    summary["saved_differs_from_codex"] = [r["source_column"] for r in rows if r["opus_saved"] != r["codex_saved"]]
    (OUT / "clark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
