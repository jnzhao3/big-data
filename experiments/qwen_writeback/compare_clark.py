"""Per-column Clark comparison: Codex new flow, Qwen new flow, Qwen old flow (saved state), gold.

Usage: python -I compare_clark.py <codex_run> <qwen_new_run> <qwen_old_run> <out_csv>
For each run: initial target (state after the first match_schema), saved target (last MCP snapshot), whether the
agent ranked the column with rank_schema_matches, the gold target's rank among those candidates, and whether
preview_domain was called on the source column.
"""
import ast
import csv
import json
import sys
from pathlib import Path

REPO = Path.home() / "Desktop/Big Data/final project/big-data"
sys.path.insert(0, str(REPO))
from hbench.data import Data  # noqa: E402
from hbench.runlog.writer import BlobStore, read_events  # noqa: E402


def load(value, blobs):
    if isinstance(value, dict) and "blob" in value:
        return blobs.get(value)
    if isinstance(value, str):
        return ast.literal_eval(value)
    return value


def summarize(run, gold):
    run = Path(run)
    events = read_events(run)
    blobs = BlobStore(run.parent / "_blobs")
    snaps = {e["span_id"]: e for e in events if e["type"] == "state_snapshot" and e["proc"] == "mcp"}
    calls = [e for e in events if e["type"] == "tool_call" and e.get("side") == "server"]

    def mapping(snap):
        return {r["source_attribute"]: r["target_attribute"] or None for r in blobs.get(snap["schema_matching_results"])}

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
            rows = sorted(rows, key=lambda r: -r["similarity"])
            targets = [r["target_attribute"] for r in rows]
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
    return {"initial": initial, "saved": saved, "ranked": ranked, "rank_top_k": rank_k,
            "previewed": previewed, "updates": updates}


def ok(target, g):
    return None if not g else (target or "").casefold() in g


def main():
    codex_run, qwen_run, old_run, out = sys.argv[1:5]
    data = Data()
    columns = data.source_columns("clark")
    gold = data.sm_gold("clark")
    runs = {"codex_new": summarize(codex_run, gold), "qwen_new": summarize(qwen_run, gold),
            "qwen_old": summarize(old_run, gold)}
    rows = []
    for c in columns:
        g = gold.get(c, set())
        row = {"source_column": c, "annotated": bool(g), "gold": "|".join(sorted(g)) if g else ""}
        for name, s in runs.items():
            rk = s["ranked"].get(c)
            row.update({f"{name}_initial": s["initial"].get(c) or "", f"{name}_initial_correct": ok(s["initial"].get(c), g),
                        f"{name}_saved": s["saved"].get(c) or "", f"{name}_saved_correct": ok(s["saved"].get(c), g),
                        f"{name}_ranked": rk is not None,
                        f"{name}_gold_rank_in_candidates": "" if rk is None or rk["gold_rank"] is None else rk["gold_rank"],
                        f"{name}_n_candidates": "" if rk is None else rk["n"],
                        f"{name}_previewed": c in s["previewed"]})
        row["codex_vs_qwen_new_differ"] = (row["codex_new_saved"] != row["qwen_new_saved"])
        rows.append(row)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for name, s in runs.items():
        summary[name] = {"initial_correct": sum(bool(r[f"{name}_initial_correct"]) for r in rows),
                         "saved_correct": sum(bool(r[f"{name}_saved_correct"]) for r in rows),
                         "annotated": sum(r["annotated"] for r in rows),
                         "n_updates": len(s["updates"]), "ranked_columns": sorted(s["ranked"]),
                         "rank_top_k_args": s["rank_top_k"], "previewed_source_columns": sorted(s["previewed"])}
    summary["differing_columns"] = [r["source_column"] for r in rows if r["codex_vs_qwen_new_differ"]]
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
