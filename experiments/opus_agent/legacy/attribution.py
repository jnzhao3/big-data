"""Build paired_column_attribution.csv for a hosted model (one row per annotated column, 10 studies, 165 rows).

No script on disk produced Codex's writeback_v1/paired_column_attribution.csv, so this re-derives every field from
run folders and is validated by rebuilding the Codex file cell for cell (--validate-codex). For Opus the hosted
prefix c_ becomes o_ (old_c_ -> old_o_); Qwen columns (q_) are the same.
Field meanings: *_initial = top-1 of the first successful match_schema (Magneto k=2); *_saved = final saved state as
scored (predictions.jsonl); c_before_commit = saved state at the write-back's initial snapshot (c_pre_span, from
writeback.json) just before the write plan was applied; q_claim = Qwen's final table (claims.md); old_c_* = the
historical-flow run of the same study (saved state and final-table claim); *_ranked / *_rank_spans = the column was
returned by a successful rank_schema_matches call; *_rank_returned_final = the final saved target was among those
candidates; *_k10 = top-1 of the standalone M6 run (Magneto k=10); *_ok = 1/0 against GDC-SM gold (any listed target).
Usage:
  ~/venvs/harmonize/bin/python -Bs attribution.py --validate-codex
  ~/venvs/harmonize/bin/python -Bs attribution.py --opus     # writes <opus_runs>/writeback_v1/paired_column_attribution.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
DOCS = OPUS_ROOT.parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
sys.path[:0] = [str(HERE), str(REPO / "experiments/codex_agent"), str(REPO)]

from hbench.data import Data  # noqa: E402
from hbench.normalize import NONE, canon_target_col  # noqa: E402
from hbench.runlog.writer import BlobStore, is_blob_ref, read_events  # noqa: E402

RAW = Path.home() / "hbench_raw"
CODEX = DOCS / "codex_runs_2026-11-19"
FIELDS = ["study", "column", "gold", "q_initial", "c_initial", "q_saved", "c_saved", "c_before_commit", "q_claim",
          "q_claim_score", "old_c_saved", "old_c_claim", "old_c_claim_score", "old_c_saved_score", "q_run", "c_run",
          "old_c_run", "c_pre_span", "q_initial_ok", "c_initial_ok", "q_saved_ok", "c_saved_ok", "c_before_commit_ok",
          "q_ranked", "q_rank_returned_final", "q_rank_spans", "c_ranked", "c_rank_returned_final", "c_rank_spans",
          "c_k10", "q_k10", "c_k10_ok", "q_k10_ok", "q_outcome"]
DATA = Data()


def canon(value):
    target = canon_target_col(value)
    return "NONE" if target is NONE else target


def right(study, col, pred):
    gold = DATA.sm_gold(study).get(col)
    return pred not in (None, "", "NONE") and canon(pred) in gold


def mapping_from_rows(rows):
    return {r["source_attribute"]: canon(r.get("target_attribute")) for r in rows}


def predictions_top1(run):
    out = {}
    path = run / "predictions.jsonl"
    if not path.is_file():  # standalone Qwen Magneto runs keep only result.json (ranked rows)
        best = {}
        for i, r in enumerate(json.loads((run / "result.json").read_text())["rows"]):
            key = (-(r.get("similarity") or 0.0), i)
            if r["source_attribute"] not in best or key < best[r["source_attribute"]][0]:
                best[r["source_attribute"]] = (key, canon(r.get("target_attribute")))
        return {k: v[1] for k, v in best.items()}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("kind") == "sm":
            targets = rec.get("targets") or []
            out[rec["source_column"]] = canon(targets[0]) if targets else "NONE"
    return out


def parse_claims(text):
    rows = {}
    for line in text.splitlines():
        s = line.strip()
        if not (s.startswith("|") and s.endswith("|")):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 2 or set(cells[0]) <= set("-: ") or cells[0].lower().startswith("source"):
            continue
        rows.setdefault(cells[0].strip("`* "), cells[1].strip("`* "))
    return rows


class Run:
    def __init__(self, run):
        self.dir = Path(run)
        self.events = read_events(self.dir)
        self.blobs = BlobStore(self.dir.parent / "_blobs")
        self.snaps = {e["span_id"]: e for e in self.events if e["type"] == "state_snapshot" and e["proc"] == "mcp"}
        self.calls = [e for e in self.events if e["type"] == "tool_call" and e.get("side") == "server"]
        end = next((e for e in reversed(self.events) if e["proc"] == "driver" and e["type"] == "run_end"), {})
        self.outcome = end.get("outcome", end.get("status"))

    def value(self, v):
        return self.blobs.get(v) if is_blob_ref(v) else v

    def snapshot(self, span):
        return mapping_from_rows(self.blobs.get(self.snaps[span]["schema_matching_results"]))

    def initial(self):
        for e in self.calls:
            if e["tool"] == "match_schema" and not (e.get("error") or e.get("is_error")):
                rows = self.value(e["result"])
                if isinstance(rows, list) and rows:
                    return mapping_from_rows(rows)
        return {}

    def saved(self):
        return predictions_top1(self.dir)

    def ranks(self):
        out = {}
        for e in self.calls:
            if e["tool"] != "rank_schema_matches" or e.get("error") or e.get("is_error"):
                continue
            rows = self.value(e["result"])
            if not isinstance(rows, list):
                continue
            for r in rows:
                entry = out.setdefault(r["source_attribute"], {"spans": [], "targets": set()})
                if e["span_id"] not in entry["spans"]:
                    entry["spans"].append(e["span_id"])
                entry["targets"].add(canon(r.get("target_attribute")))
        return out

    def claims(self):
        path = self.dir / "claims.md"
        if not path.is_file() or self.outcome != "final_table":
            return {}
        return {k: canon(v) if v not in ("—", "-", "") else "NONE" for k, v in parse_claims(path.read_text()).items()}


def claim_for(claims, col):
    """Exact source name, else the unique table row whose name is a prefix of the column (abbreviated rows)."""
    if col in claims:
        return claims[col]
    near = [k for k in claims if col.startswith(k) or k.startswith(col)]
    return claims[near[0]] if len(near) == 1 else None


def state_run(batch_dir, case_id):
    path = batch_dir / "cases" / case_id / "state.json"
    if not path.is_file():
        return None
    state = json.loads(path.read_text())
    return Path(state["run_dir"]) if state.get("status") in ("complete", "partial") and state.get("run_dir") else None


def cases():
    import batch
    cohort = batch.queue(RAW)
    primary = {c["settings"]["study"]: c for c in cohort if "primary" in c["groups"]}
    m6 = {c["settings"]["study"]: c for c in cohort if "m6" in c["groups"]}
    return primary, m6


def build(letter, wb_batch, old_batch):
    primary, m6 = cases()
    rows = []
    for study, case in primary.items():
        gold = DATA.sm_gold(study)
        q = Run(RAW / case["reference"])
        q_init, q_saved, q_claims, q_ranks = q.initial(), q.saved(), q.claims(), q.ranks()
        hrun = state_run(wb_batch, case["id"])
        h = Run(hrun) if hrun else None
        old_dir = state_run(old_batch, case["id"]) if old_batch else None
        old = Run(old_dir) if old_dir else None
        wb = json.loads((hrun / "writeback.json").read_text()) if hrun and (hrun / "writeback.json").is_file() else {}
        pre_span = wb.get("initial_snapshot")
        h_init = h.initial() if h else {}
        h_saved = h.saved() if h else {}
        h_pre = h.snapshot(pre_span) if h and pre_span else {}
        h_ranks = h.ranks() if h else {}
        m6_run = state_run(wb_batch, m6[study]["id"])
        h_k10 = predictions_top1(m6_run) if m6_run else {}
        q_k10 = predictions_top1(RAW / m6[study]["reference"])
        old_saved = old.saved() if old else {}
        old_claims = old.claims() if old else {}
        for col in DATA.source_columns(study):
            if col not in gold:
                continue
            r = {"study": study, "column": col, "gold": "|".join(sorted(gold[col]))}
            qc = claim_for(q_claims, col) if q_claims else None
            oc = claim_for(old_claims, col) if old_claims else None
            r.update({"q_initial": q_init.get(col, ""), f"{letter}_initial": h_init.get(col, ""),
                      "q_saved": q_saved.get(col, ""), f"{letter}_saved": h_saved.get(col, ""),
                      f"{letter}_before_commit": h_pre.get(col, ""), "q_claim": "" if qc in (None, "NONE") else qc,
                      "q_claim_score": "" if qc is None else right(study, col, qc),
                      f"old_{letter}_saved": old_saved.get(col, "") if old else "",
                      f"old_{letter}_claim": "" if oc in (None, "NONE") else oc,
                      f"old_{letter}_claim_score": "" if oc is None else right(study, col, oc),
                      f"old_{letter}_saved_score": right(study, col, old_saved.get(col)) if old else "",
                      "q_run": q.dir.name, f"{letter}_run": h.dir.name if h else "",
                      f"old_{letter}_run": old.dir.name if old else "", f"{letter}_pre_span": pre_span or ""})
            for who, init, saved in (("q", q_init, q_saved), (letter, h_init, h_saved)):
                r[f"{who}_initial_ok"] = int(right(study, col, init.get(col)))
                r[f"{who}_saved_ok"] = int(right(study, col, saved.get(col)))
            r[f"{letter}_before_commit_ok"] = int(right(study, col, h_pre.get(col)))
            for who, ranks, saved in (("q", q_ranks, q_saved), (letter, h_ranks, h_saved)):
                entry = ranks.get(col)
                r[f"{who}_ranked"] = entry is not None
                r[f"{who}_rank_returned_final"] = entry is not None and saved.get(col) in entry["targets"]
                r[f"{who}_rank_spans"] = ";".join(entry["spans"]) if entry else ""
            r.update({f"{letter}_k10": h_k10.get(col, ""), "q_k10": q_k10.get(col, ""),
                      f"{letter}_k10_ok": int(right(study, col, h_k10.get(col))),
                      "q_k10_ok": int(right(study, col, q_k10.get(col))), "q_outcome": q.outcome})
            rows.append(r)
    return rows


def fields_for(letter):
    return [f.replace("c_", f"{letter}_", 1) if f.startswith(("c_", "old_c_")) and not f.startswith("q_") else f
            for f in FIELDS] if letter != "c" else FIELDS


def rename_fields(letter):
    out = []
    for f in FIELDS:
        if f.startswith("c_"):
            out.append(letter + f[1:])
        elif f.startswith("old_c_"):
            out.append(f"old_{letter}_" + f[len("old_c_"):])
        else:
            out.append(f)
    return out


def write(rows, path, letter):
    fields = rename_fields(letter)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})


def validate_codex():
    import batch  # noqa: F401  (unpatched: Codex labels)
    rows = build("c", CODEX / "writeback_v1/batch", CODEX / "batch")
    original = list(csv.DictReader(open(CODEX / "writeback_v1/paired_column_attribution.csv", encoding="utf-8")))
    mine = {(r["study"], r["column"]): {k: str(v) for k, v in r.items()} for r in rows}
    diffs = []
    for o in original:
        m = mine.get((o["study"], o["column"]))
        if m is None:
            diffs.append((o["study"], o["column"], "missing", "", ""))
            continue
        for k in FIELDS:
            if str(m.get(k, "")) != o[k]:
                diffs.append((o["study"], o["column"], k, o[k], m.get(k)))
    print(json.dumps({"codex_rows": len(original), "rebuilt_rows": len(rows), "cell_differences": len(diffs),
                      "by_field": {k: sum(d[2] == k for d in diffs) for k in FIELDS if any(d[2] == k for d in diffs)},
                      "examples": diffs[:12]}, indent=1))
    return not diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--validate-codex", action="store_true")
    ap.add_argument("--opus", action="store_true")
    a = ap.parse_args()
    if a.validate_codex:
        raise SystemExit(0 if validate_codex() else 1)
    if a.opus:
        import batch_opus
        batch_opus.install()
        rows = build("o", OPUS_ROOT / "writeback_v1/batch", OPUS_ROOT / "batch")
        out = OPUS_ROOT / "writeback_v1/paired_column_attribution.csv"
        rows = [{(k.replace("c_", "o_", 1) if k.startswith("c_") else k): v for k, v in r.items()} for r in rows]
        write(rows, out, "o")
        print(json.dumps({"rows": len(rows), "out": str(out)}))


if __name__ == "__main__":
    main()
