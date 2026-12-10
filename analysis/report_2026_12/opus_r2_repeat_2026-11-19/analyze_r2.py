"""Opus write-back r1 vs r2: judge the pre-registered predictions (PREDICTIONS.md and its two addenda).

Read-only on every input. Writes r2_columns.csv next to this script and prints checks, verdicts and exploratory
numbers. No model calls. Run:
    ~/venvs/harmonize/bin/python -I -B analyze_r2.py > stdout_analyze_r2.txt
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
CMP = DOCS / "codex_qwen_comparison_2026-11-19"
sys.path.insert(0, str(CMP))
from lib import (HB, STUDIES, agent_run, annotated, canon, first_match_schema, gold, is_right,  # noqa: E402
                 predictions_top1, preview_calls, rank_calls, read_events, read_jsonl, reranker_calls,
                 source_columns, write_csv)

sys.path.insert(0, str(DOCS / "e7_analysis_2026-11-16"))
import e7lib  # noqa: E402  (read-only use of E7's tested markdown-table parser)

OP = DOCS / "opus_runs_2026-11-19"
R1 = OP / "writeback_v1" / "batch" / "cases"
R2 = OP / "writeback_v1_r2" / "batch" / "cases"
CXWB = DOCS / "codex_runs_2026-11-19" / "writeback_v1" / "batch" / "cases"
INV = json.loads((CMP / "runs_inventory.json").read_text())["studies"]
NY = ZoneInfo("America/New_York")
PRIMARY = {"clark": "e4-n1-clark-z1", "mcdermott": "e4-n1-mcdermott-z", "wang": "e4-wang-fill-wang-z",
           "huang": "e4-n1-huang-z", "cao": "e6-e6-m1-cao-z", "vasaikar": "e6-e6-m1-vasaikar-z",
           "krug": "e6-e6-m1-krug-z", "gillette": "e6-e6-m1-gillette-z", "satpathy": "e6-e6-m1-satpathy-z",
           "dou": "e6-e6-m1-dou-dou-z"}
PRED_SHA = {"PREDICTIONS.md": "6cb4d7d9469096b25cd9dc7e58ad8e2068980ab2d25eb6b69896a3cddc765b6a",
            "PREDICTIONS_ADDENDUM.md": "c217f2e9f23a6415079c5e46529c91f40209b50fe0f8dd360d08b03461919622",
            "PREDICTIONS_ADDENDUM_2.md": "03f89926c067d8b1e1292de92082ed601d7463d806e2263c7027789750d4b691"}
OFFLIST = [("mcdermott", "Anatomic site of Tumor Specimen", "biospecimen_anatomic_site"),
           ("mcdermott", "Tumor Stage (Pathological) Ovary FIGO Staging System", "figo_stage"),
           ("wang", "path_diag_to_last_contact_days", "days_to_last_follow_up"),
           ("huang", "histologic_grade", "tumor_grade"),
           ("dou", "Path_Stage_Primary_Tumor-pT", "ajcc_pathologic_t"),
           ("dou", "Path_Stage_Dist_Mets-pM", "ajcc_pathologic_m")]
GRID = ("clark", "mcdermott", "wang")   # E4 grid studies


def hdr(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def verdict(name, ok, detail):
    print(f"{name}: {'HOLDS' if ok else 'FAILS'} - {detail}")
    return ok


def case_run(cases: Path, s: str) -> Path:
    st = json.loads((cases / PRIMARY[s] / "state.json").read_text())
    assert st["status"] == "complete", (cases, s, st["status"])
    return Path(st["run_dir"])


# ------------------------------------------------------------------------------------------------ preliminaries
hdr("Pre-registration files")
for f, h in PRED_SHA.items():
    got = hashlib.sha256((HERE / f).read_bytes()).hexdigest()
    print(f"{f}: sha256 {got[:16]}... {'unchanged' if got == h else 'CHANGED'}")
    assert got == h, f

RUN1 = {s: case_run(R1, s) for s in STUDIES}
RUN2 = {s: case_run(R2, s) for s in STUDIES}
RUNC = {s: case_run(CXWB, s) for s in STUDIES}
for s in STUDIES:
    assert "_r1-" in RUN1[s].name and "_r2-" in RUN2[s].name, (RUN1[s].name, RUN2[s].name)

# review flag: Qwen T=0 first-pass top-1 score (first match_schema reranker call per column)
QTOP = {}
for s in STUDIES:
    for c in reranker_calls(HB / INV[s]["qwen_agent_run"]):
        if c["caller"].split("/")[0] == "tool:match_schema" and c["column"]:
            QTOP.setdefault((s, c["column"]), c["top_score"])
ALL = [(s, c) for s in STUDIES for c in source_columns(s)]
ANN = [(s, c) for s, c in ALL if c in gold(s)]
FLAG = {k: (k in QTOP and QTOP[k] is not None and QTOP[k] <= 0.9) for k in ALL}
print(f"source columns {len(ALL)}, annotated {len(ANN)}; flagged {sum(FLAG.values())} / annotated flagged "
      f"{sum(FLAG[k] for k in ANN)} (PREDICTIONS.md states 486 / 87)")
assert len(ALL) == 569 and len(ANN) == 165 and sum(FLAG.values()) == 486 and sum(FLAG[k] for k in ANN) == 87


# ------------------------------------------------------------------------------------------------ per-run facts
def first_agent_messages(d: Path):
    for e in read_events(d):
        if e["type"] == "llm_call" and e.get("proc") != "mcp" and not str(e.get("caller", "")).startswith("tool:"):
            return tuple(e.get("messages") or [])
    return None


def first_pass_prompts(d: Path) -> dict[str, tuple]:
    out = {}
    for c in reranker_calls(d):
        if c["caller"].split("/")[0] == "tool:match_schema" and c["column"]:
            out.setdefault(c["column"], (tuple(c["msg_hashes"]), json.dumps(c["scores"], sort_keys=True)))
    return out


def calls_log(d: Path) -> list[dict]:
    p = d / "claude_calls.jsonl"
    return read_jsonl(p) if p.exists() else []


def table_vs_state(d: Path, s: str) -> int:
    """Rows of the rendered final table (claims.md) whose target differs from the saved state."""
    saved = predictions_top1(d)
    srcs = source_columns(s)
    text = (d / "claims.md").read_text(encoding="utf-8")
    valid = e7lib.valid_targets()
    claims = {}
    for head, rows, _ in e7lib.parse_tables(text):
        if e7lib.table_kind(head) != "schema":
            continue
        roles = e7lib.header_roles(head)
        for cells in rows:
            if len(cells) <= max(roles["src_attr"], roles["tgt_attr"]):
                continue
            src, _ = e7lib.resolve_source(cells[roles["src_attr"]], srcs)
            if src is None or src in claims:
                continue
            kind, val = e7lib.target_claim(cells[roles["tgt_attr"]], valid)
            stc = e7lib.status_class(cells[roles["status"]]) if "status" in roles and roles["status"] < len(cells) else ""
            claims[src] = "NONE" if (kind == "none" or stc == "no_match") else (
                canon(val) if kind == "one" else ("|".join(sorted(val)) if kind == "set" else f"unparsed:{val}"))
    missing = [c for c in srcs if c not in claims]
    differ = [c for c in srcs if c in claims and claims[c] != saved.get(c, "NONE")
              and not ("|" in claims[c] and saved.get(c, "NONE") in claims[c].split("|"))]
    return len(differ) + len(missing)


def rank_cols(run: dict) -> set[str]:
    return {c for rc in rank_calls(run) for c in rc["columns"]}


hdr("Checks before judging (addenda): request identity, repairs, CLI date")
S1, S2, SC, F1, F2, FP1, FP2, RK1, RK2, PV2, MISMATCH = ({} for _ in range(11))
check_fail = []
for s in STUDIES:
    a1, a2 = agent_run(RUN1[s]), agent_run(RUN2[s])
    S1[s], S2[s], SC[s] = predictions_top1(RUN1[s]), predictions_top1(RUN2[s]), predictions_top1(RUNC[s])
    F1[s] = {k: v[0] for k, v in first_match_schema(a1).items()}
    F2[s] = {k: v[0] for k, v in first_match_schema(a2).items()}
    FP1[s], FP2[s] = first_pass_prompts(RUN1[s]), first_pass_prompts(RUN2[s])
    RK1[s], RK2[s] = rank_cols(a1), rank_cols(a2)
    PV2[s] = len(preview_calls(a2))
    MISMATCH[s] = table_vs_state(RUN2[s], s)
    same_req = first_agent_messages(RUN1[s]) == first_agent_messages(RUN2[s]) is not None
    l1, l2 = calls_log(RUN1[s]), calls_log(RUN2[s])
    same_wire = bool(l1 and l2 and l1[0].get("request_sha256") == l2[0].get("request_sha256"))
    cols = source_columns(s)
    fp_same = sum(1 for c in cols if c in FP1[s] and c in FP2[s] and FP1[s][c][0] == FP2[s][c][0])
    rep = {k: sum(1 for r in lg if (r.get("format_repair") not in (None, False, "") or r.get("prose_preamble") not in (None, False, "")
                                     or r.get("fence_stripped") is True)) for k, lg in (("r1", l1), ("r2", l2))}
    dates = {k: sorted({datetime.fromtimestamp(r["ts"], NY).date().isoformat() for r in lg if "ts" in r}) for k, lg in (("r1", l1), ("r2", l2))}
    print(f"{s:9s} first agent request same (event message hashes) {same_req}, first call request_sha256 same {same_wire}; "
          f"first-pass prompts same {fp_same}/{len(cols)}; repaired calls r1 {rep['r1']} r2 {rep['r2']}; "
          f"call dates r1 {dates['r1']} r2 {dates['r2']}; r2 table-vs-state differing rows {MISMATCH[s]}")
    if not (same_req and fp_same == len(cols)):
        check_fail.append(s)
    if rep["r2"]:
        check_fail.append(f"{s}:repair")
print("studies failing a check or using a repair:", check_fail or "none")

# ------------------------------------------------------------------------------------------------ per-column table
rows = []
for s, c in ALL:
    ann = c in gold(s)
    r1, r2, cx = S1[s].get(c, "NONE"), S2[s].get(c, "NONE"), SC[s].get(c, "NONE")
    f1, f2 = F1[s].get(c, "NONE"), F2[s].get(c, "NONE")
    rows.append(dict(
        study=s, column=c, annotated=ann, gold="|".join(sorted(gold(s)[c])) if ann else "",
        qwen_t0_top1_score=QTOP.get((s, c)), review_flag=FLAG[(s, c)],
        r1_saved=r1, r2_saved=r2, changed=r1 != r2,
        r1_right=is_right(s, c, r1) if ann else "", r2_right=is_right(s, c, r2) if ann else "",
        flip=(is_right(s, c, r1) != is_right(s, c, r2)) if ann else "",
        r1_first_pass=f1, r2_first_pass=f2, first_pass_changed=f1 != f2,
        first_pass_scores_changed=(FP1[s].get(c, (None, None))[1] != FP2[s].get(c, (None, None))[1]),
        r1_rechecked=c in RK1[s], r2_rechecked=c in RK2[s],
        codex_saved=cx, codex_differs_from_r1=cx != r1, codex_differs_from_r2=cx != r2))
write_csv(HERE / "r2_columns.csv", rows)
print(f"\nr2_columns.csv: {len(rows)} rows")

chg = [r for r in rows if r["changed"]]
chg_ann = [r for r in chg if r["annotated"]]
c1 = sum(1 for r in rows if r["annotated"] and r["r1_right"])
c2 = sum(1 for r in rows if r["annotated"] and r["r2_right"])
flips = [r for r in rows if r["annotated"] and r["flip"]]
fpc = [r for r in rows if r["first_pass_changed"]]
fp2_right = sum(1 for r in rows if r["annotated"] and is_right(r["study"], r["column"], r["r2_first_pass"]))
fp1_right = sum(1 for r in rows if r["annotated"] and is_right(r["study"], r["column"], r["r1_first_pass"]))

# ------------------------------------------------------------------------------------------------ verdicts
hdr("Verdicts (PREDICTIONS.md)")
d_all, d_ann = len(chg) / len(ALL), len(chg_ann) / len(ANN)
res = {}
res["P1"] = verdict("P1", 0 < d_all < 0.195, f"D_all = {len(chg)}/{len(ALL)} = {d_all:.3f} (bound: 0 < D_all < 0.195)")
res["P2"] = verdict("P2", len(chg_ann) <= 14, f"changed annotated = {len(chg_ann)}/165, D_ann = {d_ann:.3f} (bound: <= 14)")
un_ann = [r for r in chg_ann if not r["review_flag"]]
un_all = [r for r in chg if not r["review_flag"]]
res["P3"] = verdict("P3", len(un_ann) <= 1 and len(un_all) <= 2,
                    f"unflagged changes: annotated {len(un_ann)}/78 (bound <= 1), source {len(un_all)}/83 (bound <= 2)")
res["P4"] = verdict("P4", 145 <= c2 <= 155 and len(flips) <= 8,
                    f"r2 saved right {c2}/165 (r1 {c1}; bound 145-155); flips {len(flips)} (bound <= 8): "
                    f"wrong->right {sum(1 for r in flips if r['r2_right'])}, right->wrong {sum(1 for r in flips if r['r1_right'])}")
res["P5"] = verdict("P5", all(v == 0 for v in MISMATCH.values()),
                    f"rendered table vs saved state, differing or missing rows per run: {MISMATCH}")
un_fp = [r for r in fpc if not r["review_flag"]]
res["P6"] = verdict("P6", len(fpc) <= 28 and len(un_fp) <= 1 and 123 <= fp2_right <= 129,
                    f"first-pass top-1 changed {len(fpc)}/569 (bound <= 28), unflagged {len(un_fp)} (bound <= 1); "
                    f"r2 first pass right {fp2_right}/165 (r1 {fp1_right}; bound 123-129)")
rec = [(s, c, t, S2[s].get(c, "NONE")) for s, c, t in OFFLIST]
n_rec = sum(1 for s, c, t, got in rec if got == t)
res["P7"] = verdict("P7", n_rec >= 5, f"{n_rec}/6 recur: {[(s, c[:28], got) for s, c, t, got in rec]}")
print(f"\nholds {sum(res.values())}/7: {[k for k, v in res.items() if v]}; fails: {[k for k, v in res.items() if not v]}")
print("sensitivity check (addenda): " + ("not needed, no r2 run used a repair and every hash check passed"
                                        if not check_fail else f"needed for {check_fail}"))

# ------------------------------------------------------------------------------------------------ exploratory
hdr("Exploratory (no verdicts)")
print("changed annotated columns (r1 -> r2):")
for r in chg_ann:
    print(f"   {r['study']:9s} {r['column'][:44]:44s} {r['r1_saved']:30s} -> {r['r2_saved']:30s} gold={r['gold'][:40]:40s} "
          f"r1_right={r['r1_right']} r2_right={r['r2_right']} qwen_top={r['qwen_t0_top1_score']} rechecked r1/r2={r['r1_rechecked']}/{r['r2_rechecked']} "
          f"first_pass_changed={r['first_pass_changed']}")
none_sw = [r for r in chg if (r["r1_saved"] == "NONE") != (r["r2_saved"] == "NONE")]
print(f"changes that switch between NONE and a target: {len(none_sw)}/{len(chg)} "
      f"(unannotated {sum(1 for r in none_sw if not r['annotated'])}); r1 NONE -> target {sum(1 for r in none_sw if r['r1_saved'] == 'NONE')}, "
      f"target -> NONE {sum(1 for r in none_sw if r['r2_saved'] == 'NONE')}")
print(f"changed source columns by study: {dict(Counter(r['study'] for r in chg))}")
print(f"changed columns whose first-pass top-1 also changed: {sum(1 for r in chg if r['first_pass_changed'])}/{len(chg)}; "
      f"rechecked in r1 or r2: {sum(1 for r in chg if r['r1_rechecked'] or r['r2_rechecked'])}/{len(chg)}")
cx_r1 = [r for r in rows if r["codex_differs_from_r1"]]
print(f"Codex vs Opus r1 differ on {len(cx_r1)} source columns; of these, r2 changed {sum(1 for r in cx_r1 if r['changed'])}; "
      f"changed columns where Codex differs from r1: {sum(1 for r in chg if r['codex_differs_from_r1'])}/{len(chg)}")
print(f"Codex vs Opus r2 differ on {sum(1 for r in rows if r['codex_differs_from_r2'])} source columns "
      f"(annotated {sum(1 for r in rows if r['annotated'] and r['codex_differs_from_r2'])}); vs r1: {len(cx_r1)} "
      f"(annotated {sum(1 for r in cx_r1 if r['annotated'])})")
both = sum(1 for r in rows if r["annotated"] and r["r1_right"] and r["r2_right"])
either = sum(1 for r in rows if r["annotated"] and (r["r1_right"] or r["r2_right"]))
print(f"annotated right in both passes {both}, in either {either}")
rk1 = {(s, c) for s in STUDIES for c in RK1[s]}
rk2 = {(s, c) for s in STUDIES for c in RK2[s]}
print(f"rechecked source columns: r1 {len(rk1)}, r2 {len(rk2)}, both {len(rk1 & rk2)}, Jaccard {len(rk1 & rk2) / len(rk1 | rk2):.2f}")
print(f"preview_domain calls in r2 runs: {sum(PV2.values())} (r1: 0); per study {PV2}")
fps = [r for r in rows if r["first_pass_scores_changed"]]
print(f"first pass: reranker scores changed on {len(fps)}/569 identical prompts; top-1 changed on {len(fpc)}; "
      f"annotated top-1 changed {sum(1 for r in fpc if r['annotated'])}")
g_chg = [r for r in chg if r["study"] in GRID]
g_n = sum(1 for s, c in ALL if s in GRID)
print(f"E4 grid studies only (clark, mcdermott, wang): changed {len(g_chg)}/{g_n} = {len(g_chg) / g_n:.3f} "
      f"(E4 Qwen sampled pairwise D_B 0.195 on these studies)")
