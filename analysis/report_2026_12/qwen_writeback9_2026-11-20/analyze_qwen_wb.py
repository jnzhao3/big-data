"""Qwen write-back flow on the nine remaining studies: judge PREDICTIONS.md, then compare flows and models.

Read-only on every input. Writes qwen_wb_columns.csv next to this script and prints checks, verdicts and
exploratory numbers. No model calls. Run:
    ~/venvs/harmonize/bin/python -I -B analyze_qwen_wb.py > stdout_analyze_qwen_wb.txt
    ~/venvs/harmonize/bin/python -I -B analyze_qwen_wb.py --dry-run   # Clark only, no verdicts, no CSV
    ~/venvs/harmonize/bin/python -I -B analyze_qwen_wb.py --test      # exercises every code path on Clark, no CSV

Written 2026-11-20, before any of the nine runs had finished (only Clark existed); the analysis plan is fixed here.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
CMP = DOCS / "codex_qwen_comparison_2026-11-19"
sys.path.insert(0, str(CMP))
from lib import (HB, STUDIES, agent_run, canon, first_match_schema, gold, is_right, predictions_top1,  # noqa: E402
                 rank_calls, read_csv, read_events, read_jsonl, reranker_calls, source_columns, write_csv)

sys.path.insert(0, str(DOCS / "e7_analysis_2026-11-16"))
import e7lib  # noqa: E402  (read-only use of E7's tested markdown-table parser)

DRY = "--dry-run" in sys.argv
TEST = "--test" in sys.argv   # code-path test: treats Clark as a judged study, writes nothing; verdicts meaningless
NOTE = Path.home() / "Library/Application Support/Claude/side-session-notes/local_ecb4760d-01c6-4e90-865d-c96f488e0ad1/qwen_writeback9.md"
INV = json.loads((CMP / "runs_inventory.json").read_text())["studies"]
PC = {(r["study"], r["column"]): r for r in read_csv(CMP / "per_column.csv")}
CX = DOCS / "codex_runs_2026-11-19" / "writeback_v1" / "batch" / "cases"
O1 = DOCS / "opus_runs_2026-11-19" / "writeback_v1" / "batch" / "cases"
O2 = DOCS / "opus_runs_2026-11-19" / "writeback_v1_r2" / "batch" / "cases"
CLARK_WB = HB / "qwenwb-bdikit_agent_qwen3.8_27b_bdikit_nb1024_T0.0_s1_r1-clark-20261119T143526Z-8fac"
# Added 2026-11-20 after the batch finished: the nine runs keep their write-back verification in the run session's
# checks.json, not in a table_verification.json inside the run folder as the Clark run does. Definitions are unchanged.
CHECKS = DOCS / "qwen_writeback9_runs_2026-11-20" / "checks.json"
CHECKS_BY_RUN = ({r["run_id"]: r for r in json.loads(CHECKS.read_text())["runs"]} if CHECKS.exists() else {})
PRED_SHA = {"PREDICTIONS.md": "c2f708c5481c445d3ffc8baa8b47b6627a39ec1b3fdb5dddf04ce0ace61c3b0f"}
PRIMARY = {"clark": "e4-n1-clark-z1", "mcdermott": "e4-n1-mcdermott-z", "wang": "e4-wang-fill-wang-z",
           "huang": "e4-n1-huang-z", "cao": "e6-e6-m1-cao-z", "vasaikar": "e6-e6-m1-vasaikar-z",
           "krug": "e6-e6-m1-krug-z", "gillette": "e6-e6-m1-gillette-z", "satpathy": "e6-e6-m1-satpathy-z",
           "dou": "e6-e6-m1-dou-dou-z"}
NINE = [s for s in STUDIES if s != "clark"]
BEYOND_OUTSIDE_DOU = [("mcdermott", "Anatomic site of Tumor Specimen"),
                      ("mcdermott", "Tumor Stage (Pathological) Ovary FIGO Staging System"),
                      ("mcdermott", "Ischemia Time for Tumor Tissue"), ("wang", "path_diag_to_last_contact_days"),
                      ("huang", "smoke_age_start"), ("huang", "smoke_age_stop"), ("huang", "histologic_grade"),
                      ("cao", "tumor_site"), ("vasaikar", "Tumor.Status"), ("krug", "Ischemia.Time.in.Minutes")]
DOU_PTM = [("Path_Stage_Primary_Tumor-pT", "ajcc_pathologic_t"), ("Path_Stage_Dist_Mets-pM", "ajcc_pathologic_m")]


def hdr(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


def verdict(name, ok, detail):
    print(f"{name}: {'HOLDS' if ok else 'FAILS'} - {detail}")
    return ok


def beyond10(s, c) -> bool:
    g = PC[(s, c)]["gold_retrieval_rank"]
    return g in ("", "0") or g.startswith(">") or (g.isdigit() and int(g) > 10)


def case_run(cases: Path, s: str) -> Path:
    st = json.loads((cases / PRIMARY[s] / "state.json").read_text())
    assert st["status"] == "complete", (cases, s, st["status"])
    return Path(st["run_dir"])


# ------------------------------------------------------------------------------------------------ run discovery
def note_text() -> str:
    return NOTE.read_text(encoding="utf-8") if NOTE.exists() else ""


def discover_wb_runs() -> tuple[dict[str, Path], dict[str, list[str]]]:
    """Qwen write-back run per study: the run named in the hand-over note, else the latest qwenwb run dated 2026-11-20
    or later. Returns the chosen runs and every candidate (for the report)."""
    named = {m.rstrip(".-") for m in re.findall(r"qwenwb-[A-Za-z0-9_.\-]+", note_text())}
    chosen, cands = {"clark": CLARK_WB}, {"clark": [CLARK_WB.name]}
    for s in NINE:
        runs = sorted(p for p in HB.glob(f"qwenwb-*_T0.0_s1_r1-{s}-*") if p.is_dir()
                      and re.search(r"-(\d{8})T\d{6}Z-", p.name) and re.search(r"-(\d{8})T", p.name).group(1) >= "20261120")
        cands[s] = [p.name for p in runs]
        pick = [p for p in runs if p.name in named] or runs
        if pick:
            chosen[s] = pick[-1]
    return chosen, cands


def run_end(d: Path) -> dict:
    for line in reversed((d / "events.driver.jsonl").read_text(encoding="utf-8").splitlines()):
        if '"run_end"' in line:
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return {}
    return {}


def header(d: Path) -> dict:
    with open(d / "events.driver.jsonl", encoding="utf-8") as f:
        return json.loads(f.readline())


def complete(d: Path) -> bool:
    """A write-back run that ended with a final table built from saved state (predictions and write-back record present).
    Changed 2026-11-20 after the batch: table_verification.json is no longer required here (see CHECKS)."""
    return (all((d / f).exists() for f in ("predictions.jsonl", "writeback.json"))
            and run_end(d).get("outcome") == "final_table")


def first_pass(d: Path) -> dict[str, tuple]:
    """Per column: (message hashes, scores json, top score) of the first match_schema reranker call."""
    out = {}
    for c in reranker_calls(d):
        if c["caller"].split("/")[0] == "tool:match_schema" and c["column"]:
            out.setdefault(c["column"], (tuple(c["msg_hashes"]), json.dumps(c["scores"], sort_keys=True), c["top_score"]))
    return out


def rank_view(run: dict) -> dict[str, dict]:
    view = {}
    for rc in rank_calls(run):
        for col in rc["columns"]:
            v = view.setdefault(col, dict(top_k=0, cands=[]))
            v["top_k"] = max(v["top_k"], int(rc["top_k"] or 0))
            for t, _ in rc["candidates"].get(col, []):
                if t not in v["cands"]:
                    v["cands"].append(t)
    return view


def table_vs_state(d: Path, s: str) -> int:
    """Rows of the rendered final table (claims.md) that differ from the saved state, plus source columns missing."""
    saved = predictions_top1(d)
    srcs = source_columns(s)
    text = (d / "claims.md").read_text(encoding="utf-8") if (d / "claims.md").exists() else ""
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
    differ = [c for c in srcs if c in claims and claims[c] != saved.get(c, "NONE")
              and not ("|" in claims[c] and saved.get(c, "NONE") in claims[c].split("|"))]
    return len(differ) + sum(1 for c in srcs if c not in claims)


def ollama_stats(d: Path) -> dict:
    rows = read_jsonl(d / "ollama_calls.jsonl") if (d / "ollama_calls.jsonl").exists() else []
    walls = [float(r.get("wall_s") or 0) for r in rows]
    return dict(attempts=len(rows), failed=sum(1 for r in rows if not r.get("ok")),
                retries=sum(1 for r in rows if int(r.get("attempt") or 1) > 1),
                max_wall_s=max(walls) if walls else None, over_500s=sum(1 for w in walls if w > 500))


# ------------------------------------------------------------------------------------------------ main
hdr("Pre-registration and inputs")
for f, h in PRED_SHA.items():
    got = hashlib.sha256((HERE / f).read_bytes()).hexdigest()
    print(f"{f}: sha256 {got[:16]}... {'unchanged' if got == h else 'CHANGED'}")
    assert got == h, f
WB, CANDS = discover_wb_runs()
if DRY:
    WB = {"clark": CLARK_WB}
print(f"hand-over note: {'present' if NOTE.exists() else 'absent'}")
for s in STUDIES:
    print(f"  {s:9s} chosen {WB[s].name if s in WB else '-'}; candidates {len(CANDS.get(s, []))}"
          + (f" {CANDS[s]}" if len(CANDS.get(s, [])) > 1 else ""))
nt = note_text()
for line in nt.splitlines():
    if re.search(r"batch|1024|-b |num_batch|timeout|overflow|retry|excluded|fail", line, re.I):
        print("  note:", line.strip()[:220])

# review flag from the archived Qwen T=0 runs
QTOP = {}
for s in STUDIES:
    for c in reranker_calls(HB / INV[s]["qwen_agent_run"]):
        if c["caller"].split("/")[0] == "tool:match_schema" and c["column"]:
            QTOP.setdefault((s, c["column"]), c["top_score"])
FLAG = {(s, c): ((s, c) in QTOP and QTOP[(s, c)] is not None and QTOP[(s, c)] <= 0.9)
        for s in STUDIES for c in source_columns(s)}
print(f"review flag: {sum(FLAG.values())}/{len(FLAG)} source columns flagged; nine studies "
      f"{sum(v for (s, _), v in FLAG.items() if s != 'clark')}/{sum(1 for (s, _) in FLAG if s != 'clark')}")

hdr("Per-study checks")
D: dict[str, dict] = {}
for s in STUDIES:
    arch = HB / INV[s]["qwen_agent_run"]
    ra = agent_run(arch)
    info = dict(arch=arch, arch_saved=predictions_top1(arch), arch_first={k: v[0] for k, v in first_match_schema(ra).items()},
                arch_fp=first_pass(arch), arch_rank=rank_view(ra),
                codex=predictions_top1(case_run(CX, s)), opus1=predictions_top1(case_run(O1, s)),
                opus2=predictions_top1(case_run(O2, s)), wb=None, status="not_run")
    d = WB.get(s)
    if d is not None and d.exists():
        end, hd = run_end(d), header(d)
        info["status"] = "complete" if complete(d) else (end.get("outcome") or end.get("status") or "incomplete")
        info["outcome"] = end.get("outcome")
        info["wall_s"] = float(end["wall_s"]) if end.get("wall_s") else None
        dec = hd.get("condition", {}).get("decoding", {})
        info["header"] = (hd.get("condition", {}).get("model", {}).get("name"), dec.get("temperature"), dec.get("seed"),
                          dec.get("tool_llm_temperature"), dec.get("tool_llm_seed"),
                          hd.get("condition", {}).get("method", {}).get("workflow"))
        info["ollama"] = ollama_stats(d)
        info["wb_fp"] = first_pass(d)
        if info["status"] == "complete":
            rw = agent_run(d)
            info["wb"] = predictions_top1(d)
            info["wb_first"] = {k: v[0] for k, v in first_match_schema(rw).items()}
            info["wb_rank"] = rank_view(rw)
            if (d / "table_verification.json").exists():
                tv = json.loads((d / "table_verification.json").read_text())
                info["tv"] = (tv.get("valid"), tv.get("matching_rows"), tv.get("source_rows"))
                info["repairs"] = (tv.get("base_profile") or {}).get("calls", {}).get("write_plan_repair", 0)
                info["tv_from"] = "table_verification.json"
            else:  # the nine runs: the run session's verification (verify_writeback + writeback audit) in checks.json
                ck = CHECKS_BY_RUN[d.name]
                w = ck["writeback"]
                info["tv"] = (bool(ck["verification"]["valid"]) and w["n_successful_updates"] == w["n_requested_updates"]
                              and w["final_llm_calls"] == 0, w["n_sources"] - w["mismatch_rows"], w["n_sources"])
                info["repairs"] = ck["plan_repair_calls"]
                info["tv_from"] = "checks.json"
            info["tvs"] = table_vs_state(d, s)
        cols = source_columns(s)
        same_prompt = [c for c in cols if c in info["wb_fp"] and c in info["arch_fp"] and info["wb_fp"][c][0] == info["arch_fp"][c][0]]
        info["fp_same_prompt"] = same_prompt
        info["fp_same_scores"] = [c for c in same_prompt if info["wb_fp"][c][1] == info["arch_fp"][c][1]]
        print(f"{s:9s} status {info['status']} (outcome {info.get('outcome')}); header {info['header']}; "
              f"first-pass prompts identical to archived {len(same_prompt)}/{len(cols)} (calls seen {len(info['wb_fp'])}), "
              f"scores identical {len(info['fp_same_scores'])}; ollama {info['ollama']}; wall {info.get('wall_s')} s"
              + (f"; table verification {info['tv']} ({info['tv_from']}), recomputed table-vs-state {info['tvs']}, "
                 f"plan repairs {info['repairs']}"
                 if info["status"] == "complete" else ""))
    else:
        print(f"{s:9s} no write-back run")
    D[s] = info

DONE9 = [s for s in NINE if D[s]["status"] == "complete"]
DONE10 = [s for s in STUDIES if D[s]["status"] == "complete"]
if TEST:
    DONE9 = list(DONE10)
    print("TEST MODE: Clark is treated as a judged study; the verdicts below are not meaningful")
print(f"\ncompleted: nine-study set {len(DONE9)}/9 {DONE9}; with Clark {len(DONE10)}/10")
print(f"machine time of the nine runs: {sum(D[s].get('wall_s') or 0 for s in NINE) / 3600:.2f} h")

# ------------------------------------------------------------------------------------------------ per-column table
rows = []
for s in STUDIES:
    i = D[s]
    for c in source_columns(s):
        ann = c in gold(s)
        wb = i["wb"].get(c, "NONE") if i["wb"] is not None else ""
        r = dict(study=s, column=c, annotated=ann, gold="|".join(sorted(gold(s)[c])) if ann else "",
                 gold_retrieval_rank=PC[(s, c)]["gold_retrieval_rank"] if ann else "",
                 qwen_t0_top1_score=QTOP.get((s, c)), review_flag=FLAG[(s, c)], qwen_wb_status=i["status"],
                 qwen_old_saved=i["arch_saved"].get(c, "NONE"), qwen_old_first_pass=i["arch_first"].get(c, "NONE"),
                 qwen_old_rechecked=c in i["arch_rank"],
                 qwen_wb_saved=wb, qwen_wb_first_pass=(i.get("wb_first") or {}).get(c, "") if i["wb"] is not None else "",
                 qwen_wb_rechecked=(c in i["wb_rank"]) if i["wb"] is not None else "",
                 qwen_wb_rank_top_k=(i["wb_rank"][c]["top_k"] if i["wb"] is not None and c in i["wb_rank"] else ""),
                 codex_wb_saved=i["codex"].get(c, "NONE"), opus_r1_saved=i["opus1"].get(c, "NONE"),
                 opus_r2_saved=i["opus2"].get(c, "NONE"))
        for k in ("qwen_old", "qwen_wb", "codex_wb", "opus_r1", "opus_r2"):
            v = r[f"{k}_saved"]
            r[f"{k}_right"] = is_right(s, c, v) if ann and v != "" else ""
        rows.append(r)
if not DRY and not TEST:
    write_csv(HERE / "qwen_wb_columns.csv", rows)
    print(f"qwen_wb_columns.csv: {len(rows)} rows")

T = lambda v: v is True
sel = lambda studies, ann=None: [r for r in rows if r["study"] in studies and (ann is None or r["annotated"] == ann)]

# ------------------------------------------------------------------------------------------------ verdicts
if DRY:
    hdr("Dry run: Clark only (no verdicts)")
    r = sel(["clark"], True)
    print(f"clark: write-back right {sum(T(x['qwen_wb_right']) for x in r)}/{len(r)}, old flow {sum(T(x['qwen_old_right']) for x in r)}; "
          f"first-pass prompts identical {len(D['clark']['fp_same_prompt'])}, scores identical {len(D['clark']['fp_same_scores'])}")
    sys.exit(0)

hdr(f"Verdicts (PREDICTIONS.md), judged on the completed nine-study runs: {DONE9}")
res = {}
if DONE9:
    bad = {s: (D[s]["tv"], D[s]["tvs"]) for s in DONE9 if not (D[s]["tv"][0] and D[s]["tv"][1] == D[s]["tv"][2] and D[s]["tvs"] == 0)}
    res["P1"] = verdict("P1", not bad, f"table equals saved state in {len(DONE9) - len(bad)}/{len(DONE9)} runs; failures {bad}")
    sp = sum(len(D[s]["fp_same_prompt"]) for s in DONE9)
    ss = sum(len(D[s]["fp_same_scores"]) for s in DONE9)
    top_diff = [(s, c) for s in DONE9 for c in D[s]["fp_same_prompt"]
                if D[s]["wb_first"].get(c) != D[s]["arch_first"].get(c)]
    n_cols = sum(len(source_columns(s)) for s in DONE9)
    res["P2"] = verdict("P2", sp > 0 and ss / sp >= 0.985 and not top_diff,
                        f"identical prompts {sp}/{n_cols}; scores identical {ss}/{sp} ({(ss / sp if sp else 0):.3f}, bound >= 0.985); "
                        f"top-1 differs on {len(top_diff)} {top_diff[:6]}")
    ann = sel(DONE9, True)
    wb_c, old_c = sum(T(r["qwen_wb_right"]) for r in ann), sum(T(r["qwen_old_right"]) for r in ann)
    res["P3"] = verdict("P3", abs(wb_c - old_c) <= 6, f"write-back {wb_c}/{len(ann)} vs archived old flow {old_c} "
                        f"(bound {old_c - 6} to {old_c + 6})")
    b10 = [(s, c) for s, c in BEYOND_OUTSIDE_DOU if s in DONE9]
    b10_right = [(s, c, D[s]["wb"].get(c, "NONE")) for s, c in b10 if is_right(s, c, D[s]["wb"].get(c, "NONE"))]
    res["P4"] = verdict("P4", len(b10_right) <= 1, f"{len(b10_right)}/{len(b10)} beyond-top-10 columns outside dou right: {b10_right}")
    un = sel(DONE9, False)
    none = sum(1 for r in un if r["qwen_wb_saved"] == "NONE")
    res["P5"] = verdict("P5", un and none / len(un) <= 0.30, f"NONE on {none}/{len(un)} unannotated source columns "
                        f"({(none / len(un) if un else 0):.1%}, bound <= 30%)")
    edits = [(r["study"], r["column"], r["qwen_wb_first_pass"], r["qwen_wb_saved"]) for r in sel(DONE9)
             if r["qwen_wb_saved"] != r["qwen_wb_first_pass"] and not T(r["qwen_wb_rechecked"])]
    res["P6"] = verdict("P6", len(edits) <= 2, f"{len(edits)} saved targets differ from the first pass on columns never rechecked: {edits[:8]}")
    print(f"\nholds {sum(bool(v) for v in res.values())}/6: {[k for k, v in res.items() if v]}; fails {[k for k, v in res.items() if not v]}")
else:
    print("no completed nine-study run: nothing to judge")

# ------------------------------------------------------------------------------------------------ exploratory
hdr("Exploratory (no verdicts)")
# dou
i = D["dou"]
print(f"dou: status {i['status']}, outcome {i.get('outcome')}, wall {i.get('wall_s')} s, ollama {i.get('ollama')}")
if i["wb"] is not None:
    print("   pT/pM saved:", [(c, i["wb"].get(c, "NONE"), "gold" if is_right("dou", c, i["wb"].get(c, "NONE")) else "not gold") for c, _ in DOU_PTM])
# rechecks vs archived runs
for s in DONE10:
    a, w = set(D[s]["arch_rank"]), set(D[s]["wb_rank"])
    ka = sorted({v["top_k"] for v in D[s]["arch_rank"].values()})
    kw = sorted({v["top_k"] for v in D[s]["wb_rank"].values()})
    print(f"   rechecks {s:9s}: archived {len(a)} (top_k {ka}), write-back {len(w)} (top_k {kw}), both {len(a & w)}, "
          f"Jaccard {(len(a & w) / len(a | w) if a | w else 1):.2f}")


def transitions(studies, a, b):
    ann = sel(studies, True)
    out = Counter()
    for r in ann:
        ra, rb = T(r[f"{a}_right"]), T(r[f"{b}_right"])
        same = r[f"{a}_saved"] == r[f"{b}_saved"]
        out["same target" if same else ("both right, other target" if ra and rb else
                                         ("fix" if rb else ("break" if ra else "both wrong, other target")))] += 1
    return dict(out)


print(f"\nflow effect, Qwen old flow -> Qwen write-back (annotated, completed studies {DONE10}): {transitions(DONE10, 'qwen_old', 'qwen_wb')}")
allc = sel(DONE10)
chg = [r for r in allc if r["qwen_old_saved"] != r["qwen_wb_saved"]]
print(f"   all source columns changed {len(chg)}/{len(allc)}; flagged among changed {sum(r['review_flag'] for r in chg)}; "
      f"NONE<->target switches {sum(1 for r in chg if (r['qwen_old_saved'] == 'NONE') != (r['qwen_wb_saved'] == 'NONE'))}")
for r in [x for x in chg if x["annotated"]]:
    print(f"     {r['study']:9s} {r['column'][:42]:42s} old {r['qwen_old_saved']:28s} -> wb {r['qwen_wb_saved']:28s} "
          f"right {r['qwen_old_right']}->{r['qwen_wb_right']} flag {r['review_flag']} rechecked old/wb {r['qwen_old_rechecked']}/{r['qwen_wb_rechecked']}")

print(f"\nmodel effect under the same flow (studies with a complete Qwen write-back run: {DONE10})")
ann10, un10 = sel(DONE10, True), sel(DONE10, False)
for k, lab in (("qwen_old", "Qwen old flow"), ("qwen_wb", "Qwen write-back"), ("codex_wb", "Codex write-back"),
               ("opus_r1", "Opus write-back r1"), ("opus_r2", "Opus write-back r2")):
    right = sum(T(r[f"{k}_right"]) for r in ann10)
    b16 = [r for r in ann10 if beyond10(r["study"], r["column"])]
    nn = sum(1 for r in un10 if r[f"{k}_saved"] == "NONE")
    print(f"   {lab:20s} right {right}/{len(ann10)}; beyond-top-10 right {sum(T(r[f'{k}_right']) for r in b16)}/{len(b16)}; "
          f"NONE on unannotated {nn}/{len(un10)} ({(nn / len(un10) if un10 else 0):.0%})")
pairs = [("qwen_wb", "codex_wb"), ("qwen_wb", "opus_r1"), ("qwen_wb", "opus_r2"), ("codex_wb", "opus_r1"),
         ("opus_r1", "opus_r2"), ("qwen_old", "qwen_wb")]
for a, b in pairs:
    sa = sum(1 for r in ann10 if r[f"{a}_saved"] == r[f"{b}_saved"])
    sall = sum(1 for r in allc if r[f"{a}_saved"] == r[f"{b}_saved"])
    dif = [r for r in allc if r[f"{a}_saved"] != r[f"{b}_saved"]]
    print(f"   same target {a:9s} vs {b:9s}: annotated {sa}/{len(ann10)}, all source columns {sall}/{len(allc)}; "
          f"differing columns flagged {sum(r['review_flag'] for r in dif)}/{len(dif)}")
print("   transitions Qwen write-back -> Opus r1:", transitions(DONE10, "qwen_wb", "opus_r1"))
print("   transitions Qwen write-back -> Codex:", transitions(DONE10, "qwen_wb", "codex_wb"))
allwrong = [(r["study"], r["column"][:34]) for r in ann10
            if not any(T(r[f"{k}_right"]) for k in ("qwen_wb", "codex_wb", "opus_r1", "opus_r2"))]
print(f"   wrong in every write-back run (Qwen, Codex, Opus r1, Opus r2): {len(allwrong)} {allwrong}")
anyright = sum(1 for r in ann10 if any(T(r[f"{k}_right"]) for k in ("qwen_wb", "codex_wb", "opus_r1", "opus_r2")))
print(f"   right in at least one write-back run: {anyright}/{len(ann10)}")
# recheck behaviour in the write-back flow
for s_lab, studies in (("Qwen write-back", DONE10),):
    n_src = sum(len(source_columns(s)) for s in studies)
    n_rk = sum(len(D[s]["wb_rank"]) for s in studies)
    tk = Counter(v["top_k"] for s in studies for v in D[s]["wb_rank"].values())
    print(f"   {s_lab}: rechecked {n_rk}/{n_src} source columns ({(n_rk / n_src if n_src else 0):.0%}); top_k {dict(tk)}")
