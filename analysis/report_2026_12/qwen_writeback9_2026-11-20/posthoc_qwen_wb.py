"""Post-hoc breakdowns of the Qwen write-back results. Written 2026-11-20 AFTER reading the verdicts of
analyze_qwen_wb.py, so nothing here is a pre-registered test. It explains the two failed predictions (P5, P6) and
splits the model comparison by retrieval rank. Section 6 was added the same day, after the run session reported that
the plan-repair call changed some targets: it compares each run's first plan draft with the repaired plan. Section 7
was added at about 12:30 the same day, after Freya chose rule A as the scoring rule (the fenced draft is the plan when
the first reply holds exactly one fenced JSON block that passes parse_plan). It recomputes the column-level numbers
under rule A, checks rule A's conditions against the run session's rule_a_rescore.csv, reads the run session's
format_compliance.json, and compares satpathy's draft with its repair.

Read-only: reads qwen_wb_columns.csv (written by analyze_qwen_wb.py); for sections 6 and 7, the run folders' event logs
and write_plan.json; for section 7, rule_a_rescore.csv and format_compliance.json in ../qwen_writeback9_runs_2026-11-20
and runs_inventory.json in ../codex_qwen_comparison_2026-11-19. Prints column and target names and counts only, never
reply text. Run:
    ~/venvs/harmonize/bin/python -I -B posthoc_qwen_wb.py > stdout_posthoc_qwen_wb.txt
"""
from collections import Counter
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "codex_qwen_comparison_2026-11-19"))
import lib  # noqa: E402
rows = [r for r in csv.DictReader(open(HERE / "qwen_wb_columns.csv", encoding="utf-8")) if r["qwen_wb_status"] == "complete"]
ann = [r for r in rows if r["annotated"] == "True"]
una = [r for r in rows if r["annotated"] != "True"]
studies = sorted({r["study"] for r in rows})
COND = {"Qwen old flow": "qwen_old", "Qwen write-back": "qwen_wb", "Codex write-back": "codex_wb",
        "Opus write-back r1": "opus_r1", "Opus write-back r2": "opus_r2"}


def t(r, k):
    v = r[f"{k}_saved"]
    return v if v else "NONE"


def beyond(r):
    g = r["gold_retrieval_rank"]
    return g in ("", "0") or g.startswith(">") or (g.isdigit() and int(g) > 10)


print(f"studies with a complete Qwen write-back run: {len(studies)} {studies}")
print(f"source columns {len(rows)}, annotated {len(ann)}, unannotated {len(una)}")

print("\n1. Saved target differs from the run's own first pass on a column it never rechecked (P6's set):")
p6 = [r for r in rows if r["qwen_wb_rechecked"] != "True" and t(r, "qwen_wb") != (r["qwen_wb_first_pass"] or "NONE")]
print(f"   {len(p6)} columns: to NONE {sum(t(r, 'qwen_wb') == 'NONE' for r in p6)}, "
      f"to another target {sum(t(r, 'qwen_wb') != 'NONE' for r in p6)}; annotated {sum(r['annotated'] == 'True' for r in p6)}")
for r in p6:
    if r["annotated"] == "True":
        print(f"   annotated: {r['study']:9s} {r['column'][:40]:40s} first {r['qwen_wb_first_pass'][:28]:28s} -> "
              f"{t(r, 'qwen_wb')[:28]:28s} right {r['qwen_wb_right']}")
print("   per study:", dict(Counter(r["study"] for r in p6)))

print("\n2. Flow effect on every source column (Qwen old flow -> write-back):")
kinds = Counter()
for r in rows:
    a, b = t(r, "qwen_old"), t(r, "qwen_wb")
    part = "annotated" if r["annotated"] == "True" else "unannotated"
    kinds[(part, "same" if a == b else "target->NONE" if b == "NONE" else "NONE->target" if a == "NONE" else "target->other")] += 1
for k in sorted(kinds):
    print(f"   {k[0]:11s} {k[1]:14s} {kinds[k]}")

print("\n3. Annotated right, split by retrieval rank (gold in the first 10 candidates or not):")
inside = [r for r in ann if not beyond(r)]
out = [r for r in ann if beyond(r)]
for name, k in COND.items():
    ri = sum(r[f"{k}_right"] == "True" for r in inside)
    ro = sum(r[f"{k}_right"] == "True" for r in out)
    nn = sum(t(r, k) == "NONE" for r in ann)
    print(f"   {name:20s} top 10: {ri}/{len(inside)} | beyond: {ro}/{len(out)} | total {ri + ro}/{len(ann)} | "
          f"NONE on annotated {nn}")

print("\n4. NONE on unannotated columns, and agreement on it:")
for name, k in COND.items():
    print(f"   {name:20s} NONE {sum(t(r, k) == 'NONE' for r in una)}/{len(una)}")
qn = [r for r in una if t(r, "qwen_wb") == "NONE"]
qm = [r for r in una if t(r, "qwen_wb") != "NONE"]
for name, k in (("Codex", "codex_wb"), ("Opus r1", "opus_r1"), ("Opus r2", "opus_r2")):
    print(f"   where Qwen write-back answers NONE ({len(qn)}): {name} also NONE {sum(t(r, k) == 'NONE' for r in qn)}"
          f" | where Qwen maps ({len(qm)}): {name} maps {sum(t(r, k) != 'NONE' for r in qm)}, same target "
          f"{sum(t(r, k) == t(r, 'qwen_wb') for r in qm)}")
print(f"   Qwen write-back NONE on unannotated columns it rechecked: "
      f"{sum(r['qwen_wb_rechecked'] == 'True' for r in qn)}/{len(qn)}")

print("\n5. Pairwise share of source columns with a different saved target (split by annotation):")
pairs = [("qwen_old", "qwen_wb"), ("qwen_wb", "codex_wb"), ("qwen_wb", "opus_r1"), ("qwen_wb", "opus_r2"),
         ("codex_wb", "opus_r1"), ("codex_wb", "opus_r2"), ("opus_r1", "opus_r2")]
for a, b in pairs:
    d_all = sum(t(r, a) != t(r, b) for r in rows)
    d_ann = sum(t(r, a) != t(r, b) for r in ann)
    d_una = sum(t(r, a) != t(r, b) for r in una)
    nn = sum(t(r, a) != t(r, b) and "NONE" in (t(r, a), t(r, b)) for r in rows)
    print(f"   {a:9s} vs {b:9s} all {d_all:3d}/{len(rows)} ({d_all/len(rows):.1%}) | annotated {d_ann:2d}/{len(ann)} "
          f"({d_ann/len(ann):.1%}) | unannotated {d_una:3d}/{len(una)} ({d_una/len(una):.1%}) | NONE vs target {nn}")

# ---- 6. first plan draft vs the repaired plan that was written (added after the run session's correction) ----
print("\n6. First plan draft (fenced JSON in the agent's last reply) vs the repaired plan in write_plan.json:")
FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.S)


def run_dir(s):
    pat = f"qwenwb-*_T0.0_s1_r1-{s}-*" if s != "clark" else "qwenwb-*_T0.0_s1_r1-clark-20261119T143526Z-8fac"
    ds = sorted(p for p in lib.HB.glob(pat) if p.is_dir() and (s == "clark" or "-202611" in p.name))
    ds = [p for p in ds if s == "clark" or re.search(r"-(\d{8})T", p.name).group(1) >= "20261120"]
    assert len(ds) == 1, (s, ds)
    return ds[0]


def last_agent_text(d):
    """The agent's last reply before the plan-repair call (None if there is none), and whether a repair ran."""
    calls = [e for e in lib.read_events(d) if e.get("type") == "llm_call"]
    rep = [i for i, e in enumerate(calls) if e.get("caller") == "write_plan_repair"]
    before = calls[:rep[0]] if rep else calls
    for e in reversed(before):
        if e.get("caller") != "agent":
            continue
        out = lib.resolve(d, e["output"])
        text = out.get("text") if isinstance(out, dict) else out
        return (text if isinstance(text, str) else lib.resolve(d, text)), bool(rep)
    return None, bool(rep)


def draft_plan(d):
    text, repaired = last_agent_text(d)
    for block in reversed(FENCE.findall(text or "")):
        try:
            plan = json.loads(block)
        except ValueError:
            continue
        if isinstance(plan, dict) and isinstance(plan.get("rows"), list):
            return {r["source"]: lib.canon(r.get("target") or "NONE") for r in plan["rows"]}, repaired
    return None, repaired


by_key = {(r["study"], r["column"]): r for r in rows}
tot = Counter()
draft_none_una = final_none_una = 0
p6_draft = p6_final = 0
drafts, n_blocks = {}, {}
for s in studies:
    d = run_dir(s)
    draft, repaired = draft_plan(d)
    n_blocks[s] = len(FENCE.findall(last_agent_text(d)[0] or ""))
    final = {r["source"]: lib.canon(r.get("target") or "NONE")
             for r in json.loads((d / "write_plan.json").read_text())["rows"]}
    if draft is None:
        print(f"   {s:9s} no parseable fenced draft (repair call: {repaired})")
        continue
    drafts[s] = draft
    changed = []
    for c in sorted(set(final) | set(draft)):
        a, b = draft.get(c, "ABSENT"), final.get(c, "ABSENT")
        r = by_key.get((s, c))
        if r is not None and r["annotated"] != "True":
            draft_none_una += a == "NONE"
            final_none_una += b == "NONE"
        if r is not None and r["qwen_wb_rechecked"] != "True":
            fp = r["qwen_wb_first_pass"] or "NONE"
            p6_draft += a != fp
            p6_final += b != fp
        if a != b:
            changed.append((c, a, b, r))
    tot["changed"] += len(changed)
    print(f"   {s:9s} repair call: {repaired}; draft rows {len(draft)}, written rows {len(final)}; targets changed {len(changed)}")
    for c, a, b, r in changed:
        ann_ = r is not None and r["annotated"] == "True"
        tot["to NONE" if b == "NONE" else "from NONE" if a == "NONE" else "target to target"] += 1
        tot["annotated"] += ann_
        rd = lib.is_right(s, c, a) if ann_ else None
        rf = lib.is_right(s, c, b) if ann_ else None
        tot["score change"] += (rf - rd) if ann_ else 0
        print(f"      {c[:40]:40s} {a[:30]:30s} -> {b[:30]:30s} annotated {ann_}"
              + (f" right {rd}->{rf}" if ann_ else "") + f" rechecked {r['qwen_wb_rechecked'] if r else '?'}")
print(f"   total changed {tot['changed']}: to NONE {tot['to NONE']}, from NONE {tot['from NONE']}, "
      f"target to target {tot['target to target']}; annotated {tot['annotated']}; score change {tot['score change']}")
print(f"   NONE on unannotated columns: drafts {draft_none_una}, written plans {final_none_una} (of {len(una)})")
print(f"   never-rechecked columns whose target differs from the first pass: drafts {p6_draft}, written plans {p6_final}")

# ---- 7. Rule A (added 2026-11-20, after Freya chose it as the scoring rule for Qwen write-back) ----
RUNS9 = HERE.parent / "qwen_writeback9_runs_2026-11-20"
print("\n7. Rule A (Freya's scoring choice): if the first plan reply holds exactly one fenced JSON block that passes "
      "parse_plan, that block is the plan:")
ra = {r["study"]: r for r in csv.DictReader(open(RUNS9 / "rule_a_rescore.csv", encoding="utf-8"))}
gdc = {lib.canon(x) for x in lib._DATA.target_columns}
used = []
for s in studies:
    ok = (s in drafts and n_blocks[s] == 1 and set(drafts[s]) == set(lib.source_columns(s))
          and all(v == "NONE" or v in gdc for v in drafts[s].values()))
    assert ok == (ra[s]["rule_a"] == "fenced plan used"), (s, ok, ra[s]["rule_a"], n_blocks.get(s))
    if ok:
        used.append(s)
print(f"   applies in {len(used)} of {len(studies)} complete studies: one fenced block, every source column, GDC names "
      f"or null (agrees with the run session's rule_a_rescore.csv in every study)")


def ta(r):
    return drafts[r["study"]][r["column"]] if r["study"] in used else t(r, "qwen_wb")


def right_a(r):
    return lib.is_right(r["study"], r["column"], ta(r))


def share(n, d):
    return f"{n}/{d} ({n / d:.1%})"


new7 = [r for r in rows if r["study"] != "clark"]
ann7 = [r for r in new7 if r["annotated"] == "True"]
una7 = [r for r in new7 if r["annotated"] != "True"]
b7 = [r for r in ann7 if beyond(r)]
print(f"   saved targets that differ from the written plan: {sum(ta(r) != t(r, 'qwen_wb') for r in rows)} of {len(rows)}")
print(f"   annotated columns right: same set as under the written plan: "
      f"{all(right_a(r) == (r['qwen_wb_right'] == 'True') for r in ann)}")
print("   verdict statistics on the seven studies (Clark left out, as in the verdicts); written plan in brackets:")
print(f"     P3 right {sum(right_a(r) for r in ann7)}/{len(ann7)} [{sum(r['qwen_wb_right'] == 'True' for r in ann7)}]")
print(f"     P4 beyond-top-10 right {sum(right_a(r) for r in b7)}/{len(b7)} [{sum(r['qwen_wb_right'] == 'True' for r in b7)}]")
print(f"     P5 NONE on unannotated {share(sum(ta(r) == 'NONE' for r in una7), len(una7))} "
      f"[{share(sum(t(r, 'qwen_wb') == 'NONE' for r in una7), len(una7))}]")
p6a = [r for r in new7 if r["qwen_wb_rechecked"] != "True" and ta(r) != (r["qwen_wb_first_pass"] or "NONE")]
p6w = [r for r in new7 if r["qwen_wb_rechecked"] != "True" and t(r, "qwen_wb") != (r["qwen_wb_first_pass"] or "NONE")]
print(f"     P6 never-rechecked columns changed {len(p6a)}: to NONE {sum(ta(r) == 'NONE' for r in p6a)}, to another "
      f"target {sum(ta(r) != 'NONE' for r in p6a)}, annotated {sum(r['annotated'] == 'True' for r in p6a)} [{len(p6w)}]")
print("   eight studies with Clark, as in sections 2-5; written plan in brackets:")
kinds_a = Counter()
for r in rows:
    a, b = t(r, "qwen_old"), ta(r)
    part = "annotated" if r["annotated"] == "True" else "unannotated"
    kinds_a[(part, "same" if a == b else "target->NONE" if b == "NONE" else "NONE->target" if a == "NONE" else "target->other")] += 1
for k in sorted(set(kinds) | set(kinds_a)):
    print(f"     flow effect {k[0]:11s} {k[1]:14s} {kinds_a[k]} [{kinds[k]}]")
ri = sum(right_a(r) for r in inside)
ro = sum(right_a(r) for r in out)
print(f"     Qwen write-back: top 10 {ri}/{len(inside)} | beyond {ro}/{len(out)} | total {ri + ro}/{len(ann)} | NONE on "
      f"annotated {sum(ta(r) == 'NONE' for r in ann)} [{sum(t(r, 'qwen_wb') == 'NONE' for r in ann)}] | NONE on "
      f"unannotated {share(sum(ta(r) == 'NONE' for r in una), len(una))} "
      f"[{share(sum(t(r, 'qwen_wb') == 'NONE' for r in una), len(una))}]")
qna = [r for r in una if ta(r) == "NONE"]
print(f"     where Qwen answers NONE on an unannotated column ({len(qna)} [{len(qn)}]): "
      + ", ".join(f"{name} also NONE {sum(t(r, k) == 'NONE' for r in qna)}"
                  for name, k in (("Codex", "codex_wb"), ("Opus r1", "opus_r1"), ("Opus r2", "opus_r2"))))
for b in ("qwen_old", "codex_wb", "opus_r1", "opus_r2"):
    da = [sum(ta(r) != t(r, b) for r in part) for part in (rows, ann, una)]
    dw = [sum(t(r, "qwen_wb") != t(r, b) for r in part) for part in (rows, ann, una)]
    print(f"     Qwen write-back vs {b:9s} differ: all {share(da[0], len(rows))} [{dw[0]}] | annotated "
          f"{share(da[1], len(ann))} [{dw[1]}] | unannotated {share(da[2], len(una))} [{dw[2]}]")

print("   format compliance, first plan reply accepted without repair (run session's format_compliance.json):")
for a in json.loads((RUNS9 / "format_compliance.json").read_text()):
    print(f"     {a['agent']}: {a['accepted_without_repair']}/{a['sm_writeback_runs']} runs, "
          f"{len({r['study'] for r in a['runs']})} studies")
inv = json.loads((lib.OUT / "runs_inventory.json").read_text())
cx = Path(inv["studies"]["clark"]["codex_writeback_dir"])
print(f"     Codex Clark write-back run, outside that count: repair calls "
      f"{sum(e.get('type') == 'llm_call' and e.get('caller') == 'write_plan_repair' for e in lib.read_events(cx))}")

print("   satpathy (failed run, rule A does not apply): the agent's draft vs the repair call's plan:")
d = run_dir("satpathy")
blocks = FENCE.findall(last_agent_text(d)[0] or "")
draft_raw = {r["source"]: r.get("target") for r in json.loads(blocks[-1])["rows"]}
calls = [e for e in lib.read_events(d) if e.get("type") == "llm_call"]
rep_out = lib.resolve(d, next(e for e in calls if e.get("caller") == "write_plan_repair")["output"])
rep_raw = {r["source"]: r.get("target")
           for r in json.loads(rep_out.get("text") if isinstance(rep_out, dict) else rep_out)["rows"]}


def not_gdc(m):
    return sorted({v for v in m.values() if v and lib.canon(v) not in gdc})


print(f"     draft: {len(blocks)} fenced block(s), {len(draft_raw)} rows; targets that are not GDC names: {not_gdc(draft_raw)}")
print(f"     repair plan: {len(rep_raw)} rows; targets that are not GDC names: {not_gdc(rep_raw)}")
print(f"     targets changed by the repair: "
      f"{sum(lib.canon(draft_raw.get(c)) != lib.canon(rep_raw.get(c)) for c in set(draft_raw) | set(rep_raw))}")
