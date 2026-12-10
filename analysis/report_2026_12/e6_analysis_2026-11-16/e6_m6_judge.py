"""Judge E6's M6 run (doc section 5.5) against M6_PREDICTIONS.md. Read-only on the run logs; no Ollama.

    ~/venvs/harmonize/bin/python -I -B e6_m6_judge.py [--root ~/hbench_raw/e6_plans/e6_m6] [--out out_m6]
    ~/venvs/harmonize/bin/python -I -B e6_m6_judge.py --standin   # parser test on E2's 2-candidate T=0 runs

M6 ran Magneto's rank_schema_matches with 10 candidates at T=0 through the E2 driver on the 165 annotated columns.
The runs are read with E2's own collector (collect_e2.py), so a column's answer is what the tool returned first
(BDI-Kit's order), checked against the top-1 of the reranker's scores under BDI-Kit's rule.
Writes out_m6/e6_m6_results.json (P1-P9, the decision rule, gains and breaks by error class, time, lineage, audits,
self-checks) and out_m6/m6_columns.csv (one row per column). Exits 1 if a self-check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e6lib import gold_sets  # noqa: E402

DOCS = HERE.parent
E2 = DOCS / "e2_analysis_2026-11-15"
RAW = Path.home() / "hbench_raw"
M27 = "qwen3.8-27b-bdikit-nb1024"
NEW6 = ("cao", "vasaikar", "krug", "gillette", "satpathy", "dou")
BASE_K2 = 125

_spec = importlib.util.spec_from_file_location("collect_e2", E2 / "e2results" / "collect_e2.py")
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)


def r4(x):
    if x is None:
        return None
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 4)
    return x


def read_jsonl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------------------------------------- references
def references(gold: dict) -> dict:
    """Everything M6_PREDICTIONS.md lists as known before the run, recomputed from the same sources."""
    mc = pd.read_csv(E2 / "e2results" / "out" / "e2_magneto_columns.csv")
    mc = mc[(mc.model == M27) & mc.annotated.astype(bool)]
    mag = {(r.study, r.source_column): (r.T0_top1, bool(r.T0_correct)) for r in mc.itertuples()}
    p = pd.read_csv(RAW / "e2_prescreen" / "prescreen.csv")
    p = p[p.row_order == 0]
    cand = {(r.study, r.source_column, int(r.k)): json.loads(r.candidates) for r in p.itertuples()}

    def grank(key, k):
        for i, t in enumerate(cand[(key[0], key[1], k)]):
            if t in gold[key]:
                return i + 1
        return 0

    rank = {k: {kk: grank(k, kk) for kk in (2, 10, 20)} for k in mag}
    # T=0 history: reranker prompts with more candidates on annotated columns (E4 calls; M1 and dou tool results)
    hist = []
    rc = pd.read_csv(E2 / "out" / "rerank_calls.csv")
    x = rc[(rc.tool == "rank_schema_matches") & (rc.temperature.astype(float) == 0)]
    x = x[[(s, c) in gold for s, c in zip(x.study, x.source_column)]].drop_duplicates("prompt_sha256")
    for r in x.itertuples():
        cands = json.loads(r.candidates)
        hist.append((r.study, r.source_column, len(cands), bool(set(cands) & gold[(r.study, r.source_column)]),
                     r.top1 in gold[(r.study, r.source_column)]))
    for coll in ("e6_m1_collect", "e6_dou_collect"):
        rk = pd.read_csv(RAW / coll / "rank_candidates.csv")
        runs = pd.read_csv(RAW / coll / "runs.csv")
        rk = rk[rk.run_id.isin(set(runs[runs.study.isin(NEW6)].run_id))]
        for (rid, seq, s, c), g_ in rk.groupby(["run_id", "server_seq", "study", "source_column"]):
            if (s, c) in gold:
                g_ = g_.sort_values("rank")
                hist.append((s, c, len(g_), bool(set(g_.target) & gold[(s, c)]), g_.target.iloc[0] in gold[(s, c)]))
    H = pd.DataFrame(hist, columns=["study", "source_column", "k", "gold_in", "top1_ok"])
    H["mag_ok"] = [mag[(s, c)][1] for s, c in zip(H.study, H.source_column)]
    hist_col = {}
    for (s, c), g_ in H[H.gold_in].groupby(["study", "source_column"]):
        ok = int(g_.top1_ok.sum())
        hist_col[(s, c)] = True if ok * 2 > len(g_) else False if ok * 2 < len(g_) else None
    # the T=0 agent's 29 errors over ten studies, by class (dou post hoc)
    q5 = json.loads((HERE / "out_dou" / "e6_dou_posthoc.json").read_text())["Q5"]
    err_cls = {}
    for e in q5:
        k = (e["study"], e["source_column"])
        err_cls[k] = ("agent: never reranked" if not e["reranked"] else
                      "agent: reranked, gold listed" if e["gold_among_candidates"] else
                      "agent: reranked, gold not among its candidates")
    tv = pd.read_csv(E2 / "e2results" / "out" / "e2_ties_vs_flips.csv")
    tv = tv[(tv.model == M27) & tv.annotated.astype(bool)]
    top1score = {(r.study, r.source_column): float(r.t0_top1_score) for r in tv.itertuples()}
    return {"mag": mag, "rank": rank, "cand10": {k: cand[(k[0], k[1], 10)] for k in mag}, "hist": H,
            "hist_col": hist_col, "err_cls": err_cls, "top1score": top1score}


def column_class(k, ref) -> str:
    if ref["mag"][k][1]:
        return "Magneto right at k=2"
    return ref["err_cls"].get(k, "Magneto error the agent fixed at T=0")


# ---------------------------------------------------------------------------------------------- the run
def run_tables(root: Path, steps_re: str):
    tool_rows, row_rows, rr_rows, skipped = ce.collect([root])
    rx = re.compile(steps_re)
    T = pd.DataFrame([t for t in tool_rows if rx.search(t["step"])])
    Rw = pd.DataFrame([t for t in row_rows if rx.search(t["step"])])
    L = pd.DataFrame([t for t in rr_rows if rx.search(t["step"])])
    return T, Rw, L, [s for s in skipped if rx.search(s["step"])]


def audits(root: Path, run_ids: list[str]) -> dict:
    out = {}
    for rid in run_ids:
        a = json.loads((RAW / rid / "engine_audit.json").read_text())["summary"]
        out[rid] = {"calls": a["n_calls"], "matched": a["matched"], "foreign": a["foreign_tasks"],
                    "violations": len(a["protocol_violations"]), "truncated": len(a["truncated"]),
                    "sampler_mismatches": len(a["sampler_mismatches"])}
    return out


def lineage(L: pd.DataFrame) -> dict:
    """check_vs_e4's rule 1 recomputed: calls whose (temperature, top_p, seed, prompt) occur in E4 must have E4's output."""
    rc = pd.read_csv(E2 / "out" / "rerank_calls.csv")
    key = lambda t, p, s, h: (round(float(t), 4), round(float(p), 4), int(float(s)), h)  # noqa: E731
    idx = {}
    for r in rc.itertuples():
        if pd.notna(r.temperature) and pd.notna(r.top_p) and pd.notna(r.seed):
            idx.setdefault(key(r.temperature, r.top_p, r.seed, r.prompt_sha256), set()).add(r.output_sha256)
    hits, bad = [], []
    for r in L.itertuples():
        ref = idx.get(key(r.temperature, r.top_p, r.seed, r.prompt_sha256))
        if ref is not None:
            hits.append(f"{r.study}|{r.source_column}")
            if r.output_sha256 not in ref:
                bad.append(f"{r.study}|{r.source_column}")
    return {"hits": len(hits), "columns": sorted(hits), "different_outputs": bad}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=RAW / "e6_plans" / "e6_m6")
    ap.add_argument("--out", type=Path, default=HERE / "out_m6")
    ap.add_argument("--standin", action="store_true", help="parser test on E2's 2-candidate T=0 runs (items 2)")
    a = ap.parse_args(argv)
    gold = gold_sets()
    ref = references(gold)
    checks = {}
    if a.standin:
        T, Rw, L, skipped = run_tables(RAW / "e2_plans" / "items234_v2", r"^item2:[a-z]+:T0$")
        top = Rw[Rw.rank_in_source == 1].set_index(["study", "source_column"]).target
        keys = list(top.index)
        checks["stand-in: 117 columns of the 7 studies outside the grid"] = len(keys) == 117 == len(set(keys))
        checks["stand-in: first row = E2's T=0 answer"] = all(top[k] == ref["mag"][k][0] for k in keys)
        lt = L.set_index(["study", "source_column"]).top1
        checks["stand-in: first row = BDI-Kit top-1 of the scores"] = all(lt[k] == top[k] for k in keys)
        cand = {(r.study, r.source_column): json.loads(r.candidates) for r in L.itertuples()}
        p = pd.read_csv(RAW / "e2_prescreen" / "prescreen.csv")
        p = p[(p.row_order == 0) & (p.k == 2)]
        pre = {(r.study, r.source_column): json.loads(r.candidates) for r in p.itertuples()}
        checks["stand-in: candidates = pre-screen k=2"] = all(cand[k] == pre[k] for k in keys)
        checks["stand-in: right count = E2's T=0 count on these columns"] = sum(top[k] in gold[k] for k in keys) == sum(
            ref["mag"][k][1] for k in keys)
        print(f"stand-in: {len(keys)} columns, {sum(top[k] in gold[k] for k in keys)} right")
        for k, v in checks.items():
            print(("PASS " if v else "FAIL ") + k)
        return 0 if all(checks.values()) else 1

    a.out.mkdir(parents=True, exist_ok=True)
    R = {"predictions_sha256": hashlib.sha256((HERE / "M6_PREDICTIONS.md").read_bytes()).hexdigest(),
         "plan_sha256": hashlib.sha256((HERE / "queue" / "e6_m6.json").read_bytes()).hexdigest()}
    T, Rw, L, skipped = run_tables(a.root, r"^m6:")
    ex = {r["name"]: r for r in read_jsonl(a.root / "execution.jsonl")}
    steps = [r for n, r in ex.items() if n.startswith("m6:")]
    R["steps"] = {r["name"]: {"status": r["status"], "secs": r["secs"]} for r in steps}
    for n in ("check:m6_lineage", "check:m6_all"):
        r = ex.get(n)
        R[n] = None if r is None else {"status": r["status"], "out": (r.get("out") or "").strip()}
    R["skipped_steps"] = skipped
    checks["10 driver steps ok"] = len(steps) == 10 and all(r["status"] == "ok" for r in steps)
    checks["lineage check in the plan passed"] = bool(R["check:m6_lineage"] and R["check:m6_lineage"]["status"] == "ok"
                                                      and R["check:m6_lineage"]["out"].endswith("PASS"))
    checks["final check in the plan passed"] = bool(R["check:m6_all"] and R["check:m6_all"]["status"] == "ok"
                                                    and R["check:m6_all"]["out"].endswith("PASS"))
    lin = lineage(L)
    R["lineage"] = lin
    checks["lineage: 8 calls repeat E4 T=0 prompts, all equal"] = lin["hits"] == 8 and not lin["different_outputs"]
    au = audits(a.root, sorted(T.run_id.unique()))
    R["engine_audit"] = {"runs": len(au), "calls": sum(v["calls"] for v in au.values()),
                         "matched": sum(v["matched"] for v in au.values()), "foreign": sum(v["foreign"] for v in au.values()),
                         "violations": sum(v["violations"] for v in au.values()),
                         "truncated": sum(v["truncated"] for v in au.values()),
                         "sampler_mismatches": sum(v["sampler_mismatches"] for v in au.values())}
    e = R["engine_audit"]
    checks["engine audit: every call matched, 0 foreign, no violations"] = (
        e["calls"] == e["matched"] == 165 and e["foreign"] == 0 and e["violations"] == 0 and e["truncated"] == 0)

    # ------------------------------------------------------------------------------------------ per column
    top = Rw[Rw.rank_in_source == 1].set_index(["study", "source_column"]).target
    keys = sorted(top.index)
    checks["165 columns, each once"] = len(keys) == 165 == len(set(Rw[["study", "source_column"]].apply(tuple, axis=1)))
    checks["columns = the 165 annotated"] = set(keys) == set(ref["mag"])
    checks["every call parsed, one per column"] = len(L) == 165 and bool(L.parse_ok.all()) and L.error.isna().all()
    lt = {(r.study, r.source_column): r for r in L.itertuples()}
    checks["first row = BDI-Kit top-1 of the scores"] = all(lt[k].top1 == top[k] for k in keys)
    checks["10 candidates per column = pre-screen k=10 (same order)"] = all(
        json.loads(lt[k].candidates) == ref["cand10"][k] for k in keys)
    rows = []
    for k in keys:
        g = gold[k]
        cands = json.loads(lt[k].candidates)
        rk = next((i + 1 for i, t in enumerate(cands) if t in g), 0)
        rows.append({"study": k[0], "source_column": k[1], "gold": "|".join(sorted(g)), "class": column_class(k, ref),
                     "gold_rank_in_10": rk, "magneto_k2": ref["mag"][k][0], "magneto_k2_right": ref["mag"][k][1],
                     "m6_top1": top[k], "m6_right": top[k] in g, "m6_top1_score": lt[k].top1_score,
                     "m6_gap12": lt[k].gap12, "m6_tied_top": lt[k].n_tied_top, "m6_top1_prompt_pos": lt[k].top1_prompt_pos,
                     "latency_s": lt[k].latency_s, "thinking_chars": lt[k].thinking_chars,
                     "magneto_k2_top1_score": ref["top1score"][k], "t0_history": ref["hist_col"].get(k)})
    C = pd.DataFrame(rows)
    C.to_csv(a.out / "m6_columns.csv", index=False)
    right = int(C.m6_right.sum())
    gain = right - BASE_K2
    acc = right / 165

    # ------------------------------------------------------------------------------------------ reference counts
    can_gain = [k for k in keys if not ref["mag"][k][1] and 0 < ref["rank"][k][10]]
    checks["references: 125 right at k=2; gold in top 2/10/20 = 127/149/155"] = (
        sum(v[1] for v in ref["mag"].values()) == 125 and
        [sum(1 for k in keys if ref["rank"][k][kk] > 0) for kk in (2, 10, 20)] == [127, 149, 155])
    checks["references: 24 columns can gain"] = len(can_gain) == 24
    hist_keys = [k for k in can_gain if ref["hist_col"].get(k) is not None]
    checks["references: 14 with a T=0 history, 11 right, 3 wrong"] = (
        len(hist_keys) == 14 and sum(ref["hist_col"][k] for k in hist_keys) == 11)
    never = [k for k in keys if ref["err_cls"].get(k) == "agent: never reranked"]
    never10 = [k for k in never if ref["rank"][k][10] > 0]
    checks["references: 29 agent errors (14/14/1); 10 never-reranked with gold in the top 10"] = (
        len(ref["err_cls"]) == 29 and len(never) == 14 and len(never10) == 10 and
        Counter(ref["err_cls"].values())["agent: reranked, gold not among its candidates"] == 14)
    low = [k for k in keys if ref["top1score"][k] <= 0.2]
    checks["references: 9 columns with Magneto top-1 <= 0.2, 1 with gold in the top 10"] = (
        len(low) == 9 and sum(1 for k in low if ref["rank"][k][10] > 0) == 1)
    o16 = [("clark", "Tumor_Site"), ("mcdermott", "Ischemia Time for Tumor Tissue")]

    # ------------------------------------------------------------------------------------------ predictions
    cr = dict(zip(zip(C.study, C.source_column), C.m6_right))
    pr = {}
    pr["P1"] = {"value": f"{right}/165 = {r4(acc)}", "held": 0.76 <= acc <= 0.82}
    pr["P2"] = {"value": f"{right} (gain {gain:+d})", "held": right >= 128}
    pr["P3"] = {"value": right, "held": 132 <= right <= 143}
    g24 = sum(cr[k] for k in can_gain)
    pr["P4"] = {"value": f"{g24}/24", "held": g24 >= 14}
    kept = sum(cr[k] for k in keys if ref["mag"][k][1])
    pr["P5"] = {"value": f"{kept}/125 stay right ({125 - kept} breaks)", "held": kept >= 119}
    match = sum(cr[k] == ref["hist_col"][k] for k in hist_keys)
    pr["P6"] = {"value": f"{match}/14 match the T=0 history", "held": match >= 12}
    n10 = sum(cr[k] for k in never10)
    pr["P7"] = {"value": f"{n10}/10", "held": n10 >= 5}
    nlow = sum(cr[k] for k in low)
    pr["P8"] = {"value": f"{nlow}/9 right; O16 exceptions right: {sum(cr[k] for k in o16)}",
                "held": nlow <= 1 and not any(cr[k] for k in o16)}
    lat = C.latency_s.astype(float)
    hours = sum(r["secs"] for r in steps) / 3600
    pr["P9"] = {"value": {"median_s": r4(float(lat.median())), "driver_hours": r4(hours)},
                "held": 60 <= float(lat.median()) <= 95 and hours <= 4.4}
    R["P"] = pr
    R["P_summary"] = {"held": sum(v["held"] for v in pr.values()), "of": len(pr),
                      "not_held": [k for k, v in pr.items() if not v["held"]]}
    R["decision"] = ("n2 sentence: widening to 10 candidates recovers x columns" if gain >= 5 else
                     "small gain: keep the offline wording" if gain >= 3 else "widening does not help at the tool layer")

    # ------------------------------------------------------------------------------------------ description
    R["accuracy"] = {"m6_right": right, "of": 165, "acc": r4(acc), "k2_right": BASE_K2, "gain": gain,
                     "ceiling_gold_in_10": 149}
    cls = {}
    for c_, g_ in C.groupby("class"):
        cls[c_] = {"columns": len(g_), "gold_in_10": int((g_.gold_rank_in_10 > 0).sum()), "m6_right": int(g_.m6_right.sum()),
                   "right_columns": [f"{s}|{c}" for s, c, ok in zip(g_.study, g_.source_column, g_.m6_right) if ok]
                   if c_ != "Magneto right at k=2" else None,
                   "wrong_columns": [f"{s}|{c}" for s, c, ok in zip(g_.study, g_.source_column, g_.m6_right) if not ok]}
    R["by_class"] = cls
    R["gains"] = [f"{s}|{c}" for s, c, ok, mk in zip(C.study, C.source_column, C.m6_right, C.magneto_k2_right) if ok and not mk]
    R["breaks"] = [{"column": f"{s}|{c}", "m6": t, "k2": m} for s, c, ok, mk, t, m in
                   zip(C.study, C.source_column, C.m6_right, C.magneto_k2_right, C.m6_top1, C.magneto_k2) if mk and not ok]
    R["by_gold_rank"] = {str(rk): {"columns": len(g_), "m6_right": int(g_.m6_right.sum())}
                         for rk, g_ in C.groupby("gold_rank_in_10")}
    R["by_study"] = {s: {"columns": len(g_), "m6_right": int(g_.m6_right.sum()), "k2_right": int(g_.magneto_k2_right.sum())}
                     for s, g_ in C.groupby("study")}
    R["history_mismatches"] = [f"{s}|{c}" for (s, c) in hist_keys if cr[(s, c)] != ref["hist_col"][(s, c)]]
    R["time"] = {"latency_median_s": r4(float(lat.median())), "latency_mean_s": r4(float(lat.mean())),
                 "latency_p90_s": r4(float(lat.quantile(0.9))), "llm_hours": r4(float(lat.sum()) / 3600),
                 "driver_hours": r4(hours), "per_column_wall_s": r4(sum(r["secs"] for r in steps) / 165),
                 "k2_e2_per_column_wall_s": "28-33 (E2 item 2)",
                 "by_study_wall_s_per_column": {r["name"][3:]: r4(r["secs"] / int((C.study == r["name"][3:]).sum()))
                                                for r in steps}}
    R["checks"] = checks
    (a.out / "e6_m6_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(R["P_summary"]))
    for k, v in pr.items():
        print(f"M6-{k}: {'held' if v['held'] else 'NOT held'}  {v['value']}")
    print("decision:", R["decision"])
    fails = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"{len(checks)} checks, {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
