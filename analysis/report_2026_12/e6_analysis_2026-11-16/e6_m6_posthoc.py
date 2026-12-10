"""Exploratory analyses of E6's M6 run, written after e6_m6_judge.py had judged it; none of this was predicted.
Read-only on the run logs and earlier outputs; no Ollama.

    ~/venvs/harmonize/bin/python -I -B e6_m6_posthoc.py   -> out_m6/e6_m6_posthoc.json

A. M6 (Magneto, 10 candidates, T=0, no agent) against the T=0 agent on the same 165 columns.
B. Time at 10 candidates against 2 on the same 117 columns (E2 item 2: same driver, engine and T=0).
C. Why M6-P6 failed: the list sizes behind the T=0 history of the 14 columns.
D. O16's threshold out of sample: where widening changed Magneto's answer, by Magneto's k=2 top-1 score.
E. The 12 columns with gold among the 10 candidates that M6 still gets wrong: ties, near ties, repeated picks.
F. The two breaks: where the new top-1 sat in the list.
Exits 1 if a cross-check fails.
"""

from __future__ import annotations

import json
import re
import sys
from math import comb
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e6_m6_judge as J  # noqa: E402
from e6lib import gold_sets  # noqa: E402

OUT = HERE / "out_m6"
r4 = J.r4


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test: binomial(b + c, 1/2) on the discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> int:
    gold = gold_sets()
    ref = J.references(gold)
    res = json.loads((OUT / "e6_m6_results.json").read_text())
    C = pd.read_csv(OUT / "m6_columns.csv")
    key = list(zip(C.study, C.source_column))
    checks, R = {}, {}

    # ------------------------------------------------------------------------------- A. against the T=0 agent
    q5 = json.loads((HERE / "out_dou" / "e6_dou_posthoc.json").read_text())["Q5"]
    agent_wrong = {(e["study"], e["source_column"]) for e in q5}
    x10 = json.loads((HERE / "out_dou" / "e6_dou_results.json").read_text())["X10"]
    C["agent_right"] = [k not in agent_wrong for k in key]
    both = int((C.agent_right & C.m6_right).sum())
    a_only = int((C.agent_right & ~C.m6_right).sum())
    m_only = int((~C.agent_right & C.m6_right).sum())
    neither = int((~C.agent_right & ~C.m6_right).sum())
    R["A_against_agent"] = {
        "columns": len(C), "agent_t0_right": int(C.agent_right.sum()), "m6_right": int(C.m6_right.sum()),
        "magneto_k2_right": int(C.magneto_k2_right.sum()), "no_llm_right": x10["total"]["noLLM"],
        "both_right": both, "agent_only": a_only, "m6_only": m_only, "both_wrong": neither,
        "mcnemar_exact_p": r4(mcnemar_exact(a_only, m_only)), "either_right": len(C) - neither,
        "agent_only_columns": [f"{s}|{c}" for s, c, a, m in zip(C.study, C.source_column, C.agent_right, C.m6_right)
                               if a and not m],
        "m6_only_columns": [f"{s}|{c}" for s, c, a, m in zip(C.study, C.source_column, C.agent_right, C.m6_right)
                            if m and not a],
        "by_study": {s: {"columns": len(g), "agent_t0": int(g.agent_right.sum()), "m6": int(g.m6_right.sum()),
                         "magneto_k2": int(g.magneto_k2_right.sum())} for s, g in C.groupby("study")},
    }
    A = R["A_against_agent"]
    checks["A: agent right = 165 - 29 = ten-study pool (136), per study too"] = (
        A["agent_t0_right"] == 165 - len(agent_wrong) == x10["total"]["agent_t0"] and
        all(A["by_study"][s]["agent_t0"] == v["agent_t0"] for s, v in x10["by_study"].items()))
    checks["A: 2x2 sums to 165; M6 right = judge"] = (
        both + a_only + m_only + neither == 165 and A["m6_right"] == res["accuracy"]["m6_right"])

    # ------------------------------------------------------------------------------- B. time, same 117 columns
    E = pd.read_csv(J.E2 / "e2results" / "out" / "e2_rerank_calls.csv")
    k2 = E[E.step.str.match(r"^item2:[a-z]+:T0$")]
    ex2 = J.read_jsonl(J.RAW / "e2_plans" / "items234_v2" / "execution.jsonl")
    k2_secs = {r["name"].split(":")[1]: r["secs"] for r in ex2 if re.match(r"^item2:[a-z]+:T0$", r["name"])}
    studies = sorted(k2_secs)
    m6 = C[C.study.isin(studies)]
    m6_secs = {s: res["steps"][f"m6:{s}"]["secs"] for s in studies}
    n117 = len(m6)
    lat2, lat10 = k2.latency_s.astype(float), m6.latency_s.astype(float)
    wall2, wall10 = sum(k2_secs.values()) / n117, sum(m6_secs.values()) / n117
    R["B_time_same_columns"] = {
        "studies": studies, "columns": n117, "k2_tool": sorted(k2.tool.unique()),
        "k2": {"latency_median_s": r4(float(lat2.median())), "latency_mean_s": r4(float(lat2.mean())),
               "thinking_chars_median": r4(float(k2.thinking_chars.median())), "wall_s_per_column": r4(wall2)},
        "k10": {"latency_median_s": r4(float(lat10.median())), "latency_mean_s": r4(float(lat10.mean())),
                "thinking_chars_median": r4(float(m6.thinking_chars.median())), "wall_s_per_column": r4(wall10)},
        "ratio_latency_median": r4(float(lat10.median() / lat2.median())),
        "ratio_latency_mean": r4(float(lat10.mean() / lat2.mean())),
        "ratio_wall_per_column": r4(wall10 / wall2),
        "by_study_wall_s_per_column": {s: {"k2": r4(k2_secs[s] / int((m6.study == s).sum())),
                                           "k10": r4(m6_secs[s] / int((m6.study == s).sum()))} for s in studies},
    }
    k2keys = set(zip(k2.study, k2.source_column))
    checks["B: E2 item 2 T=0 = 117 calls with 2 candidates on the same columns as M6 (7 studies)"] = (
        len(k2) == 117 == len(k2keys) == n117 and k2keys == set(zip(m6.study, m6.source_column))
        and bool((k2.n_candidates == 2).all()) and bool((k2.temperature.astype(float) == 0).all()))

    # ------------------------------------------------------------------------------- C. the T=0 history (P6)
    H = ref["hist"]
    keys = sorted(key)
    can_gain = [k for k in keys if not ref["mag"][k][1] and 0 < ref["rank"][k][10]]
    hist_keys = [k for k in can_gain if ref["hist_col"].get(k) is not None]
    same_prompt = set(res["lineage"]["columns"])
    cr = dict(zip(key, C.m6_right))
    rows = []
    for k in hist_keys:
        h = H[(H.study == k[0]) & (H.source_column == k[1]) & H.gold_in]
        rows.append({"column": f"{k[0]}|{k[1]}", "history_right": bool(ref["hist_col"][k]),
                     "history_prompts": [[int(n), bool(ok)] for n, ok in zip(h.k, h.top1_ok)],
                     "same_10_candidate_prompt_in_history": f"{k[0]}|{k[1]}" in same_prompt,
                     "m6_right": bool(cr[k]), "match": bool(cr[k]) == bool(ref["hist_col"][k])})
    sp = [r for r in rows if r["same_10_candidate_prompt_in_history"]]
    ot = [r for r in rows if not r["same_10_candidate_prompt_in_history"]]
    R["C_history"] = {
        "columns": rows, "matches": sum(r["match"] for r in rows),
        "with_the_same_prompt": {"columns": len(sp), "matches": sum(r["match"] for r in sp)},
        "other_list_sizes_only": {"columns": len(ot), "matches": sum(r["match"] for r in ot),
                                  "list_sizes": sorted({n for r in ot for n, _ in r["history_prompts"]})},
        "mismatches": [r["column"] for r in rows if not r["match"]],
    }
    checks["C: 14 history columns, matches = judge's P6"] = (
        len(rows) == 14 and f"{R['C_history']['matches']}/14" in res["P"]["P6"]["value"]
        and sorted(R["C_history"]["mismatches"]) == sorted(res["history_mismatches"]))

    # ------------------------------------------------------------------------------- D. O16's 0.9 threshold
    C["changed"] = C.m6_top1 != C.magneto_k2
    C["low90"] = C.magneto_k2_top1_score < 0.9
    D = {}
    for name, g in (("magneto_top1_below_0.9", C[C.low90]), ("magneto_top1_0.9_or_more", C[~C.low90])):
        D[name] = {"columns": len(g), "changed": int(g.changed.sum()),
                   "gains": int((g.m6_right & ~g.magneto_k2_right).sum()),
                   "breaks": int((~g.m6_right & g.magneto_k2_right).sum()),
                   "wrong_to_other_wrong": int((g.changed & ~g.m6_right & ~g.magneto_k2_right).sum()),
                   "right_to_other_right": int((g.changed & g.m6_right & g.magneto_k2_right).sum()),
                   "wrong_unchanged": int((~g.changed & ~g.m6_right).sum())}
    D["changed_at_0.9_or_more"] = [
        {"column": f"{r.study}|{r.source_column}", "magneto_top1_score": r4(float(r.magneto_k2_top1_score)),
         "k2": r.magneto_k2, "m6": r.m6_top1, "m6_right": bool(r.m6_right), "gold_rank": int(r.gold_rank_in_10)}
        for r in C[~C.low90 & C.changed].itertuples()]
    R["D_o16_threshold"] = D
    tot = [sum(D[n][f] for n in ("magneto_top1_below_0.9", "magneto_top1_0.9_or_more"))
           for f in ("columns", "gains", "breaks")]
    parts = all(v["changed"] == v["gains"] + v["breaks"] + v["wrong_to_other_wrong"] + v["right_to_other_right"]
                for n, v in D.items() if not n.startswith("changed_at"))
    checks["D: 165 columns; gains and breaks = judge (14, 2); changes split into the four kinds"] = (
        tot == [165, len(res["gains"]), len(res["breaks"])] and parts)

    # ------------------------------------------------------------------------------- E. gold listed, still wrong
    _, _, L, _ = J.run_tables(J.RAW / "e6_plans" / "e6_m6", r"^m6:")
    lt = {(r.study, r.source_column): r for r in L.itertuples()}
    W = C[~C.m6_right & (C.gold_rank_in_10 > 0)]
    wrows = []
    for r in W.to_dict("records"):
        k = (r["study"], r["source_column"])
        tied = json.loads(lt[k].tied_top)  # the top-scored targets; M6's pick is wrong, so gold here means a tie
        wrows.append({"column": f"{k[0]}|{k[1]}", "gold_rank": int(r["gold_rank_in_10"]), "m6": r["m6_top1"],
                      "m6_score": r4(float(r["m6_top1_score"])), "gap12": r4(float(r["m6_gap12"])),
                      "gold_tied_at_top": len(tied) > 1 and bool(set(tied) & gold[k]), "class": r["class"]})
    ties_all = [k for k in keys if int(lt[k].n_tied_top) > 1]
    tie_gold = [k for k in ties_all if set(json.loads(lt[k].tied_top)) & gold[k]]
    pick = W.assign(name=W.source_column.str.lower()).groupby(["name", "m6_top1"]).study.apply(sorted)
    R["E_gold_listed_still_wrong"] = {
        "columns": wrows, "n": len(wrows),
        "gold_tied_at_top": sum(r["gold_tied_at_top"] for r in wrows),
        "near_tie_gap_0.05_or_less_not_tied": sum((not r["gold_tied_at_top"]) and r["gap12"] <= 0.05 for r in wrows),
        "gap_0.2_or_more": sum(r["gap12"] >= 0.2 for r in wrows),
        "same_pick_in_two_studies": {f"{n} -> {t}": s for (n, t), s in pick.items() if len(s) > 1},
        "ties_at_top_all_165": {"columns": len(ties_all), "with_gold_in_the_tie": len(tie_gold),
                                "of_those_right": sum(bool(cr[k]) for k in tie_gold)},
    }
    checks["E: 149 with gold listed - 137 right = 12 still wrong"] = len(wrows) == 149 - res["accuracy"]["m6_right"] == 12

    # ------------------------------------------------------------------------------- F. the breaks, G. positions
    F = []
    for b in res["breaks"]:
        s, c = b["column"].split("|", 1)
        cands = ref["cand10"][(s, c)]
        F.append({"column": b["column"], "k2": b["k2"], "m6": b["m6"], "m6_pick_rank_in_list": cands.index(b["m6"]) + 1,
                  "pick_was_in_the_2_list": cands.index(b["m6"]) < 2,
                  "m6_score": r4(float(lt[(s, c)].top1_score)), "gap12": r4(float(lt[(s, c)].gap12))})
    R["F_breaks"] = F
    pos = C.m6_top1_prompt_pos.astype(int)
    R["G_top1_position_in_list"] = {"counts": {str(p): int((pos == p).sum()) for p in sorted(pos.unique())},
                                    "not_first": int((pos > 1).sum())}
    checks["F: break picks are among the 10 candidates"] = len(F) == 2 and all(1 <= f["m6_pick_rank_in_list"] <= 10
                                                                               for f in F)

    R["checks"] = checks
    (OUT / "e6_m6_posthoc.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    a, b = R["A_against_agent"], R["B_time_same_columns"]
    print(f"A: agent T=0 {a['agent_t0_right']}, M6 {a['m6_right']}, Magneto k=2 {a['magneto_k2_right']}; "
          f"agent only {a['agent_only']}, M6 only {a['m6_only']}, both wrong {a['both_wrong']} (p {a['mcnemar_exact_p']})")
    print(f"B: {b['columns']} columns, latency median {b['k2']['latency_median_s']} -> {b['k10']['latency_median_s']} s "
          f"(x{b['ratio_latency_median']}), wall per column {b['k2']['wall_s_per_column']} -> "
          f"{b['k10']['wall_s_per_column']} s (x{b['ratio_wall_per_column']})")
    c_ = R["C_history"]
    print(f"C: history matches {c_['matches']}/14; same prompt {c_['with_the_same_prompt']}, "
          f"other sizes {c_['other_list_sizes_only']}")
    print(f"D: {json.dumps({k: v for k, v in D.items() if not k.startswith('changed_at')})}")
    e = R["E_gold_listed_still_wrong"]
    print(f"E: {e['n']} still wrong with gold listed: tied {e['gold_tied_at_top']}, "
          f"near tie {e['near_tie_gap_0.05_or_less_not_tied']}, gap >= 0.2 {e['gap_0.2_or_more']}")
    fails = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"{len(checks)} checks, {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
