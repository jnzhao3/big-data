"""E6 M1 post-hoc analyses (EXPLORATORY: written after the M1 results were seen; not among the hashed M1 predictions).

Questions, pooled over the nine studies that have a T=0 agent run (E4's clark Z1, huang, mcdermott, wang; M1's cao,
vasaikar, krug, gillette, satpathy):
  H1  paired agent T=0 vs the run's own Magneto first answer: fixes, breaks, exact two-sided sign test on the discordant
      columns (exact McNemar);
  H2  what happens to Magneto's errors: reranked and fixed / reranked, gold among the rerank candidates, not fixed /
      reranked, gold not among them (retrieval miss at the requested top_k) / never reranked (accepted);
  H3  the "agent reranked this column" flag on the final answers, per study group;
  H4  wall time of the M1 runs against the plan estimates, and the E4-vs-M1 engine speed on the identical clark run.

Read-only on ~/hbench_raw (the E4 and M1 collect tables); no Ollama.
  ~/venvs/harmonize/bin/python -I -B e6_m1_posthoc.py
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

from e6_m1_analyze import reranked_columns  # noqa: E402
from e6lib import gold_sets  # noqa: E402

RAW = Path.home() / "hbench_raw"
E4 = RAW / "e4_analysis_s1s2"
M1 = RAW / "e6_m1_collect"
PRESCREEN = RAW / "e2_prescreen"
GRID4 = ["clark", "huang", "mcdermott", "wang"]
NEW5 = ["cao", "vasaikar", "krug", "gillette", "satpathy"]


def r4(x):
    return None if x is None else round(float(x), 4)


def nn(v):
    """NaN -> None, else int (for JSON)."""
    return None if v is None or pd.isna(v) else int(v)


def sign_test_p(a: int, b: int) -> float:
    """Exact two-sided sign test (exact McNemar) on a vs b discordant pairs."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def prf(flag: pd.Series, err: pd.Series) -> dict:
    tp = int((flag & err).sum())
    fl = int(flag.sum())
    e = int(err.sum())
    return {"n": int(len(flag)), "flagged": fl, "errors": e, "tp": tp,
            "precision": r4(tp / fl) if fl else None, "recall": r4(tp / e) if e else None}


def load(collect: Path, run_ids: list[str] | None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    runs = pd.read_csv(collect / "runs.csv")
    items = pd.read_csv(collect / "items.csv")
    rc = pd.read_csv(collect / "rank_candidates.csv")
    trajs = [json.loads(x) for x in (collect / "trajectories.jsonl").read_text().splitlines() if x.strip()]
    if run_ids is not None:
        runs = runs[runs.run_id.isin(run_ids)]
        trajs = [t for t in trajs if t["run_id"] in set(run_ids)]
    items = items[items.run_id.isin(runs.run_id)]
    rc = rc[rc.run_id.isin(runs.run_id)]
    return items, rc, reranked_columns(trajs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "out_m1")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    gold = gold_sets()

    e4runs = pd.read_csv(E4 / "runs.csv")
    z = e4runs[e4runs.arm.isin(["Z", "Z1"]) & (e4runs.task == "sm") & e4runs.valid.astype(bool)]
    assert sorted(z.study) == sorted(GRID4), sorted(z.study)
    m1runs = pd.read_csv(M1 / "runs.csv")
    m1runs = m1runs[m1runs.study.isin(NEW5)]
    assert sorted(m1runs.study) == sorted(NEW5), sorted(m1runs.study)

    rows = []
    for collect, ids, grp in ((E4, list(z.run_id), "grid4"), (M1, list(m1runs.run_id), "new5")):
        items, rc, rer = load(collect, ids)
        for x in items.itertuples(index=False):
            if not bool(x.annotated):
                continue
            g = gold[(x.study, x.source_column)]
            gl = {v.casefold() for v in g}
            init = x.initial_pred if isinstance(x.initial_pred, str) else "NONE"
            pred = x.pred if isinstance(x.pred, str) else "NONE"
            cols = rer.get(x.run_id, set())
            reranked = ("*" in cols) or (x.source_column in cols)
            cand = rc[(rc.run_id == x.run_id) & (rc.source_column == x.source_column)]
            gold_ranks = sorted(int(v) for v in cand[cand.target.str.casefold().isin(gl)]["rank"]) if len(cand) else []
            rows.append({"group": grp, "study": x.study, "source_column": x.source_column,
                         "gold": ";".join(sorted(g)), "initial_pred": init, "pred": pred,
                         "initial_correct": init.casefold() in gl, "correct": pred.casefold() in gl,
                         "correct_collect": bool(x.correct), "reranked": reranked,
                         "rerank_top_k": int(cand.top_k.max()) if len(cand) else None,
                         "gold_rank_in_rerank": gold_ranks[0] if gold_ranks else None})
    T = pd.DataFrame(rows)
    # the per-item correctness must equal the collect table's (1:n gold, case-insensitive)
    assert (T.correct == T.correct_collect).all(), T[T.correct != T.correct_collect]
    T = T.drop(columns="correct_collect")

    def outcome(r):
        if r.initial_correct and r.correct:
            return "kept_correct" if not r.reranked else "kept_correct_reranked"
        if r.initial_correct and not r.correct:
            return "broken"
        if not r.reranked:
            return "magneto_error_not_reranked"
        if r.correct:
            return "magneto_error_reranked_fixed"
        if pd.isna(r.gold_rank_in_rerank):
            return "magneto_error_reranked_gold_not_in_candidates"
        return "magneto_error_reranked_gold_in_candidates_not_fixed"

    T["outcome"] = [outcome(r) for r in T.itertuples(index=False)]
    T.to_csv(a.out / "m1_posthoc_items.csv", index=False)

    R = {"note": "EXPLORATORY: written after the M1 results were seen; not pre-registered."}
    # ---------------------------------------------------------------- H1 paired accuracy
    H1 = {}
    for name, sub in (("grid4", T[T.group == "grid4"]), ("new5", T[T.group == "new5"]), ("all9", T)):
        fixes = int((~sub.initial_correct & sub.correct).sum())
        breaks = int((sub.initial_correct & ~sub.correct).sum())
        H1[name] = {"annotated": len(sub), "agent_t0": int(sub.correct.sum()), "magneto_first": int(sub.initial_correct.sum()),
                    "fixes": fixes, "breaks": breaks, "sign_test_p": r4(sign_test_p(fixes, breaks)),
                    "studies_agent_ge_magneto": int(sum(g.correct.sum() >= g.initial_correct.sum() for _, g in sub.groupby("study"))),
                    "studies": int(sub.study.nunique())}
    R["H1"] = H1
    # ---------------------------------------------------------------- H2 fate of Magneto's errors
    H2 = {}
    for name, sub in (("grid4", T[T.group == "grid4"]), ("new5", T[T.group == "new5"]), ("all9", T)):
        me = sub[~sub.initial_correct]
        vc = me.outcome.value_counts().to_dict()
        rr = sub[sub.reranked]
        H2[name] = {"magneto_errors": len(me), **{k: int(v) for k, v in sorted(vc.items())},
                    "reranked_columns": len(rr), "reranked_that_were_magneto_errors": int((~rr.initial_correct).sum()),
                    "share_of_magneto_errors_reranked": r4(me.reranked.mean()) if len(me) else None,
                    "fix_rate_when_reranked": r4((me.reranked & me.correct).sum() / me.reranked.sum()) if me.reranked.sum() else None,
                    "final_errors": int((~sub.correct).sum()),
                    "final_errors_not_reranked": int((~sub.correct & ~sub.reranked).sum())}
    R["H2"] = H2
    R["H2_not_reranked_errors"] = [
        {"study": r.study, "source_column": r.source_column, "agent_and_magneto": r.pred, "gold": r.gold}
        for r in T[(~T.correct) & (~T.reranked)].itertuples(index=False)]
    R["H2_reranked_errors"] = [
        {"study": r.study, "source_column": r.source_column, "agent": r.pred, "gold": r.gold, "rerank_top_k": nn(r.rerank_top_k),
         "gold_rank_in_rerank": nn(r.gold_rank_in_rerank)}
        for r in T[(~T.correct) & (T.reranked)].itertuples(index=False)]
    # ---------------------------------------------------------------- H5 retrieval rank of gold for the residual errors
    # E2 prescreen (Magneto retrieval candidates, original row order) at k = 2, 10, 20: would a wider list show the gold?
    ps = pd.read_csv(PRESCREEN / "prescreen.csv")
    ps = ps[ps.row_order == 0]

    def retrieval_rank(study, col):
        gl = {v.casefold() for v in gold[(study, col)]}
        sub = ps[(ps.study == study) & (ps.source_column == col) & (ps.k == 20)]
        if not len(sub):
            return None
        c = [v.casefold() for v in json.loads(sub.iloc[0].candidates)]
        hit = [i + 1 for i, v in enumerate(c) if v in gl]
        return hit[0] if hit else None

    T["gold_retrieval_rank_k20"] = [retrieval_rank(s, c) if not ok else None
                                    for s, c, ok in zip(T.study, T.source_column, T.correct)]
    H5 = {}
    for cat, sub in (("not_reranked", T[~T.correct & ~T.reranked]), ("reranked", T[~T.correct & T.reranked])):
        rk = [nn(v) for v in sub.gold_retrieval_rank_k20]
        H5[cat] = {"errors": len(sub), "gold_in_retrieval_top10": sum(1 for v in rk if v is not None and v <= 10),
                   "gold_in_retrieval_top20": sum(1 for v in rk if v is not None), "ranks": rk}
    R["H5"] = H5
    for x in R["H2_not_reranked_errors"] + R["H2_reranked_errors"]:
        x["gold_retrieval_rank_k20"] = retrieval_rank(x["study"], x["source_column"])
    T.to_csv(a.out / "m1_posthoc_items.csv", index=False)
    # ---------------------------------------------------------------- H3 reranked flag on final answers
    R["H3"] = {name: prf(sub.reranked.astype(bool), ~sub.correct.astype(bool))
               for name, sub in (("grid4", T[T.group == "grid4"]), ("new5", T[T.group == "new5"]), ("all9", T))}
    # ---------------------------------------------------------------- H4 timing
    est = pd.read_csv(HERE / "out" / "plan_estimates.csv").set_index("item")
    m1all = pd.read_csv(M1 / "runs.csv")
    tim = []
    for s in NEW5:
        x = m1all[m1all.study == s].iloc[-1]
        e = est.loc[f"M1:{s}"]
        tim.append({"study": s, "wall_min": r4(x.wall_s / 60), "est_low_min": r4(e.hours_low * 60),
                    "est_high_min": r4(e.hours_high * 60), "actual_over_low": r4(x.wall_s / 60 / (e.hours_low * 60))})
    c3 = m1all[m1all.study == "clark"].iloc[-1]
    z1 = z[z.study == "clark"].iloc[0]
    ex = [json.loads(v) for v in (RAW / "e6_plans" / "e6_m1" / "execution.jsonl").read_text().splitlines() if v.strip()]
    R["H4"] = {"runs": tim,
               "new5_actual_over_low_pooled": r4(sum(t["wall_min"] for t in tim) / sum(t["est_low_min"] for t in tim)),
               "queue_wall_h": r4((ex[-1]["start"] + ex[-1]["secs"] - ex[0]["start"]) / 3600),
               "queue_estimate_h": [r4(est.loc[[i for i in est.index if i == "M1.0" or (i.startswith("M1:") and i[3:] in NEW5)], "hours_low"].sum()),
                                    r4(est.loc[[i for i in est.index if i == "M1.0" or (i.startswith("M1:") and i[3:] in NEW5)], "hours_high"].sum())],
               "clark_same_run_E4_vs_M1": {"wall_s": [r4(z1.wall_s), r4(c3.wall_s)],
                                           "agent_llm_s": [r4(z1.agent_llm_s), r4(c3.agent_llm_s)],
                                           "tool_llm_s": [r4(z1.tool_llm_s), r4(c3.tool_llm_s)],
                                           "tool_llm_calls": [int(z1.tool_llm_calls), int(c3.tool_llm_calls)],
                                           "M1_over_E4_wall": r4(c3.wall_s / z1.wall_s)}}
    # ---------------------------------------------------------------- cross-checks against e6_m1_analyze.py's output
    # (a different code path: there Magneto's answer comes from E2's T=0 table, here from the run's own first answer)
    pre = json.loads((a.out / "e6_m1_results.json").read_text())
    checks = {
        "new5 totals = A (agent, Magneto, annotated)": (H1["new5"]["agent_t0"], H1["new5"]["magneto_first"], H1["new5"]["annotated"])
        == (pre["A"]["total"]["agent_t0"], pre["A"]["total"]["magneto_t0_e2"], pre["A"]["total"]["annotated"]),
        "grid4 totals = X": all(H1["grid4"][k1] == sum(pre["X"][s][k2] for s in GRID4)
                                for k1, k2 in (("agent_t0", "agent_t0"), ("magneto_first", "magneto_t0_e2"), ("annotated", "annotated"))),
        "new5 reranked flag = F": all(R["H3"]["new5"][k] == pre["F"]["reranked"][k] for k in ("flagged", "errors", "tp")),
        "new5 breaks = C": H1["new5"]["breaks"] == pre["C"]["broken"],
        "H2 parts sum to Magneto errors": all(
            v["magneto_errors"] == sum(n for k, n in v.items() if k.startswith("magneto_error_")) for v in H2.values()),
        "final errors = Magneto errors - fixes + breaks": all(
            H2[g]["final_errors"] == H2[g]["magneto_errors"] - H1[g]["fixes"] + H1[g]["breaks"] for g in H2),
        "all9 = grid4 + new5": all(H1["all9"][k] == H1["grid4"][k] + H1["new5"][k] for k in ("annotated", "agent_t0", "magneto_first", "fixes", "breaks")),
        "every reranked error has rerank candidates": all(x["rerank_top_k"] is not None for x in R["H2_reranked_errors"]),
    }
    R["checks"] = checks
    bad = [k for k, v in checks.items() if not v]
    (a.out / "e6_m1_posthoc.json").write_text(json.dumps(R, indent=1, default=str) + "\n")
    print(json.dumps({k: R[k] for k in ("H1", "H2", "H3", "H5")}, indent=1, default=str))
    print(f"checks: {len(checks) - len(bad)}/{len(checks)} ok" + (f"; FAILED: {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
