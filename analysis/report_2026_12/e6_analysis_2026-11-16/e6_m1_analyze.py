"""E6 M1 analysis: the T=0 agent (Z arm) on the studies E4 never ran, plus the clark lineage re-run. Read-only; no
Ollama. Doc E6_Analysis_and_Plan_2026-11-16.md section 5.2; predictions in M1_PREDICTIONS.md (hashed before results).

Step 1, E4's collector (read-only; run from its worktree with -B so nothing is written there):
    export HBENCH_DATA="<repo>/datasets"
    ~/venvs/harmonize/bin/python -I -B ~/bigdata-wt/e4-analysis/experiments/e4_agent_repeats/collect.py \
        ~/hbench_raw/e6_plans/e6_m1 --out ~/hbench_raw/e6_m1_collect
Step 2:
    ~/venvs/harmonize/bin/python -I -B e6_m1_analyze.py [--collect ~/hbench_raw/e6_m1_collect]
        [--root ~/hbench_raw/e6_plans/e6_m1] [--studies cao,vasaikar,krug,gillette,satpathy] [--out out_m1]

Sections of <out>/e6_m1_results.json:
  L  lineage: the plan's stop-on-fail check step, and clark:Z3's final mapping against E4 Z1's
  R  runs: outcome, wall time against the estimate, agent steps, tool errors, validity
  A  accuracy on annotated columns: the agent at T=0, its own first Magneto answer (and whether that equals E2's
     Magneto T=0 answer), E2's Magneto T=0, the no-LLM baseline, gold among the 2 candidates
  C  changes the agent made (fixed / broken / wrong to wrong / between golds) and changes without a rerank
  F  flags on annotated column-runs: the agent reranked the column, the agent changed it, Magneto T=0 tie or low score
  U  unannotated columns answered with a GDC target (not NONE)
  X  pooled with E4's T=0 runs (clark Z1, mcdermott, wang, huang): agent vs Magneto T=0 vs no-LLM on 9 studies
  P  the M1 predictions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e6lib import gold_sets  # noqa: E402

RAW = Path.home() / "hbench_raw"
E4 = RAW / "e4_analysis_s1s2"
E2RES = HERE.parent / "e2_analysis_2026-11-15" / "e2results" / "out"
PRESCREEN = RAW / "e2_prescreen"
M27 = "qwen3.8-27b-bdikit-nb1024"
NEW = ("cao", "vasaikar", "krug", "gillette", "satpathy")
CHECK_STEP = "check:clark:Z3=E4Z1"
Z1_STEP = "clark:Z1"


def r4(x):
    try:
        return None if x is None or pd.isna(x) else round(float(x), 4)
    except TypeError:
        return x


def prf(flag: pd.Series, wrong: pd.Series) -> dict:
    tp, fp, fn = int((flag & wrong).sum()), int((flag & ~wrong).sum()), int((~flag & wrong).sum())
    return {"n": int(len(flag)), "flagged": tp + fp, "errors": tp + fn, "tp": tp,
            "precision": r4(tp / (tp + fp)) if tp + fp else None, "recall": r4(tp / (tp + fn)) if tp + fn else None}


def reranked_columns(trajs: list[dict]) -> dict:
    """run_id -> the source columns any rank_schema_matches call of the run covered (a call without attributes ranks
    every column: marked '*')."""
    out = {}
    for t in trajs:
        cols = set()
        for st in t.get("steps", []):
            for name, args in st.get("calls", []):
                if name != "rank_schema_matches":
                    continue
                try:
                    attrs = json.loads(args).get("attributes")
                except (TypeError, ValueError):
                    attrs = None
                cols |= set(attrs) if attrs else {"*"}
        out[t["run_id"]] = cols
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", type=Path, default=RAW / "e6_m1_collect")
    ap.add_argument("--root", type=Path, default=RAW / "e6_plans" / "e6_m1")
    ap.add_argument("--studies", default=",".join(NEW))
    ap.add_argument("--lineage-step", default="clark:Z3", help="the re-run compared with E4 Z1 (empty: skip)")
    ap.add_argument("--out", type=Path, default=HERE / "out_m1")
    a = ap.parse_args(argv)
    studies = [s for s in a.studies.split(",") if s]
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    R = {"predictions_sha256": hashlib.sha256((HERE / "M1_PREDICTIONS.md").read_bytes()).hexdigest(), "studies": studies}
    gold = gold_sets()
    runs = pd.read_csv(a.collect / "runs.csv") if (a.collect / "runs.csv").exists() else pd.DataFrame()
    items = pd.read_csv(a.collect / "items.csv") if (a.collect / "items.csv").exists() else pd.DataFrame()
    trajs = [json.loads(x) for x in (a.collect / "trajectories.jsonl").read_text().splitlines() if x.strip()] \
        if (a.collect / "trajectories.jsonl").exists() else []
    rer = reranked_columns(trajs)

    # ---------------------------------------------------------------- L lineage
    L = {}
    ex = a.root / "execution.jsonl"
    recs = {}
    if ex.exists():
        for line in ex.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["name"]] = r
    L["check_step_status"] = recs.get(CHECK_STEP, {}).get("status")
    e4runs = pd.read_csv(E4 / "runs.csv")
    e4items = pd.read_csv(E4 / "items.csv")
    if a.lineage_step and len(runs):
        new = runs[runs.step == a.lineage_step]
        ref = e4runs[e4runs.step == Z1_STEP]
        if len(new) and len(ref):
            pn = items[items.run_id == new.run_id.iloc[0]].set_index("source_column").pred
            pr = e4items[e4items.run_id == ref.run_id.iloc[0]].set_index("source_column").pred
            L["final_mapping_equal_to_E4_Z1"] = bool(pn.sort_index().equals(pr.sort_index()))
            L["wall_min"] = r4(new.wall_s.iloc[0] / 60)
    R["L"] = L

    # ---------------------------------------------------------------- R runs
    est = pd.read_csv(HERE / "out" / "plan_estimates.csv").set_index("item") if (HERE / "out" / "plan_estimates.csv").exists() else None
    rr = []
    for s in studies:
        g = runs[(runs.study == s)] if len(runs) else pd.DataFrame()
        if not len(g):
            rr.append({"study": s, "status": "not run (yet)"})
            continue
        x = g.iloc[-1]
        e = est.loc[f"M1:{s}"] if est is not None and f"M1:{s}" in est.index else None
        txt = lambda v: None if pd.isna(v) else str(v)  # noqa: E731
        rr.append({"study": s, "run_id": x["run_id"], "outcome": x["outcome"], "validity": x["validity"],
                   "flags": txt(x["flags"]), "wall_min": r4(x["wall_s"] / 60),
                   "estimate_h": None if e is None else [float(e["hours_low"]), float(e["hours_high"])],
                   "agent_steps": int(x["n_agent_steps"]), "followups": int(x["followups"]),
                   "tool_errors": txt(x["tool_errors"]), "top1_correct": int(x["top1_correct"]),
                   "n_annotated": int(x["n_annotated"]), "n_columns": int(x["n_columns"])})
    R["R"] = rr
    done = [r for r in rr if "run_id" in r]

    # ---------------------------------------------------------------- per-item table for the new studies
    mc = pd.read_csv(E2RES / "e2_magneto_columns.csv")
    mc = mc[mc.model == M27].set_index(["study", "source_column"])
    tv = pd.read_csv(E2RES / "e2_ties_vs_flips.csv")
    tv = tv[tv.model == M27].set_index(["study", "source_column"])
    base = pd.read_csv(PRESCREEN / "baseline_ft_bp.csv").set_index(["study", "source_column"]).target
    rows = []
    for r in done:
        it = items[items.run_id == r["run_id"]]
        for x in it.itertuples(index=False):
            key = (r["study"], x.source_column)
            ann = bool(x.annotated)
            g = gold.get(key)
            m = mc.loc[key] if key in mc.index else None
            t = tv.loc[key] if key in tv.index else None
            init = x.initial_pred if isinstance(x.initial_pred, str) else "NONE"
            pred = x.pred if isinstance(x.pred, str) else "NONE"
            rows.append({
                "study": r["study"], "run_id": r["run_id"], "source_column": x.source_column, "annotated": ann,
                "pred": pred, "initial_pred": init, "correct": bool(x.correct) if ann else None,
                "initial_correct": (init in {v.casefold() for v in g}) if ann and g else None,
                "change": x.change, "changed": pred != init,
                "reranked": ("*" in rer.get(r["run_id"], set())) or (x.source_column in rer.get(r["run_id"], set())),
                "magneto_t0_top1": None if m is None else m["T0_top1"],
                "magneto_t0_correct": None if m is None else bool(m["T0_correct"]),
                "initial_equals_magneto_t0": None if m is None else (init == str(m["T0_top1"]).casefold()),
                "magneto_flag": None if t is None else (bool(t["t0_tie"]) or float(t["t0_top1_score"]) <= 0.2),
                "gold_in_top2": None if t is None or not g else bool(set(json.loads(t["t0_candidates"])) & g),
                "noLLM_correct": (base.get(key) in g) if ann and g else None})
    T = pd.DataFrame(rows)
    T.to_csv(out / "m1_items.csv", index=False)

    # ---------------------------------------------------------------- A accuracy, C changes, F flags, U unannotated
    if len(T):
        A_ = T[T.annotated]
        by = {}
        for s, g in A_.groupby("study"):
            by[s] = {"annotated": len(g), "agent_t0": int(g.correct.sum()), "agent_initial": int(g.initial_correct.sum()),
                     "magneto_t0_e2": int(g.magneto_t0_correct.sum()), "noLLM": int(g.noLLM_correct.sum()),
                     "gold_in_top2": int(g.gold_in_top2.sum())}
        tot = {k: int(sum(v[k] for v in by.values())) for k in ("annotated", "agent_t0", "agent_initial", "magneto_t0_e2", "noLLM", "gold_in_top2")}
        R["A"] = {"by_study": by, "total": tot,
                  "initial_equals_magneto_t0": {"annotated": int(A_.initial_equals_magneto_t0.sum()), "of": len(A_)},
                  "initial_differs_columns": [f"{s}|{c}" for s, c, x in zip(A_.study, A_.source_column, A_.initial_equals_magneto_t0) if not x]}
        R["C"] = {"changes": T.change.value_counts().to_dict(),
                  "broken": int((T.change == "broken").sum()),
                  "changed_without_rerank": int((T.changed & ~T.reranked).sum()), "changed": int(T.changed.sum())}
        w = ~A_.correct.astype(bool)
        R["F"] = {"reranked": prf(A_.reranked.astype(bool), w), "changed": prf(A_.changed.astype(bool), w),
                  "magneto_t0": prf(A_.magneto_flag.fillna(False).astype(bool), w),
                  "reranked_or_magneto": prf(A_.reranked.astype(bool) | A_.magneto_flag.fillna(False).astype(bool), w)}
        U_ = T[~T.annotated]
        R["U"] = {"unannotated": len(U_), "answered_with_target": int((U_.pred != "NONE").sum()),
                  "share": r4((U_.pred != "NONE").mean()) if len(U_) else None}

    # ---------------------------------------------------------------- X pooled with E4's T=0 runs
    z = e4runs[(e4runs.arm.isin(["Z", "Z1"])) & (e4runs.task == "sm") & e4runs.valid.astype(bool)]
    zi = e4items[e4items.run_id.isin(z.run_id) & e4items.annotated.astype(bool)]
    X = {}
    for s, g in zi.groupby("study"):
        X[s] = {"annotated": len(g), "agent_t0": int(g.correct.astype(bool).sum()),
                "magneto_t0_e2": int(sum(bool(mc.loc[(s, c)]["T0_correct"]) for c in g.source_column if (s, c) in mc.index)),
                "noLLM": int(sum(base.get((s, c)) in gold[(s, c)] for c in g.source_column))}
    for s, v in R.get("A", {}).get("by_study", {}).items():
        X[s] = {k: v[k] for k in ("annotated", "agent_t0", "magneto_t0_e2", "noLLM")}
    X["total"] = {k: int(sum(v[k] for s, v in X.items() if s != "total")) for k in ("annotated", "agent_t0", "magneto_t0_e2", "noLLM")}
    X["studies"] = sorted(s for s in X if s != "total")
    R["X"] = X

    # ---------------------------------------------------------------- P predictions
    P = {}
    P["M1-P1"] = {"observed": L.get("check_step_status"), "held": L.get("check_step_status") == "ok"}
    outc = [r.get("outcome") for r in done]
    P["M1-P2"] = {"observed": {"runs": len(done), "final_table": sum(o == "final_table" for o in outc),
                               "turn_timeout": sum(o == "turn_timeout" for o in outc)},
                  "held": len(done) == len(studies) and all(o == "final_table" for o in outc)}
    if "A" in R:
        ag, mg = R["A"]["total"]["agent_t0"], R["A"]["total"]["magneto_t0_e2"]
        P["M1-P3"] = {"observed": {"agent_t0": ag, "magneto_t0": mg, "annotated": R["A"]["total"]["annotated"]},
                      "held": mg <= ag <= mg + 6}
        P["M1-P4"] = {"observed": R["C"]["broken"], "held": R["C"]["broken"] <= 1}
        P["M1-P5"] = {"observed": R["C"]["changed_without_rerank"], "held": R["C"]["changed_without_rerank"] == 0}
        fr, fm = R["F"]["reranked"], R["F"]["magneto_t0"]
        P["M1-P6"] = {"observed": {"reranked": fr, "magneto": fm},
                      "held": (fr["recall"] or 0) >= 0.5 and (fr["precision"] or 0) >= 0.3 and (fm["recall"] or 0) <= 0.3}
        P["M1-P7"] = {"observed": R["U"], "held": (R["U"]["share"] or 0) >= 0.9}
    R["P"] = P
    R["P_summary"] = {k: ("held" if v["held"] else "not held") for k, v in P.items()}
    (out / "e6_m1_results.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps({"L": R["L"], "P": R["P_summary"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
