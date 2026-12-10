"""E6 offline analyses (stabilization) on existing E4 / E2 / E1 outputs. Read-only; no Ollama, no model.

    ~/venvs/harmonize/bin/python -I -B e6_offline.py [--out out]

Sections (PREDICTIONS.md has the pre-registered predictions; section P of the JSON judges them):
  O1  agent-level majority vote (virtual votes from E4 runs), per study and arm
  O2  Magneto-level majority vote (E2 per-column answers across tool seeds)
  O3  1:n-aware agreement
  O4  review flags: k-run disagreement vs single-run signals
  O5  three classes (always / sometimes / never correct) and migrations
  O6  same-view residual disagreement (upper bound for a fixed procedure)
  O7  reuse rate of tool LLM prompts (cache potential)
  O8  candidate width: retrieval recall@k, reranker accuracy at k >= 8, no-LLM baselines
  O9  accuracy-stability frontier
  O10 canonical row order (check)
  O11 E1 Stage 3 synthetic agent: vote-of-3
Inputs: ~/hbench_raw/e4_analysis_s1s2 (E4 collect/analyze), docs/e2_analysis_2026-11-15/{out,e2results/out},
~/hbench_raw/e2_prescreen, docs/e1_27b_2026-11-11/stage3_analysis, the GDC-SM ground truth and the study sources.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import csv
import itertools
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e6lib import auc, gold_sets, pair_D, pass_at_k, pass_hat_k, vote_column  # noqa: E402

RAW = Path.home() / "hbench_raw"
E4 = RAW / "e4_analysis_s1s2"
DOCS = HERE.parent
E2OUT = DOCS / "e2_analysis_2026-11-15" / "out"
E2RES = DOCS / "e2_analysis_2026-11-15" / "e2results" / "out"
E1S3 = DOCS / "e1_27b_2026-11-11" / "stage3_analysis"
PRESCREEN = RAW / "e2_prescreen"
DATA = (Path(__file__).resolve().parents[3] / "datasets")
GRID = ("clark", "mcdermott", "wang")
M27 = "qwen3.8-27b-bdikit-nb1024"
SAMPLED_ARMS = ("D", "T", "A", "Qp", "Q")
N_BOOT = 2000


def r4(x):
    if x is None:
        return None
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) else round(float(x), 4)
    return x


def boot_ratio(num: dict, den: dict, groups: dict, seed: int = 0) -> list:
    """95% percentile CI of sum(num)/sum(den) over columns, resampling columns within each study."""
    rng = np.random.default_rng(seed)
    keys = list(num)
    by = defaultdict(list)
    for k in keys:
        by[groups[k]].append(k)
    vals = []
    for _ in range(N_BOOT):
        s_n = s_d = 0.0
        for g, ks in by.items():
            pick = rng.integers(0, len(ks), len(ks))
            for i in pick:
                s_n += num[ks[i]]
                s_d += den[ks[i]]
        vals.append(s_n / s_d if s_d else float("nan"))
    lo, hi = np.nanquantile(vals, [0.025, 0.975])
    return [r4(lo), r4(hi)]


def boot_mean_diff(a: dict, b: dict, groups: dict, seed: int = 0) -> list:
    """95% CI of mean(a) - mean(b) over the same columns, resampling columns within study."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for k in a:
        by[groups[k]].append(k)
    vals = []
    for _ in range(N_BOOT):
        d, n = 0.0, 0
        for g, ks in by.items():
            for i in rng.integers(0, len(ks), len(ks)):
                d += a[ks[i]] - b[ks[i]]
                n += 1
        vals.append(d / n)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [r4(lo), r4(hi)]


# ============================================================================================== loading
def load_e4():
    runs = pd.read_csv(E4 / "runs.csv")
    items = pd.read_csv(E4 / "items.csv")
    runs = runs[runs.valid.astype(bool)]
    sm = runs[runs.task == "sm"].copy()
    sm["arm"] = sm.arm.replace({"Z1": "Z", "Z2": "Z"})
    it = items.merge(sm[["run_id", "arm", "a", "t", "k", "step"]], on="run_id")
    it["gold_set"] = [set(g.split("|")) if isinstance(g, str) else None for g in it.gold]
    it["pred"] = it.pred.fillna("NONE")
    it["initial_pred"] = it.initial_pred.fillna("NONE")
    return sm, it


def answers_by_column(it: pd.DataFrame, study: str, arm: str, run_ids=None):
    g = it[(it.study == study) & (it.arm == arm)]
    if run_ids is not None:
        g = g[g.run_id.isin(run_ids)]
    out = {}
    for col, gg in g.groupby("source_column"):
        gg = gg.sort_values("run_id")
        out[col] = {"answers": list(gg.pred), "runs": list(gg.run_id), "gold": gg.gold_set.iloc[0],
                    "annotated": bool(gg.annotated.iloc[0]), "correct": list(gg.correct)}
    return out


# ============================================================================================== O1 agent votes
def o1_agent_votes(sm, it, R, T):
    rows = []
    for study in sorted(set(it.study)):
        for arm in SAMPLED_ARMS:
            cols = answers_by_column(it, study, arm)
            if not cols:
                continue
            n = len(next(iter(cols.values()))["answers"])
            for col, c in cols.items():
                rec = {"study": study, "arm": arm, "source_column": col, "annotated": c["annotated"], "n_runs": n,
                       "D_single": pair_D(c["answers"])}
                if c["annotated"]:
                    rec["acc_single"] = sum(1 for x in c["answers"] if x in c["gold"]) / n
                for k in (3, 5):
                    if n < k:
                        continue
                    v = vote_column(c["answers"], k, c["gold"] if c["annotated"] else None)
                    rec["D_single"] = v["D_single"]
                    rec[f"D_vote{k}"] = v["D_vote"]
                    rec[f"tie{k}"] = v["tie"]
                    if c["annotated"]:
                        rec["acc_single"] = v["acc_single"]
                        rec[f"acc_vote{k}"] = v["acc_vote"]
                if c["annotated"]:
                    cc = sum(1 for a in c["answers"] if a in c["gold"])
                    for k in (1, 3, 5):
                        rec[f"pass@{k}"] = pass_at_k(n, cc, k)
                        rec[f"pass^{k}"] = pass_hat_k(n, cc, k)
                rows.append(rec)
    V = pd.DataFrame(rows)
    V.to_csv(T / "o1_agent_vote_columns.csv", index=False)

    summ = []
    for (study, arm), g in V.groupby(["study", "arm"]):
        a = g[g.annotated]
        summ.append({"study": study, "arm": arm, "n_runs": int(g.n_runs.iloc[0]), "n_columns": len(g),
                     "n_annotated": len(a),
                     "D_single": r4(g.D_single.mean()), "D_vote3": r4(g.D_vote3.mean()) if "D_vote3" in g else None,
                     "D_vote5": r4(g.D_vote5.mean()) if "D_vote5" in g and g.D_vote5.notna().any() else None,
                     "ratio_vote3": r4(g.D_vote3.mean() / g.D_single.mean()) if g.D_single.mean() > 0 else None,
                     "ratio_vote5": r4(g.D_vote5.mean() / g.D_single.mean()) if "D_vote5" in g and g.D_vote5.notna().any() and g.D_single.mean() > 0 else None,
                     "ratio_vote3_ci": (boot_ratio(dict(zip(g.source_column, g.D_vote3)), dict(zip(g.source_column, g.D_single)),
                                                   {c: study for c in g.source_column})
                                        if "D_vote3" in g and g.D_vote3.notna().all() and g.D_single.mean() > 0 else None),
                     "tie3": r4(g.tie3.mean()) if "tie3" in g else None,
                     "acc_single": r4(a.acc_single.mean()), "acc_vote3": r4(a.acc_vote3.mean()),
                     "acc_vote5": r4(a.acc_vote5.mean()) if "acc_vote5" in a and a.acc_vote5.notna().any() else None,
                     "pass@3": r4(a["pass@3"].mean()), "pass^3": r4(a["pass^3"].mean()),
                     "pass@5": r4(a["pass@5"].mean()) if a["pass@5"].notna().any() else None,
                     "pass^5": r4(a["pass^5"].mean()) if a["pass^5"].notna().any() else None})
    S = pd.DataFrame(summ)
    S.to_csv(T / "o1_agent_vote_summary.csv", index=False)

    # pooled over the three grid studies, arm D
    g = V[(V.arm == "D") & V.study.isin(GRID)]
    keys = list(zip(g.study, g.source_column))
    grp = {k: k[0] for k in keys}
    num3 = dict(zip(keys, g.D_vote3)); num5 = dict(zip(keys, g.D_vote5)); den = dict(zip(keys, g.D_single))
    a = g[g.annotated]
    ka = list(zip(a.study, a.source_column))
    pooled = {
        "n_columns": len(g), "n_annotated": len(a),
        "D_single": r4(g.D_single.mean()), "D_vote3": r4(g.D_vote3.mean()), "D_vote5": r4(g.D_vote5.mean()),
        "ratio_vote3": r4(g.D_vote3.mean() / g.D_single.mean()), "ratio_vote3_ci": boot_ratio(num3, den, grp),
        "ratio_vote5": r4(g.D_vote5.mean() / g.D_single.mean()), "ratio_vote5_ci": boot_ratio(num5, den, grp),
        "tie3": r4(g.tie3.mean()), "tie5": r4(g.tie5.mean()),
        "acc_single": r4(a.acc_single.mean()), "acc_vote3": r4(a.acc_vote3.mean()), "acc_vote5": r4(a.acc_vote5.mean()),
        "acc_gain_vote3": r4(a.acc_vote3.mean() - a.acc_single.mean()),
        "acc_gain_vote3_ci": boot_mean_diff(dict(zip(ka, a.acc_vote3)), dict(zip(ka, a.acc_single)), {k: k[0] for k in ka}),
        "acc_gain_vote5": r4(a.acc_vote5.mean() - a.acc_single.mean()),
        "pass@3": r4(a["pass@3"].mean()), "pass^3": r4(a["pass^3"].mean()),
        "pass@5": r4(a["pass@5"].mean()), "pass^5": r4(a["pass^5"].mean()),
        "correct_columns_single": r4(a.acc_single.sum()), "correct_columns_vote3": r4(a.acc_vote3.sum()),
    }
    # pass@k / pass^k curves, arm D, pooled annotated columns
    curves = []
    for k in range(1, 17):
        pa, ph = [], []
        for study in GRID:
            cols = answers_by_column(it, study, "D")
            for c in cols.values():
                if c["annotated"]:
                    n = len(c["answers"]); cc = sum(1 for x in c["answers"] if x in c["gold"])
                    pa.append(pass_at_k(n, cc, k)); ph.append(pass_hat_k(n, cc, k))
        curves.append({"k": k, "pass@k": r4(np.mean(pa)), "pass^k": r4(np.mean(ph))})
    pd.DataFrame(curves).to_csv(T / "o1_passk_curve_armD.csv", index=False)

    # independent triples (distinct agent and tool seeds) within each grid: vote accuracy, vs exchangeable
    indep = {}
    for study in GRID:
        d = sm[(sm.study == study) & (sm.arm == "D")]
        info = {r.run_id: (int(r.a), int(r.t)) for r in d.itertuples()}
        cols = answers_by_column(it, study, "D")
        trip = [c for c in itertools.combinations(sorted(info), 3)
                if len({info[x][0] for x in c}) == 3 and len({info[x][1] for x in c}) == 3]
        accs = []
        for c in cols.values():
            if not c["annotated"]:
                continue
            amap = dict(zip(c["runs"], c["answers"]))
            tot = 0.0
            for tr in trip:
                cnt = Counter(amap[x] for x in tr)
                m = max(cnt.values()); tied = [x for x, v in cnt.items() if v == m]
                tot += sum(1 for x in tied if x in c["gold"]) / len(tied)
            accs.append(tot / len(trip))
        indep[study] = {"n_triples": len(trip), "acc_vote3_independent": r4(np.mean(accs))}
    # the CRN bias check for D: single-run D over all pairs vs over pairs that differ in both seeds (E4's D_B)
    crn = {}
    for study in GRID:
        d = sm[(sm.study == study) & (sm.arm == "D")]
        info = {r.run_id: (int(r.a), int(r.t)) for r in d.itertuples()}
        cols = answers_by_column(it, study, "D")
        allp, bp = [], []
        for c in cols.values():
            amap = dict(zip(c["runs"], c["answers"]))
            pa = [(i, j) for i, j in itertools.combinations(sorted(info), 2)]
            pb = [(i, j) for i, j in pa if info[i][0] != info[j][0] and info[i][1] != info[j][1]]
            allp.append(np.mean([amap[i] != amap[j] for i, j in pa]))
            bp.append(np.mean([amap[i] != amap[j] for i, j in pb]))
        crn[study] = {"D_all_pairs": r4(np.mean(allp)), "D_B": r4(np.mean(bp)), "B_over_all": r4(np.mean(bp) / np.mean(allp))}
    pooled["independent_triples"] = indep
    pooled["crn_check"] = crn
    ncol = {s: len(answers_by_column(it, s, "D")) for s in GRID}
    db_pooled = sum(crn[s]["D_B"] * ncol[s] for s in GRID) / sum(ncol.values())   # column-weighted, as E4 pools D_B
    pooled["D_B_pooled"] = r4(db_pooled)
    pooled["D_vote3_scaled_to_DB"] = r4(pooled["ratio_vote3"] * db_pooled)
    pooled["D_vote5_scaled_to_DB"] = r4(pooled["ratio_vote5"] * db_pooled)
    R["O1"] = {"by_study_arm": S.to_dict(orient="records"), "pooled_armD": pooled}
    return V


# ============================================================================================== O2 Magneto votes
def parse_answers(s: str) -> list:
    out = []
    for part in str(s).split("; "):
        name, cnt = part.rsplit(":", 1)
        out += [name] * int(cnt)
    return out


def plugin_vote_D(answers: list, k: int):
    """Plug-in (with replacement) single D and vote-of-k D, treating the empirical answer shares as the truth."""
    c = Counter(answers); n = len(answers)
    labels = sorted(c); p = [c[a] / n for a in labels]
    q = [0.0] * len(labels)
    for x in itertools.product(range(len(labels)), repeat=k):
        w = 1.0
        for i in x:
            w *= p[i]
        cnt = Counter(x); m = max(cnt.values()); tied = [i for i, v in cnt.items() if v == m]
        for i in tied:
            q[i] += w / len(tied)
    return 1 - sum(pi * pi for pi in p), 1 - sum(qi * qi for qi in q), dict(zip(labels, q))


def o2_magneto_votes(R, T, gold):
    mc = pd.read_csv(E2RES / "e2_magneto_columns.csv")
    mc = mc[(mc.model == M27) & mc.annotated.astype(bool)].copy()
    rows = []
    for r in mc.itertuples(index=False):
        ans = parse_answers(r.answers)
        gs = gold[(r.study, r.source_column)]
        v3 = vote_column(ans, 3, gs)
        d1p, d3p, q = plugin_vote_D(ans, 3)
        cnt = Counter(ans); m = max(cnt.values()); modes = [a for a, v in cnt.items() if v == m]
        rows.append({"study": r.study, "source_column": r.source_column, "n_seeds": len(ans),
                     "D_single": v3["D_single"], "D_vote3": v3["D_vote"], "D_single_plugin": d1p, "D_vote3_plugin": d3p,
                     "acc_single": v3["acc_single"], "acc_vote3": v3["acc_vote"], "T0_top1": r.T0_top1,
                     "T0_correct": bool(r.T0_correct), "e2_D": r.D, "e2_acc_sampled": r.acc_sampled,
                     "mode_unique": len(modes) == 1, "T0_is_a_mode": r.T0_top1 in modes,
                     "T0_is_unique_mode": len(modes) == 1 and modes[0] == r.T0_top1,
                     "flip": bool(r.flip), "all_answers_gold": r.all_answers_gold})
    M = pd.DataFrame(rows)
    M.to_csv(T / "o2_magneto_vote_columns.csv", index=False)
    g8 = M[M.n_seeds >= 6]
    res = {
        "n_columns": len(M), "check_D_matches_e2": bool(np.allclose(M.D_single, M.e2_D)),
        "check_acc_matches_e2": bool(np.allclose(M.acc_single, M.e2_acc_sampled)),
        "acc_T0": r4(M.T0_correct.mean()), "acc_single": r4(M.acc_single.mean()), "acc_vote3": r4(M.acc_vote3.mean()),
        "acc_vote3_minus_T0": r4(M.acc_vote3.mean() - M.T0_correct.mean()),
        "D_single": r4(M.D_single.mean()),
        "plugin_D_single": r4(M.D_single_plugin.mean()), "plugin_D_vote3": r4(M.D_vote3_plugin.mean()),
        "plugin_ratio": r4(M.D_vote3_plugin.mean() / M.D_single_plugin.mean()),
        "grid8": {"n_columns": len(g8), "D_single": r4(g8.D_single.mean()), "D_vote3": r4(g8.D_vote3.mean()),
                  "ratio": r4(g8.D_vote3.mean() / g8.D_single.mean()) if g8.D_single.mean() > 0 else None},
        "T0_is_a_mode": r4(M.T0_is_a_mode.mean()), "T0_is_unique_mode": r4(M.T0_is_unique_mode.mean()),
        "columns_T0_not_a_mode": [f"{s}|{c}" for s, c, x in zip(M.study, M.source_column, M.T0_is_a_mode) if not x],
        "flip_columns": int(M.flip.sum()),
        "flip_columns_vote3_better_than_single": int(((M.acc_vote3 > M.acc_single + 1e-9) & M.flip).sum()),
        "flip_columns_vote3_worse_than_single": int(((M.acc_vote3 < M.acc_single - 1e-9) & M.flip).sum()),
    }
    R["O2"] = res
    return M


# ============================================================================================== O3 1:n-aware agreement
def grid_pairs(sm, study, arm="D", kind="B"):
    d = sm[(sm.study == study) & (sm.arm == arm)]
    info = {r.run_id: (r.a, r.t) for r in d.itertuples()}
    out = []
    for i, j in itertools.combinations(sorted(info), 2):
        if kind == "all":
            out.append((i, j))
        elif kind == "B" and info[i][0] != info[j][0] and info[i][1] != info[j][1]:
            out.append((i, j))
    return out


def o3_one_to_n(sm, it, R, T):
    recs = []
    for study in GRID:
        cols = answers_by_column(it, study, "D")
        for kind in ("B", "all"):
            pairs = grid_pairs(sm, study, "D", kind)
            for col, c in cols.items():
                amap = dict(zip(c["runs"], c["answers"]))
                raw = gg = corr = 0
                for i, j in pairs:
                    x, y = amap[i], amap[j]
                    if x != y:
                        raw += 1
                        if c["annotated"] and x in c["gold"] and y in c["gold"]:
                            gg += 1
                    if c["annotated"] and ((x in c["gold"]) != (y in c["gold"])):
                        corr += 1
                n = len(pairs)
                recs.append({"study": study, "pairs": kind, "source_column": col, "annotated": c["annotated"],
                             "D_raw": raw / n, "D_gold_gold": gg / n, "D_1n": (raw - gg) / n,
                             "D_correctness": corr / n if c["annotated"] else np.nan})
    O = pd.DataFrame(recs)
    O.to_csv(T / "o3_one_to_n_columns.csv", index=False)
    res = {}
    for kind in ("B", "all"):
        g = O[O.pairs == kind]
        a = g[g.annotated]
        keys = list(zip(a.study, a.source_column)); grp = {k: k[0] for k in keys}
        res[kind] = {
            "annotated": {"D_raw": r4(a.D_raw.mean()), "D_gold_gold": r4(a.D_gold_gold.mean()),
                          "D_1n": r4(a.D_1n.mean()), "D_correctness": r4(a.D_correctness.mean()),
                          "share_gold_gold": r4(a.D_gold_gold.sum() / a.D_raw.sum()),
                          "share_gold_gold_ci": boot_ratio(dict(zip(keys, a.D_gold_gold)), dict(zip(keys, a.D_raw)), grp),
                          "correctness_over_raw": r4(a.D_correctness.sum() / a.D_raw.sum()),
                          "correctness_over_raw_ci": boot_ratio(dict(zip(keys, a.D_correctness)), dict(zip(keys, a.D_raw)), grp)},
            "all_columns": {"D_raw": r4(g.D_raw.mean()), "D_1n": r4(g.D_1n.mean()),
                            "ratio_1n_over_raw": r4(g.D_1n.sum() / g.D_raw.sum()),
                            "D_unannotated": r4(g[~g.annotated].D_raw.mean()), "n_unannotated": int((~g.annotated).sum()),
                            "share_of_D_from_unannotated": r4(g[~g.annotated].D_raw.sum() / g.D_raw.sum())},
            "by_study": {s: {"D_raw_all": r4(gs.D_raw.mean()), "D_1n_all": r4(gs.D_1n.mean()),
                             "D_raw_annot": r4(gs[gs.annotated].D_raw.mean()),
                             "D_1n_annot": r4(gs[gs.annotated].D_1n.mean()),
                             "D_correctness_annot": r4(gs[gs.annotated].D_correctness.mean())}
                         for s, gs in g.groupby("study")},
            "gold_gold_columns": sorted({f"{s}|{c}" for s, c, x in zip(a.study, a.source_column, a.D_gold_gold) if x > 0}),
        }
    R["O3"] = res


# ============================================================================================== O4 flags
def reranked_columns(sm) -> dict:
    tc = pd.read_csv(E2OUT / "tool_calls.csv")
    rk = tc[tc.tool == "rank_schema_matches"]
    out = defaultdict(set)
    for r in rk.itertuples(index=False):
        attrs = json.loads(r.attributes) if isinstance(r.attributes, str) else None
        if attrs:
            out[r.run_id] |= set(attrs)
    return out


def prf(tp, fp, fn, total):
    return {"flag_rate": r4((tp + fp) / total), "precision": r4(tp / (tp + fp)) if tp + fp else None,
            "recall": r4(tp / (tp + fn)) if tp + fn else None, "error_rate": r4((tp + fn) / total),
            "tp": r4(tp), "fp": r4(fp), "fn": r4(fn), "n": int(total)}


def o4_flags(sm, it, R, T):
    res = {}
    rer = reranked_columns(sm)
    mflag = pd.read_csv(E2OUT / "j_t0_match_flags.csv")
    mf = {(r.study, r.source_column): (bool(r.tie) or float(r.top1_score) <= 0.2) for r in mflag.itertuples()}
    mgap = {(r.study, r.source_column): float(r.gap) for r in mflag.itertuples()}
    # 2-run flag over ordered pairs that differ in both seeds; deliver run i
    tp = fp = fn = tot = 0
    per_study = {}
    for study in GRID:
        cols = answers_by_column(it, study, "D")
        stp = sfp = sfn = stot = 0
        for i, j in grid_pairs(sm, study, "D", "B"):
            for (x, y) in ((i, j), (j, i)):
                for c in cols.values():
                    if not c["annotated"]:
                        continue
                    amap = dict(zip(c["runs"], c["answers"]))
                    wrong = amap[x] not in c["gold"]
                    flag = amap[x] != amap[y]
                    stp += flag and wrong; sfp += flag and not wrong; sfn += (not flag) and wrong; stot += 1
        per_study[study] = prf(stp, sfp, sfn, stot)
        tp += stp; fp += sfp; fn += sfn; tot += stot
    res["two_run"] = {"pooled": prf(tp, fp, fn, tot), "by_study": per_study}
    # 2-run flag but counting a disagreement between two gold answers as no flag (what a 1:n-aware reviewer would see)
    # is not observable at run time; instead report how many flags are gold-gold (false alarms on correct answers)
    gg = alarms = 0
    for study in GRID:
        cols = answers_by_column(it, study, "D")
        for i, j in grid_pairs(sm, study, "D", "B"):
            for c in cols.values():
                if not c["annotated"]:
                    continue
                amap = dict(zip(c["runs"], c["answers"]))
                if amap[i] != amap[j]:
                    alarms += 1
                    gg += amap[i] in c["gold"] and amap[j] in c["gold"]
    res["two_run"]["flags_between_two_gold_answers"] = r4(gg / alarms)
    # 3-run flags over independent triples (distinct agent and tool seeds)
    t_v = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "n": 0}
    t_1 = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "n": 0}
    for study in GRID:
        d = sm[(sm.study == study) & (sm.arm == "D")]
        info = {r.run_id: (int(r.a), int(r.t)) for r in d.itertuples()}
        trip = [c for c in itertools.combinations(sorted(info), 3)
                if len({info[x][0] for x in c}) == 3 and len({info[x][1] for x in c}) == 3]
        cols = answers_by_column(it, study, "D")
        for c in cols.values():
            if not c["annotated"]:
                continue
            amap = dict(zip(c["runs"], c["answers"]))
            for tr in trip:
                ans = [amap[x] for x in tr]
                cnt = Counter(ans); m = max(cnt.values()); tied = [a for a, v in cnt.items() if v == m]
                p_wrong = sum(1 for a in tied if a not in c["gold"]) / len(tied)
                flag = len(cnt) > 1
                t_v["tp"] += flag * p_wrong; t_v["fp"] += flag * (1 - p_wrong); t_v["fn"] += (not flag) * p_wrong; t_v["n"] += 1
                for a in ans:   # deliver each of the three runs in turn
                    w = a not in c["gold"]
                    t_1["tp"] += flag and w; t_1["fp"] += flag and not w; t_1["fn"] += (not flag) and w; t_1["n"] += 1
    res["three_run_vote_delivered"] = prf(t_v["tp"], t_v["fp"], t_v["fn"], t_v["n"])
    res["three_run_single_delivered"] = prf(t_1["tp"], t_1["fp"], t_1["fn"], t_1["n"])
    # single-run flags on arm D column-runs
    d = it[(it.arm == "D") & it.study.isin(GRID) & it.annotated.astype(bool)].copy()
    d["wrong"] = ~d.correct.astype(bool)
    d["f_reranked"] = [c in rer.get(r, set()) for r, c in zip(d.run_id, d.source_column)]
    d["f_changed"] = d.pred != d.initial_pred
    d["f_magneto_t0"] = [mf[(s, c)] for s, c in zip(d.study, d.source_column)]
    d["f_magneto_initial_wrong"] = ~d.initial_correct.astype(bool)   # oracle reference: Magneto's first answer is wrong
    for f in ("f_reranked", "f_changed", "f_magneto_t0"):
        x = d[f].astype(bool); w = d.wrong
        res[f] = prf(int((x & w).sum()), int((x & ~w).sum()), int((~x & w).sum()), len(d))
        res[f]["by_study"] = {s: prf(int((g[f] & g.wrong).sum()), int((g[f] & ~g.wrong).sum()),
                                     int((~g[f] & g.wrong).sum()), len(g)) for s, g in d.groupby("study")}
    x = d.f_reranked | d.f_magneto_t0; w = d.wrong
    res["f_reranked_or_magneto_t0"] = prf(int((x & w).sum()), int((x & ~w).sum()), int((~x & w).sum()), len(d))
    # how errors split: in a reranked column or not; systematic (column never right) vs occasional
    res["errors_total_D"] = int(d.wrong.sum())
    # P4f: Magneto T=0 gap vs agent-level column instability (arm D, all 66 columns)
    V = pd.read_csv(T / "o1_agent_vote_columns.csv")
    g = V[(V.arm == "D") & V.study.isin(GRID)]
    unstable = [(-mgap[(s, c)]) for s, c, x in zip(g.study, g.source_column, g.D_single) if x > 0]
    stable = [(-mgap[(s, c)]) for s, c, x in zip(g.study, g.source_column, g.D_single) if x == 0]
    res["auc_gap_agent_instability"] = {"auc": r4(auc(unstable, stable)), "unstable": len(unstable), "stable": len(stable)}
    ga = g[g.annotated]
    wr = [(-mgap[(s, c)]) for s, c, x in zip(ga.study, ga.source_column, ga.acc_single) if x < 1]
    rt = [(-mgap[(s, c)]) for s, c, x in zip(ga.study, ga.source_column, ga.acc_single) if x == 1]
    res["auc_gap_agent_any_error_annotated"] = {"auc": r4(auc(wr, rt)), "with_errors": len(wr), "always_right": len(rt)}
    # gold_set is a Python set (its text order follows the per-process string hash); "gold" holds the same targets sorted
    d.drop(columns=["gold_set"]).to_csv(T / "o4_flag_cells.csv", index=False)
    R["O4"] = res


# ============================================================================================== O5 classes
def cls(c, n):
    return "always" if c == n else "never" if c == 0 else "sometimes"


def o5_classes(sm, it, R, T, M_e2):
    res = {}
    rows = []
    base = pd.read_csv(PRESCREEN / "baseline_ft_bp.csv")
    bp = {(r.study, r.source_column): r.target for r in base.itertuples()}
    mc = pd.read_csv(E2RES / "e2_magneto_columns.csv")
    mc = mc[(mc.model == M27)]
    mag = {(r.study, r.source_column): r for r in mc.itertuples()}
    V = pd.read_csv(T / "o1_agent_vote_columns.csv")
    vv = {(r.study, r.arm, r.source_column): r for r in V.itertuples()}
    for study in GRID:
        z = answers_by_column(it, study, "Z")
        for arm in SAMPLED_ARMS:
            pass
        cols = answers_by_column(it, study, "D")
        for col, c in cols.items():
            if not c["annotated"]:
                continue
            n = len(c["answers"]); cc = sum(1 for a in c["answers"] if a in c["gold"])
            rec = {"study": study, "source_column": col, "gold": "|".join(sorted(c["gold"])), "D_n": n, "D_c": cc,
                   "D_class": cls(cc, n), "D_acc": cc / n,
                   "Z_correct": z[col]["answers"][0] in c["gold"], "Z_answer": z[col]["answers"][0],
                   "vote3_acc": vv[(study, "D", col)].acc_vote3, "vote5_acc": vv[(study, "D", col)].acc_vote5}
            for arm in ("T", "A", "Qp", "Q"):
                a = answers_by_column(it, study, arm)
                if a:
                    na = len(a[col]["answers"]); ca = sum(1 for x in a[col]["answers"] if x in c["gold"])
                    rec[f"{arm}_acc"] = ca / na
                    rec[f"{arm}_class"] = cls(ca, na)
            m = mag.get((study, col))
            if m is not None:
                ans = parse_answers(m.answers)
                cm = sum(1 for x in ans if x in c["gold"])
                rec.update({"magneto_T0_correct": bool(m.T0_correct), "magneto_sampled_acc": cm / len(ans),
                            "magneto_sampled_class": cls(cm, len(ans))})
            rec["noLLM_bp_correct"] = bp.get((study, col)) in c["gold"]
            rows.append(rec)
    C = pd.DataFrame(rows)
    C.to_csv(T / "o5_classes_columns.csv", index=False)
    # error cells in D-sometimes columns
    err = (C.D_n - C.D_c)
    res["error_cells_total"] = int(err.sum())
    res["error_cells_in_sometimes"] = int(err[C.D_class == "sometimes"].sum())
    res["share_error_cells_in_sometimes"] = r4(err[C.D_class == "sometimes"].sum() / err.sum())
    res["D_class_counts"] = C.D_class.value_counts().to_dict()
    so = C[C.D_class == "sometimes"]
    res["Z_correct_on_sometimes"] = {"correct": int(so.Z_correct.sum()), "of": len(so), "share": r4(so.Z_correct.mean())}
    res["Z_on_always"] = {"correct": int(C[C.D_class == "always"].Z_correct.sum()), "of": int((C.D_class == "always").sum())}
    res["Z_on_never"] = {"correct": int(C[C.D_class == "never"].Z_correct.sum()), "of": int((C.D_class == "never").sum())}
    up = int((so.vote3_acc > so.D_acc + 1e-9).sum()); down = int((so.vote3_acc < so.D_acc - 1e-9).sum())
    res["vote3_on_sometimes"] = {"up": up, "down": down, "equal": len(so) - up - down,
                                 "mean_single": r4(so.D_acc.mean()), "mean_vote3": r4(so.vote3_acc.mean()),
                                 "mean_vote5": r4(so.vote5_acc.mean())}
    # equalized classes at m runs (expected counts over random m-subsets of each arm's runs)
    eq = {}
    for arm in SAMPLED_ARMS:
        recs = []
        for study in GRID:
            a = answers_by_column(it, study, arm)
            if not a:
                continue
            for col, c in a.items():
                if c["annotated"]:
                    n = len(c["answers"]); cc = sum(1 for x in c["answers"] if x in c["gold"])
                    recs.append((n, cc, study))
        if not recs:
            continue
        for m in (4, 6):
            if min(n for n, _, _ in recs) < m:
                continue
            al = sum(pass_hat_k(n, cc, m) for n, cc, _ in recs)
            nv = sum(1 - pass_at_k(n, cc, m) for n, cc, _ in recs)
            eq[f"{arm}_m{m}"] = {"studies": sorted({s for _, _, s in recs}), "columns": len(recs), "always": r4(al),
                                 "never": r4(nv), "sometimes": r4(len(recs) - al - nv)}
    res["equalized_classes"] = eq
    # migration tables from the arm-D class (16 runs)
    mig = {}
    for target in ("Z_correct", "magneto_T0_correct", "noLLM_bp_correct"):
        mig[target] = {k: {"correct": int(g[target].sum()), "of": len(g)} for k, g in C.groupby("D_class")}
    for arm in ("T", "A", "Qp", "Q", "magneto_sampled"):
        colname = f"{arm}_class"
        if colname in C:
            g = C.dropna(subset=[colname])
            mig[arm] = pd.crosstab(g.D_class, g[colname]).to_dict(orient="index")
    mig["vote3_bins"] = {k: {"p>=0.95": int((g.vote3_acc >= 0.95).sum()), "0.05<p<0.95": int(((g.vote3_acc > 0.05) & (g.vote3_acc < 0.95)).sum()),
                             "p<=0.05": int((g.vote3_acc <= 0.05).sum())} for k, g in C.groupby("D_class")}
    res["migration_from_D_class"] = mig
    res["sometimes_columns"] = [{"column": f"{r.study}|{r.source_column}", "D_acc": r4(r.D_acc), "vote3": r4(r.vote3_acc),
                                 "Z": bool(r.Z_correct), "magneto_T0": r.magneto_T0_correct if "magneto_T0_correct" in C else None}
                                for r in so.itertuples()]
    res["never_columns"] = [f"{r.study}|{r.source_column}" for r in C[C.D_class == "never"].itertuples()]
    R["O5"] = res


# ============================================================================================== O6 same view
def o6_same_view(sm, it, R, T):
    rows = pd.read_csv(E2OUT / "tool_rows.csv")
    rk = rows[rows.tool == "rank_schema_matches"]
    view = {}
    for (run, seq, col), g in rk.groupby(["run_id", "server_seq", "source_column"]):
        top = g.sort_values("rank_in_source").target.iloc[0]
        k = int(g.top_k.iloc[0]) if pd.notna(g.top_k.iloc[0]) else 10
        view.setdefault((run, col), set()).add((k, top if isinstance(top, str) else "NONE"))
    strata = pd.read_csv(E4 / "c1_columns.csv")
    stratum = {(r.study, r.source_column): r.stratum for r in strata.itertuples()}
    recs = []
    for study in GRID:
        for arm, kind in (("D", "B"), ("T", "all"), ("A", "all")):
            cols = answers_by_column(it, study, arm)
            pairs = grid_pairs(sm, study, arm, kind)
            init = {}
            for (r, c), x in it[(it.study == study) & (it.arm == arm)].set_index(["run_id", "source_column"]).initial_pred.items():
                init[(r, c)] = x
            for col, c in cols.items():
                amap = dict(zip(c["runs"], c["answers"]))
                for i, j in pairs:
                    vi, vj = view.get((i, col), set()), view.get((j, col), set())
                    mi, mj = init[(i, col)], init[(j, col)]
                    if mi != mj:
                        status = "magneto_first_differs"
                    elif vi == vj:
                        status = "same_view_not_reranked" if not vi else "same_view_reranked"
                    elif not vi or not vj:
                        status = "reranked_in_one_only"
                    else:
                        ki = {k for k, _ in vi}; kj = {k for k, _ in vj}
                        status = "same_k_other_top1" if (ki & kj and any((k, t) not in vj for k, t in vi if k in kj)) \
                            else "rerank_k_or_coverage_differs"
                    recs.append({"study": study, "arm": arm, "source_column": col,
                                 "stratum": stratum.get((study, col)), "status": status,
                                 "differ": amap[i] != amap[j]})
    S = pd.DataFrame(recs)
    S.to_csv(T / "o6_same_view_pairs.csv", index=False)
    S["same"] = S.status.str.startswith("same_view")
    res = {}
    for arm, g in S.groupby("arm"):
        tab = g.groupby("status").differ.agg(["mean", "size", "sum"]).reset_index()
        res[arm] = {
            "pairs_x_columns": len(g), "share_same_view": r4(g.same.mean()),
            "P_differ_same_view": r4(g[g.same].differ.mean()), "P_differ_view_differs": r4(g[~g.same].differ.mean()),
            "P_differ_overall": r4(g.differ.mean()),
            "share_of_disagreements_with_same_view": r4(g[g.same].differ.sum() / g.differ.sum()),
            "by_status": {r.status: {"P_differ": r4(r["mean"]), "n": int(r["size"]), "differ": int(r["sum"])} for _, r in tab.iterrows()},
            "hard": {"P_differ_same_view": r4(g[g.same & (g.stratum != "magneto_top1")].differ.mean()),
                     "n_same": int((g.same & (g.stratum != "magneto_top1")).sum()),
                     "P_differ_view_differs": r4(g[~g.same & (g.stratum != "magneto_top1")].differ.mean())},
            "easy": {"P_differ_same_view": r4(g[g.same & (g.stratum == "magneto_top1")].differ.mean()),
                     "n_same": int((g.same & (g.stratum == "magneto_top1")).sum())},
            "by_stratum": {s: {"P_differ_same_view": r4(gs[gs.same].differ.mean()), "n_same": int(gs.same.sum()),
                               "P_differ_view_differs": r4(gs[~gs.same].differ.mean()), "n_differs": int((~gs.same).sum())}
                           for s, gs in g.groupby("stratum")},
        }
        # counterfactual: if every column-pair had the same view, D would be the same-view rate per stratum,
        # weighted by the stratum's columns (keeps the column mix)
        w = g.groupby("stratum").size() / len(g)
        cf = sum(w[s] * (g[(g.stratum == s) & g.same].differ.mean() if (g[(g.stratum == s) & g.same].shape[0] > 0) else g[g.stratum == s].differ.mean())
                 for s in w.index)
        res[arm]["counterfactual_D_if_same_view"] = r4(cf)
        res[arm]["counterfactual_ratio"] = r4(cf / g.differ.mean())
        # post hoc, two procedure counterfactuals (assume tools at T=0, so equal requests give equal results):
        # (a) fixed K: pairs that reranked a column in both runs but with other k / other top-1 behave like pairs whose
        #     reranked views were identical (rate p_svr); pairs where only one run reranked, or Magneto differed, keep
        #     their rate. (b) every hard column (stratum not magneto_top1) is reranked the same way in every run: all hard
        #     pairs at p_svr; easy columns keep their rate.
        svr = g[g.status == "same_view_reranked"].differ.mean()
        to_svr = g.status.isin(["rerank_k_or_coverage_differs", "same_k_other_top1"])
        cf_a = (g[~to_svr].differ.sum() + to_svr.sum() * svr) / len(g)
        hard = g.stratum != "magneto_top1"
        cf_b = (g[~hard].differ.sum() + hard.sum() * svr) / len(g)
        res[arm]["p_differ_same_view_reranked"] = r4(svr)
        res[arm]["cf_fixed_k"] = {"D": r4(cf_a), "ratio": r4(cf_a / g.differ.mean())}
        res[arm]["cf_rerank_all_hard_same_way"] = {"D": r4(cf_b), "ratio": r4(cf_b / g.differ.mean())}
    R["O6"] = res


# ============================================================================================== O7 reuse
def run_time(run_id: str) -> str:
    return run_id.rsplit("-", 2)[-2]


def o7_reuse(sm, R, T):
    rr = pd.read_csv(E2OUT / "rerank_calls.csv")
    rr = rr[rr.run_id.isin(set(sm.run_id))]
    rr["when"] = rr.run_id.map(run_time)
    rows = []
    res = {}
    for study, g in rr.groupby("study"):
        seen_any, seen_same, seen_t0 = set(), set(), set()
        order = sorted(g.run_id.unique(), key=run_time)
        for idx, run in enumerate(order):
            x = g[g.run_id == run]
            ps = list(x.prompt_sha256)
            settings = list(zip(x.prompt_sha256, x.tool_temperature, x.tool_top_p))
            t0 = (x.tool_temperature == 0).to_numpy()
            n = len(ps)
            hit_any = sum(1 for p in ps if p in seen_any)
            hit_same = sum(1 for s in settings if s in seen_same)
            hit_t0 = sum(1 for p, z in zip(ps, t0) if z and p in seen_t0)
            lat_hit = float(x[[p in seen_any for p in ps]].latency_s.sum())
            new_prompts = len(set(ps) - seen_any)
            rows.append({"study": study, "order": idx + 1, "run_id": run, "arm": sm.set_index("run_id").at[run, "arm"],
                         "calls": n, "t0_calls": int(t0.sum()), "seen_prompt_any_setting": hit_any,
                         "seen_same_setting": hit_same, "t0_exact_reusable": hit_t0, "new_distinct_prompts": new_prompts,
                         "latency_s": float(x.latency_s.sum()), "latency_seen_s": lat_hit})
            seen_any |= set(ps); seen_same |= set(settings); seen_t0 |= {p for p, z in zip(ps, t0) if z}
    U = pd.DataFrame(rows)
    U.to_csv(T / "o7_reuse_by_run.csv", index=False)
    for study, g in U.groupby("study"):
        later = g[g.order > 1]
        gs = g.sort_values("order").reset_index(drop=True)
        cuts = np.array_split(np.arange(len(gs)), 3)
        thirds = [gs.iloc[c] for c in cuts]
        res[study] = {"runs": len(g), "calls": int(g.calls.sum()), "distinct_prompts": int(g.new_distinct_prompts.sum()),
                      "share_calls_prompt_seen_before": r4(g.seen_prompt_any_setting.sum() / g.calls.sum()),
                      "median_run_share_seen_later_runs": r4((later.seen_prompt_any_setting / later.calls).median()),
                      "share_calls_same_setting_seen": r4(g.seen_same_setting.sum() / g.calls.sum()),
                      "t0_calls": int(g.t0_calls.sum()), "t0_exact_reusable": int(g.t0_exact_reusable.sum()),
                      "share_latency_seen": r4(g.latency_seen_s.sum() / g.latency_s.sum()),
                      "new_prompts_per_run_first_third": r4(thirds[0].new_distinct_prompts.mean()),
                      "new_prompts_per_run_last_third": r4(thirds[-1].new_distinct_prompts.mean())}
    # app-default arm D only, in run order within the arm
    dres = {}
    for study in GRID:
        g = rr[(rr.study == study) & rr.run_id.isin(set(sm[(sm.arm == "D") & (sm.study == study)].run_id))]
        seen = set(); per = []
        for run in sorted(g.run_id.unique(), key=run_time):
            ps = list(g[g.run_id == run].prompt_sha256)
            per.append(sum(p in seen for p in ps) / len(ps)); seen |= set(ps)
        dres[study] = {"runs": len(per), "median_share_seen_after_first": r4(np.median(per[1:])), "distinct_prompts": len(seen),
                       "calls": len(g)}
    res["armD_only"] = dres
    R["O7"] = res


# ============================================================================================== O8 candidate width
def o8_width(R, T, gold):
    ps = pd.read_csv(PRESCREEN / "prescreen.csv")
    ps = ps[ps.row_order == 0]
    recs = []
    for r in ps.itertuples(index=False):
        g = gold.get((r.study, r.source_column))
        if not g:
            continue
        cand = json.loads(r.candidates)
        pos = next((i + 1 for i, c in enumerate(cand) if c in g), None)
        recs.append({"study": r.study, "source_column": r.source_column, "k": int(r.k), "gold_in": pos is not None,
                     "gold_pos": pos, "retrieval_top1_correct": cand[0] in g if cand else False})
    W = pd.DataFrame(recs)
    W.to_csv(T / "o8_recall_at_k.csv", index=False)
    res = {"columns": int(W[W.k == 2].shape[0]),
           "recall_at": {int(k): r4(g.gold_in.mean()) for k, g in W.groupby("k")},
           "gold_in_count": {int(k): int(g.gold_in.sum()) for k, g in W.groupby("k")},
           "retrieval_top1_acc": r4(W[W.k == 2].retrieval_top1_correct.mean()),
           "retrieval_top1_correct": int(W[W.k == 2].retrieval_top1_correct.sum())}
    base = pd.read_csv(PRESCREEN / "baseline_ft_bp.csv")
    bpc = [t in gold[(s, c)] for s, c, t in zip(base.study, base.source_column, base.target) if (s, c) in gold]
    res["bp_baseline_acc"] = r4(np.mean(bpc)); res["bp_baseline_correct"] = int(sum(bpc)); res["bp_columns"] = len(bpc)
    # by study, recall at k for the three grid studies
    res["recall_by_study"] = {s: {int(k): r4(gg.gold_in.mean()) for k, gg in g.groupby("k")} for s, g in W.groupby("study")}
    # E4 rank calls at T=0 with k >= 8: is the reranker's top-1 gold when gold is listed?
    rr = pd.read_csv(E2OUT / "rerank_calls.csv")
    x = rr[(rr.tool == "rank_schema_matches") & (rr.tool_temperature == 0) & (rr.top_k >= 8)].copy()
    x["gold"] = [gold.get((s, c)) for s, c in zip(x.study, x.source_column)]
    x = x[x.gold.notna()]
    x["gold_listed"] = [bool(set(json.loads(c)) & g) for c, g in zip(x.candidates, x.gold)]
    x["top1_gold"] = [isinstance(t, str) and t in g for t, g in zip(x.top1, x.gold)]
    y = x[x.gold_listed]
    yd = y.drop_duplicates("prompt_sha256")
    res["rank_t0_k_ge_8"] = {"cases": len(y), "top1_gold": int(y.top1_gold.sum()), "share": r4(y.top1_gold.mean()),
                             "distinct_prompts": len(yd), "distinct_top1_gold": int(yd.top1_gold.sum()),
                             "distinct_share": r4(yd.top1_gold.mean()),
                             "distinct_columns": int(yd[["study", "source_column"]].drop_duplicates().shape[0]),
                             "misses": sorted({f"{s}|{c}" for s, c, t in zip(yd.study, yd.source_column, yd.top1_gold) if not t})}
    # sampled (T=1) rank calls with k >= 8, for comparison
    xs = rr[(rr.tool == "rank_schema_matches") & (rr.tool_temperature > 0) & (rr.top_k >= 8)].copy()
    xs["gold"] = [gold.get((s, c)) for s, c in zip(xs.study, xs.source_column)]
    xs = xs[xs.gold.notna()]
    xs["gold_listed"] = [bool(set(json.loads(c)) & g) for c, g in zip(xs.candidates, xs.gold)]
    xs["top1_gold"] = [isinstance(t, str) and t in g for t, g in zip(xs.top1, xs.gold)]
    ys = xs[xs.gold_listed]
    res["rank_sampled_k_ge_8"] = {"cases": len(ys), "share": r4(ys.top1_gold.mean())}
    R["O8"] = res


# ============================================================================================== O10 canonical order
def permute_rows(raw: bytes, seed: int) -> bytes:
    """Copy of experiments/e3_agent/run_agent.py:permute_rows (commit 5cfbc73)."""
    lines = raw.splitlines(keepends=True)
    n_rows = sum(1 for _ in csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
    if n_rows != len(lines):
        raise SystemExit("multi-line fields")
    header, recs = lines[0], lines[1:]
    eol = b"\r\n" if header.endswith(b"\r\n") else b"\r" if header.endswith(b"\r") else b"\n"
    trailing = raw.endswith((b"\n", b"\r"))
    if recs and not trailing:
        recs[-1] += eol
    order = list(range(len(recs)))
    random.Random(seed).shuffle(order)
    out = header + b"".join(recs[i] for i in order)
    return out if trailing or not recs else out[: -len(eol)]


def canonical(raw: bytes) -> bytes:
    lines = raw.splitlines(keepends=True)
    header, recs = lines[0], lines[1:]
    eol = b"\r\n" if header.endswith(b"\r\n") else b"\n"
    recs = [r if r.endswith((b"\n", b"\r")) else r + eol for r in recs]
    return header + b"".join(sorted(recs))


def o10_canonical(sm, R):
    res = {}
    dirs = {"clark": "clark", "mcdermott": "mcdermott", "wang": "wang"}
    sorted_already = {}
    for d in sorted((DATA / "GDC_new").iterdir()):
        f = d / "source.csv"
        if f.exists():
            raw = f.read_bytes()
            sorted_already[d.name] = canonical(raw) == raw
    R["O10_source_already_sorted"] = sorted_already
    for study in GRID:
        raw = (DATA / "GDC_new" / dirs[study] / "source.csv").read_bytes()
        sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
        prow = sm[(sm.study == study) & (sm.arm == "P-row")]
        logged = {int(r.row_order): r.input_sha256 for r in prow.itertuples()}
        rebuilt = {k: sha(permute_rows(raw, k)) for k in (1, 2, 3)}
        canon = {k: sha(canonical(permute_rows(raw, k))) for k in (1, 2, 3)}
        res[study] = {"rebuilt_matches_logged": all(rebuilt[k] == logged.get(k) for k in (1, 2, 3)),
                      "canonical_identical": len(set(canon.values()) | {sha(canonical(raw))}) == 1,
                      "canonical_differs_from_original": sha(canonical(raw)) != sha(raw)}
    R["O10"] = res


# ============================================================================================== O11 E1 synthetic agent
def o11_e1(R, T, gold):
    s3 = pd.read_csv(E1S3 / "stage3_columns.csv")
    recs = []
    for r in s3.itertuples(index=False):
        finals = json.loads(r.finals)
        ans = [a for a, n in finals for _ in range(n)]
        g = gold.get((r.study, r.column))
        ok = (lambda a: a in g) if g else (lambda a: a == "NONE")   # E1's closed-world rule for unannotated
        v = vote_column(ans, 3, None)
        c = Counter(ans); labels = sorted(c)
        from e6lib import vote_stats
        s = vote_stats(tuple(c[a] for a in labels), 3)
        acc_v = sum(p for a, p in zip(labels, s["p_vote"]) if ok(a))
        recs.append({"study": r.study, "column": r.column, "candidates": r.candidates, "n": len(ans),
                     "acc_single": sum(ok(a) for a in ans) / len(ans), "e1_accuracy": r.accuracy,
                     "acc_vote3": acc_v, "T0_correct": bool(r.correct_T0), "D_single": pair_D(ans), "tie3": v["tie"]})
    E = pd.DataFrame(recs)
    E.to_csv(T / "o11_e1_stage3_votes.csv", index=False)
    R["O11"] = {"columns": len(E), "check_acc_matches_e1": bool(np.allclose(E.acc_single, E.e1_accuracy)),
                "acc_T0": r4(E.T0_correct.mean()), "acc_single": r4(E.acc_single.mean()), "acc_vote3": r4(E.acc_vote3.mean()),
                "D_single": r4(E.D_single.mean()), "columns_changed_by_vote": int((abs(E.acc_vote3 - E.acc_single) > 1e-9).sum())}


# ============================================================================================== O12 T=0 runs (post hoc)
def o12_t0(sm, it, R, T):
    """Exploratory, written after O1-O11 ran (no pre-registered prediction): the deterministic arm.
    (a) T=0 accuracy minus the mean sampled (arm D) accuracy, per annotated column, with a column bootstrap;
    (b) voting over T=0 runs that differ only in row order (Z + P-row1..3), i.e. permutation ensembling;
    (c) the single-run flags on T=0 runs (Z and P-row), where the delivered answer is deterministic."""
    res = {}
    C = pd.read_csv(T / "o5_classes_columns.csv")
    keys = list(zip(C.study, C.source_column))
    res["Z_minus_D_acc"] = {"diff": r4((C.Z_correct.astype(float) - C.D_acc).mean()),
                            "ci": boot_mean_diff(dict(zip(keys, C.Z_correct.astype(float))), dict(zip(keys, C.D_acc)),
                                                 {k: k[0] for k in keys}),
                            "Z_correct": int(C.Z_correct.sum()), "D_mean_correct": r4(C.D_acc.sum()), "columns": len(C)}
    rer = reranked_columns(sm)
    mflag = pd.read_csv(E2OUT / "j_t0_match_flags.csv")
    mf = {(r.study, r.source_column): (bool(r.tie) or float(r.top1_score) <= 0.2) for r in mflag.itertuples()}
    perm = {}
    cells = []
    for study in GRID:
        runs_t0 = list(sm[(sm.study == study) & sm.arm.isin(["Z", "P-row"])].sort_values("run_id").run_id)
        z_id = sm[(sm.study == study) & (sm.arm == "Z")].sort_values("run_id").run_id.iloc[0]
        runs_t0 = [z_id] + [r for r in runs_t0 if r in set(sm[(sm.study == study) & (sm.arm == "P-row")].run_id)]
        g = it[(it.study == study) & it.run_id.isin(runs_t0)]
        recs = []
        for col, gg in g.groupby("source_column"):
            amap = dict(zip(gg.run_id, gg.pred))
            ans = [amap[r] for r in runs_t0]
            gold = gg.gold_set.iloc[0] if bool(gg.annotated.iloc[0]) else None
            v = vote_column(ans, 3, gold)
            recs.append({"column": col, "annotated": gold is not None, "D": pair_D(ans),
                         "acc_Z": (ans[0] in gold) if gold else None, "acc_single": v.get("acc_single"),
                         "acc_vote3": v.get("acc_vote")})
        P = pd.DataFrame(recs)
        a = P[P.annotated]
        perm[study] = {"runs": len(runs_t0), "D_all": r4(P.D.mean()), "D_annot": r4(a.D.mean()),
                       "acc_Z": r4(a.acc_Z.astype(float).mean()), "acc_single_mean": r4(a.acc_single.mean()),
                       "acc_vote3": r4(a.acc_vote3.mean()), "columns_changed": int((P.D > 0).sum())}
        for r in runs_t0:
            x = g[(g.run_id == r) & g.annotated.astype(bool)]
            for row in x.itertuples(index=False):
                cells.append({"study": study, "run": r, "is_Z": r == z_id, "column": row.source_column,
                              "wrong": not bool(row.correct), "f_reranked": row.source_column in rer.get(r, set()),
                              "f_changed": row.pred != row.initial_pred, "f_magneto_t0": mf[(study, row.source_column)]})
    res["permutation_vote"] = perm
    X = pd.DataFrame(cells)
    X.to_csv(T / "o12_t0_flag_cells.csv", index=False)
    for scope, g in (("Z_only", X[X.is_Z]), ("Z_and_Prow", X)):
        out = {"cells": len(g), "errors": int(g.wrong.sum())}
        for f in ("f_reranked", "f_changed", "f_magneto_t0"):
            x = g[f]; w = g.wrong
            out[f] = prf(int((x & w).sum()), int((x & ~w).sum()), int((~x & w).sum()), len(g))
        x = g.f_reranked | g.f_magneto_t0; w = g.wrong
        out["f_reranked_or_magneto_t0"] = prf(int((x & w).sum()), int((x & ~w).sum()), int((~x & w).sum()), len(g))
        res[scope] = out
    # does the agent ever change a column it did not rerank? (arm D)
    d = it[(it.arm == "D") & it.study.isin(GRID)]
    ch = d.pred != d.initial_pred
    rr_ = pd.Series([c in rer.get(r, set()) for r, c in zip(d.run_id, d.source_column)], index=d.index)
    res["armD_changed_without_rerank"] = {"changed": int(ch.sum()), "changed_not_reranked": int((ch & ~rr_).sum())}
    R["O12"] = res


# ============================================================================================== O13 tie-break (post hoc)
def top1_rule(scores: list, rule: str):
    """BDI-Kit's rule: the first maximum in the reranker's output order (stable sort, strict >). The content rule:
    among the maximal scores, the smallest target name (independent of the order the candidates were shown in)."""
    if not scores:
        return None
    m = max(s for _, s in scores)
    tied = [n for n, s in scores if s == m]
    return tied[0] if rule == "bdikit" else min(tied)


def o13_tiebreak(R, T, gold):
    """Exploratory (no pre-registered prediction): would a content-based tie-break remove T=0 row-order flips at the
    Magneto layer (E2 item 1b), and what does it do to T=0 accuracy on the 165 annotated columns?"""
    rc = pd.read_csv(E2RES / "e2_rerank_calls.csv")
    x = rc[(rc.item == "item1b") & (rc.model == M27)].copy()
    x["sc"] = [json.loads(s) if isinstance(s, str) else [] for s in x.scores]
    orig = {(r.study, r.source_column): r.sc for r in x[x.row_order.isna()].itertuples()}
    rows = []
    for r in x[x.row_order.notna()].itertuples():
        o = orig.get((r.study, r.source_column))
        if o is None:
            continue
        g = gold.get((r.study, r.source_column))
        b0, b1 = top1_rule(o, "bdikit"), top1_rule(r.sc, "bdikit")
        c0, c1 = top1_rule(o, "content"), top1_rule(r.sc, "content")
        rows.append({"study": r.study, "source_column": r.source_column, "row_order": int(r.row_order),
                     "same_candidate_set": {n for n, _ in o} == {n for n, _ in r.sc},
                     "bdikit_changed": b0 != b1, "content_changed": c0 != c1, "annotated": g is not None,
                     "bdikit_correct_orig": (b0 in g) if g else None, "bdikit_correct_perm": (b1 in g) if g else None,
                     "content_correct_orig": (c0 in g) if g else None, "content_correct_perm": (c1 in g) if g else None})
    X = pd.DataFrame(rows)
    X.to_csv(T / "o13_tiebreak_rowperm.csv", index=False)
    chk = pd.read_csv(E2RES / "e2_rowperm_item1b_top1.csv")
    res = {"pairs": len(X), "bdikit_changes": int(X.bdikit_changed.sum()), "e2_reported_changes": int(chk.top1_changed.sum()),
           "content_changes": int(X.content_changed.sum()),
           "same_set": {"pairs": int(X.same_candidate_set.sum()), "bdikit": int(X[X.same_candidate_set].bdikit_changed.sum()),
                        "content": int(X[X.same_candidate_set].content_changed.sum())},
           "new_candidate": {"pairs": int((~X.same_candidate_set).sum()), "bdikit": int(X[~X.same_candidate_set].bdikit_changed.sum()),
                             "content": int(X[~X.same_candidate_set].content_changed.sum())}}
    # T=0 accuracy under the content rule, 165 annotated columns (two candidates on the match path)
    tv = pd.read_csv(E2RES / "e2_ties_vs_flips.csv")
    tv = tv[(tv.model == M27) & tv.annotated.astype(bool)]
    ch, cur_ok, new_ok = 0, 0, 0
    for r in tv.itertuples(index=False):
        cand = json.loads(r.t0_candidates)
        g = gold[(r.study, r.source_column)]
        mc = pd.read_csv if False else None
        if bool(r.t0_tie):
            cur, new = cand[0], min(cand)
            ch += cur != new
            cur_ok += cur in g; new_ok += new in g
    res["t0_ties_annotated"] = {"ties": int(tv.t0_tie.astype(bool).sum()), "winner_changes": ch,
                                "correct_now": cur_ok, "correct_with_content_rule": new_ok}
    R["O13"] = res


# ============================================================================================== O14 M1 baselines
def o14_m1_baselines(R, T, gold):
    """Reference numbers for queue item M1 (T=0 agent on studies E4 never ran), from E2's T=0 Magneto outputs."""
    tv = pd.read_csv(E2RES / "e2_ties_vs_flips.csv")
    tv = tv[(tv.model == M27) & tv.annotated.astype(bool)]
    mc = pd.read_csv(E2RES / "e2_magneto_columns.csv")
    mc = mc[(mc.model == M27) & mc.annotated.astype(bool)].set_index(["study", "source_column"])
    base = pd.read_csv(PRESCREEN / "baseline_ft_bp.csv").set_index(["study", "source_column"]).target
    res = {}
    groups = {"M1_five": ("cao", "vasaikar", "krug", "gillette", "satpathy"), "dou": ("dou",),
              "grid3": GRID, "huang": ("huang",)}
    for name, studies in groups.items():
        g = tv[tv.study.isin(studies)]
        flag = g.t0_tie.astype(bool) | (g.t0_top1_score <= 0.2)
        t0ok = [bool(mc.at[(s, c), "T0_correct"]) for s, c in zip(g.study, g.source_column)]
        bp = [base.get((s, c)) in gold[(s, c)] for s, c in zip(g.study, g.source_column)]
        top2 = [bool(set(json.loads(x)) & gold[(s, c)]) for s, c, x in zip(g.study, g.source_column, g.t0_candidates)]
        t0ok_s = pd.Series(t0ok, index=g.index)
        res[name] = {"annotated": len(g), "magneto_t0_correct": int(sum(t0ok)), "noLLM_correct": int(sum(bp)),
                     "gold_in_top2": int(sum(top2)), "magneto_flagged": int(flag.sum()),
                     "magneto_flagged_wrong": int((flag & ~t0ok_s).sum()), "magneto_wrong": int((~t0ok_s).sum())}
    R["O14"] = res


# ============================================================================================== O15 E7 status label
E7ROWS = DOCS / "e7_analysis_2026-11-16" / "out" / "rows_sm.csv"


def o15_e7_status(R, T):
    """Post hoc: E7's flag (the final table's status label is not OK) on the same 768 arm-D annotated column-runs
    as O4, next to the 'agent reranked' flag, and their overlap. Skipped when E7's table is absent."""
    f = T / "o4_flag_cells.csv"
    if not E7ROWS.exists() or not f.exists():
        R["O15"] = {"skipped": "E7 rows_sm.csv not found"}
        return
    d = pd.read_csv(f)
    e7 = pd.read_csv(E7ROWS)
    st = {(r.run_id, r.src): r.status_class for r in e7.itertuples(index=False)}
    d["status"] = [st.get((r, c)) for r, c in zip(d.run_id, d.source_column)]
    d["f_status"] = d.status.notna() & (d.status != "ok")
    res = {"cells": len(d), "cells_without_e7_row": int(d.status.isna().sum())}
    w = d.wrong.astype(bool)
    for name, x in (("f_status_not_ok", d.f_status), ("f_reranked", d.f_reranked.astype(bool)),
                    ("f_status_and_reranked", d.f_status & d.f_reranked.astype(bool)),
                    ("f_status_or_reranked", d.f_status | d.f_reranked.astype(bool))):
        res[name] = prf(int((x & w).sum()), int((x & ~w).sum()), int((~x & w).sum()), len(d))
    x, y = d.f_status, d.f_reranked.astype(bool)
    res["overlap"] = {"status_flagged": int(x.sum()), "reranked_flagged": int(y.sum()), "both": int((x & y).sum()),
                      "status_not_reranked": int((x & ~y).sum()), "reranked_not_status": int((~x & y).sum())}
    R["O15"] = res


# ============================================================================================== O9 frontier
def o9_frontier(sm, it, R, T):
    """Accuracy (annotated) and disagreement for every configuration on the three grid studies (clark-only arms flagged)."""
    rows = []
    V = pd.read_csv(T / "o1_agent_vote_columns.csv")
    M = pd.read_csv(T / "o2_magneto_vote_columns.csv")
    C = pd.read_csv(T / "o5_classes_columns.csv")
    wall = sm.groupby(["study", "arm"]).wall_s.median() / 60
    for scope, studies in (("pooled3", GRID), ("clark", ("clark",)), ("mcdermott", ("mcdermott",)), ("wang", ("wang",))):
        g = V[V.study.isin(studies)]
        for arm in SAMPLED_ARMS:
            ga = g[g.arm == arm]
            if ga.study.nunique() < len(studies):
                continue
            a = ga[ga.annotated]
            rows.append({"scope": scope, "config": f"agent {arm}", "acc": r4(a.acc_single.mean()), "D_all": r4(ga.D_single.mean()),
                         "D_annot": r4(a.D_single.mean()), "minutes_per_run": r4(np.mean([wall[(s, arm)] for s in studies]))})
            if arm == "D":
                rows.append({"scope": scope, "config": "agent D vote-of-3", "acc": r4(a.acc_vote3.mean()), "D_all": r4(ga.D_vote3.mean()),
                             "D_annot": r4(a.D_vote3.mean()), "minutes_per_run": r4(3 * np.mean([wall[(s, arm)] for s in studies]))})
                rows.append({"scope": scope, "config": "agent D vote-of-5", "acc": r4(a.acc_vote5.mean()), "D_all": r4(ga.D_vote5.mean()),
                             "D_annot": r4(a.D_vote5.mean()), "minutes_per_run": r4(5 * np.mean([wall[(s, arm)] for s in studies]))})
        cz = C[C.study.isin(studies)]
        rows.append({"scope": scope, "config": "agent T=0 (Z)", "acc": r4(cz.Z_correct.mean()), "D_all": 0.0, "D_annot": 0.0,
                     "minutes_per_run": r4(np.mean([wall[(s, "Z")] for s in studies]))})
        mg = M[M.study.isin(studies)]
        rows.append({"scope": scope, "config": "Magneto T=0", "acc": r4(mg.T0_correct.mean()), "D_all": None, "D_annot": 0.0,
                     "minutes_per_run": None})
        rows.append({"scope": scope, "config": "Magneto sampled", "acc": r4(mg.acc_single.mean()), "D_all": None,
                     "D_annot": r4(mg.D_single.mean()), "minutes_per_run": None})
        rows.append({"scope": scope, "config": "Magneto vote-of-3", "acc": r4(mg.acc_vote3.mean()), "D_all": None,
                     "D_annot": r4(mg.D_vote3.mean()), "minutes_per_run": None})
        rows.append({"scope": scope, "config": "no-LLM Magneto (ft_bp)", "acc": r4(cz.noLLM_bp_correct.mean()), "D_all": None,
                     "D_annot": 0.0, "minutes_per_run": None})
    F = pd.DataFrame(rows)
    F.to_csv(T / "o9_frontier.csv", index=False)
    R["O9"] = F.to_dict(orient="records")


# ============================================================================================== predictions
def judge(R):
    P = {}
    o1 = R["O1"]["pooled_armD"]
    P["P1a"] = {"observed": o1["ratio_vote3"], "held": 0.45 <= o1["ratio_vote3"] <= 0.80}
    P["P1b"] = {"observed": o1["acc_gain_vote3"], "held": -0.01 <= o1["acc_gain_vote3"] <= 0.03}
    P["P1c"] = {"observed": o1["tie3"], "held": o1["tie3"] <= 0.05}
    P["P1d"] = {"observed": o1["ratio_vote5"], "held": o1["ratio_vote5"] <= 0.60}
    cl = {r["arm"]: r for r in R["O1"]["by_study_arm"] if r["study"] == "clark"}
    obs = {a: (cl[a]["D_vote3"], cl[a]["D_single"]) for a in ("T", "A", "Qp", "Q")}
    P["P1e"] = {"observed": obs, "held": all(v < s for v, s in obs.values())}
    o2 = R["O2"]
    P["P2a"] = {"observed": o2["acc_vote3_minus_T0"], "held": abs(o2["acc_vote3_minus_T0"]) <= 0.02}
    ratio = o2["grid8"]["ratio"]
    P["P2b"] = {"observed": {"grid8_exact": ratio, "all165_plugin": o2["plugin_ratio"]}, "held": ratio is not None and ratio <= 0.6,
                "note": "exact disjoint-triple estimate needs >= 6 seeds, so the verdict uses the 48 grid columns (8 seeds)"}
    P["P2c"] = {"observed": {"T0_is_a_mode": o2["T0_is_a_mode"], "T0_is_unique_mode": o2["T0_is_unique_mode"]},
                "held": o2["T0_is_a_mode"] >= 0.90, "note": "verdict on 'T=0 top-1 is among the most frequent answers'"}
    o3 = R["O3"]["B"]
    P["P3a"] = {"observed": o3["annotated"]["share_gold_gold"], "held": 0.25 <= o3["annotated"]["share_gold_gold"] <= 0.40,
                "note": "pairs differing in both seeds (E4's D_B pairs); all-pairs value in O3.all"}
    P["P3b"] = {"observed": o3["annotated"]["correctness_over_raw"], "held": o3["annotated"]["correctness_over_raw"] <= 0.6}
    P["P3c"] = {"observed": o3["all_columns"]["ratio_1n_over_raw"], "held": 0.75 <= o3["all_columns"]["ratio_1n_over_raw"] <= 0.92}
    o4 = R["O4"]
    t2 = o4["two_run"]["pooled"]
    P["P4a"] = {"observed": t2, "held": 0.10 <= t2["flag_rate"] <= 0.20 and 0.35 <= t2["precision"] <= 0.55 and 0.25 <= t2["recall"] <= 0.45}
    t3 = o4["three_run_vote_delivered"]
    P["P4b"] = {"observed": t3, "held": t3["recall"] >= t2["recall"] + 0.05 and t3["precision"] >= 0.25}
    fr = o4["f_reranked"]
    P["P4c"] = {"observed": fr, "held": fr["recall"] >= 0.6 and fr["precision"] <= 0.40}
    fc = o4["f_changed"]
    P["P4d"] = {"observed": fc, "held": 0.30 <= fc["precision"] <= 0.50 and 0.20 <= fc["recall"] <= 0.40}
    fm = o4["f_magneto_t0"]
    P["P4e"] = {"observed": fm, "held": fm["recall"] <= 0.45 and fm["precision"] >= 0.30}
    a4 = o4["auc_gap_agent_instability"]["auc"]
    P["P4f"] = {"observed": a4, "held": 0.55 <= a4 <= 0.80}
    o5 = R["O5"]
    P["P5a"] = {"observed": o5["share_error_cells_in_sometimes"], "held": 0.65 <= o5["share_error_cells_in_sometimes"] <= 0.85}
    P["P5b"] = {"observed": o5["Z_correct_on_sometimes"], "held": o5["Z_correct_on_sometimes"]["share"] >= 0.5}
    P["P5c"] = {"observed": o5["vote3_on_sometimes"], "held": o5["vote3_on_sometimes"]["up"] > o5["vote3_on_sometimes"]["down"]}
    o6 = R["O6"]["D"]
    P["P6a"] = {"observed": {"same": o6["P_differ_same_view"], "differs": o6["P_differ_view_differs"]},
                "held": o6["P_differ_same_view"] <= 0.12 and o6["P_differ_view_differs"] >= 0.30}
    P["P6b"] = {"observed": o6["share_same_view"], "held": o6["share_same_view"] >= 0.60}
    P["P6c"] = {"observed": o6["hard"]["P_differ_same_view"], "held": o6["hard"]["P_differ_same_view"] <= 0.25}
    o7 = R["O7"]
    med = {s: o7[s]["median_run_share_seen_later_runs"] for s in GRID}
    P["P7a"] = {"observed": med, "held": all(v >= 0.5 for v in med.values())}
    dec = {s: (o7[s]["new_prompts_per_run_first_third"], o7[s]["new_prompts_per_run_last_third"]) for s in GRID}
    P["P7b"] = {"observed": dec, "held": all(b < a for a, b in dec.values())}
    o8 = R["O8"]
    P["P8a"] = {"observed": o8["recall_at"], "held": 0.88 <= o8["recall_at"][10] <= 0.95 and 0.92 <= o8["recall_at"][20] <= 0.98}
    P["P8b"] = {"observed": {"cases": o8["rank_t0_k_ge_8"]["share"], "distinct_prompts": o8["rank_t0_k_ge_8"]["distinct_share"]},
                "held": o8["rank_t0_k_ge_8"]["share"] >= 0.75 and o8["rank_t0_k_ge_8"]["distinct_share"] >= 0.75}
    P["P8c"] = {"observed": o8["retrieval_top1_acc"], "held": o8["retrieval_top1_acc"] <= 0.679}
    f = {r["config"]: r for r in R["O9"] if r["scope"] == "pooled3"}
    P["P9a"] = {"observed": {"vote3": f["agent D vote-of-3"]["acc"], "Z": f["agent T=0 (Z)"]["acc"]},
                "held": f["agent D vote-of-3"]["acc"] >= f["agent T=0 (Z)"]["acc"] - 0.02}
    o10 = R["O10"]
    P["P10a"] = {"observed": o10, "held": all(v["canonical_identical"] for v in o10.values())}
    R["P"] = P
    R["P_summary"] = {k: ("held" if v["held"] else "not held") for k, v in P.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "out")
    a = ap.parse_args(argv)
    T = a.out
    T.mkdir(parents=True, exist_ok=True)
    R = {"predictions_sha256": hashlib.sha256((HERE / "PREDICTIONS.md").read_bytes()).hexdigest()}
    gold = gold_sets()
    sm, it = load_e4()
    # self-check: E4's correct column equals membership in the pipe-separated gold
    ann = it[it.annotated.astype(bool)]
    R["check_e4_correct_equals_gold_membership"] = bool(all((p in g) == bool(c) for p, g, c in zip(ann.pred, ann.gold_set, ann.correct)))
    R["runs"] = sm.groupby(["study", "arm"]).size().reset_index().rename(columns={0: "n"}).to_dict(orient="records")
    o1_agent_votes(sm, it, R, T)
    M = o2_magneto_votes(R, T, gold)
    o3_one_to_n(sm, it, R, T)
    o4_flags(sm, it, R, T)
    o5_classes(sm, it, R, T, M)
    o6_same_view(sm, it, R, T)
    o7_reuse(sm, R, T)
    o8_width(R, T, gold)
    o10_canonical(sm, R)
    o11_e1(R, T, gold)
    o9_frontier(sm, it, R, T)
    o12_t0(sm, it, R, T)
    o13_tiebreak(R, T, gold)
    o14_m1_baselines(R, T, gold)
    o15_e7_status(R, T)
    judge(R)
    (T / "e6_results.json").write_text(json.dumps(R, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
    print(json.dumps(R["P_summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
