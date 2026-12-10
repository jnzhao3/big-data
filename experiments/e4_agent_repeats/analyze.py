"""Stage-1 analysis of E4 (design doc §13): validity checks, C1 stability, C2 variance decomposition, C3 strata,
divergence and corrections, C4 perturbations, the stage-2 rules (§9.4) and the pre-registered predictions (§12).

    python -s experiments/e4_agent_repeats/analyze.py --in ~/hbench_raw/e4_analysis [--out DIR] [--n-boot 2000]

Reads the tables of collect.py and writes under --out (default: --in):
    c1_stability.csv      study x arm: accuracy, pairwise disagreement, kappa, unstable columns, pass@k / pass^k
    c1_columns.csv        study x column: gold, stratum, the T=0 answer and each arm's answers (strip-plot data)
    c2_decomposition.csv  D_B, D_A, D_T, their components and ratios, the greedy arms; two bootstrap intervals
    c2_catanova.csv       CATANOVA sums of squares and variance components on complete grids
    c3_strata.csv         change rates by candidate status, with permutation tests
    c3_e1.csv             clark columns: E1 stage 3 change rate against E4's
    c3_pairs.csv          every pair of grid runs: identical trajectory or mapping, first divergence and its type
    c3_divergence.csv     the pairs summarized by study and pair type
    c3_corrections.csv    what the agent changed in Magneto's initial mapping, by study and arm
    c4_perturbations.csv  each T=0 perturbation against the study's T=0 reference
    analysis.json         everything above that is not a table, including checks, rules and predictions
    report.md             a readable summary
Partial data works: a statistic that needs runs not done yet is left empty and its rule or prediction "pending".
Runs with engine faults (doc §11.2) are left out; agent failures stay in as data.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import decompose as dc  # noqa: E402
from hbench.stability import pairwise_disagreement, pass_at_k, pass_hat_k, stability_report  # noqa: E402

E1_COLUMNS = REPO / "experiments" / "e1_noise_floor" / "results" / "stage3_27b" / "stage3_columns.csv"
E1_UNSTABLE = ("Tumor/Normal", "Tumor_Site_Other", "Case_ID")      # doc §12 P4
STUDY_ORDER = ("clark", "mcdermott", "huang", "wang")
Z_ARMS = ("Z1", "Z", "Z2")
GROUPS = {"Z": Z_ARMS, "D": ("D",), "T": ("T",), "A": ("A",), "Qp": ("Qp",), "Q": ("Q",)}
RUN_ARMS = ("T", "A", "Qp", "Q")                                   # exchangeable runs of one condition (dc.Runs)
# C2 statistic of each RUN_ARM; every pair of its runs differs in both seeds (Qp, Q: diagonal seeds k = k)
# or in the one sampled side (T: tools, A: agent), so each is compared with the grid's D_B
ARM_STAT = {"T": "D_agent_greedy", "A": "D_tool_greedy", "Qp": "D_Qp", "Q": "D_Q"}
FRAGILE_FROM = ("P-row", "P-prompt")                               # doc §9.5: columns any T=0 perturbation moved
HARD = ("unannotated", "not_in_candidates")                       # doc §12 P4: no gold, or gold not offered
EASY = ("magneto_top1",)
UNKNOWN_STRATA = ("no_reference",)                                 # no T=0 reference run yet
KS = (1, 2, 3, 4)
MAIN_STUDIES = ("clark", "mcdermott", "wang")                      # the grid studies after the swap (doc §9.1)
# Arguments the agent may spell out or leave to BDI-Kit's defaults (bdikit/mcp_server.py, 0.11.0); calls that
# differ only there are the same call.
DEFAULT_ARGS = {"match_schema": {"target_dataset_path": "gdc", "method": "magneto_ft_llm", "method_args": {}},
                "rank_schema_matches": {"target_dataset_path": "gdc", "attributes": None, "top_k": 10,
                                        "method": "magneto_ft_llm", "method_args": {}}}


# ------------------------------------------------------------------ loading

def _bool(x):
    if x is None or (isinstance(x, float) and math.isnan(x)) or x == "":
        return None
    return x if isinstance(x, bool) else str(x) == "True"


def load(inp: Path, drop_flagged: str | None = None):
    """drop_flagged: also exclude valid runs whose flags contain this text (sensitivity versions)."""
    runs = pd.read_csv(inp / "runs.csv", keep_default_na=False, na_values=[""])
    runs["valid"] = runs["valid"].map(_bool)
    if drop_flagged:
        hit = runs["flags"].fillna("").astype(str).str.contains(drop_flagged, regex=False) & (runs.valid == True)  # noqa: E712
        runs.loc[hit, "valid"] = False
        runs["engine_faults"] = runs["engine_faults"].astype(object)
        runs.loc[hit, "engine_faults"] = "dropped for sensitivity: " + runs.loc[hit, "flags"].astype(str)
    for c in ("a", "t", "k"):
        runs[c] = pd.to_numeric(runs[c], errors="coerce").astype("Int64")
    excluded = runs[runs.valid != True]  # noqa: E712
    runs = runs[runs.valid == True].copy()  # noqa: E712
    items = pd.read_csv(inp / "items.csv", keep_default_na=False, na_values=[""])
    for c in ("annotated", "correct", "initial_correct"):
        items[c] = items[c].map(_bool)
    items = items[items.run_id.isin(runs.run_id)]
    trajs = {}
    for line in (inp / "trajectories.jsonl").read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            trajs[t["run_id"]] = t
    try:
        ranks = pd.read_csv(inp / "rank_candidates.csv", keep_default_na=False, na_values=[""])
    except pd.errors.EmptyDataError:
        ranks = pd.DataFrame(columns=["run_id", "study", "tool_temperature", "source_column", "target"])
    return runs, excluded, items, trajs, ranks


def split_tasks(runs):
    """(schema-matching runs, value-matching runs). Tables collected before stage 2 have no task column: all SM."""
    task = runs["task"].fillna("sm") if "task" in runs else pd.Series("sm", index=runs.index)
    return runs[task != "vm_pairs"], runs[task == "vm_pairs"]


def load_vm_items(inp: Path, run_ids) -> pd.DataFrame:
    f = inp / "vm_items.csv"
    try:
        vm = pd.read_csv(f, keep_default_na=False, na_values=[""]) if f.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        vm = pd.DataFrame()
    if not len(vm):
        return pd.DataFrame(columns=["run_id", "item_id", "pred", "correct", "attempted", "in_task", "category"])
    for c in ("correct", "attempted", "in_task"):
        vm[c] = vm[c].map(_bool)
    return vm[vm.run_id.isin(run_ids)]


def studies(runs) -> list[str]:
    return sorted(runs.study.unique(), key=lambda s: (STUDY_ORDER.index(s) if s in STUDY_ORDER else 9, s))


def zref(runs, study):
    """The study's T=0 reference run: Z1, else Z, else Z2."""
    for arm in Z_ARMS:
        r = runs[(runs.study == study) & (runs.arm == arm)]
        if len(r):
            return r.iloc[0]
    return None


def matrix(items, run_ids, field="pred") -> pd.DataFrame:
    """runs x source columns (sorted), in the order of run_ids."""
    sub = items[items.run_id.isin(run_ids)]
    piv = sub.pivot(index="run_id", columns="source_column", values=field)
    return piv.loc[list(run_ids), sorted(piv.columns)]


def golds(items, study) -> dict:
    g = items[items.study == study].drop_duplicates("source_column")
    return {r.source_column: (set(r.gold.split("|")) if isinstance(r.gold, str) and r.gold else None)
            for r in g.itertuples()}


def canon_call(name: str, args_json: str) -> str:
    """A tool call without the arguments that equal BDI-Kit's defaults."""
    args = json.loads(args_json) if args_json else {}
    if isinstance(args, dict):
        dflt = DEFAULT_ARGS.get(name, {})
        args = {k: v for k, v in args.items() if not (k in dflt and dflt[k] == v)}
    return json.dumps([name, args], sort_keys=True)


def step_calls(step: dict) -> list[str]:
    return [canon_call(n, a) for n, a in step["calls"]]


def traj_sig(t: dict) -> str:
    """Identical trajectory: the same tool calls at every agent step and the same tool results."""
    return json.dumps([[step_calls(s) for s in t["steps"]], [r["result_sha"] for r in t["tool_results"]]])


def _f(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


# ------------------------------------------------------------------ C1

def c1(runs, items, trajs):
    rows, col_rows = [], []
    for study in studies(runs):
        z = zref(runs, study)
        zpred = matrix(items, [z.run_id]).iloc[0] if z is not None else None
        gold = golds(items, study)
        per_col = {}
        for group, arms in GROUPS.items():
            g = runs[(runs.study == study) & runs.arm.isin(arms)].sort_values("step")
            if not len(g):
                continue
            ids = list(g.run_id)
            lab = matrix(items, ids)
            corr = matrix(items, ids, "correct")
            ann = [c for c in lab.columns if gold.get(c)]
            acc = g.top1_correct.astype(float)
            row = {"study": study, "arm": group, "n_runs": len(g), "n_columns": lab.shape[1], "n_annotated": len(ann),
                   "outcomes": json.dumps(dict(Counter(g.outcome))), "top1_mean": acc.mean(),
                   "top1_sd": acc.std(ddof=1) if len(g) > 1 else None, "top1_min": acc.min(), "top1_max": acc.max(),
                   "unannotated_claims_mean": g.unannotated_claims.astype(float).mean()}
            if zpred is not None and group != "Z":
                row["top1_mean_minus_Z"] = acc.mean() - float(z.top1_correct)
            if len(g) > 1:
                long = items[items.run_id.isin(ids)][["run_id", "source_column", "pred", "correct"]].rename(
                    columns={"source_column": "item_id"})
                rep = stability_report(long)
                off_diag = ~np.eye(len(ids), dtype=bool)
                d_col = dc.per_column(dc.disagreement_tensor(lab.values), off_diag)
                init = matrix(items, ids, "initial_pred")                # Magneto's first output in each run
                d_init = dc.per_column(dc.disagreement_tensor(init.values), off_diag)
                row.update(D_all=float(d_col.mean()), D_initial=float(d_init.mean()),
                           fleiss_kappa=rep.get("fleiss_kappa_pred"),
                           columns_changed=int((lab.nunique() > 1).sum()),
                           always_correct=rep.get("always_correct"), sometimes_correct=rep.get("sometimes_correct"),
                           never_correct=rep.get("never_correct"))
                pairs = list(combinations(range(len(ids)), 2))
                row["identical_mapping_pairs"] = float(np.mean([(lab.iloc[i] == lab.iloc[j]).all() for i, j in pairs]))
                sig = [traj_sig(trajs[r]) for r in ids]
                row["identical_trajectory_pairs"] = float(np.mean([sig[i] == sig[j] for i, j in pairs]))
                if group == "D":
                    grid = dc.Grid(lab.values, g.a.astype(int).values, g.t.astype(int).values)
                    by_type = grid.per_column()
                    row["D_B"] = float(np.mean(by_type["B"])) if not np.isnan(by_type["B"]).all() else None
                    c = corr[ann].astype(bool).values
                    for k in KS:
                        pa, ph, n_sets = dc.transversal_pass(c, g.a.astype(int).values, g.t.astype(int).values, k)
                        if n_sets:
                            row[f"pass@{k}"], row[f"pass^{k}"] = float(np.mean(pa)), float(np.mean(ph))
                elif group in RUN_ARMS:
                    n = len(ids)
                    cnt = corr[ann].astype(bool).sum(axis=0)
                    for k in KS:
                        if k <= n:
                            row[f"pass@{k}"] = float(np.mean([pass_at_k(n, int(x), k) for x in cnt]))
                            row[f"pass^{k}"] = float(np.mean([pass_hat_k(n, int(x), k) for x in cnt]))
            if zpred is not None and group != "Z":
                row["columns_off_Z"] = int((lab != zpred).any(axis=0).sum())
            rows.append(row)
            for col in lab.columns:
                vals = lab[col]
                cnt = Counter(vals)
                pc = per_col.setdefault(col, {"study": study, "source_column": col, "gold": "|".join(sorted(gold[col]))
                                              if gold.get(col) else "", "Z_pred": zpred[col] if zpred is not None else None})
                pc[f"{group}_n"] = len(vals)
                pc[f"{group}_answers"] = "; ".join(f"{k}:{v}" for k, v in cnt.most_common())
                pc[f"{group}_distinct"] = len(cnt)
                if len(vals) > 1:
                    pc[f"{group}_D"] = pairwise_disagreement(vals)
                if zpred is not None and group != "Z":
                    pc[f"{group}_off_Z"] = float((vals != zpred[col]).mean())
                if group == "D":
                    ch = items[items.run_id.isin(ids) & (items.source_column == col)].change
                    pc["D_agent_changed_share"] = float((~ch.isin(["unchanged", "no_initial"])).mean())
        col_rows += list(per_col.values())
    return pd.DataFrame(rows), pd.DataFrame(col_rows)


# ------------------------------------------------------------------ C2

def c2_units(runs, items):
    """Bootstrap units per study: the sampled grid and the greedy arms, all on the study's columns."""
    units, info = {}, {}
    for study in studies(runs):
        u = {}
        d = runs[(runs.study == study) & (runs.arm == "D")].sort_values("step")
        if len(d) >= 2:
            u["grid"] = dc.Grid(matrix(items, d.run_id).values, d.a.astype(int).values, d.t.astype(int).values)
        for arm in RUN_ARMS:
            r = runs[(runs.study == study) & (runs.arm == arm)].sort_values("step")
            if len(r) >= 2:
                u[arm] = dc.Runs(matrix(items, r.run_id).values)
        if u:
            units[study] = u
            g = u.get("grid")
            info[study] = {"n_grid_runs": len(d), "complete_grid": len(d) == 16,
                           "pairs": {k: int(m.sum() // 2) for k, m in g.masks.items()} if g else {},
                           **{f"n_{arm}": int((runs[(runs.study == study)].arm == arm).sum()) for arm in RUN_ARMS}}
    pooled = [s for s, i in info.items() if i["pairs"] and all(i["pairs"].get(k) for k in dc.PAIR_TYPES)]
    return units, info, pooled


def c2_stat_fn(pooled: list[str]):
    def stat(sample):
        out = {}
        acc = {k: [] for k in dc.PAIR_TYPES}
        weights = []
        for study, s in sample.items():
            cw = s["cols"]
            if "grid" in s:
                g = s["grid"]
                d = {k: dc.column_mean(g[k], cw) for k in dc.PAIR_TYPES}
                for k, v in d.items():
                    out[f"{study}|D_{k}"] = v
                for k, v in dc.components(d["B"], d["A"], d["T"]).items():
                    out[f"{study}|{k}"] = v
                if study in pooled:
                    for k in dc.PAIR_TYPES:
                        acc[k].append(g[k])
                    weights.append(cw)
            for arm, name in ARM_STAT.items():
                if arm in s:
                    v = dc.column_mean(s[arm]["D"], cw)
                    out[f"{study}|{name}"] = v
                    db = out.get(f"{study}|D_B")
                    if db is not None:
                        out[f"{study}|{name}_over_DB"] = v / db if db else float("nan")
        if weights:
            w = np.concatenate(weights)
            d = {k: dc.column_mean(np.concatenate(acc[k]), w) for k in dc.PAIR_TYPES}
            for k, v in d.items():
                out[f"pooled|D_{k}"] = v
            for k, v in dc.components(d["B"], d["A"], d["T"]).items():
                out[f"pooled|{k}"] = v
        return out
    return stat


def c2(runs, items, n_boot: int, seed: int):
    units, info, pooled = c2_units(runs, items)
    rows = []
    if units:
        stat = c2_stat_fn(pooled)
        point, reps = dc.bootstrap(units, stat, n_boot=n_boot, seed=seed, columns=False)
        _, reps_c = dc.bootstrap(units, stat, n_boot=n_boot, seed=seed + 1, columns=True)
        for key, est in point.items():
            scope, name = key.split("|")
            lo, hi, nan = dc.percentile_ci(reps, key)
            lo_c, hi_c, nan_c = dc.percentile_ci(reps_c, key)
            rows.append({"scope": scope, "statistic": name, "estimate": est, "ci_seeds_lo": lo, "ci_seeds_hi": hi,
                         "ci_seeds_columns_lo": lo_c, "ci_seeds_columns_hi": hi_c, "boot_undefined": nan + nan_c,
                         "n_boot": n_boot})
    cat_rows = []
    pooled_ss = {k: 0.0 for k in ("ss_total", "ss_agent", "ss_tool", "ss_inter")}
    for study in studies(runs):
        d = runs[(runs.study == study) & (runs.arm == "D")].sort_values("step")
        if len(d) != 16:
            continue
        res = dc.catanova(matrix(items, d.run_id).values, d.a.astype(int).values, d.t.astype(int).values)
        tot = res["ss_total"].sum()
        row = {"scope": study, "n_columns": len(res["ss_total"]), "ss_total": tot}
        for k in ("agent", "tool", "inter"):
            row[f"share_{k}"] = res[f"ss_{k}"].sum() / tot if tot else None
            row[f"var_{k}"] = float(res[f"var_{k}"].mean())
        for k in pooled_ss:
            pooled_ss[k] += res[k].sum()
        cat_rows.append(row)
    if len(cat_rows) > 1 and pooled_ss["ss_total"]:
        cat_rows.append({"scope": "pooled", "ss_total": pooled_ss["ss_total"],
                         **{f"share_{k}": pooled_ss[f"ss_{k}"] / pooled_ss["ss_total"] for k in ("agent", "tool", "inter")}})
    return pd.DataFrame(rows), pd.DataFrame(cat_rows), info, pooled


# ------------------------------------------------------------------ C3

def strata(runs, items, ranks) -> pd.DataFrame:
    """Candidate status per (study, column), doc §3.4: no gold; the gold is Magneto's T=0 top-1 (the T=0 reference's
    initial mapping); the gold is among the T=0 rank_schema_matches candidates; it is not; or the column was never
    ranked at T=0 (status unknown)."""
    rows = []
    t0 = ranks[pd.to_numeric(ranks.tool_temperature, errors="coerce") == 0] if len(ranks) else ranks
    for study in studies(runs):
        z = zref(runs, study)
        init = matrix(items, [z.run_id], "initial_pred").iloc[0] if z is not None else None
        cands = t0[t0.study == study].groupby("source_column").target.apply(lambda s: {str(x).lower() for x in s}) \
            if len(t0) else {}
        for col, g in golds(items, study).items():
            if init is None:
                st = "no_reference"            # strata are defined against the study's T=0 reference
            elif not g:
                st = "unannotated"
            elif isinstance(init[col], str) and init[col] in g:
                st = "magneto_top1"
            elif col in cands:
                st = "in_candidates" if g & cands[col] else "not_in_candidates"
            else:
                st = "not_ranked"
            rows.append({"study": study, "source_column": col, "stratum": st,
                         "magneto_t0_top1": init[col] if init is not None else None})
    return pd.DataFrame(rows)


def c3_strata(cols: pd.DataFrame, n_perm: int, seed: int):
    rows, tests = [], {}
    if "D_D" not in cols:
        return pd.DataFrame(rows), tests
    d = cols[cols.D_n >= 2].copy()
    d["D_changed"] = (d.D_distinct > 1).astype(float)
    for st, g in d.groupby("stratum"):
        rows.append({"stratum": st, "n_columns": len(g), "mean_D": g.D_D.mean(), "share_changed": g.D_changed.mean(),
                     "mean_off_Z": g.D_off_Z.mean() if "D_off_Z" in g else None})
    known = d[~d.stratum.isin(UNKNOWN_STRATA)]
    for name, hard in (("hard_vs_easy", HARD), ("not_easy_vs_easy", None)):
        sub = known[known.stratum.isin(EASY + (hard or tuple(set(known.stratum) - set(EASY))))]
        if not len(sub):
            continue
        grp = ~sub.stratum.isin(EASY)
        for metric in ("D_D", "D_off_Z"):
            if metric in sub and sub[metric].notna().all():
                tests[f"{name}:{metric}"] = dc.permutation_test(sub[metric].values, grp.values, sub.study.values,
                                                                n_perm=n_perm, seed=seed)
    return pd.DataFrame(rows), tests


def c3_e1(cols: pd.DataFrame):
    if not E1_COLUMNS.exists() or "D_off_Z" not in cols:
        return pd.DataFrame(), {}
    e1 = pd.read_csv(E1_COLUMNS)
    e1 = e1[e1.study == "clark"].assign(e1_rate=lambda x: x.changed_vs_T0 / x.n_sampled)
    m = e1.merge(cols[cols.study == "clark"], left_on="column", right_on="source_column", how="inner")
    out = m[["column", "candidates", "e1_rate", "D_off_Z", "D_D", "D_distinct"]].rename(
        columns={"candidates": "e1_candidates", "D_off_Z": "e4_off_Z", "D_D": "e4_D", "D_distinct": "e4_distinct"})
    res = {"n_columns": len(out)}
    if len(out) >= 3 and out.e4_off_Z.notna().all():
        from scipy.stats import spearmanr
        r = spearmanr(out.e1_rate, out.e4_off_Z)
        res.update(spearman_rho=float(r.statistic), spearman_p=float(r.pvalue))
    flagged = out[out.column.isin(E1_UNSTABLE)]
    res["e1_flagged_unstable_in_e4"] = int((flagged.e4_distinct > 1).sum())
    res["e1_flagged_present"] = len(flagged)
    return out, res


def _first_diff(xs, ys):
    for i, (x, y) in enumerate(zip(xs, ys)):
        if x != y:
            return i
    return None if len(xs) == len(ys) else min(len(xs), len(ys))


def _norm_args(call: str) -> str:
    """A canonical call with its list arguments sorted (the same request up to order)."""
    name, a = json.loads(call)
    if isinstance(a, dict):
        a = {k: sorted(map(str, v)) if isinstance(v, list) else v for k, v in a.items()}
    return json.dumps([name, a], sort_keys=True)


def divergence(ta: dict, tb: dict) -> dict:
    """First agent step whose input, or whose tool calls, differ between two runs (1-based), the first tool result
    that differs, and how the agents' actions differ at that step."""
    sa, sb = ta["steps"], tb["steps"]
    act = _first_diff([step_calls(s) for s in sa], [step_calls(s) for s in sb])
    ctx = _first_diff([s["prompt_sha"] for s in sa], [s["prompt_sha"] for s in sb])
    res = _first_diff([r["result_sha"] for r in ta["tool_results"]], [r["result_sha"] for r in tb["tool_results"]])
    out = {"first_action_step": None if act is None else act + 1,
           "first_context_step": None if ctx is None else ctx + 1,
           "first_result_call": None if res is None else res + 1, "divergence_type": None, "differing_args": None}
    if act is not None:
        if act >= len(sa) or act >= len(sb):
            out["divergence_type"] = "one_run_ended"
        else:
            ca, cb = sa[act]["calls"], sb[act]["calls"]
            if not ca or not cb:
                out["divergence_type"] = "one_step_without_tool"
            elif [n for n, _ in ca] != [n for n, _ in cb]:
                out["divergence_type"] = "different_tool"
            elif sorted(_norm_args(c) for c in step_calls(sa[act])) == sorted(_norm_args(c) for c in step_calls(sb[act])):
                out["divergence_type"] = "same_calls_reordered"
            else:
                out["divergence_type"] = "same_tools_different_args"
                diffs = set()
                for x, y in zip(step_calls(sa[act]), step_calls(sb[act])):
                    xa, ya = json.loads(x)[1], json.loads(y)[1]
                    if isinstance(xa, dict) and isinstance(ya, dict):
                        diffs |= {k for k in set(xa) | set(ya) if xa.get(k) != ya.get(k)}
                out["differing_args"] = ",".join(sorted(diffs))
    return out


def c3_pairs(runs, items, trajs):
    rows = []
    for study in studies(runs):
        d = runs[(runs.study == study) & (runs.arm == "D")].sort_values("step")
        if len(d) < 2:
            continue
        lab = matrix(items, d.run_id)
        recs = list(d.itertuples())
        for i, j in combinations(range(len(recs)), 2):
            x, y = recs[i], recs[j]
            kind = "B" if x.a != y.a and x.t != y.t else ("A" if x.t == y.t else "T")
            ta, tb = trajs[x.run_id], trajs[y.run_id]
            changed = int((lab.iloc[i] != lab.iloc[j]).sum())
            rows.append({"study": study, "pair_type": kind, "run_a": x.step, "run_b": y.step,
                         "identical_trajectory": traj_sig(ta) == traj_sig(tb), "same_final_mapping": changed == 0,
                         "columns_different": changed, **divergence(ta, tb)})
    return pd.DataFrame(rows)


def c3_divergence(pairs: pd.DataFrame):
    rows = []
    if not len(pairs):
        return pd.DataFrame(rows)
    for (study, kind), g in pairs.groupby(["study", "pair_type"]):
        div = g[g.first_action_step.notna()]
        row = {"study": study, "pair_type": kind, "n_pairs": len(g),
               "identical_trajectory": g.identical_trajectory.mean(), "same_final_mapping": g.same_final_mapping.mean(),
               "n_action_divergent": len(div)}
        if len(div):
            row.update(first_action_step_median=div.first_action_step.median(),
                       first_action_before_step3=(div.first_action_step <= 2).mean(),
                       final_changed_given_divergent=(~div.same_final_mapping).mean(),
                       types=json.dumps(dict(Counter(div.divergence_type))),
                       differing_args=json.dumps(dict(Counter(a for x in div.differing_args.dropna() for a in x.split(",")))))
        res = g[g.first_result_call.notna()]
        if len(res):
            row["first_result_call_median"] = res.first_result_call.median()
        rows.append(row)
    return pd.DataFrame(rows)


def c3_corrections(runs, items):
    rows = []
    for study in studies(runs):
        for group, arms in GROUPS.items():
            ids = runs[(runs.study == study) & runs.arm.isin(arms)].run_id
            if not len(ids):
                continue
            ch = items[items.run_id.isin(ids)]
            cnt = Counter(ch.change)
            row = {"study": study, "arm": group, "n_runs": len(ids)}
            for k in ("fixed", "broken", "wrong_to_wrong", "correct_to_correct", "changed_unannotated", "unchanged",
                      "no_initial"):
                row[f"{k}_per_run"] = cnt.get(k, 0) / len(ids)
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ C4 and checks

def bitwise(ta: dict, tb: dict) -> bool:
    return ta["llm"] == tb["llm"]


def c4(runs, items, trajs):
    rows = []
    for study in studies(runs):
        z = zref(runs, study)
        if z is None:
            continue
        p = runs[(runs.study == study) & runs.arm.str.startswith("P")].sort_values("step")
        for r in p.itertuples():
            lab = matrix(items, [z.run_id, r.run_id])
            diff = [c for c in lab.columns if lab.iloc[0][c] != lab.iloc[1][c]]
            ta, tb = trajs[z.run_id], trajs[r.run_id]
            div = {k: v for k, v in divergence(ta, tb).items() if k != "differing_args"}
            rows.append({"study": study, "run": r.step, "against": z.step, "bitwise_equal": bitwise(ta, tb),
                         "same_final_mapping": not diff, "columns_changed": "; ".join(diff),
                         "top1_minus_Z": int(r.top1_correct) - int(z.top1_correct),
                         "first_driver_call_diff": _first_diff(ta["llm"]["driver"], tb["llm"]["driver"]),
                         **div, **_first_result(ta, tb, div["first_result_call"])})
    return pd.DataFrame(rows)


def _first_result(ta: dict, tb: dict, k) -> dict:
    """The tool of the first tool result that differs, and whether the two calls had the same arguments (then the
    tool itself answered differently). None when one run made no k-th call."""
    ra, rb = ta["tool_results"], tb["tool_results"]
    if k is None or k > len(ra) or k > len(rb):
        return {"first_result_tool": None, "first_result_same_args": None}
    a, b = ra[k - 1], rb[k - 1]
    return {"first_result_tool": a.get("tool") if a.get("tool") == b.get("tool") else None,
            "first_result_same_args": a.get("tool") == b.get("tool") and a.get("args_sha") == b.get("args_sha")}


def _tool_first(r: pd.DataFrame) -> str:
    """How many perturbed runs first differ in a tool result for the same call, by tool."""
    same = r[r.first_result_same_args.map(_bool) == True] if "first_result_same_args" in r else r.iloc[0:0]  # noqa: E712
    by_tool = ", ".join(f"{k} {v}" for k, v in Counter(same.first_result_tool).most_common())
    return f"first difference is a tool result for the same call in {len(same)}/{len(r)}" + (
        f" ({by_tool})" if by_tool else "")


def checks(runs, excluded, items, trajs) -> dict:
    out = {"n_runs_valid": len(runs), "excluded": [{"step": r.step, "run_id": r.run_id, "faults": r.engine_faults}
                                                    for r in excluded.itertuples()],
           "outcomes": dict(Counter(runs.outcome)),
           "flags": [{"step": r.step, "flags": r.flags} for r in runs.itertuples() if isinstance(r.flags, str) and r.flags],
           "validate_unknown": int((runs.validate == "unknown").sum()),
           "tool_errors": [{"step": r.step, "errors": r.tool_errors} for r in runs.itertuples()
                           if isinstance(getattr(r, "tool_errors", None), str) and r.tool_errors],
           "git_commits": sorted(runs.git_commit.dropna().unique()), "per_study_arm": {}}
    for (s, a), g in runs.groupby(["study", "arm"]):
        out["per_study_arm"][f"{s}:{a}"] = len(g)
    z1 = runs[(runs.study == "clark") & (runs.arm == "Z1")]
    z2 = runs[(runs.study == "clark") & (runs.arm == "Z2")]
    if len(z1) and len(z2):
        out["clark_Z1_equals_Z2"] = bitwise(trajs[z1.iloc[0].run_id], trajs[z2.iloc[0].run_id])
    crn = []
    for study in studies(runs):
        d = runs[(runs.study == study) & (runs.arm == "D")]
        init = matrix(items, d.run_id, "initial_pred") if len(d) else None
        for t, g in d.groupby("t"):
            if len(g) > 1:
                same_out = len({trajs[r]["tool_results"][0]["result_sha"] for r in g.run_id}) == 1
                same_init = init.loc[list(g.run_id)].nunique().max() == 1
                crn.append({"study": study, "check": f"same tool seed t={t}: same Magneto output",
                            "n": len(g), "ok": bool(same_out and same_init)})
        for a, g in d.groupby("a"):
            if len(g) > 1:
                first = {(trajs[r]["steps"][0]["request_sha"], trajs[r]["steps"][0]["output_sha"]) for r in g.run_id}
                crn.append({"study": study, "check": f"same agent seed a={a}: first agent call bitwise equal",
                            "n": len(g), "ok": len(first) == 1 and None not in next(iter(first))})
        tarm = runs[(runs.study == study) & (runs.arm == "T")]
        for r in tarm.itertuples():
            twin = d[d.t == r.k]
            if len(twin):
                crn.append({"study": study, "check": f"T{r.k} and grid column t={r.k}: same Magneto output", "n": 1 + len(twin),
                            "ok": trajs[r.run_id]["tool_results"][0]["result_sha"] ==
                            trajs[twin.iloc[0].run_id]["tool_results"][0]["result_sha"]})
        z = zref(runs, study)
        for r in runs[(runs.study == study) & (runs.arm == "A")].itertuples():
            first = trajs[r.run_id]["tool_results"][0]
            ok = z is not None and first["result_sha"] == trajs[z.run_id]["tool_results"][0]["result_sha"]
            crn.append({"study": study, "check": f"A{r.k}: Magneto output equals the T=0 reference's"
                        f" (cache hits {first['cache'].get('hits')})", "n": 2, "ok": bool(ok)})
    out["common_random_numbers"] = crn
    return out


# ------------------------------------------------------------------ value matching (stage-2 V block)

def vm_tables(runs, items, trajs):
    """Value matching on the attribute pairs the task named (items outside them are never asked for). Per arm:
    accuracy per run, pairwise disagreement of the predicted values, and how many run pairs are bitwise equal
    (all LLM calls); per item: the answers. Arms in the order of the runs table."""
    if "in_task" in items:
        items = items[items.in_task.map(_bool) == True]  # noqa: E712
    arm_rows, item_rows = [], []
    for (study, arm), g in runs.groupby(["study", "arm"], sort=False):
        ids = list(g.sort_values("step").run_id)
        sub = items[items.run_id.isin(ids)]
        if not len(sub):
            continue
        lab = sub.pivot(index="run_id", columns="item_id", values="pred").loc[ids]
        acc = sub.assign(correct=sub.correct.map(_bool).astype(float)).groupby("run_id").correct.mean().loc[ids]
        row = {"study": study, "arm": arm, "n_runs": len(ids), "n_items": lab.shape[1], "micro_mean": acc.mean(),
               "micro_sd": acc.std(ddof=1) if len(ids) > 1 else None, "micro_min": acc.min(), "micro_max": acc.max(),
               "runs_with_tool_errors": int(g.tool_errors.fillna("").astype(str).str.len().gt(0).sum())
               if "tool_errors" in g else None}
        if "attempted" in sub:
            row["coverage_mean"] = sub.attempted.map(_bool).astype(float).mean()
        if len(ids) > 1:
            pairs = list(combinations(range(len(ids)), 2))
            row["D"] = float(dc.per_column(dc.disagreement_tensor(lab.values), ~np.eye(len(ids), dtype=bool)).mean())
            row["items_changed"] = int((lab.nunique() > 1).sum())
            row["identical_prediction_pairs"] = float(np.mean([(lab.iloc[i] == lab.iloc[j]).all() for i, j in pairs]))
            row["bitwise_equal_pairs"] = float(np.mean([bitwise(trajs[ids[i]], trajs[ids[j]]) for i, j in pairs]))
        arm_rows.append(row)
        for item, vals in lab.items():
            cnt = Counter(vals)
            corr = sub[sub.item_id == item].correct.map(_bool).astype(float)
            item_rows.append({"study": study, "arm": arm, "item_id": item, "distinct": len(cnt),
                              "answers": "; ".join(f"{k}:{v}" for k, v in cnt.most_common()),
                              "share_correct": float(corr.mean())})
    return pd.DataFrame(arm_rows), pd.DataFrame(item_rows)


# ------------------------------------------------------------------ rules and predictions

def _est(c2df, scope, stat):
    r = c2df[(c2df.scope == scope) & (c2df.statistic == stat)] if len(c2df) else c2df
    if not len(r):
        return None
    r = r.iloc[0]
    if pd.isna(r.estimate):
        return None
    return {"estimate": round(float(r.estimate), 4),
            "ci": [round(float(r.ci_seeds_columns_lo), 4), round(float(r.ci_seeds_columns_hi), 4)]}


def rules(c2df, info, pooled, runs, c4df) -> list[dict]:
    """The stage-2 decision rules of doc §9.4 on the current data."""
    out = []
    complete = [s for s in pooled if info[s]["complete_grid"]]
    pending = len(complete) < 3
    db, da, dt = (_est(c2df, "pooled", k) for k in ("D_B", "DA_over_DB", "DT_over_DB"))
    note = f"pooled over {', '.join(pooled) or 'no study'} ({len(complete)} complete grids)"

    def rule(n, text, fires, value, pooled_rule=True):
        out.append({"rule": n, "text": text, "status": "pending" if fires is None else ("fires" if fires else "does not fire"),
                    "provisional": pending, "value": value, "basis": note if pooled_rule else "per study"})

    rule(1, "pooled D_B < 0.03: stage 2 moves to krug and wang, and Q becomes T=1.0, top_p 0.95",
         None if db is None else db["estimate"] < 0.03, db)
    rule(2, "tool-dominated, D_A/D_B < 0.5: A arm on mcdermott first; value-matching block earlier",
         None if da is None else da["estimate"] < 0.5, da)
    rule(3, "agent-dominated, D_T/D_B < 0.5: T arm on mcdermott first; add the Q arm",
         None if dt is None else dt["estimate"] < 0.5, dt)
    bad = {}
    for study in studies(runs):
        g = runs[runs.study == study]
        n = int(((g.outcome == "turn_timeout") | (pd.to_numeric(g.audit_truncated, errors="coerce") > 0)).sum())
        if n:
            bad[study] = n
    rule(4, "a study with >= 2 timeouts or truncations: stop its grid, give the time to wang",
         any(v >= 2 for v in bad.values()), bad, pooled_rule=False)
    p = c4df[c4df.study == "clark"] if len(c4df) else c4df
    n_planned = 6
    if len(p) < n_planned:
        rule(5, "every clark P run bitwise equal to Z: mcdermott's P block runs only row x3", None,
             f"{len(p)}/{n_planned} P runs done", pooled_rule=False)
    else:
        rule(5, "every clark P run bitwise equal to Z: mcdermott's P block runs only row x3",
             bool(p.bitwise_equal.all()), f"{int(p.bitwise_equal.sum())}/{len(p)} bitwise equal", pooled_rule=False)
    out.append(extension_rule(c2df))
    return out


def extension_rule(c2df) -> dict:
    """Doc §9.5: if Qp or Q brings clark's D below 0.1, run the same setting 6 times on mcdermott or wang."""
    got = {k: e["estimate"] for k in ("D_Qp", "D_Q") if (e := _est(c2df, "clark", k))}
    fires = True if any(v < 0.1 for v in got.values()) else (False if len(got) == 2 else None)
    return {"rule": "9.5", "text": "clark D_Qp or D_Q < 0.1: run that setting 6 times on mcdermott or wang",
            "status": "pending" if fires is None else ("fires" if fires else "does not fire"), "provisional": False,
            "value": got, "basis": "clark"}


def fragile_columns(c4df, study: str = "clark") -> list[str]:
    """Columns that a T=0 row-order or prompt perturbation changed against the study's T=0 reference."""
    if not len(c4df):
        return []
    p = c4df[(c4df.study == study) & c4df.run.str.contains("|".join(FRAGILE_FROM))]
    return sorted({c.strip() for x in p.columns_changed.fillna("") for c in str(x).split(";") if c.strip()},
                  key=str.lower)


def _ci(e) -> str:
    return "" if e is None else f"{_f(e['estimate'])} [{_f(e['ci'][0])}, {_f(e['ci'][1])}]"


def stage2_predictions(c2df, cols, c4df) -> list[dict]:
    """Doc §9.5 predictions, and the clark predictions P6 and P7 applied to the stage-2 arms of mcdermott and wang."""
    out = []

    def add(pid, text, observed, ok, pending=False):
        out.append({"id": pid, "prediction": text, "observed": observed, "verdict": _verdict(ok, pending)})

    qp, q, db = (_est(c2df, "clark", k) for k in ("D_Qp", "D_Q", "D_B"))
    add("S2.1", "tail sampling is the main cause: Qp (T=1.0, top_p 0.95) brings clark's D below 0.15",
        f"D_Qp {_ci(qp)}; grid D_B {_ci(db)}", None if qp is None else qp["estimate"] < 0.15)
    add("S2.2", "chaos: Q (T=0.6, top_p 0.95) keeps clark's D >= 0.15", f"D_Q {_ci(q)}",
        None if q is None else q["estimate"] >= 0.15)
    frag = fragile_columns(c4df)
    if frag and len(cols) and "Q_distinct" in cols:
        c = cols[(cols.study == "clark") & cols.source_column.isin(frag)].set_index("source_column")
        vary = [x for x in frag if x in c.index and c.at[x, "Q_distinct"] > 1]
        add("S2.3", f"the {len(frag)} fragile clark columns (moved by a T=0 perturbation) still vary across Q runs",
            f"{len(vary)}/{len(frag)} vary ({', '.join(vary) or 'none'})", len(vary) == len(frag))
    else:
        add("S2.3", "the fragile clark columns still vary across Q runs", "needs the Q runs and clark's P block", None)
    t = _est(c2df, "mcdermott", "D_agent_greedy")
    add("S2.4", "mcdermott agent greedy (T arm): D in [0.18, 0.22]", _ci(t),
        None if t is None else 0.18 <= t["estimate"] <= 0.22)
    for name, pid, text, cmp in (
            ("D_agent_greedy_over_DB", "P6 mcdermott T", "agent greedy (T arm) leaves >= 0.5 D_B", lambda v: v >= 0.5),
            ("D_tool_greedy_over_DB", "P6 mcdermott A", "tools greedy (A arm) leaves <= 0.7 D_B", lambda v: v <= 0.7)):
        e = _est(c2df, "mcdermott", name)
        add(pid, text, _ci(e), None if e is None else cmp(e["estimate"]))
    for study in ("mcdermott", "wang"):
        r = c4df[(c4df.study == study) & c4df.run.str.contains("P-row")] if len(c4df) else c4df
        if len(r):
            n = int((~r.same_final_mapping.map(_bool).astype(bool)).sum())
            add(f"P7 {study}", "row order: final mapping changes in <= 1 of 3", f"{n}/{len(r)} changed; {_tool_first(r)}",
                n <= 1, len(r) < 3)
    return out


def _verdict(ok, pending=False):
    return "pending" if ok is None or pending else ("held" if ok else "not held")


def predictions(runs, c1df, c2df, info, pooled, strata_tests, e1res, pairs, c4df, chk) -> list[dict]:
    """Doc §12 predictions on the current data. 'pending' when the runs they need are not all in."""
    out = []

    def add(pid, text, observed, ok, pending=False):
        out.append({"id": pid, "prediction": text, "observed": observed, "verdict": _verdict(ok, pending)})

    z = chk.get("clark_Z1_equals_Z2")
    add("P1", "clark Z1 and Z2 bitwise equal", z, z)
    for study in studies(runs):
        if study not in info or not info[study]["complete_grid"]:
            continue
        lo, hi = (0.05, 0.25) if study == "clark" else (0.12, 0.30)
        e = _est(c2df, study, "D_B")
        row = c1df[(c1df.study == study) & (c1df.arm == "D")].iloc[0]
        share = row.columns_off_Z / row.n_columns if pd.notna(row.get("columns_off_Z")) else None
        add(f"P2 {study}", f"D_B in [{lo}, {hi}]", _f(e["estimate"]), lo <= e["estimate"] <= hi)
        add(f"P2 {study}", "25%-50% of columns deviate from Z at least once", _f(share),
            None if share is None else 0.25 <= share <= 0.50)
        add(f"P2 {study}", "mean top-1 within 1 column of Z; run sd <= 1", f"{_f(row.get('top1_mean_minus_Z'))}, sd "
            f"{_f(row.top1_sd)}", abs(row.top1_mean_minus_Z) <= 1 and row.top1_sd <= 1)
        add(f"P2 {study}", "Fleiss kappa >= 0.75", _f(row.fleiss_kappa), row.fleiss_kappa >= 0.75)
    first = (runs.first_tool == "match_schema").mean() if len(runs) else None
    add("P3", ">= 95% of runs start with match_schema", _f(first), None if first is None else first >= 0.95)
    if len(pairs):
        div = pairs[pairs.first_action_step.notna()]
        early = (div.first_action_step <= 2).mean() if len(div) else None
        add("P3", ">= 80% of diverging grid pairs diverge before step 3", _f(early),
            None if early is None else early >= 0.8)
        ident = pairs.identical_trajectory.mean()
        add("P3", "<= 10% of grid pairs have identical trajectories", _f(ident), ident <= 0.10)
        cl = pairs[pairs.study == "clark"]
        if len(cl):
            same = cl.same_final_mapping.mean()
            add("P3", "clark: 10%-50% of grid pairs have the same final mapping", _f(same), 0.10 <= same <= 0.50,
                not info.get("clark", {}).get("complete_grid"))
    t = strata_tests.get("hard_vs_easy:D_off_Z") or strata_tests.get("hard_vs_easy:D_D")
    if t:
        add("P4", "change rate of hard columns >= 2x Magneto-top-1 columns",
            f"ratio {_f(t['ratio'], 2)}, p {_f(t['p'])}", t["ratio"] >= 2)
    if e1res.get("e1_flagged_present"):
        n = e1res["e1_flagged_unstable_in_e4"]
        add("P4", ">= 2 of E1's 3 unstable clark columns also unstable", f"{n}/{e1res['e1_flagged_present']}", n >= 2)
    pend = len([s for s in pooled if info[s]["complete_grid"]]) < 3
    db, da, dt = (_est(c2df, "pooled", k) for k in ("D_B", "D_A", "D_T"))
    if db and da and dt:
        b, a_, t_ = db["estimate"], da["estimate"], dt["estimate"]
        add("P5", "D_A >= 0.25 D_B and D_T >= 0.25 D_B", f"D_A/D_B {_f(a_ / b)}, D_T/D_B {_f(t_ / b)}",
            a_ >= 0.25 * b and t_ >= 0.25 * b, pend)
        add("P5", "D_T >= D_A (tools at least as much as the agent)", f"D_T {_f(t_)}, D_A {_f(a_)}", t_ >= a_, pend)
        add("P5", "small interaction: D_B <= D_A + D_T", f"{_f(b)} vs {_f(a_ + t_)}", b <= a_ + t_, pend)
    for name, text, cmp in (("D_agent_greedy_over_DB", "agent greedy (T arm) leaves >= 0.5 D_B", lambda v: v >= 0.5),
                            ("D_tool_greedy_over_DB", "tools greedy (A arm) leaves <= 0.7 D_B", lambda v: v <= 0.7)):
        e = _est(c2df, "clark", name)
        arm = "T" if "agent" in name else "A"
        if e:
            add("P6", text, _f(e["estimate"]), cmp(e["estimate"]),
                info["clark"][f"n_{arm}"] < 8 or not info["clark"]["complete_grid"])
    if len(c4df):
        p = c4df[c4df.study == "clark"]
        h = p[p.run.str.contains("P-hash")]
        if len(h):
            add("P7", "P-hash: 2/2 bitwise equal to Z", f"{int(h.bitwise_equal.sum())}/{len(h)}", h.bitwise_equal.all(),
                len(h) < 2)
        r = p[p.run.str.contains("P-row")]
        if len(r):
            n = int((~r.same_final_mapping).sum())
            add("P7", "row order: final mapping changes in <= 1 of 3", f"{n}/{len(r)}", n <= 1, len(r) < 3)
        q = p[p.run.str.contains("P-prompt")]
        if len(q):
            add("P7", "prompt variant: top-1 within 1 of Z", int(q.iloc[0].top1_minus_Z), abs(q.iloc[0].top1_minus_Z) <= 1)
    nft = (runs.outcome != "final_table").mean() if len(runs) else None
    add("P8", "<= 10% of runs without a final table", _f(nft), None if nft is None else nft <= 0.10)
    to = runs[runs.outcome == "turn_timeout"].groupby("study").size().to_dict()
    add("P8", "0 timeouts on clark and mcdermott; <= 1 on the third study", json.dumps(to),
        not to.get("clark") and not to.get("mcdermott") and all(v <= 1 for s, v in to.items()
                                                               if s not in ("clark", "mcdermott")))
    add("P9", "10%-40% of final-table runs have a claim/state mismatch", "needs the E7 claims check", None)
    lims = {"clark": (24, 30), "mcdermott": (27, 36), "huang": (35, 50)}
    for study, (lo, hi) in lims.items():
        g = runs[(runs.study == study) & (runs.arm == "D")]
        if len(g):
            med = g.wall_s.median() / 60
            add("P10", f"{study} sampled runs take {lo}-{hi} min", f"median {med:.1f} min", lo <= med <= hi)
    share = (runs.tool_llm_s / runs.wall_s).median() if len(runs) else None
    add("P10", "tool LLM >= 60% of a run", _f(share), None if share is None else share >= 0.6)
    return out


# ------------------------------------------------------------------ report

def md_table(df: pd.DataFrame, cols: list[str]) -> list[str]:
    cols = [c for c in cols if c in df]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(_f(x) if isinstance(x, float) else str(x) for x in r) + " |")
    return lines


def _stage2_lines(res: dict, t: dict) -> list[str]:
    c2t, L = t["c2"], ["", "## Stage 2 (doc §9.5)", ""]

    def est(scope, stat):
        return _ci(_est(c2t, scope, stat)) or "n/a"

    if len(c2t) and (c2t.statistic == "D_Qp").any():
        L += ["Sampling settings on clark. Every pair of runs differs in both seeds, so each is compared with the "
              "grid's D_B; intervals over seeds and columns:", "",
              f"- T=1.0, top_p 1.0 (grid D_B): {est('clark', 'D_B')}",
              f"- T=1.0, top_p 0.95 (Qp): {est('clark', 'D_Qp')}; share of D_B {est('clark', 'D_Qp_over_DB')}",
              f"- T=0.6, top_p 0.95 (Q): {est('clark', 'D_Q')}; share of D_B {est('clark', 'D_Q_over_DB')}",
              "- T=0 (Z1, Z2): bitwise equal, so 0", ""]
    greedy = [s for s in ("clark", "mcdermott", "wang") if len(c2t) and
              ((c2t.scope == s) & (c2t.statistic == "D_agent_greedy_over_DB")).any()]
    if greedy:
        L += ["Greedy arms, share of D_B that is left:", ""]
        L += [f"- {s}: agent greedy (T arm) {est(s, 'D_agent_greedy_over_DB')}; tools greedy (A arm) "
              f"{est(s, 'D_tool_greedy_over_DB')}" for s in greedy]
        L.append("")
    c1t = t["c1"]
    if len(c1t) and "D_initial" in c1t:
        L += ["Magneto's first output against the final mapping (mean pairwise disagreement within an arm):", ""]
        L += md_table(c1t[c1t.arm.isin(["D", *RUN_ARMS])], ["study", "arm", "n_runs", "D_initial", "D_all", "top1_mean"])
        L.append("")
    c4t = t["c4"]
    if len(c4t):
        L += ["T=0 perturbations by study (against the study's T=0 reference):", ""]
        for study, g in c4t.groupby("study", sort=False):
            for kind in ("P-row", "P-prompt", "P-hash"):
                r = g[g.run.str.contains(kind)]
                if len(r):
                    n_cols = [len([c for c in str(x).split(";") if c.strip()]) for x in r.columns_changed.fillna("")]
                    L.append(f"- {study} {kind}: final mapping changed in {int((~r.same_final_mapping.astype(bool)).sum())}"
                             f"/{len(r)}; {_tool_first(r)}; columns changed {n_cols}")
        L.append("")
    if len(t["vm"]):
        L += ["Value matching on clark, scored on the 5 attribute pairs the vm_pairs prompt names (15 GDC-VM items; "
              "hbench's study-wide headline also counts the pairs never asked for):", ""]
        L += md_table(t["vm"], ["study", "arm", "n_runs", "n_items", "micro_mean", "micro_sd", "micro_min", "micro_max",
                                "coverage_mean", "D", "items_changed", "identical_prediction_pairs",
                                "bitwise_equal_pairs", "runs_with_tool_errors"])
        if res.get("vm_tool_errors"):
            L.append("")
            L += [f"- {e['step']}: {e['errors']}" for e in res["vm_tool_errors"]]
    return L


def report(out: Path, res: dict, t: dict):
    L = ["# E4 analysis (stages 1 and 2)", "", f"Runs analyzed: {res['checks']['n_runs_valid']} valid schema-matching "
         f"runs and {res.get('n_vm_runs', 0)} value-matching runs; {len(res['checks']['excluded'])} excluded for engine "
         f"faults. Code: {', '.join(res['checks']['git_commits'])}. Outcomes: {res['checks']['outcomes']}.", ""]
    L += ["## Checks", ""]
    z = res["checks"].get("clark_Z1_equals_Z2")
    L.append(f"- clark Z1 = Z2 bit for bit: {z}")
    bad = [c for c in res["checks"]["common_random_numbers"] if not c["ok"]]
    L.append(f"- Common random numbers: {len(res['checks']['common_random_numbers']) - len(bad)} of "
             f"{len(res['checks']['common_random_numbers'])} checks ok" + (f"; failing: {bad}" if bad else ""))
    if res["checks"]["flags"]:
        L.append(f"- Flags: {res['checks']['flags']}")
    if res["checks"]["validate_unknown"]:
        L.append(f"- validate not run for {res['checks']['validate_unknown']} runs")
    if res["checks"].get("tool_errors"):
        L.append(f"- Tool calls that raised in schema-matching runs (agent side; the runs count): "
                 + "; ".join(f"{e['step']} ({e['errors']})" for e in res["checks"]["tool_errors"]))
    L += ["", "## C1 stability", ""]
    L += md_table(t["c1"], ["study", "arm", "n_runs", "top1_mean", "top1_sd", "top1_min", "top1_max", "D_all", "D_B",
                            "D_initial", "fleiss_kappa", "columns_changed", "columns_off_Z", "identical_mapping_pairs",
                            "identical_trajectory_pairs", "pass@1", "pass@4", "pass^4"])
    L += ["", "## C2 decomposition", "", "Intervals: 95% percentile bootstrap over agent and tool seeds, then also "
          "over columns.", ""]
    c2t = t["c2"].copy()
    if len(c2t):
        c2t = c2t[c2t.estimate.notna()]
        c2t["ci_seeds"] = c2t.apply(lambda r: f"[{_f(r.ci_seeds_lo)}, {_f(r.ci_seeds_hi)}]", axis=1)
        c2t["ci_seeds_columns"] = c2t.apply(lambda r: f"[{_f(r.ci_seeds_columns_lo)}, {_f(r.ci_seeds_columns_hi)}]",
                                            axis=1)
        L += md_table(c2t, ["scope", "statistic", "estimate", "ci_seeds", "ci_seeds_columns", "boot_undefined"])
    if len(t["catanova"]):
        L += ["", "CATANOVA on complete grids:", ""]
        L += md_table(t["catanova"], ["scope", "n_columns", "share_agent", "share_tool", "share_inter", "var_agent",
                                      "var_tool", "var_inter"])
    L += ["", "## C3", "", "Change rate by candidate status (grid runs):", ""]
    L += md_table(t["strata"], ["stratum", "n_columns", "mean_D", "share_changed", "mean_off_Z"])
    for k, v in res["c3_tests"].items():
        L.append(f"- {k}: mean {_f(v.get('mean_true'))} vs {_f(v.get('mean_false'))}, ratio {_f(v['ratio'], 2)}, "
                 f"permutation p {_f(v['p'])} ({v['n_true']} vs {v['n_false']} columns)")
    if res["c3_e1"]:
        L.append(f"- E1 against E4 on clark: {res['c3_e1']}")
    L += ["", "Divergence of grid pairs:", ""]
    L += md_table(t["divergence"], ["study", "pair_type", "n_pairs", "identical_trajectory", "same_final_mapping",
                                    "first_action_step_median", "first_action_before_step3",
                                    "final_changed_given_divergent", "first_result_call_median", "types"])
    L += ["", "Agent corrections of Magneto's initial mapping (per run):", ""]
    L += md_table(t["corrections"], ["study", "arm", "n_runs", "fixed_per_run", "broken_per_run",
                                     "wrong_to_wrong_per_run", "changed_unannotated_per_run"])
    if len(t["c4"]):
        L += ["", "## C4 perturbations at T=0", ""]
        L += md_table(t["c4"], ["study", "run", "bitwise_equal", "same_final_mapping", "columns_changed",
                                "top1_minus_Z", "first_result_call", "first_result_tool", "first_result_same_args",
                                "first_action_step"])
    L += _stage2_lines(res, t)
    L += ["", "## Stage-2 rules (doc §9.4, §9.5)", ""]
    for r in res["rules"]:
        prov = " (provisional)" if r["provisional"] and r["status"] != "pending" else ""
        L.append(f"- Rule {r['rule']}: {r['status']}{prov}. {r['text']}. Value: {r['value']}. Basis: {r['basis']}.")
    L += ["", "## Predictions (doc §12; S2.x: doc §9.5)", ""]
    L += md_table(pd.DataFrame(res["predictions"]), ["id", "prediction", "observed", "verdict"])
    (out / "report.md").write_text("\n".join(L) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="inp", type=Path, required=True, help="collect.py's output dir")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--studies", default=",".join(MAIN_STUDIES),
                    help="grid studies for C2, C3 and the rules; other studies appear in C1, C4 and the checks only")
    ap.add_argument("--drop-flagged", default=None, metavar="TEXT",
                    help="also exclude runs whose flags contain TEXT, e.g. 'client retry' for the version without them")
    a = ap.parse_args(argv)
    inp = a.inp.expanduser()
    out = (a.out or a.inp).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    runs, excluded, items, trajs, ranks = load(inp, a.drop_flagged)
    runs, vm_runs = split_tasks(runs)
    items = items[items.run_id.isin(runs.run_id)]
    vm_items = load_vm_items(inp, vm_runs.run_id)
    main_studies = [x for x in a.studies.split(",") if x]
    gruns = runs[runs.study.isin(main_studies)]
    gitems = items[items.run_id.isin(gruns.run_id)]
    c1df, cols = c1(runs, items, trajs)
    st = strata(runs, items, ranks)
    cols = cols.merge(st[["study", "source_column", "stratum", "magneto_t0_top1"]], on=["study", "source_column"],
                      how="left") if len(cols) else cols
    c2df, catdf, info, pooled = c2(gruns, gitems, a.n_boot, a.seed)
    strata_df, tests = c3_strata(cols[cols.study.isin(main_studies)] if len(cols) else cols, a.n_perm, a.seed)
    e1df, e1res = c3_e1(cols)
    pairs = c3_pairs(gruns, gitems, trajs)
    divdf = c3_divergence(pairs)
    corr = c3_corrections(runs, items)
    c4df = c4(runs, items, trajs)
    chk = checks(runs, excluded, items, trajs)
    vmdf, vm_item_df = vm_tables(vm_runs, vm_items, trajs)
    res = {"checks": chk, "grid_studies": main_studies, "c2_info": info, "pooled_studies": pooled,
           "c3_tests": tests, "c3_e1": e1res, "rules": rules(c2df, info, pooled, gruns, c4df),
           "predictions": predictions(runs, c1df, c2df, info, pooled, tests, e1res, pairs, c4df, chk)
           + stage2_predictions(c2df, cols, c4df),
           "n_vm_runs": len(vm_runs),
           "vm_tool_errors": [{"step": r.step, "errors": r.tool_errors} for r in vm_runs.itertuples()
                              if isinstance(r.tool_errors, str) and r.tool_errors]}
    tables = {"c1": c1df, "columns": cols, "c2": c2df, "catanova": catdf, "strata": strata_df, "e1": e1df,
              "pairs": pairs, "divergence": divdf, "corrections": corr, "c4": c4df, "vm": vmdf, "vm_items": vm_item_df}
    names = {"c1": "c1_stability", "columns": "c1_columns", "c2": "c2_decomposition", "catanova": "c2_catanova",
             "strata": "c3_strata", "e1": "c3_e1", "pairs": "c3_pairs", "divergence": "c3_divergence",
             "corrections": "c3_corrections", "c4": "c4_perturbations", "vm": "vm_arms", "vm_items": "vm_items_by_arm"}
    for k, df in tables.items():
        df.to_csv(out / f"{names[k]}.csv", index=False)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item")
                                                  else str(o)) + "\n")
    report(out, res, tables)
    print(f"{out}/report.md: {len(runs)} runs; pooled over {pooled or 'no study yet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
