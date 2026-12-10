"""E4 analysis without run logs: pair types, the two-way bootstrap, CATANOVA, transversals, the permutation test,
trajectory divergence and the collector's run classification."""

import json
import sys
from itertools import combinations

import numpy as np
import pytest

from hbench.data import REPO_ROOT

E4 = REPO_ROOT / "experiments" / "e4_agent_repeats"
sys.path.insert(0, str(E4))
import analyze as an  # noqa: E402
import collect as co  # noqa: E402
import decompose as dc  # noqa: E402

A = np.repeat([1, 2, 3, 4], 4)
T = np.tile([1, 2, 3, 4], 4)


def _grid(*cols):
    """runs x columns labels on the 4 x 4 grid, one function of (a, t) per column."""
    return np.array([[f(a, t) for f in cols] for a, t in zip(A, T)], dtype=object)


def test_pair_types_isolate_agent_tool_and_interaction():
    lab = _grid(lambda a, t: f"x{a}", lambda a, t: f"y{t}", lambda a, t: f"z{(a + t) % 4}")
    g = dc.Grid(lab, A, T)
    d = g.per_column()
    assert np.allclose(d["B"], [1, 1, 2 / 3]) and list(d["A"]) == [1, 0, 1] and list(d["T"]) == [0, 1, 1]
    comp = dc.components(d["B"], d["A"], d["T"])
    assert np.allclose(comp["s_agent"], [1, 0, -1 / 3]) and np.allclose(comp["s_tool"], [0, 1, -1 / 3])
    assert np.allclose(comp["s_inter"], [0, 0, 4 / 3])                # moment estimates can go negative ...
    cat = dc.catanova(lab, A, T)                                       # ... sums of squares cannot
    assert np.allclose(cat["ss_agent"][2], 0) and np.allclose(cat["ss_tool"][2], 0)
    assert np.allclose(cat["ss_inter"], [0, 0, cat["ss_total"][2]])
    assert {k: int(m.sum() // 2) for k, m in g.masks.items()} == {"B": 72, "A": 24, "T": 24}


def test_catanova_variance_components_equal_the_pairwise_ones():
    rng = np.random.default_rng(3)
    lab = rng.choice(["p", "q", "r"], size=(16, 6)).astype(object)
    d = dc.Grid(lab, A, T).per_column()
    cat = dc.catanova(lab, A, T)
    comp = dc.components(d["B"], d["A"], d["T"])
    for k in ("agent", "tool", "inter"):
        assert np.allclose(cat[f"var_{k}"], comp[f"s_{k}"])
    assert np.allclose(cat["ss_agent"] + cat["ss_tool"] + cat["ss_inter"], cat["ss_total"])
    with pytest.raises(ValueError):
        dc.catanova(lab[:15], A[:15], T[:15])                         # incomplete grid


def test_bootstrap_never_pairs_a_seed_with_itself():
    lab = _grid(lambda a, t: f"{a}-{t}")                              # every run differs from every other
    units = {"s": {"grid": dc.Grid(lab, A, T)}}

    def stat(sample):
        g = sample["s"]["grid"]
        return {k: dc.column_mean(g[k], sample["s"]["cols"]) for k in dc.PAIR_TYPES}

    point, reps = dc.bootstrap(units, stat, n_boot=300, seed=1)
    assert point == {"B": 1.0, "A": 1.0, "T": 1.0}
    vals = np.array([[r[k] for k in dc.PAIR_TYPES] for r in reps])
    assert np.all(np.isnan(vals) | (vals == 1.0))                     # a duplicated seed would add 0s
    lo, hi, n_nan = dc.percentile_ci(reps, "B")
    assert (lo, hi) == (1.0, 1.0) and 0 < n_nan < 60                  # collapsed draws (prob. about 1/32) are dropped


def test_bootstrap_point_estimate_and_column_layer():
    rng = np.random.default_rng(5)
    lab = rng.choice(["p", "q"], size=(16, 8), p=[0.8, 0.2]).astype(object)
    g = dc.Grid(lab, A, T)
    units = {"s": {"grid": g}, "u": {"T": dc.Runs(lab[:8])}}

    def stat(sample):
        return {"B": dc.column_mean(sample["s"]["grid"]["B"], sample["s"]["cols"]),
                "R": dc.column_mean(sample["u"]["T"]["D"], sample["u"]["cols"])}

    point, reps = dc.bootstrap(units, stat, n_boot=50, seed=2, columns=True)
    assert point["B"] == pytest.approx(g.per_column()["B"].mean())
    direct = np.mean([[lab[i, c] != lab[j, c] for c in range(8)] for i, j in combinations(range(8), 2)])
    assert point["R"] == pytest.approx(direct)
    assert len({round(r["B"], 9) for r in reps if not np.isnan(r["B"])}) > 5


def test_transversals_count_and_pass_at_k_by_brute_force():
    assert [len(dc.transversals(A, T, k)) for k in (1, 2, 3, 4)] == [16, 72, 96, 24]
    rng = np.random.default_rng(7)
    corr = rng.random((16, 5)) < 0.7
    for k in (2, 3):
        pa, ph, n = dc.transversal_pass(corr, A, T, k)
        sets = [s for s in combinations(range(16), k) if len({A[i] for i in s}) == k and len({T[i] for i in s}) == k]
        assert n == len(sets)
        assert np.allclose(pa, np.mean([corr[list(s)].any(axis=0) for s in sets], axis=0))
        assert np.allclose(ph, np.mean([corr[list(s)].all(axis=0) for s in sets], axis=0))
    keep = [i for i in range(16) if (A[i], T[i]) != (1, 1)]          # a missing cell drops its sets
    assert len(dc.transversals(A[keep], T[keep], 4)) == 18


def test_permutation_test_within_strata():
    v = np.array([0.0] * 10 + [1.0] * 10)
    g = np.array([False] * 10 + [True] * 10)
    res = dc.permutation_test(v, g, strata=["a", "b"] * 10, n_perm=2000, seed=0)
    assert res["diff"] == 1.0 and res["p"] < 0.01 and res["ratio"] == float("inf")
    flat = dc.permutation_test(np.ones(20), g, n_perm=200)
    assert flat["diff"] == 0.0 and flat["p"] == 1.0


def _traj(steps, results):
    return {"steps": [{"prompt_sha": p, "request_sha": None, "output_sha": None,
                       "calls": [[n, json.dumps(a, sort_keys=True)] for n, a in calls]} for p, calls in steps],
            "tool_results": [{"result_sha": r} for r in results], "llm": {"driver": [], "mcp": []}}


def test_divergence_ignores_default_arguments_and_names_the_difference():
    src = {"source_dataset_path": "/x/clark.csv"}
    a = _traj([("p1", [("match_schema", src)]),
               ("p2", [("rank_schema_matches", {**src, "attributes": ["A", "B"], "top_k": 8})])], ["r1", "r2"])
    b = _traj([("p1", [("match_schema", {**src, "method": "magneto_ft_llm", "target_dataset_path": "gdc"})]),
               ("p2b", [("rank_schema_matches", {**src, "attributes": ["B", "A"], "top_k": 8})])], ["r1", "r2"])
    d = an.divergence(a, b)
    assert d["first_action_step"] == 2 and d["divergence_type"] == "same_calls_reordered"
    assert d["first_context_step"] == 2 and d["first_result_call"] is None
    c = _traj([("p1", [("match_schema", src)]), ("p2", [("preview_domain", {"dataset_path": "gdc", "attribute": "x"})])],
              ["r1", "r9"])
    d = an.divergence(a, c)
    assert (d["first_action_step"], d["divergence_type"], d["first_result_call"]) == (2, "different_tool", 2)
    e = _traj([("p1", [("match_schema", src)]),
               ("p2", [("rank_schema_matches", {**src, "attributes": ["A", "B"], "top_k": 10})])], ["r1", "r2"])
    d = an.divergence(a, e)
    assert d["divergence_type"] == "same_tools_different_args" and d["differing_args"] == "top_k"
    assert an.divergence(a, a)["first_action_step"] is None
    assert an.divergence(a, _traj([("p1", [("match_schema", src)])], ["r1"]))["divergence_type"] == "one_run_ended"
    assert an.traj_sig(a) == an.traj_sig(_traj([("q", [("match_schema", {**src, "method_args": {}})]),
                                                ("q", [("rank_schema_matches", {**src, "attributes": ["A", "B"],
                                                                                "top_k": 8})])], ["r1", "r2"]))


def test_collector_classifies_runs_by_doc_11_2():
    ok = {"n_calls": 14, "matched": 14, "foreign_tasks": 0, "truncated": []}
    assert co.validity(ok, {"outcome": "final_table", "status": "ok"}, []) == ("final_table", [], [])
    cls, faults, _ = co.validity({**ok, "matched": 13}, {"outcome": "final_table", "status": "ok"}, None)
    assert cls == "engine_fault" and faults == ["audit matched 13/14"]
    cls, faults, flags = co.validity({**ok, "truncated": ["x"]}, {"outcome": "turn_timeout", "status": "ok"}, [])
    assert cls == "turn_timeout" and not faults and flags == ["truncated: 1", "review: turn_timeout"]
    assert co.validity(ok, {"outcome": "final_table"}, ["foreign request"])[0] == "engine_fault"
    assert co.cell_seeds({"arm": "D", "a": 2, "t": 3}) == (2, 3)
    assert co.cell_seeds({"arm": "T", "k": 5}) == (None, 5) and co.cell_seeds({"arm": "A", "k": 6}) == (6, None)
    assert co.cell_seeds({"arm": "P-row", "k": 1}) == (None, None)
    assert co.sm_change(True, False, True, "x", "y") == "fixed" and co.sm_change(False, None, None, "x", "y") == \
        "changed_unannotated"
    assert co.sm_change(True, True, True, "x", "x") == "unchanged" and co.sm_change(True, None, True, None, "x") == \
        "no_initial"


def test_collector_keeps_a_client_retry_after_timeout_and_flags_it():
    http = lambda t, s, lat: {"date": "2026/11/14", "time": t, "status": s, "latency": lat}
    full = {"summary": {"n_calls": 2, "matched": 2, "foreign_tasks": 1, "truncated": []},
            "calls": [{"span_id": "driver:5", "task": 1, "n_tokens": 900, "http": http("01:20:00", 200, "30s")},
                      {"span_id": "driver:30", "task": 2, "n_tokens": 14069, "http": http("01:39:08", 500, "10m0s")}],
            "foreign": [{"task": 3, "n_tokens": 14069, "http": http("01:48:43", 200, "9m35s")}]}
    retries = co.client_retries(full)
    assert [(r["span_id"], r["retry_task"]) for r in retries] == [("driver:30", 3)]
    audit = {**full["summary"], "client_retries": retries}
    problem = ["1 request(s) from another client during the run"]
    cls, faults, flags = co.validity(audit, {"outcome": "final_table", "status": "ok"}, problem)
    assert cls == "final_table" and not faults and flags == ["client retry after timeout: driver:30"]
    other = {**full, "foreign": [{"task": 4, "n_tokens": 500, "http": http("01:48:43", 200, "9m35s")}]}
    assert co.client_retries(other) == []                              # a different prompt is a real other client
    late = {**full, "foreign": [{"task": 3, "n_tokens": 14069, "http": http("01:58:43", 200, "9m35s")}]}
    assert co.client_retries(late) == []                               # did not start when the call was cut
    cls, faults, _ = co.validity({**full["summary"], "client_retries": []}, {"outcome": "final_table"}, problem)
    assert cls == "engine_fault" and faults == ["1 foreign tasks", "validate: 1 problems"]


def test_figures_strip_matrix_ranks_answers_and_writes_files(tmp_path):
    sys.path.insert(0, str(E4))
    import figures as fg
    import pandas as pd
    ids = [f"r{i}" for i in range(4)]
    items = pd.DataFrame([{"run_id": r, "source_column": c, "pred": p, "correct": str(p == g) if g else "",
                           "gold": g} for r, preds in zip(ids, (["x", "a"], ["x", "a"], ["y", "a"], [None, "a"]))
                          for c, p, g in zip(("unstable", "stable"), preds, ("x", ""))])
    order, codes, correct, has_gold = fg.strip_matrix(items, ids)
    assert order == ["unstable", "stable"] and list(has_gold) == [True, False]
    assert codes[0].tolist() == [0, 0, 1, 2] and codes[1].tolist() == [0, 0, 0, 0]
    assert correct[0].tolist() == [True, True, False, False]
    runs = pd.DataFrame([{"run_id": r, "study": "s", "arm": arm, "a": a, "t": t, "k": None, "step": r}
                         for r, arm, a, t in zip(ids, ("Z1", "D", "D", "D"), (None, 2, 1, 1), (None, 1, 2, 1))])
    assert fg.run_order(runs, "s") == [("Z", ["r0"]), ("D", ["r3", "r2", "r1"])]
    assert fg.fig1(runs, items, "s", tmp_path).exists()


# ------------------------------------------------------------------ stage 2 (doc §9.5)

def test_collector_gives_the_stage2_sampled_arms_both_seeds_k():
    assert co.cell_seeds({"arm": "Qp", "k": 3}) == (3, 3) and co.cell_seeds({"arm": "Q", "k": 5}) == (5, 5)
    assert co.cell_seeds({"arm": "V", "k": 2}) == (2, 2)
    assert co.cell_seeds({"arm": "VZ", "k": 1}) == (None, None)       # T=0 value matching


def test_collector_flattens_hbench_value_matching_summary():
    s = {"n_items": 9, "all_but_no_legal_target": {"n_items": 8, "micro": 0.75, "macro_by_task": 0.7, "coverage": 1.0},
         "categorical": {"n_items": 6, "micro": 0.5}, "no_legal_target": {"n_items": 1, "micro": 1.0}}
    f = co.vm_run_fields(s)
    assert (f["vm_items"], f["vm_micro"], f["vm_macro_by_task"], f["vm_coverage"]) == (8, 0.75, 0.7, 1.0)
    assert f["vm_micro_categorical"] == 0.5 and f["vm_micro_no_legal_target"] == 1.0
    assert f["vm_micro_age_conversion"] is None                       # category absent from this study


def test_collector_lists_tool_errors_by_tool_and_type():
    res = [{"tool": "match_values", "error_type": None}, {"tool": "rank_value_matches", "error_type": "ValueError"},
           {"tool": "rank_value_matches", "error_type": "ValidationError"},
           {"tool": "rank_value_matches", "error_type": "ValueError"}]
    assert co.tool_errors(res) == "rank_value_matches ValueError x2; rank_value_matches ValidationError x1"
    assert co.tool_errors([{"tool": "match_schema", "error_type": None}]) == ""


def test_analysis_separates_value_matching_runs():
    import pandas as pd
    runs = pd.DataFrame({"run_id": ["a", "b", "c"], "task": ["sm", "vm_pairs", None]})
    sm, vm = an.split_tasks(runs)
    assert list(sm.run_id) == ["a", "c"] and list(vm.run_id) == ["b"]
    sm, vm = an.split_tasks(runs.drop(columns="task"))                 # stage-1 tables have no task column
    assert list(sm.run_id) == ["a", "b", "c"] and vm.empty


def _stage2_tables():
    """One study with a T=0 reference, a complete 4 x 4 grid and the stage-2 sampling arms on two columns: "x"
    follows the agent seed in the grid and has gold x1, "y" never changes and has no gold."""
    import pandas as pd
    runs, items, trajs = [], [], {}

    def add(rid, arm, a=None, t=None, k=None, x="x1", x0="x1"):
        runs.append({"run_id": rid, "study": "s", "arm": arm, "step": f"s:{rid}", "a": a, "t": t, "k": k,
                     "outcome": "final_table", "top1_correct": int(x == "x1"), "unannotated_claims": 0})
        for col, p, p0, g in (("x", x, x0, "x1"), ("y", "y", "y", "")):
            items.append({"run_id": rid, "study": "s", "source_column": col, "pred": p, "gold": g, "annotated": bool(g),
                          "correct": (p == g) if g else None, "initial_pred": p0, "change": "unchanged"})
        trajs[rid] = {"steps": [], "tool_results": [{"result_sha": "m"}], "llm": {"driver": [], "mcp": []}}

    add("z1", "Z1")
    for a_, t_ in zip(A, T):
        add(f"d{a_}{t_}", "D", a=int(a_), t=int(t_), x=f"x{a_}")
    for k, x in zip((1, 2, 3), ("x1", "x1", "x2")):                   # Magneto's x1 every time; the agent moves one
        add(f"qp{k}", "Qp", a=k, t=k, k=k, x=x)
    for k in (1, 2):
        add(f"q{k}", "Q", a=k, t=k, k=k)
    runs = pd.DataFrame(runs)
    for c in ("a", "t", "k"):
        runs[c] = pd.to_numeric(runs[c]).astype("Int64")
    return runs, pd.DataFrame(items), trajs


def test_c1_reports_the_stage2_sampling_arms_like_the_greedy_arms():
    runs, items, trajs = _stage2_tables()
    c1df, cols = an.c1(runs, items, trajs)
    qp = c1df[c1df.arm == "Qp"].iloc[0]
    assert qp.n_runs == 3 and qp.D_all == pytest.approx(1 / 3) and qp.D_initial == 0
    assert qp["pass@1"] == pytest.approx(2 / 3) and qp["pass@3"] == 1.0
    assert c1df[c1df.arm == "Q"].iloc[0].D_all == 0
    assert c1df[c1df.arm == "D"].iloc[0].D_initial == 0               # the agent alone moved column x
    assert cols.set_index("source_column").loc["x", "Qp_distinct"] == 2


def test_c2_compares_the_stage2_sampling_arms_with_the_grid():
    runs, items, _ = _stage2_tables()
    c2df, _, info, _ = an.c2(runs, items, n_boot=40, seed=0)
    est = c2df.set_index(["scope", "statistic"]).estimate
    assert est["s", "D_B"] == pytest.approx(0.5)                      # x differs whenever the agent seeds do
    assert est["s", "D_Qp"] == pytest.approx(1 / 3) and est["s", "D_Qp_over_DB"] == pytest.approx(2 / 3)
    assert est["s", "D_Q"] == 0 and est["s", "D_Q_over_DB"] == 0
    assert (info["s"]["n_Qp"], info["s"]["n_Q"]) == (3, 2)


def test_vm_tables_measure_disagreement_and_cross_process_identity():
    import pandas as pd
    runs = pd.DataFrame([{"run_id": r, "study": "clark", "arm": arm, "k": k, "step": f"clark:{arm}{k}", "tool_errors": e}
                         for r, arm, k, e in (("z1", "VZ", 1, ""), ("z2", "VZ", 2, ""),
                                              ("v1", "V", 1, "rank_value_matches ValueError x1"), ("v2", "V", 2, ""),
                                              ("v3", "V", 3, ""))])
    preds = {"z1": "abq", "z2": "abq", "v1": "abq", "v2": "abr", "v3": "xbs"}   # answers to items i1, i2, o1
    gold = {"i1": "x", "i2": "b", "o1": "q"}                            # o1: a pair the task did not name
    items = pd.DataFrame([{"run_id": r, "item_id": i, "category": "categorical", "pred": p[n], "correct": p[n] == gold[i],
                           "attempted": True, "in_task": i != "o1"}
                          for r, p in preds.items() for n, i in enumerate(("i1", "i2", "o1"))])
    same = {"driver": [["agent", "q", "o", None, 1]], "mcp": []}
    trajs = {r: {"llm": same if r.startswith("z") else {"driver": [[r]], "mcp": []}} for r in preds}
    arms, per_item = an.vm_tables(runs, items, trajs)
    a = arms.set_index("arm")
    assert a.loc["VZ", "D"] == 0 and a.loc["VZ", "bitwise_equal_pairs"] == 1.0
    assert a.loc["V", "D"] == pytest.approx(1 / 3) and a.loc["V", "items_changed"] == 1
    assert a.loc["V", "bitwise_equal_pairs"] == 0 and a.loc["V", "runs_with_tool_errors"] == 1
    assert a.loc["V", "micro_mean"] == pytest.approx(2 / 3)
    assert per_item.set_index(["arm", "item_id"]).loc[("V", "i1"), "distinct"] == 2
    assert "o1" not in set(per_item.item_id) and a.loc["V", "n_items"] == 2


def test_collector_scores_value_matching_on_the_task_pairs_only():
    import pandas as pd
    vdf = pd.DataFrame([{"source_attribute": s, "target_attribute": t, "correct": c, "attempted": at}
                        for s, t, c, at in (("Gender", "gender", True, True), ("Gender", "gender", False, True),
                                            ("Race", "race", False, False), ("Age", "age_at_index", False, False))])
    f = co.vm_task_fields(vdf, {("Gender", "gender"), ("Race", "race")})
    assert f == {"vm_task_items": 3, "vm_task_micro": pytest.approx(1 / 3), "vm_task_coverage": pytest.approx(2 / 3)}
    assert co.vm_task_fields(vdf, set())["vm_task_items"] == 0


def _c2_rows(est: dict):
    import pandas as pd
    return pd.DataFrame([{"scope": s, "statistic": k, "estimate": v, "ci_seeds_columns_lo": v - 0.05,
                          "ci_seeds_columns_hi": v + 0.05} for (s, k), v in est.items()])


def test_stage2_predictions_apply_the_doc_thresholds():
    import pandas as pd
    c2df = _c2_rows({("clark", "D_B"): 0.29, ("clark", "D_Qp"): 0.23, ("clark", "D_Q"): 0.18,
                     ("mcdermott", "D_B"): 0.2, ("mcdermott", "D_agent_greedy"): 0.164,
                     ("mcdermott", "D_agent_greedy_over_DB"): 0.82, ("mcdermott", "D_tool_greedy_over_DB"): 0.82})
    fragile = "Histologic_Type; pN; Tumor_Site"
    c4df = pd.DataFrame([{"study": "clark", "run": "clark:P-row1", "same_final_mapping": False,
                          "columns_changed": fragile, "first_result_call": 1},
                         {"study": "clark", "run": "clark:P-hash1", "same_final_mapping": True, "columns_changed": "",
                          "first_result_call": None}]
                        + [{"study": s, "run": f"{s}:P-row{r}", "same_final_mapping": False, "columns_changed": "c",
                            "first_result_call": 1 if r < 3 else 2, "first_result_same_args": True,
                            "first_result_tool": "match_schema" if r < 3 else "rank_schema_matches"}
                           for s in ("mcdermott", "wang") for r in (1, 2, 3)])
    cols = pd.DataFrame([{"study": "clark", "source_column": c, "Q_distinct": d}
                         for c, d in (("Histologic_Type", 1), ("pN", 2), ("Tumor_Site", 3), ("Age", 2))])
    got = {r["id"]: r for r in an.stage2_predictions(c2df, cols, c4df)}
    verdicts = {k: v["verdict"] for k, v in got.items()}
    assert verdicts == {"S2.1": "not held", "S2.2": "held", "S2.3": "not held", "S2.4": "not held",
                        "P6 mcdermott T": "held", "P6 mcdermott A": "not held", "P7 mcdermott": "not held",
                        "P7 wang": "not held"}
    assert "pN, Tumor_Site" in got["S2.3"]["observed"]
    assert "same call in 3/3 (match_schema 2, rank_schema_matches 1)" in got["P7 mcdermott"]["observed"]


def test_c4_names_the_first_tool_result_that_differs():
    import pandas as pd
    runs = pd.DataFrame([{"run_id": r, "study": "s", "arm": arm, "step": f"s:{arm}", "top1_correct": 5}
                         for r, arm in (("z", "Z1"), ("p", "P-row1"))])
    items = pd.DataFrame([{"run_id": r, "source_column": "x", "pred": v} for r, v in (("z", "a"), ("p", "b"))])
    src = {"source_dataset_path": "/x/s.csv"}
    steps = [("p1", [("match_schema", src)]), ("p2", [("rank_schema_matches", src)])]
    z, p = _traj(steps, ["m", "r1"]), _traj(steps, ["m", "r2"])     # same calls; the ranking came back different
    for tr in (z, p):
        for res, (_, calls) in zip(tr["tool_results"], steps):
            res.update(tool=calls[0][0], args_sha=calls[0][0])
    row = an.c4(runs, items, {"z": z, "p": p}).iloc[0]
    assert (row.first_result_call, row.first_result_tool, row.first_result_same_args) == (2, "rank_schema_matches", True)
    short = _traj(steps[:1], ["m"])                                   # one run stopped before the second call
    short["tool_results"][0].update(tool="match_schema", args_sha="match_schema")
    row = an.c4(runs, items, {"z": z, "p": short}).iloc[0]
    assert row.first_result_call == 2 and row.first_result_tool is None


def test_extension_rule_fires_only_below_0_1():
    assert an.extension_rule(_c2_rows({("clark", "D_Qp"): 0.23, ("clark", "D_Q"): 0.18}))["status"] == "does not fire"
    assert an.extension_rule(_c2_rows({("clark", "D_Qp"): 0.23, ("clark", "D_Q"): 0.08}))["status"] == "fires"
    assert an.extension_rule(_c2_rows({("clark", "D_B"): 0.29}))["status"] == "pending"


def test_figures_order_the_sampling_settings_and_write_the_dose_figure(tmp_path):
    import figures as fg
    import pandas as pd
    runs = pd.DataFrame([{"run_id": r, "study": "clark", "arm": arm, "a": a, "t": t, "k": k, "step": r,
                          "top1_correct": n, "n_annotated": 14}
                         for r, arm, a, t, k, n in (("z", "Z1", None, None, None, 12), ("d", "D", 1, 1, None, 11),
                                                    ("qp2", "Qp", 2, 2, 2, 11), ("qp1", "Qp", 1, 1, 1, 12),
                                                    ("q1", "Q", 1, 1, 1, 12))])
    assert [g for g, _ in fg.run_order(runs, "clark")] == ["Z", "D", "Qp", "Q"]
    assert dict(fg.run_order(runs, "clark"))["Qp"] == ["qp1", "qp2"]
    c2 = pd.DataFrame([{"scope": "clark", "statistic": k, "estimate": v, "ci_seeds_lo": v - 0.05,
                        "ci_seeds_hi": v + 0.05} for k, v in (("D_B", 0.29), ("D_Qp", 0.23), ("D_Q", 0.18))])
    rows = fg.dose_rows(c2, "clark")
    assert [r["arm"] for r in rows] == ["Z", "Q", "Qp", "D"] and rows[0]["estimate"] == 0
    assert rows[-1]["estimate"] == 0.29
    assert fg.fig4(c2, runs, tmp_path).exists()
