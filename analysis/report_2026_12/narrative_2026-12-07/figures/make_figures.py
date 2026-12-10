"""Figures 1, 2, 2B, 2C and 4-6 for the final report and talk (storyline v2), minimal-text versions.

Reads result files under `final project/docs/` and the E4 collect output under
`~/hbench_raw/` (read-only). Writes PNG and PDF figures and `figure_data.csv`
(every plotted number with its source) next to this script. Calls no model.

Run from anywhere:
    MPLCONFIGDIR=<scratch dir> ~/venvs/harmonize/bin/python -I make_figures.py

Each figure is written twice:
    <name>.png / .pdf          with a short title (for sharing and review)
    <name>_notitle.png / .pdf  no title (slides and report: the slide title or caption carries the claim)
"""
import csv
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent.parent  # final project/docs
E4 = DOCS / "e4_analysis_s1s2"  # E4 collect output, copied into this folder
if not E4.is_dir():
    E4 = Path.home() / "hbench_raw" / "e4_analysis_s1s2"  # original location (read-only)

# Light-mode tokens from the dataviz reference palette.
BLUE = "#257de0"        # categorical slot 1: the series the figure is about
BLUE_LIGHT = "#6aabf1"  # lighter step of the same ramp: the spread of a range
GRAY = "#8c8c8c"        # de-emphasis: context series
BOX = "#f1f1f1"         # diagram steps
ARROW = "#9a9a9a"       # diagram arrows
INK = "#191919"         # primary text
INK2 = "#666666"        # secondary text
AXIS = "#c2c2c2"        # baseline and connectors
REF = "#b5b5b5"         # reference lines
ORANGE = "#f47230"      # categorical slot 2: wrong answers in the run grid (Figure 2B)
CELL = "#dadada"        # quiet cell: a right answer in the run grid
SURFACE = "#ffffff"

_names = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((n for n in ("Helvetica Neue", "Arial", "Helvetica") if n in _names), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT,
    "font.size": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

ROWS = []  # rows for figure_data.csv


def record(figure, label, value, num=None, den=None, unit="", source=""):
    ROWS.append({"figure": figure, "label": label, "value": value, "numerator": num,
                 "denominator": den, "unit": unit, "source": source})


# ---------------------------------------------------------------- data

def canon(v):
    return v if v not in ("", None) else "NONE"


def load_data():
    d = {}

    # Figure 4A: first pass (2 candidates) and Magneto with 10 candidates, per model.
    src = "opus_runs_2026-11-19/headlines.json"
    head = json.load(open(DOCS / src, encoding="utf-8"))
    tab = {(r["model"], r["condition"]): r for r in head["table"]}
    d["k"] = {m: (tab[(m, "first_pass_k2")]["correct"], tab[(m, "m6_k10")]["correct"])
              for m in ("qwen", "codex", "opus")}
    assert all(tab[(m, c)]["annotated"] == 165 for m in ("qwen", "codex", "opus")
               for c in ("first_pass_k2", "m6_k10"))
    for m, (k2, k10) in d["k"].items():
        record("4A", f"{m} first pass, 2 candidates", k2, k2, 165, "correct columns", src)
        record("4A", f"{m} Magneto, 10 candidates", k10, k10, 165, "correct columns", src)

    # Ceilings: columns whose right answer is among the 2 / 10 retrieved candidates.
    src = "opus_runs_2026-11-19/three_model_per_column.csv"
    ranks = [int(r["gold_rank_in_10"]) for r in csv.DictReader(open(DOCS / src, encoding="utf-8"))
             if r["model"] == "qwen" and r["condition"] == "m6_k10"]
    assert len(ranks) == 165
    d["ceil2"] = sum(1 <= x <= 2 for x in ranks)
    d["ceil10"] = sum(x >= 1 for x in ranks)
    record("4A", "best possible with 2 candidates", d["ceil2"], d["ceil2"], 165, "columns", src)
    record("4A", "best possible with 10 candidates", d["ceil10"], d["ceil10"], 165, "columns", src)

    # Figures 4B, 6A, 6B: one row per source column, the 8 studies with a completed
    # Qwen write-back run. Qwen write-back targets under rule A (Freya's choice).
    src = "qwen_writeback9_2026-11-20/qwen_wb_columns.csv"
    rows = [r for r in csv.DictReader(open(DOCS / src, encoding="utf-8"))
            if r["qwen_wb_status"] == "complete"]
    rsrc = "qwen_writeback9_runs_2026-11-20/rule_a_rescore.json"
    rule_a = {}
    for run in json.load(open(DOCS / rsrc, encoding="utf-8"))["runs"]:
        for c in run.get("targets_changed_by_repair") or []:
            rule_a[(run["study"], c["source"])] = canon(c["draft"])
    assert len(rows) == 308 and len(rule_a) == 8

    def qwen_wb(r):
        return rule_a.get((r["study"], r["column"]), canon(r["qwen_wb_saved"]))

    ann = [r for r in rows if r["annotated"] == "True"]
    unann = [r for r in rows if r["annotated"] != "True"]

    def in_top10(r):
        v = r["gold_retrieval_rank"]
        return v.isdigit() and 1 <= int(v) <= 10

    inside = [r for r in ann if in_top10(r)]
    beyond = [r for r in ann if not in_top10(r)]
    assert (len(ann), len(inside), len(beyond)) == (133, 121, 12)
    d["list"] = {}
    for key, col in (("qwen", "qwen_wb_right"), ("codex", "codex_wb_right"),
                     ("opus1", "opus_r1_right"), ("opus2", "opus_r2_right")):
        a = sum(r[col] == "True" for r in inside)
        b = sum(r[col] == "True" for r in beyond)
        d["list"][key] = (a, b)
        record("4B", f"{key} right, answer in top 10", round(a / len(inside), 3), a, len(inside), "share", src)
        record("4B", f"{key} right, answer beyond top 10", round(b / len(beyond), 3), b, len(beyond), "share", src)
    d["n_inside"], d["n_beyond"] = len(inside), len(beyond)

    pairs = [
        ("rerun", "Opus run 1 vs run 2", lambda r: canon(r["opus_r1_saved"]), lambda r: canon(r["opus_r2_saved"])),
        ("codex_opus", "Codex vs Opus", lambda r: canon(r["codex_wb_saved"]), lambda r: canon(r["opus_r1_saved"])),
        ("qwen_codex", "Qwen vs Codex", qwen_wb, lambda r: canon(r["codex_wb_saved"])),
        ("qwen_opus", "Qwen vs Opus", qwen_wb, lambda r: canon(r["opus_r1_saved"])),
        ("flow", "Qwen: BDI-Kit flow vs write-back", lambda r: canon(r["qwen_old_saved"]), qwen_wb),
    ]
    d["ladder"] = {}
    for key, label, fa, fb in pairs:
        n = sum(fa(r) != fb(r) for r in rows)
        d["ladder"][key] = n / len(rows)
        record("6A", label, round(n / len(rows), 4), n, len(rows), "share of columns", f"{src}; {rsrc}")
    d["n_cols"] = len(rows)

    d["nomatch"] = {}
    for key, label, f in (("qwen_old", "Qwen, BDI-Kit flow", lambda r: canon(r["qwen_old_saved"])),
                          ("qwen_wb", "Qwen, write-back", qwen_wb),
                          ("codex", "Codex, write-back", lambda r: canon(r["codex_wb_saved"])),
                          ("opus1", "Opus run 1, write-back", lambda r: canon(r["opus_r1_saved"])),
                          ("opus2", "Opus run 2, write-back", lambda r: canon(r["opus_r2_saved"]))):
        n = sum(f(r) == "NONE" for r in unann)
        d["nomatch"][key] = (n, len(unann))
        record("6B", label, round(n / len(unann), 3), n, len(unann), "share of unscored columns", f"{src}; {rsrc}")

    # Figure 5: runs whose final table differs from the saved mapping.
    esrc = "e7_analysis_2026-11-16/out/runs.csv"
    e4 = [r for r in csv.DictReader(open(DOCS / esrc, encoding="utf-8"))
          if r["runset"] == "E4" and r["task"] == "sm"]
    samp = [r for r in e4 if float(r["temperature"]) > 0]
    greedy = [r for r in e4 if float(r["temperature"]) == 0]
    osrc = "e7_analysis_2026-11-16/out_oos/runs.csv"
    # New T=0 studies only; clark:Z3 repeats an E4 greedy run and is left out (E7 summary).
    oos = [r for r in csv.DictReader(open(DOCS / osrc, encoding="utf-8")) if r["label"] != "clark:Z3"]

    def bad(rs):
        return sum(int(r["n_O"] or 0) > 0 for r in rs)

    d["mismatch"] = {
        "qwen_sampled": (bad(samp), len(samp)),
        "qwen_t0": (bad(greedy) + bad(oos), len(greedy) + len(oos)),
    }
    assert d["mismatch"] == {"qwen_sampled": (12, 76), "qwen_t0": (1, 38)}
    for key in ("qwen_sampled", "qwen_t0"):
        n, t = d["mismatch"][key]
        record("5", f"{key}, BDI-Kit flow", round(n / t, 3), n, t, "share of runs", f"{esrc}; {osrc}")
    for key, csrc in (("codex", "codex_runs_2026-11-19/e7_historical_reaudit/summary.json"),
                      ("opus", "opus_runs_2026-11-19/e7/summary.json")):
        s = json.load(open(DOCS / csrc, encoding="utf-8"))
        d["mismatch"][key] = (s["with_detected_mismatch"], s["assessable"])
        record("5", f"{key}, BDI-Kit flow", round(s["with_detected_mismatch"] / s["assessable"], 3),
               s["with_detected_mismatch"], s["assessable"], "share of runs", csrc)
    # Write-back runs with any table-vs-state difference: none.
    # Codex 10 [codex_qwen_comparison_2026-11-19/INSIGHTS.md, insight 9]; Opus 10 + 10
    # [opus_runs_2026-11-19/writeback_v1*/writeback_audit/summary.json]; Qwen 7 + Clark
    # [qwen_writeback9_2026-11-20/RESULTS.md, P1].
    for wsrc in ("opus_runs_2026-11-19/writeback_v1/writeback_audit/summary.json",
                 "opus_runs_2026-11-19/writeback_v1_r2/writeback_audit/summary.json"):
        t = json.load(open(DOCS / wsrc, encoding="utf-8"))["totals_verified_cases"]
        assert t["schema_displayed"] == t["schema_matching"] == t["schema_saved"]
    d["mismatch"]["writeback"] = (0, 38)
    record("5", "write-back flow, all three models", 0.0, 0, 38, "share of runs",
           "INSIGHTS.md insight 9; opus writeback audits; qwen_writeback9 RESULTS.md P1")

    assert d["k"] == {"qwen": (125, 137), "codex": (125, 148), "opus": (126, 148)}
    assert (d["ceil2"], d["ceil10"]) == (127, 149)
    d["turn"], grid = load_turn()
    d["rank"], d["strip"] = load_turn_by_rank(grid)
    d["sources"] = load_sources()
    d["example"] = load_example()
    return d


def load_sources():
    """Figure 2C: how often a column's answer changes between two runs (pairwise disagreement, averaged
    over columns) when one source of randomness at a time is on. E4, clark and mcdermott, all 38 columns
    (the two studies where every arm ran). Agent and tool are the two LLMs: the BDI-Kit agent and the
    reranker inside its matching tool (Magneto)."""
    studies = ("clark", "mcdermott")
    runs = {r["run_id"]: r for r in csv.DictReader(open(E4 / "runs.csv", encoding="utf-8"))
            if r["study"] in studies and r["task"] == "sm" and r["valid"] == "True"}
    pred = {}
    for it in csv.DictReader(open(E4 / "items.csv", encoding="utf-8")):
        if it["run_id"] in runs:
            pred.setdefault((it["study"], it["source_column"]), {})[it["run_id"]] = it["pred"]

    def blk(st, b):
        return sorted((r for r in runs.values() if r["study"] == st and r["block"] == b),
                      key=lambda r: (r["replicate"], r["seed"], r["tool_seed"], r["row_order"]))

    def pairs(st, setting):
        if setting == "both_t1":  # grid pairs whose agent seed and tool seed both differ (D_B)
            return [(a, b) for a, b in itertools.combinations(blk(st, "D"), 2)
                    if a["seed"] != b["seed"] and a["tool_seed"] != b["tool_seed"]]
        if setting == "agent_t0":  # T arm: agent T=0, tool T=1
            return list(itertools.combinations(blk(st, "T"), 2))
        if setting == "tool_t0":   # A arm: agent T=1, tool T=0
            return list(itertools.combinations(blk(st, "A"), 2))
        if setting == "both_t0":   # Z: both T=0 (clark ran twice)
            return list(itertools.combinations(blk(st, "Z"), 2))
        if setting == "rows":      # both T=0, the same table with its rows shuffled, against the original
            return [(q, blk(st, "Z")[0]) for q in blk(st, "P-row")]
        raise ValueError(setting)

    out = {}
    for setting in ("both_t1", "agent_t0", "tool_t0", "both_t0", "rows"):
        per_col = []
        for k in sorted(pred):
            ps = pairs(k[0], setting)
            if ps:
                per_col.append(sum(pred[k][a["run_id"]] != pred[k][b["run_id"]] for a, b in ps) / len(ps))
        out[setting] = (sum(per_col) / len(per_col), len(per_col))
    expect = {"both_t1": 0.2376, "agent_t0": 0.1935, "tool_t0": 0.2002, "both_t0": 0.0, "rows": 0.1491}
    assert all(abs(out[k][0] - v) < 0.002 for k, v in expect.items()), out
    assert [out[k][1] for k in expect] == [38, 38, 38, 16, 38]
    src = ("~/hbench_raw/e4_analysis_s1s2/runs.csv and items.csv (clark, mcdermott; blocks D, T, A, Z, P-row); "
           "per-study values match E4_Design_2026-11-12.md section 13")
    names = {"both_t1": "both LLMs at T=1 (app default)", "agent_t0": "only the agent at T=0",
             "tool_t0": "only the tool's LLM at T=0", "both_t0": "both at T=0 (clark's two runs)",
             "rows": "both at T=0, rows shuffled vs original order"}
    for k, (v, n) in out.items():
        record("2C", f"answer changes between two runs: {names[k]}", round(100 * v, 1), None, n, "% of columns", src)
    return out


def load_example():
    """The tool-call slide's example: Codex on clark, BDI-Kit's own flow. The row comes from the run's final
    message (claims.md); the saved state and the update count from the E7 re-audit of the Codex runs."""
    base = DOCS / "codex_runs_2026-11-19"
    rows = [r for r in csv.DictReader(open(base / "e7_historical_reaudit" / "rows_sm.csv", encoding="utf-8"))
            if r["study"] == "clark" and r["src"] == "Tumor/Normal"]
    runs = [r for r in csv.DictReader(open(base / "e7_historical_reaudit" / "runs.csv", encoding="utf-8"))
            if r["run_id"] == rows[0]["run_id"]]
    assert len(rows) == 1 and len(runs) == 1
    r, run = rows[0], runs[0]
    claims = (base / "raw" / r["run_id"] / "claims.md").read_text(encoding="utf-8")
    line = "| `Tumor/Normal` | `tissue_type` | \u26a0\ufe0f AI-corrected | From `tumor_regression_grade`; tumor vs. normal tissue |"
    assert line in claims, "the quoted row is not in the final message"
    assert (r["claim"], r["state"], r["orig"], r["n_updates"]) == ("tissue_type", "tumor_regression_grade",
                                                                   "tumor_regression_grade", "0")
    assert (r["claim_correct"], r["state_correct"], r["gold"]) == ("True", "False", "tissue_type")
    assert (run["n_upd_sm"], run["n_rows_corrected"], run["n_A_corrected_not_applied"]) == ("0", "8", "8")
    src = f"codex_runs_2026-11-19/raw/{r['run_id']}/claims.md; e7_historical_reaudit/rows_sm.csv and runs.csv"
    record("slide", "example: save-tool (update) calls in the Codex clark run", 0, None, None, "calls", src)
    record("slide", "example: rows marked AI-corrected and not applied", 8, 8, 8, "rows", src)
    return {"model": "Codex", "study": "clark", "column": "Tumor/Normal", "claim": "tissue_type",
            "status": "AI-corrected", "reason_1": "From tumor_regression_grade;", "reason_2": "tumor vs. normal tissue",
            "state": "tumor_regression_grade", "n_save_calls": 0, "n_corrected": 8}


def load_turn():
    """Figure 2: E4's three grid studies (clark, mcdermott, wang), 48 scored columns.

    T=1: the 16 runs of the 4 x 4 grid of agent and tool seeds at the app's default
         sampling (agent and tool both T=1.0, top_p 1.0), block D.
    T=0: agent and tool both at T=0, block Z: one run per study, two for clark.
    """
    studies = ("clark", "mcdermott", "wang")
    runs = {r["run_id"]: r for r in csv.DictReader(open(E4 / "runs.csv", encoding="utf-8"))
            if r["study"] in studies and r["task"] == "sm" and r["valid"] == "True" and r["block"] in ("D", "Z")}
    pred, corr, ann = {}, {}, {}
    for it in csv.DictReader(open(E4 / "items.csv", encoding="utf-8")):
        if it["run_id"] in runs:
            key = (it["study"], it["source_column"])
            pred.setdefault(key, {})[it["run_id"]] = it["pred"]
            corr.setdefault(key, {})[it["run_id"]] = it["correct"] == "True"
            ann[key] = it["annotated"] == "True"
    scored = [k for k in pred if ann[k]]
    grid = {s: [r for r in runs.values() if r["study"] == s and r["block"] == "D"] for s in studies}
    zero = {s: sorted([r for r in runs.values() if r["study"] == s and r["block"] == "Z"],
                      key=lambda r: r["replicate"]) for s in studies}
    assert len(scored) == 48 and all(len(g) == 16 for g in grid.values())
    assert all(r["temperature"] == r["tool_temperature"] == "1.0" for g in grid.values() for r in g)
    assert all(r["temperature"] == r["tool_temperature"] == "0.0" for z in zero.values() for r in z)
    # Changed on re-run at T=1: pairs of grid runs whose agent seed and tool seed both differ
    # (the D_B pairs of E6 §4.3), over every scored column.
    changed = pairs = flips = 0
    for k in scored:
        for a, b in itertools.combinations(grid[k[0]], 2):
            if a["seed"] != b["seed"] and a["tool_seed"] != b["tool_seed"]:
                pairs += 1
                changed += pred[k][a["run_id"]] != pred[k][b["run_id"]]
                flips += corr[k][a["run_id"]] != corr[k][b["run_id"]]
    # Changed on re-run at T=0: clark's two T=0 runs (the only grid study run twice at T=0).
    z1, z2 = (r["run_id"] for r in zero["clark"])
    clark = [k for k in scored if k[0] == "clark"]
    assert all(pred[k][z1] == pred[k][z2] for k in pred if k[0] == "clark")  # all 16 clark columns
    t = {"changed_t1": (changed, pairs),
         "changed_t0": (sum(pred[k][z1] != pred[k][z2] for k in clark), len(clark)),
         "wrong_t1": (sum(not corr[k][r["run_id"]] for k in scored for r in grid[k[0]]), 16 * len(scored)),
         "wrong_t0": (sum(not corr[k][zero[k[0]][0]["run_id"]] for k in scored), len(scored))}
    assert t == {"changed_t1": (488, 3456), "changed_t0": (0, 14),
                 "wrong_t1": (140, 768), "wrong_t0": (8, 48)} and flips == 208
    src = ("~/hbench_raw/e4_analysis_s1s2/runs.csv and items.csv (clark, mcdermott, wang; blocks D and Z); "
           "matches E6_Analysis_and_Plan_2026-11-16.md §4.3, §4.4, §4.9")
    labels = {"changed_t1": "answer changed between two T=1 runs (scored column x run pair)",
              "changed_t0": "answer changed between clark's two T=0 runs (scored columns)",
              "wrong_t1": "wrong answer, T=1 runs (scored column x run)",
              "wrong_t0": "wrong answer, T=0 run (scored columns)"}
    for key, (n, m) in t.items():
        record("2", labels[key], round(100 * n / m, 1), n, m, "%", src)
    record("2", "flip between right and wrong, two T=1 runs (caption only)", round(100 * flips / pairs, 1),
           flips, pairs, "%", src)
    return t, {"corr": corr, "scored": scored, "grid": grid, "zero": zero}


def load_turn_by_rank(g):
    """Figure 2B: Figure 2's 48 columns grouped by where the right answer ranked in Magneto's
    retrieval list (top 10, Qwen M6 run): among the 2 candidates of the first pass, ranked 3-10
    (shown only if the agent rechecks the column), or outside the top 10.
    Per group: [wrong at T=1, column x runs at T=1, wrong at T=0, columns]."""
    src = "opus_runs_2026-11-19/three_model_per_column.csv"
    rank = {(r["study"], r["source_column"]): int(r["gold_rank_in_10"])
            for r in csv.DictReader(open(DOCS / src, encoding="utf-8"))
            if r["model"] == "qwen" and r["condition"] == "m6_k10"}  # 0 = not in the top 10

    def group(k):
        x = rank[k]
        return "top2" if 1 <= x <= 2 else ("r3_10" if x >= 3 else "out10")

    out = {"top2": [0, 0, 0, 0], "r3_10": [0, 0, 0, 0], "out10": [0, 0, 0, 0]}
    for k in g["scored"]:
        row = out[group(k)]
        row[0] += sum(not g["corr"][k][r["run_id"]] for r in g["grid"][k[0]])
        row[1] += len(g["grid"][k[0]])
        row[2] += not g["corr"][k][g["zero"][k[0]][0]["run_id"]]
        row[3] += 1
    assert out == {"top2": [5, 576, 0, 36], "r3_10": [43, 96, 2, 6], "out10": [92, 96, 6, 6]}
    where = {"top2": "among the 2 candidates shown first", "r3_10": "ranked 3-10",
             "out10": "outside the top 10"}
    s = f"Figure 2 runs joined with gold_rank_in_10 (qwen, m6_k10) from {src}"
    for key, (w1, n1, w0, n0) in out.items():
        record("2B", f"wrong at T=1, right answer {where[key]}", round(100 * w1 / n1, 1), w1, n1, "%", s)
        record("2B", f"wrong at T=0, right answer {where[key]}", round(100 * w0 / n0, 1), w0, n0, "%", s)

    # The run grid: columns on the shortlist first, then the rest; fewest wrong runs first in each block.
    # Rows: the 16 T=1 runs in agent-seed, tool-seed order (the same seed pair in every study), then T=0.
    def n_wrong(k):
        return sum(not g["corr"][k][r["run_id"]] for r in g["grid"][k[0]])

    on = sorted((k for k in g["scored"] if group(k) == "top2"), key=lambda k: (n_wrong(k), k))
    off = sorted((k for k in g["scored"] if group(k) != "top2"), key=lambda k: (n_wrong(k), k))
    order = {s: sorted(g["grid"][s], key=lambda r: (r["seed"], r["tool_seed"])) for s in g["grid"]}
    t1 = [[not g["corr"][k][order[k[0]][i]["run_id"]] for k in on + off] for i in range(16)]
    t0 = [not g["corr"][k][g["zero"][k[0]][0]["run_id"]] for k in on + off]
    assert len(on) == 36 and sum(map(sum, t1)) == 140 and sum(t0) == 8 and not any(t0[:36])
    assert sum(sum(row[:36]) for row in t1) == 5
    record("2B", "columns with the right answer on the shortlist (top 2)", 36, 36, 48, "columns", s)
    record("2B", "wrong T=1 cells, right answer off the shortlist", round(100 * 135 / 192, 1), 135, 192, "%", s)
    record("2B", "wrong at T=0, right answer off the shortlist", round(100 * 8 / 12, 1), 8, 12, "%", s)

    # T=0 run split by whether the right answer was ever among the candidates the model saw,
    # from the T=0 agent's logged calls as classified in E6 M6.
    m6src = "e6_analysis_2026-11-16/out_m6/m6_columns.csv"
    cls = {(r["study"], r["source_column"]): r["class"] for r in csv.DictReader(open(DOCS / m6src, encoding="utf-8"))}

    def never_shown(k):
        return cls[k] == "agent: reranked, gold not among its candidates" or (
            cls[k] == "agent: never reranked" and group(k) != "top2")

    split = {}
    for k in g["scored"]:
        cell_key = ("never" if never_shown(k) else "shown") + "_" + (
            "wrong" if not g["corr"][k][g["zero"][k[0]][0]["run_id"]] else "right")
        split[cell_key] = split.get(cell_key, 0) + 1
    assert split == {"shown_right": 40, "never_wrong": 8}
    s2 = f"{s}; classes from {m6src}"
    record("2B", "T=0: right answer shown to the model, answer right", 40, 40, 40, "columns", s2)
    record("2B", "T=0: right answer never shown to the model, answer wrong", 8, 8, 8, "columns", s2)
    return out, {"t1": t1, "t0": t0, "n_on": len(on), "split": split}


# ---------------------------------------------------------------- drawing helpers

KAPPA = 0.5523  # cubic Bezier approximation of a quarter circle


def _radii(ax, r_pt):
    bbox = ax.get_window_extent()
    xl, xh = ax.get_xlim()
    yl, yh = ax.get_ylim()
    px = r_pt / 72 * ax.figure.dpi
    return px * abs(xh - xl) / bbox.width, px * abs(yh - yl) / bbox.height


def rounded_hbar(ax, y, x1, h, color, x0=0.0, r_pt=3.5, zorder=2):
    """Horizontal bar from x0 to x1: square at x0, rounded corners at x1."""
    if x1 <= x0:
        return
    rx, ry = _radii(ax, r_pt)
    rx, ry = min(rx, (x1 - x0) / 2), min(ry, h / 2)
    yb, yt = y - h / 2, y + h / 2
    verts = [(x0, yb), (x1 - rx, yb),
             (x1 - rx + KAPPA * rx, yb), (x1, yb + ry - KAPPA * ry), (x1, yb + ry),
             (x1, yt - ry),
             (x1, yt - ry + KAPPA * ry), (x1 - rx + KAPPA * rx, yt), (x1 - rx, yt),
             (x0, yt), (x0, yb)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder))


def rounded_vbar(ax, x, y1, w, color, y0=0.0, r_pt=3.5, zorder=2):
    """Vertical bar from y0 up to y1: square at the baseline, rounded corners on top."""
    if y1 <= y0:
        return
    rx, ry = _radii(ax, r_pt)
    rx, ry = min(rx, w / 2), min(ry, (y1 - y0) / 2)
    xl, xr = x - w / 2, x + w / 2
    verts = [(xl, y0), (xl, y1 - ry),
             (xl, y1 - ry + KAPPA * ry), (xl + rx - KAPPA * rx, y1), (xl + rx, y1),
             (xr - rx, y1),
             (xr - rx + KAPPA * rx, y1), (xr, y1 - ry + KAPPA * ry), (xr, y1 - ry),
             (xr, y0), (xl, y0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder))


def add_title(fig, text, pad_in=0.3):
    w, h = fig.get_size_inches()
    fig.text(pad_in / w, 1 - 0.25 / h, text, ha="left", va="top", fontsize=15,
             fontweight="semibold", color=INK)


def bare(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def minimal_hbars(items, xmax, title, titled, width=7.5, left=1.9, header=None):
    """Labeled horizontal bars with no axis: every value is printed at its bar.

    items: ("tag", text) for a small group label, ("space",) for a gap, or
           ("bar", label, value, color, text) / ("range", label, lo, hi, text).
    header: optional line above the bars that names the measure (used when the figure has no title).
    """
    ys, y = [], 0.0
    for it in items:
        ys.append(y)
        y += {"tag": 0.72, "space": 0.3}.get(it[0], 0.92)
    plot_h = 0.44 * (ys[-1] + 1.0)
    top = (0.75 if titled else 0.15) + (0.5 if header else 0.0)
    bottom = 0.15
    height = top + plot_h + bottom
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left / width, bottom / height, (width - left - 0.3) / width, plot_h / height])
    if header:
        fig.text(0.3 / width, 1 - ((0.75 if titled else 0.15) + 0.05) / height, header, ha="left", va="top",
                 fontsize=13, color=INK2)
    ax.set_xlim(0, xmax)
    ax.set_ylim(ys[-1] + 0.5, -0.45)
    bare(ax)
    ax.set_xticks([])
    ax.axvline(0, color=AXIS, lw=1.0, zorder=1)
    ticks, labels = [], []
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    for it, y in zip(items, ys):
        if it[0] == "tag":
            ax.text(0.3 / width, y, it[1], transform=tr, ha="left", va="center", fontsize=11,
                    fontweight="semibold", color=INK2)
        elif it[0] == "bar":
            _, label, v, color, text = it
            rounded_hbar(ax, y, v, 0.5, color)
            ax.annotate(text, xy=(v, y), xytext=(8, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=13, color=INK)
            ticks.append(y)
            labels.append(label)
        elif it[0] == "range":
            _, label, lo, hi, text = it
            rounded_hbar(ax, y, hi, 0.5, BLUE_LIGHT)
            ax.add_patch(plt.Rectangle((0, y - 0.25), lo, 0.5, facecolor=BLUE, edgecolor="none", zorder=3))
            ax.annotate(text, xy=(hi, y), xytext=(8, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=13, color=INK)
            ticks.append(y)
            labels.append(label)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=12.5, color=INK)
    ax.tick_params(axis="y", pad=10)
    if titled:
        add_title(fig, title)
    return fig


# ---------------------------------------------------------------- figures

def fig4a(d, titled):
    """Dumbbell: 2 candidates (gray) -> 10 candidates (blue), with the best possible score."""
    models = [("qwen", "Qwen (local)"), ("codex", "Codex"), ("opus", "Opus")]
    width, left, right = 7.5, 1.6, 0.4
    plot_h, top, bottom = 2.7, (0.75 if titled else 0.15), 0.6
    height = top + plot_h + bottom
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width, plot_h / height])
    ax.set_xlim(116, 156)
    ax.set_ylim(2.95, -1.0)
    bare(ax)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xticks([120, 130, 140, 150])
    ax.tick_params(axis="x", length=3, color=AXIS, labelsize=11, labelcolor=INK2, pad=5)
    ax.set_xlabel("correct columns (of 165)", fontsize=11, color=INK2, labelpad=6)
    for x in (d["ceil2"], d["ceil10"]):
        ax.plot([x, x], [-0.45, 2.95], color=REF, lw=1.0, zorder=0)
        ax.text(x, -0.5, f"best possible: {x}", ha="center", va="bottom", fontsize=10.5, color=INK2)
    clear = dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none")
    for y, (key, _) in enumerate(models):
        k2, k10 = d["k"][key]
        ax.plot([k2, k10], [y, y], color=AXIS, lw=2.4, solid_capstyle="round", zorder=1)
        ax.scatter([k2], [y], s=150, color=GRAY, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.scatter([k10], [y], s=150, color=BLUE, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(f"{k10}", xy=(k10, y), xytext=(12, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=13, color=INK, bbox=clear, zorder=4)
    # Direct series labels under the bottom row replace a legend.
    last = len(models) - 1
    for x, text in ((d["k"]["opus"][0], "2 candidates"), (d["k"]["opus"][1], "10 candidates")):
        ax.annotate(text, xy=(x, last), xytext=(0, -14), textcoords="offset points",
                    ha="center", va="top", fontsize=11, color=INK2, bbox=clear, zorder=4)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m[1] for m in models], fontsize=12.5, color=INK)
    ax.tick_params(axis="y", pad=10)
    if titled:
        add_title(fig, "Same shortlist, same score")
    return fig


def fig4b(d, titled):
    """Grouped columns: share right when the answer is on the list vs off the list."""
    models = [("qwen", "Qwen", BLUE), ("codex", "Codex", GRAY), ("opus1", "Opus", GRAY)]
    width, left, right = 7.5, 0.5, 0.3
    plot_h, top, bottom = 2.6, (0.8 if titled else 0.2), 0.8
    height = top + plot_h + bottom
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left / width, bottom / height, (width - left - right) / width, plot_h / height])
    groups = [(0, f"Right answer on the list", d["n_inside"]),
              (1, f"Right answer not on the list", d["n_beyond"])]
    ax.set_xlim(-0.8, 7.0)
    ax.set_ylim(0, 112)
    bare(ax)
    ax.set_yticks([])
    ax.axhline(0, color=AXIS, lw=1.0, zorder=1)
    xticks, xlabels = [], []
    for g, (idx, gname, den) in enumerate(groups):
        base = g * 4.0
        for i, (key, name, color) in enumerate(models):
            x = base + i * 1.0
            v = 100 * d["list"][key][idx] / den
            rounded_vbar(ax, x, v, 0.62, color)
            ax.annotate(f"{v:.0f}%", xy=(x, v), xytext=(0, 5), textcoords="offset points",
                        ha="center", va="bottom", fontsize=13, color=INK)
            xticks.append(x)
            xlabels.append(name)
        ax.text(base + 1.0, -26, gname, ha="center", va="top", fontsize=12, fontweight="semibold",
                color=INK2, clip_on=False)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=12, color=INK)
    ax.tick_params(axis="x", pad=6)
    if titled:
        add_title(fig, "Off the list, only hosted models find the answer")
    return fig


def fig5(d, titled):
    m = d["mismatch"]

    def p(key):
        n, t = m[key]
        return 100 * n / t

    items = [("tag", "Agent saves"),
             ("bar", "Codex", p("codex"), BLUE, f"{p('codex'):.0f}%"),
             ("bar", "Opus", p("opus"), BLUE, f"{p('opus'):.0f}%"),
             ("bar", "Qwen, sampled", p("qwen_sampled"), BLUE, f"{p('qwen_sampled'):.0f}%"),
             ("bar", "Qwen, T=0", p("qwen_t0"), BLUE, f"{p('qwen_t0'):.0f}%"),
             ("space",),
             ("tag", "Code saves"),
             ("bar", "All three", p("writeback"), BLUE, "0%")]
    return minimal_hbars(items, 118, "Changes reported but never saved", titled)


def fig6a(d, titled):
    L = d["ladder"]
    lo, hi = 100 * min(L["codex_opus"], L["qwen_codex"], L["qwen_opus"]), \
        100 * max(L["codex_opus"], L["qwen_codex"], L["qwen_opus"])
    items = [("bar", "Re-run", 100 * L["rerun"], GRAY, f"{100 * L['rerun']:.1f}%"),
             ("range", "Switch model", lo, hi, f"{lo:.0f}–{hi:.0f}%"),
             ("bar", "Switch save flow", 100 * L["flow"], BLUE, f"{100 * L['flow']:.0f}%")]
    return minimal_hbars(items, 58, "Redesign moves 4–7× more answers than re-running", titled)


def fig6b(d, titled):
    N = d["nomatch"]

    def p(key):
        n, t = N[key]
        return 100 * n / t

    items = [("tag", "Agent saves"),
             ("bar", "Qwen", p("qwen_old"), BLUE, f"{p('qwen_old'):.0f}%"),
             ("space",),
             ("tag", "Code saves"),
             ("bar", "Qwen", p("qwen_wb"), BLUE, f"{p('qwen_wb'):.0f}%"),
             ("bar", "Codex", p("codex"), GRAY, f"{p('codex'):.0f}%"),
             ("bar", "Opus", p("opus1"), GRAY, f"{p('opus1'):.0f}%")]
    return minimal_hbars(items, 100, "Saying “no match” depends on the flow", titled)


def fig1(d, titled):
    """The agent under audit: four steps, then the two outputs the audit compares."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    width, plot_h = 7.5, 1.75
    top, bottom = (0.75 if titled else 0.15), 0.1
    height = top + plot_h + bottom
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, bottom / height, 1, plot_h / height])
    ax.set_xlim(0, width)  # data units are inches
    ax.set_ylim(0, plot_h)
    ax.axis("off")
    yc, bw, bh, gap = plot_h / 2, 1.0, 0.8, 0.34
    steps = ["Source\ncolumn", "Shortlist\n2 of 736", "LLM\npicks one", "Agent\nrechecks"]
    x0 = [0.3 + i * (bw + gap) for i in range(len(steps))]  # left edges

    def box(x, y, w, h, text, fc=BOX, ec="none"):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=fc, ec=ec, lw=1.2, zorder=1))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=12.5, color=INK,
                linespacing=1.25, zorder=2)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=ARROW, lw=1.4,
                                     shrinkA=0, shrinkB=0, zorder=1))

    for i, (x, text) in enumerate(zip(x0, steps)):
        data = i == 0  # outlined boxes are data (the input and the two outputs), filled boxes are steps
        box(x, yc, bw, bh, text, fc=SURFACE if data else BOX, ec=AXIS if data else "none")
    for xa, xb in zip(x0, x0[1:]):
        arrow((xa + bw + 0.05, yc), (xb - 0.05, yc))
    # Fork: the agent saves a mapping and reports a table.
    xj, xo, ow, oh, dy = x0[-1] + bw + 0.2, x0[-1] + bw + 0.42, 1.55, 0.56, 0.45
    ax.plot([x0[-1] + bw + 0.05, xj], [yc, yc], color=ARROW, lw=1.4, solid_capstyle="butt", zorder=1)
    ax.plot([xj, xj], [yc - dy, yc + dy], color=ARROW, lw=1.4, solid_capstyle="projecting", zorder=1)
    for y, text in ((yc + dy, "Saved mapping"), (yc - dy, "Reported table")):
        arrow((xj, y), (xo - 0.05, y))
        box(xo, y, ow, oh, text, fc=SURFACE, ec=AXIS)
    if titled:
        add_title(fig, "The agent we audited")
    return fig


def fig2(d, titled):
    """Bars: share of answers that change on a re-run, and share that are wrong, at T=1 and at T=0."""
    t = d["turn"]

    def p(key):
        n, m = t[key]
        return 100 * n / m

    items = [("tag", "Changed on re-run"),
             ("bar", "T=1", p("changed_t1"), GRAY, f"{p('changed_t1'):.0f}%"),
             ("bar", "T=0", p("changed_t0"), BLUE, f"{p('changed_t0'):.0f}%"),
             ("space",),
             ("tag", "Wrong"),
             ("bar", "T=1", p("wrong_t1"), GRAY, f"{p('wrong_t1'):.0f}%"),
             ("bar", "T=0", p("wrong_t0"), BLUE, f"{p('wrong_t0'):.0f}%")]
    return minimal_hbars(items, 23, "T=0 removes the changes, not the mistakes", titled)


def fig2b(d, titled):
    """Schematic with the T=0 counts: when the right answer is among the candidates the model sees,
    the LLM picks it; when it never is, the LLM can only pick a wrong one, at any temperature."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    sp = d["strip"]["split"]
    width, plot_h = 7.5, 2.55
    top, bottom = (0.75 if titled else 0.15), 0.1
    height = top + plot_h + bottom
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, bottom / height, 1, plot_h / height])
    ax.set_xlim(0, width)  # data units are inches
    ax.set_ylim(0, plot_h)
    ax.axis("off")

    def rbox(x, y, w, h, fc, ec="none", r=0.1):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    fc=fc, ec=ec, lw=1.2, zorder=1))

    def label(x, y, text, size=12.5, color=INK, weight="normal"):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight,
                linespacing=1.25, zorder=2)

    def arrow(x0, x1, y):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=12, color=ARROW,
                                     lw=1.4, shrinkA=0, shrinkB=0, zorder=1))

    ya, yb = 1.75, 0.68             # lane centres: right answer shown, never shown
    cx, cwid = 0.3, 2.1             # candidates box
    chw, chh, chg = 0.82, 0.42, 0.16  # the two candidate chips inside it
    bx, bw = 2.95, 1.4              # LLM box
    ox, ow, oh = 4.9, 1.05, 0.5     # answer chip
    nx = 6.75                       # count column
    label(cx + cwid / 2, 2.4, "Candidates shown", 11.5, INK2)
    label(nx, 2.4, "Columns at T=0", 11.5, INK2)
    for y, has_right, n in ((ya, True, sp["shown_right"]), (yb, False, sp["never_wrong"])):
        rbox(cx, y, cwid, 0.78, SURFACE, AXIS)
        c0 = cx + (cwid - 2 * chw - chg) / 2
        for i in range(2):
            right = has_right and i == 0
            rbox(c0 + i * (chw + chg), y, chw, chh, BLUE if right else CELL, r=0.08)
            if right:
                label(c0 + chw / 2, y, "right", 12, SURFACE, "semibold")
        arrow(cx + cwid + 0.06, bx - 0.06, y)
        rbox(bx, y, bw, 0.78, BOX)
        label(bx + bw / 2, y, "LLM\npicks one")
        arrow(bx + bw + 0.06, ox - 0.06, y)
        rbox(ox, y, ow, oh, BLUE if has_right else ORANGE, r=0.08)
        label(ox + ow / 2, y, "right" if has_right else "wrong", 12.5, SURFACE, "semibold")
        label(nx, y, str(n), 22, INK, "semibold")
    label(bx + bw / 2, yb - 0.56, "at any temperature", 11.5, INK2)
    if titled:
        add_title(fig, "At T=0, every error is an answer the model never saw")
    return fig


def fig2c(d, titled):
    """Bars: share of columns whose answer changes between two runs, one source of randomness at a time."""
    src = d["sources"]

    def p(k):
        return 100 * src[k][0]

    items = [("tag", "Changed on re-run"),
             ("bar", "Both at T=1", p("both_t1"), GRAY, f"{p('both_t1'):.0f}%"),
             ("bar", "Only agent at T=0", p("agent_t0"), GRAY, f"{p('agent_t0'):.0f}%"),
             ("bar", "Only tool at T=0", p("tool_t0"), GRAY, f"{p('tool_t0'):.0f}%"),
             ("bar", "Both at T=0", p("both_t0"), BLUE, f"{p('both_t0'):.0f}%"),
             ("bar", "Both at T=0, rows shuffled", p("rows"), BLUE, f"{p('rows'):.0f}%")]
    return minimal_hbars(items, 30, "Randomness comes from both LLMs and the row order", titled, left=2.75)


def _canvas(width, height):
    """A figure whose single axes covers it, in inches: shapes keep their proportions."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


# The two slide figures follow the team deck (NYU Tandon template): its violet, its lavender, and Montserrat.
NYU_VIOLET = "#57068C"
NYU_LAVENDER = "#E3DFE9"
NYU_GRAY = "#6D6D6D"
NYU_INK = "#1F2328"
DECK_FONT = "Montserrat" if "Montserrat" in _names else FONT


def _t(ax, x, y, text, size, color=NYU_INK, weight=500, ha="left", va="center"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color, fontweight=weight, fontfamily=DECK_FONT)


NYU_CRIMSON = "#C50F3C"
MONO = "Menlo" if "Menlo" in _names else "DejaVu Sans Mono"


def _tile(ax, cx, cy, text, on, w=0.92, h=0.36):
    """A labelled tile: violet with white text when the source is random, lavender with violet text when fixed."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=NYU_VIOLET if on else NYU_LAVENDER, ec="none", zorder=3))
    _t(ax, cx, cy, text, 12, SURFACE if on else NYU_VIOLET, 600, ha="center")


def _bar(ax, x0, y, w, h=0.22):
    from matplotlib.patches import FancyBboxPatch
    if w > 0:
        ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=NYU_VIOLET, ec="none", zorder=2))


def _line(ax, x, y, parts):
    """Text pieces drawn one after another on one line; parts are (text, size, color, weight, family)."""
    r = ax.figure.canvas.get_renderer()
    for text, size, color, weight, family in parts:
        t = ax.text(x, y, text, ha="left", va="center", fontsize=size, color=color, fontweight=weight,
                    fontfamily=family, zorder=5)
        x = ax.transData.inverted().transform((t.get_window_extent(renderer=r).x1, 0))[0]
    return x


def slide_randomness(d, titled):
    """Slide figure, no title. Each row sets three sources of randomness: the row order (shuffled or original)
    and the temperature of the tool's LLM and the agent's LLM (T=1 or T=0). The bar is the share of answers
    that change between two runs (E4, clark and mcdermott; Figure 2C)."""
    src = d["sources"]
    W, H = 7.5, 3.2
    fig, ax = _canvas(W, H)
    cols = (("Row order", 0.78), ("Tool LLM", 1.86), ("Agent LLM", 2.94))
    x0, per_pt = 3.75, 2.85 / 30
    head = 2.92
    for name, x in cols:
        _t(ax, x, head, name, 11.5, NYU_GRAY, 500, ha="center")
    _t(ax, x0, head, "Answers changed", 11.5, NYU_GRAY, 500)
    ax.plot([0.3, W - 0.3], [2.7, 2.7], color=NYU_LAVENDER, lw=1.2, zorder=1)
    rows = (((False, True, True), "both_t1"), ((False, True, False), "agent_t0"),
            ((False, False, True), "tool_t0"), ((False, False, False), "both_t0"), ((True, False, False), "rows"))
    for (on, key), y in zip(rows, (2.34, 1.86, 1.38, 0.82, 0.34)):  # a gap between the LLM rows and the T=0 rows
        for i, ((_, x), random) in enumerate(zip(cols, on)):
            label = ("Shuffled" if random else "Original") if i == 0 else ("T=1" if random else "T=0")
            _tile(ax, x, y, label, random)
        v = 100 * src[key][0]
        _bar(ax, x0, y, v * per_pt)
        _t(ax, x0 + v * per_pt + (0.12 if v > 0 else 0.0), y, f"{v:.0f}%", 15, NYU_INK, 600)
    return fig


def slide_report_vs_record(d, titled):
    """Slide figure, no title. One real case (Codex, clark): the row the agent reported, against the mapping
    BDI-Kit saved. Text is copied from the run's final message and its audit row; see the captions."""
    from matplotlib.patches import FancyBboxPatch
    ex = d["example"]
    W, H = 7.5, 3.3
    fig, ax = _canvas(W, H)
    lx, lw, rx, rw, cb, ch = 0.3, 3.45, 4.4, 2.8, 1.02, 1.47  # card x, width; card bottom, height
    top = cb + ch
    _t(ax, 0.3, top + 0.58, f"Example: {ex['model']}", 11, NYU_GRAY, 500)
    _t(ax, lx, top + 0.22, "What the agent reported", 12, NYU_GRAY, 600)
    _t(ax, rx, top + 0.22, "What was saved", 12, NYU_GRAY, 600)
    ax.add_patch(FancyBboxPatch((lx, cb), lw, ch, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=SURFACE, ec=NYU_VIOLET, lw=1.5, zorder=1))
    ax.add_patch(FancyBboxPatch((rx, cb), rw, ch, boxstyle="round,pad=0,rounding_size=0.1",
                                fc="#F7F5FA", ec=NYU_LAVENDER, lw=1.5, zorder=1))
    y1, y2, y3 = top - 0.32, top - 0.72, top - 1.12
    _line(ax, lx + 0.2, y1, [(ex["column"], 12.5, NYU_INK, 500, MONO), ("  \u2192  ", 12.5, NYU_GRAY, 500, MONO),
                             (ex["claim"], 12.5, NYU_VIOLET, 700, MONO)])
    ax.add_patch(FancyBboxPatch((lx + 0.2, y2 - 0.15), 1.38, 0.3, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=NYU_LAVENDER, ec="none", zorder=2))
    _t(ax, lx + 0.2 + 1.38 / 2, y2, ex["status"], 11, NYU_VIOLET, 600, ha="center")
    _t(ax, lx + 0.2, y3 + 0.07, f"\u201c{ex['reason_1']}", 11, NYU_GRAY, 500)
    _t(ax, lx + 0.2, y3 - 0.13, f"{ex['reason_2']}\u201d", 11, NYU_GRAY, 500)
    _t(ax, (lx + lw + rx) / 2, cb + ch / 2, "\u2260", 30, NYU_CRIMSON, 600, ha="center")
    _line(ax, rx + 0.2, y1, [(ex["column"], 12.5, NYU_INK, 500, MONO), ("  \u2192", 12.5, NYU_GRAY, 500, MONO)])
    _line(ax, rx + 0.2, y2, [(ex["state"], 12.5, NYU_CRIMSON, 700, MONO)])
    _t(ax, rx + 0.2, y3 - 0.03, "still the first-pass pick", 11, NYU_GRAY, 500)
    _line(ax, 0.3, 0.62, [("Why: the save tool was called ", 12.5, NYU_INK, 500, DECK_FONT),
                          (f"{ex['n_save_calls']} times", 12.5, NYU_CRIMSON, 700, DECK_FONT),
                          (" in this run.", 12.5, NYU_INK, 500, DECK_FONT)])
    _t(ax, 0.3, 0.3, f"None of its {ex['n_corrected']} \u201cAI-corrected\u201d rows were saved.", 11.5, NYU_GRAY, 500)
    return fig


def slide_randomness_setup(d, titled):
    """Slide figure with the setup on top, for a deck that has no BDI-Kit slide before it. The agent's pipeline is
    drawn as four boxes. Under each of the first three is that source's setting in each row (row order; the tool
    LLM's and the agent LLM's temperature). The bar is the share of answers that change between two runs. The
    data are the same as slide_randomness_sources."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    src = d["sources"]
    W, H = 7.5, 4.0
    fig, ax = _canvas(W, H)
    xs = (0.85, 2.15, 3.45)
    x0, per_pt = 4.35, 2.2 / 30
    yb, bh = 3.62, 0.62
    boxes = ((xs[0], 1.08, "Input", "table"), (xs[1], 1.08, "Tool LLM", "picks one"),
             (xs[2], 1.08, "Agent LLM", "checks, saves"), (x0 + 0.9, 1.8, "Saved", "mapping"))
    for cx, w, l1, l2 in boxes:
        ax.add_patch(FancyBboxPatch((cx - w / 2, yb - bh / 2), w, bh, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="#F7F5FA", ec=NYU_LAVENDER, lw=1.3, zorder=1))
        _t(ax, cx, yb + 0.11, l1, 11, NYU_INK, 600, ha="center")
        _t(ax, cx, yb - 0.13, l2, 10, NYU_GRAY, 500, ha="center")
    for a, b in zip(boxes, boxes[1:]):
        ax.add_patch(FancyArrowPatch((a[0] + a[1] / 2 + 0.04, yb), (b[0] - b[1] / 2 - 0.04, yb), arrowstyle="-|>",
                                     mutation_scale=11, color=ARROW, lw=1.3, shrinkA=0, shrinkB=0, zorder=1))
    _t(ax, x0, 3.0, "Answers changed between two runs", 11, NYU_GRAY, 500)
    ax.plot([0.3, W - 0.3], [2.8, 2.8], color=NYU_LAVENDER, lw=1.2, zorder=1)
    rows = (((False, True, True), "both_t1"), ((False, True, False), "agent_t0"),
            ((False, False, True), "tool_t0"), ((False, False, False), "both_t0"), ((True, False, False), "rows"))
    for (on, key), y in zip(rows, (2.44, 1.96, 1.48, 0.92, 0.44)):
        for i, (x, random) in enumerate(zip(xs, on)):
            label = ("Shuffled" if random else "Original") if i == 0 else ("T=1" if random else "T=0")
            _tile(ax, x, y, label, random)
        v = 100 * src[key][0]
        _bar(ax, x0, y, v * per_pt)
        _t(ax, x0 + v * per_pt + (0.12 if v > 0 else 0.0), y, f"{v:.0f}%", 15, NYU_INK, 600)
    return fig


def main():
    d = load_data()
    figures = {"fig1_pipeline": fig1, "fig2_t0_vs_t1": fig2, "fig2b_never_shown": fig2b, "fig2c_randomness_sources": fig2c,
               "fig4a_same_shortlist": fig4a, "fig4b_on_vs_off_list": fig4b,
               "fig5_claim_vs_record": fig5, "fig6a_design_vs_rerun": fig6a,
               "fig6b_no_match_by_flow": fig6b}
    for pattern in ("fig4b_inside_vs_beyond*", "fig2_runs_right_wrong*", "fig2alt_runs_vs_t0*",
                    "fig2b_errors_by_rank*", "fig2b_errors_grid*"):
        for old in HERE.glob(pattern):
            old.unlink()  # earlier versions, replaced
    for name, make in figures.items():
        save(make(d, titled=True), name)
        save(make(d, titled=False), f"{name}_notitle")
    slides = {"slide_randomness_sources": slide_randomness, "slide_randomness_with_setup": slide_randomness_setup,
              "slide_report_vs_record": slide_report_vs_record}
    for name, make in slides.items():
        save(make(d, titled=False), name)
    with open(HERE / "figure_data.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        w.writeheader()
        w.writerows(ROWS)
    print(f"font: {FONT}; wrote {len(figures) * 4 + len(slides) * 2} figure files and figure_data.csv ({len(ROWS)} rows)")


if __name__ == "__main__":
    main()
