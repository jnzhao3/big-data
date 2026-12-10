"""E4 figures 1-4 from collect.py's and analyze.py's output (no run logs, no Ollama).

    python -s experiments/e4_agent_repeats/figures.py --in ~/hbench_raw/e4_analysis [--out DIR]

Figure 1 (one file per grid study): stability strip. Rows are source columns, cells are runs, grouped by arm
(Z = T=0 reference, D = 4 x 4 grid in (agent seed, tool seed) order, T = agent greedy, A = tools greedy, and the
stage-2 sampling arms Qp = T=1.0 with top_p 0.95, Q = T=0.6 with top_p 0.95). A cell's color is the rank of its
answer within the row (most common, 2nd, 3rd, any other), so a single-color row is a stable column. A dot marks an
answer equal to the gold label; rows without gold are labeled "no gold".

Figure 2: disagreement rate by pair type per study, with 95% seed-bootstrap intervals: D_B (both seeds differ),
D_A (same tool seed), D_T (same agent seed), the two greedy arms where they ran, and fixed seeds (0 by
construction: same seeds give bitwise-equal runs).

Figure 3: where two grid runs first part, and how many columns of the final mapping differ, per pair type.

Figure 4 (when the stage-2 Qp or Q arms are in): clark's disagreement by sampling setting, from T=0 to the app's
default (T=1.0, top_p 1.0), next to every run's top-1 accuracy in the same settings.

Writes PNG (200 dpi) and PDF next to each other in --out (default: <in>/figures).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

GRID_STUDIES = ("clark", "mcdermott", "wang")
ARMS = ("Z", "D", "T", "A", "Qp", "Q")
ARM_LABELS = {"Z": "T=0 ref", "D": "grid (a x t)", "T": "agent greedy", "A": "tools greedy",
              "Qp": "T=1, top_p .95", "Q": "T=0.6, top_p .95"}
# figure 4, least to most random; each sampled setting's D is over pairs that differ in both seeds
DOSE = (("Z", None, "T=0\n(Z1 = Z2)"), ("Q", "D_Q", "T=0.6\ntop_p 0.95"), ("Qp", "D_Qp", "T=1.0\ntop_p 0.95"),
        ("D", "D_B", "T=1.0\ntop_p 1.0"))

# reference palette, light mode (categorical slots 1-4 in fixed order; validated: CVD and normal-vision separation
# pass, slots 3-4 are below 3:1 on the surface, so every figure has a legend and a CSV table view)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#c9c8c2"
GRID_LINE = "#e6e5e0"
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
OTHER = "#8f8e88"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "semibold",
    "axes.spines.top": False, "axes.spines.right": False,
})


def _bool(x):
    return str(x) == "True"


def load(inp: Path):
    runs = pd.read_csv(inp / "runs.csv", keep_default_na=False, na_values=[""])
    runs = runs[runs["valid"].map(_bool)].copy()
    items = pd.read_csv(inp / "items.csv", keep_default_na=False, na_values=[""])
    items = items[items.run_id.isin(runs.run_id)]
    c2 = pd.read_csv(inp / "c2_decomposition.csv")
    pairs = pd.read_csv(inp / "c3_pairs.csv", keep_default_na=False, na_values=[""])
    return runs, items, c2, pairs


def run_order(runs: pd.DataFrame, study: str) -> list[tuple[str, list[str]]]:
    """[(arm, [run_id, ...])] in display order; empty arms are dropped."""
    out = []
    s = runs[runs.study == study]
    for arm in ARMS:
        g = s[s.arm.str.match(r"^Z\d*$")].copy() if arm == "Z" else s[s.arm == arm].copy()
        if not len(g):
            continue
        for c in ("a", "t", "k"):
            g[c] = pd.to_numeric(g[c], errors="coerce")
        g = g.sort_values(["a", "t"] if arm == "D" else ["k", "step"])
        out.append((arm, list(g.run_id)))
    return out


def strip_matrix(items: pd.DataFrame, run_ids: list[str]):
    """rows x runs: answer rank codes (0..3 = slots, 4 = other, -1 = missing) and correctness; rows sorted by
    instability (number of distinct answers, then share off the most common), stable columns last."""
    it = items[items.run_id.isin(run_ids)]
    pred = it.pivot_table(index="source_column", columns="run_id", values="pred", aggfunc="first").reindex(
        columns=run_ids)
    corr = it.pivot_table(index="source_column", columns="run_id", values="correct", aggfunc="first").reindex(
        index=pred.index, columns=run_ids)
    gold = it.groupby("source_column").gold.first()
    codes = np.full(pred.shape, -1, dtype=int)
    keys = []
    for i, col in enumerate(pred.index):
        vals = [v if isinstance(v, str) else None for v in pred.loc[col]]
        cnt = Counter(v if v is not None else "<none>" for v in vals)
        rank = {v: r for r, (v, _) in enumerate(cnt.most_common())}
        for j, v in enumerate(vals):
            codes[i, j] = min(rank[v if v is not None else "<none>"], 4)
        keys.append((-len(cnt), -(1 - cnt.most_common(1)[0][1] / len(vals)), col))
    order = [k[2] for k in sorted(keys)]
    idx = [list(pred.index).index(c) for c in order]
    correct = corr.loc[order].map(_bool).values
    has_gold = np.array([isinstance(gold.get(c), str) and gold.get(c) != "" for c in order])
    return order, codes[idx], correct, has_gold


def _short(name: str, n: int = 40) -> str:
    return name if len(name) <= n else name[: n - 1].rstrip() + "…"


def fig1(runs, items, study, out: Path) -> Path | None:
    groups = run_order(runs, study)
    if not groups:
        return None
    run_ids = [r for _, ids in groups for r in ids]
    order, codes, correct, has_gold = strip_matrix(items, run_ids)
    gap = 0.6
    xs, x, centers = [], 0.0, []
    for arm, ids in groups:
        start = x
        for _ in ids:
            xs.append(x)
            x += 1
        centers.append((arm, (start + x - 1) / 2, len(ids)))
        x += gap
    n_rows = len(order)
    label_in = 0.055 * max(len(_short(c)) + (0 if g else 10) for c, g in zip(order, has_gold))
    fig, ax = plt.subplots(figsize=(0.19 * len(xs) + label_in + 0.8, 0.24 * n_rows + 1.5))
    colors = list(SLOTS) + [OTHER]
    for i in range(n_rows):
        y = n_rows - 1 - i
        for j, xx in enumerate(xs):
            c = codes[i, j]
            if c < 0:
                continue
            ax.add_patch(plt.Rectangle((xx + 0.06, y + 0.08), 0.88, 0.84, color=colors[c], lw=0))
            if correct[i, j]:
                ax.plot(xx + 0.5, y + 0.5, "o", ms=2.6, color=SURFACE, mec=INK, mew=0.5)
    ax.set_xlim(-0.3, x - gap + 0.3)
    ax.set_ylim(-0.2, n_rows + 0.2)
    ax.set_yticks([n_rows - 1 - i + 0.5 for i in range(n_rows)])
    ax.set_yticklabels([_short(c) + ("" if g else " (no gold)") for c, g in zip(order, has_gold)], fontsize=7.5)
    ax.set_xticks([c for _, c, _ in centers])
    ax.set_xticklabels([f"{ARM_LABELS[a]}\n{n} run{'s' if n != 1 else ''}" for a, _, n in centers], fontsize=7.5)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{study}: answer per source column and run", loc="left")
    handles = [Patch(color=SLOTS[0], label="most common answer"), Patch(color=SLOTS[1], label="2nd"),
               Patch(color=SLOTS[2], label="3rd"), Patch(color=SLOTS[3], label="4th"),
               Patch(color=OTHER, label="any other"),
               Line2D([], [], ls="", marker="o", ms=4, color=SURFACE, mec=INK, mew=0.6, label="equals gold")]
    ncol = 6 if len(xs) > 24 else 3
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.06 if n_rows > 20 else -0.12), ncol=ncol,
              frameon=False, fontsize=7.5, handlelength=1.0, columnspacing=1.0)
    fig.tight_layout()
    return save(fig, out / f"fig1_stability_{study}")


FIG2_BARS = (("D_B", "both\ndiffer"), ("D_A", "same\ntool seed"), ("D_T", "same\nagent seed"),
             ("D_agent_greedy", "agent\ngreedy"), ("D_tool_greedy", "tools\ngreedy"), ("fixed", "both\nfixed"))


def fig2(c2: pd.DataFrame, out: Path) -> Path:
    scopes = [s for s in (*GRID_STUDIES, "pooled") if (c2.scope == s).any()]
    nbars = [sum(1 for k, _ in FIG2_BARS if k == "fixed" or (c2[c2.scope == sc].statistic == k).any())
             for sc in scopes]
    fig, axes = plt.subplots(1, len(scopes), figsize=(0.62 * sum(nbars) + 1.4, 3.1), sharey=True,
                             gridspec_kw={"width_ratios": nbars})
    axes = np.atleast_1d(axes)
    top = 0.55
    for ax, scope in zip(axes, scopes):
        d = c2[c2.scope == scope].set_index("statistic")
        bars = [(k, lab) for k, lab in FIG2_BARS if k == "fixed" or k in d.index]
        for i, (k, lab) in enumerate(bars):
            if k == "fixed":
                ax.plot([i - 0.32, i + 0.32], [0, 0], color=INK_2, lw=2, solid_capstyle="round")
                ax.text(i, 0.012, "0", ha="center", va="bottom", fontsize=7.5, color=INK_2)
                continue
            r = d.loc[k]
            ax.bar(i, r.estimate, width=0.62, color=SLOTS[0], lw=0)
            ax.errorbar(i, r.estimate, yerr=[[r.estimate - r.ci_seeds_lo], [r.ci_seeds_hi - r.estimate]],
                        fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
            ax.text(i, r.ci_seeds_hi + 0.012, f"{r.estimate:.2f}", ha="center", va="bottom", fontsize=7.5,
                    color=INK)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([lab for _, lab in bars], fontsize=6.8)
        ax.set_xlim(-0.6, len(bars) - 0.4)
        ax.set_title(scope if scope != "pooled" else "pooled (3 studies)", loc="left")
        ax.set_ylim(0, top)
        ax.yaxis.grid(True, color=GRID_LINE, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("share of columns that differ\nbetween two runs")
    fig.text(0.01, 0.005, "Bars: point estimate; whiskers: 95% bootstrap interval over agent and tool seeds.",
             fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, out / "fig2_decomposition")


PAIR_LABELS = {"B": "both seeds differ", "T": "same agent seed", "A": "same tool seed"}


def fig3(pairs: pd.DataFrame, out: Path) -> Path:
    """Left: where two grid runs first part (Magneto's first output already differs, or identical tool results
    until the agent's next call differs). Right: how many columns of the final mapping differ, per pair type.
    Pooled over the grid studies; c3_pairs.csv is the table view."""
    p = pairs[pairs.study.isin(GRID_STUDIES)].copy()
    p["first_result_call"] = pd.to_numeric(p.first_result_call, errors="coerce")
    p["ncols"] = pd.to_numeric(p.columns_different, errors="coerce").astype(int)
    types = [t for t in ("B", "T", "A") if (p.pair_type == t).any()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.1), gridspec_kw={"width_ratios": [1, 1.5]})
    for i, t in enumerate(types):
        g = p[p.pair_type == t]
        tool = int((g.first_result_call == 1).sum())
        agent = len(g) - tool
        y = len(types) - 1 - i
        ax1.barh(y, tool / len(g), height=0.55, color=SLOTS[0], lw=0)
        ax1.barh(y, agent / len(g), left=tool / len(g), height=0.55, color=SLOTS[1], lw=0, edgecolor=SURFACE)
        for x0, n in ((0, tool), (tool / len(g), agent)):
            if n:
                ax1.text(x0 + 0.02, y, f"{n}", va="center", ha="left", fontsize=7.5, color=SURFACE)
        same = int(g.same_final_mapping.map(_bool).sum())
        ax1.text(1.02, y, f"{same}/{len(g)} same\nfinal mapping", va="center", fontsize=7, color=INK_2)
    ax1.set_yticks(range(len(types)))
    ax1.set_yticklabels([f"{PAIR_LABELS[t]}\n({(p.pair_type == t).sum()} pairs)" for t in reversed(types)],
                        fontsize=7.5)
    ax1.set_xlim(0, 1)
    ax1.set_xticks([0, 0.5, 1])
    ax1.set_xticklabels(["0", "50%", "100%"])
    ax1.tick_params(axis="y", length=0)
    ax1.spines["left"].set_visible(False)
    ax1.set_title("Where two runs first part", loc="left")
    ax1.legend(handles=[Patch(color=SLOTS[0], label="Magneto's first output differs"),
                        Patch(color=SLOTS[1], label="same tool results, agent's next call differs")],
               loc="upper left", bbox_to_anchor=(0, -0.12), frameon=False, fontsize=7, ncol=1)
    bins = np.arange(0, p.ncols.max() + 1)
    w = 0.8 / len(types)
    for i, t in enumerate(types):
        g = p[p.pair_type == t]
        share = np.array([(g.ncols == b).mean() for b in bins])
        ax2.bar(bins + (i - (len(types) - 1) / 2) * w, share, width=w * 0.92, color=SLOTS[i], lw=0,
                label=f"{PAIR_LABELS[t]} (median {int(g.ncols.median())})")
    ax2.set_xticks(bins)
    ax2.set_xlabel("columns whose final answer differs between the two runs")
    ax2.set_ylabel("share of pairs")
    ax2.yaxis.grid(True, color=GRID_LINE, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="x", length=0)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    n_studies = p.study.nunique()
    ax2.set_title(f"How much the final mapping differs ({n_studies} studies)", loc="left")
    steps = pd.to_numeric(p.first_action_step, errors="coerce")
    dist = ", ".join(f"step {int(k)}: {v}" for k, v in steps.value_counts().sort_index().items())
    n_ident = int(steps.isna().sum())
    fig.text(0.01, 0.01, f"First agent step whose tool calls differ ({len(p)} pairs): {dist}"
             + (f"; identical trajectories: {n_ident}" if n_ident else "") + ". Table view: c3_pairs.csv.",
             fontsize=7, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, out / "fig3_divergence")


def dose_rows(c2: pd.DataFrame, scope: str = "clark") -> list[dict]:
    """Figure 4's settings, least to most random, with D and its seed interval; T=0 is 0 (Z1 = Z2 bit for bit)."""
    d = c2[c2.scope == scope].set_index("statistic")
    rows = []
    for arm, stat, label in DOSE:
        if stat is None:
            rows.append({"arm": arm, "label": label, "estimate": 0.0, "lo": 0.0, "hi": 0.0})
        elif stat in d.index:
            r = d.loc[stat]
            rows.append({"arm": arm, "label": label, "estimate": float(r.estimate), "lo": float(r.ci_seeds_lo),
                         "hi": float(r.ci_seeds_hi)})
    return rows


def fig4(c2: pd.DataFrame, runs: pd.DataFrame, out: Path, scope: str = "clark") -> Path:
    """Left: disagreement between two runs by sampling setting. Right: top-1 accuracy of every run in the same
    settings (one dot per run, mean as a bar). Two panels, one scale each."""
    rows = dose_rows(c2, scope)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for i, r in enumerate(rows):
        if r["arm"] == "Z":
            ax1.plot([i - 0.32, i + 0.32], [0, 0], color=INK_2, lw=2, solid_capstyle="round")
            ax1.text(i, 0.012, "0", ha="center", va="bottom", fontsize=7.5, color=INK_2)
            continue
        ax1.bar(i, r["estimate"], width=0.62, color=SLOTS[0], lw=0)
        ax1.errorbar(i, r["estimate"], yerr=[[r["estimate"] - r["lo"]], [r["hi"] - r["estimate"]]], fmt="none",
                     ecolor=INK, elinewidth=0.9, capsize=2.5)
        ax1.text(i, r["hi"] + 0.012, f"{r['estimate']:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax1.set_xticks(range(len(rows)))
    ax1.set_xticklabels([r["label"] for r in rows], fontsize=7.2)
    ax1.set_ylim(0, 0.45)
    ax1.set_ylabel("share of columns that differ\nbetween two runs")
    ax1.set_title(f"{scope}: disagreement by sampling setting", loc="left")
    s = runs[runs.study == scope]
    rng = np.random.default_rng(0)
    for i, r in enumerate(rows):
        g = s[s.arm.str.match(r"^Z\d*$")] if r["arm"] == "Z" else s[s.arm == r["arm"]]
        acc = (pd.to_numeric(g.top1_correct) / pd.to_numeric(g.n_annotated)).dropna()
        if not len(acc):
            continue
        ax2.plot([i - 0.3, i + 0.3], [acc.mean()] * 2, color=INK_2, lw=1.6, solid_capstyle="round")
        ax2.plot(i + rng.uniform(-0.18, 0.18, len(acc)), acc, "o", ms=4.5, color=SLOTS[0], mec=SURFACE, mew=0.8,
                 alpha=0.9)
        ax2.text(i + 0.34, acc.mean(), f"{acc.mean():.2f}", va="center", fontsize=7.2, color=INK_2)
        ax2.text(i, 1.005, f"n={len(acc)}", ha="center", va="bottom", fontsize=6.8, color=INK_2)
    ax2.set_xticks(range(len(rows)))
    ax2.set_xticklabels([r["label"] for r in rows], fontsize=7.2)
    ax2.set_ylim(0.5, 1.06)
    ax2.set_ylabel("top-1 accuracy (annotated columns)")
    ax2.set_title("accuracy of each run", loc="left")
    for ax in (ax1, ax2):
        ax.yaxis.grid(True, color=GRID_LINE, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(rows) - 0.4)
    fig.text(0.01, 0.005, "Left: point estimate, 95% bootstrap interval over seeds; pairs differ in both seeds. "
             "Right: one dot per run, line = mean. Table view: c2_decomposition.csv, runs.csv.", fontsize=7,
             color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, out / "fig4_sampling_settings")


def save(fig, stem: Path) -> Path:
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)
    return stem.with_suffix(".png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", type=Path, required=True, help="collect.py and analyze.py output dir")
    ap.add_argument("--out", type=Path, default=None, help="default: <in>/figures")
    ap.add_argument("--studies", default=",".join(GRID_STUDIES), help="studies for figure 1")
    a = ap.parse_args(argv)
    inp = a.inp.expanduser()
    out = (a.out or inp / "figures").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    runs, items, c2, pairs = load(inp)
    written = [fig1(runs, items, s, out) for s in a.studies.split(",") if s]
    written += [fig2(c2, out), fig3(pairs, out)]
    if (c2.statistic.isin(["D_Qp", "D_Q"]) & (c2.scope == "clark")).any():
        written.append(fig4(c2, runs, out))
    for w in written:
        if w:
            print(w)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
