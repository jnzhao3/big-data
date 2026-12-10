"""Pairwise disagreement of E4 runs by comparison type, its bootstrap, and CATANOVA (design doc §3.3-§3.4).

The unit is the design's: the probability that two runs give a source column different top-1 answers
(Gini-Simpson), averaged over columns.

Grid runs carry an agent seed a and a tool seed t (common random numbers, doc §3.2). A pair of grid runs is of type
    B   a != a' and t != t'   both seeds differ: two users who each run once
    A   t == t' and a != a'   tools frozen (same tool seed), agents differ
    T   a == a' and t != t'   agent frozen (same agent seed), tools differ
For one-hot answers, half the squared distance between two runs is their disagreement, so the pair types give the
components of the random two-way model by the method of moments. There is no residual, because every cell is
deterministic:
    D_A = s_agent + s_inter,   D_T = s_tool + s_inter,   D_B = s_agent + s_tool + s_inter
On a complete grid these are exactly CATANOVA's variance components (catanova() returns both views). Like any
moment estimate they can be negative on a finite grid (a Latin square gives s_agent = s_tool = -1/3); CATANOVA's
sums of squares cannot, and give the shares.

Bootstrap (doc §3.4): agent seeds and tool seeds are drawn with replacement, independently and per study, and
optionally the columns too. A run's weight is the product of its seeds' multiplicities. A pair keeps the type given
by its original seeds, so a seed drawn twice never pairs with itself.
"""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np

PAIR_TYPES = ("B", "A", "T")


def disagreement_tensor(labels) -> np.ndarray:
    """labels: runs x columns. Returns columns x runs x runs, 1.0 where two runs' labels differ."""
    lab = np.asarray(labels, dtype=object)
    if lab.ndim != 2:
        raise ValueError("labels must be runs x columns")
    by_col = lab.T
    return (by_col[:, :, None] != by_col[:, None, :]).astype(float)


def pair_masks(a, t) -> dict[str, np.ndarray]:
    """Boolean runs x runs masks of the pair types B, A and T (see the module docstring)."""
    a, t = np.asarray(a), np.asarray(t)
    same_a = a[:, None] == a[None, :]
    same_t = t[:, None] == t[None, :]
    return {"B": ~same_a & ~same_t, "A": same_t & ~same_a, "T": same_a & ~same_t}


def per_column(dt: np.ndarray, mask: np.ndarray, w=None) -> np.ndarray:
    """Per-column mean disagreement over the pairs in mask, pair (i, j) weighted by w_i * w_j. NaN without pairs."""
    n = dt.shape[1]
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    pw = np.outer(w, w) * mask
    den = pw.sum()
    if den == 0:
        return np.full(dt.shape[0], np.nan)
    return (dt * pw).sum(axis=(1, 2)) / den


def column_mean(values: np.ndarray, w=None) -> float:
    """Weighted mean over columns, NaN if every weight is zero or a value is NaN."""
    values = np.asarray(values, dtype=float)
    w = np.ones(len(values)) if w is None else np.asarray(w, dtype=float)
    if w.sum() == 0:
        return float("nan")
    return float((values * w).sum() / w.sum())


def _ratio(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(y != 0, x / np.where(y != 0, y, 1.0), np.nan)
    return float(r) if r.ndim == 0 else r


def components(d_b, d_a, d_t) -> dict:
    """Method-of-moments components and the ratios the report uses (scalars, or arrays over columns)."""
    out = {"s_agent": d_b - d_t, "s_tool": d_b - d_a, "s_inter": d_a + d_t - d_b}
    out["DA_over_DB"] = _ratio(d_a, d_b)    # left after freezing the tools
    out["DT_over_DB"] = _ratio(d_t, d_b)    # left after freezing the agent
    return out


class Grid:
    """One study's sampled grid: runs with an agent seed and a tool seed, at most one run per cell."""

    def __init__(self, labels, a, t):
        self.a, self.t = np.asarray(a), np.asarray(t)
        if len(set(zip(self.a.tolist(), self.t.tolist()))) != len(self.a):
            raise ValueError("a grid holds at most one run per (agent seed, tool seed) cell")
        self.dt = disagreement_tensor(labels)
        self.masks = pair_masks(self.a, self.t)
        self.agent_seeds, self.tool_seeds = np.unique(self.a), np.unique(self.t)

    @property
    def n_columns(self) -> int:
        return self.dt.shape[0]

    def draw(self, rng) -> np.ndarray:
        ma = dict(zip(self.agent_seeds.tolist(), rng.multinomial(len(self.agent_seeds),
                                                                 np.full(len(self.agent_seeds), 1 / len(self.agent_seeds)))))
        mt = dict(zip(self.tool_seeds.tolist(), rng.multinomial(len(self.tool_seeds),
                                                                np.full(len(self.tool_seeds), 1 / len(self.tool_seeds)))))
        return np.array([ma[x] * mt[y] for x, y in zip(self.a.tolist(), self.t.tolist())], dtype=float)

    def per_column(self, w=None) -> dict[str, np.ndarray]:
        return {k: per_column(self.dt, m, w) for k, m in self.masks.items()}


class Runs:
    """Independent runs of one condition (the T and A arms): every pair of different runs counts."""

    def __init__(self, labels):
        self.dt = disagreement_tensor(labels)
        n = self.dt.shape[1]
        self.mask = ~np.eye(n, dtype=bool)

    @property
    def n_columns(self) -> int:
        return self.dt.shape[0]

    def draw(self, rng) -> np.ndarray:
        n = self.dt.shape[1]
        return rng.multinomial(n, np.full(n, 1 / n)).astype(float)

    def per_column(self, w=None) -> dict[str, np.ndarray]:
        return {"D": per_column(self.dt, self.mask, w)}


def bootstrap(units: dict, stat, n_boot: int = 2000, seed: int = 0, columns: bool = False):
    """units: {study: {name: Grid | Runs, ...}}; every unit of a study has the same columns in the same order.
    stat(sample) -> dict of floats, where sample = {study: {"cols": column weights, name: unit.per_column(w)}}.
    Returns (point estimate, list of replicate dicts). Column draws, when columns=True, are shared by the units of
    a study, so comparisons within a study stay paired."""
    rng = np.random.default_rng(seed)

    def sample(draw: bool) -> dict:
        out = {}
        for study, us in units.items():
            n_cols = next(iter(us.values())).n_columns
            cols = rng.multinomial(n_cols, np.full(n_cols, 1 / n_cols)).astype(float) if draw and columns \
                else np.ones(n_cols)
            out[study] = {"cols": cols}
            for name, u in us.items():
                out[study][name] = u.per_column(u.draw(rng) if draw else None)
        return out

    point = stat(sample(False))
    reps = [stat(sample(True)) for _ in range(n_boot)]
    return point, reps


def percentile_ci(reps: list[dict], key: str, alpha: float = 0.05) -> tuple[float, float, int]:
    """Percentile interval of one statistic over the replicates; also the number of undefined (NaN) replicates."""
    v = np.array([r.get(key, np.nan) for r in reps], dtype=float)
    ok = v[~np.isnan(v)]
    if not len(ok):
        return float("nan"), float("nan"), len(v)
    lo, hi = np.quantile(ok, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), int(len(v) - len(ok))


def catanova(labels, a, t) -> dict:
    """Two-way decomposition of one-hot answers on a complete grid (one run per cell), per column (Light & Margolin
    1971; no residual, as cells are deterministic). Returns arrays over columns: ss_total, ss_agent, ss_tool,
    ss_inter, and the variance components var_agent, var_tool, var_inter, which equal the pairwise
    s_agent, s_tool, s_inter on a complete grid."""
    lab = np.asarray(labels, dtype=object)
    ua, ut = sorted(set(np.asarray(a).tolist())), sorted(set(np.asarray(t).tolist()))
    n_a, n_t = len(ua), len(ut)
    if n_a < 2 or n_t < 2 or len(lab) != n_a * n_t:
        raise ValueError("catanova needs a complete grid with at least 2 agent and 2 tool seeds")
    pos = {(x, y): i for i, (x, y) in enumerate(zip(np.asarray(a).tolist(), np.asarray(t).tolist()))}
    if len(pos) != len(lab):
        raise ValueError("catanova needs one run per cell")
    res = {k: [] for k in ("ss_total", "ss_agent", "ss_tool", "ss_inter")}
    for c in range(lab.shape[1]):
        cats = sorted({str(x) for x in lab[:, c]})
        y = np.zeros((n_a, n_t, len(cats)))
        for i, x in enumerate(ua):
            for j, z in enumerate(ut):
                y[i, j, cats.index(str(lab[pos[(x, z)], c]))] = 1.0
        g = y.mean(axis=(0, 1))
        ss_tot = float(((y - g) ** 2).sum())
        ss_a = float(n_t * ((y.mean(axis=1) - g) ** 2).sum())
        ss_t = float(n_a * ((y.mean(axis=0) - g) ** 2).sum())
        for k, v in zip(res, (ss_tot, ss_a, ss_t, ss_tot - ss_a - ss_t)):
            res[k].append(v)
    out = {k: np.array(v) for k, v in res.items()}
    ms_a = out["ss_agent"] / (n_a - 1)
    ms_t = out["ss_tool"] / (n_t - 1)
    ms_at = out["ss_inter"] / ((n_a - 1) * (n_t - 1))
    out.update(var_agent=(ms_a - ms_at) / n_t, var_tool=(ms_t - ms_at) / n_a, var_inter=ms_at)
    return out


def transversals(a, t, k: int) -> list[list[int]]:
    """Every set of k runs with pairwise different agent seeds and pairwise different tool seeds (k users who share
    no random numbers), as run indices. Sets with a missing cell are left out."""
    idx = {(x, y): i for i, (x, y) in enumerate(zip(np.asarray(a).tolist(), np.asarray(t).tolist()))}
    ua, ut = sorted({x for x, _ in idx}), sorted({y for _, y in idx})
    out = []
    for rows in combinations(ua, k):
        for cols in permutations(ut, k):
            cells = list(zip(rows, cols))
            if all(c in idx for c in cells):
                out.append([idx[c] for c in cells])
    return out


def transversal_pass(correct, a, t, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-column pass@k (any of k correct) and pass^k (all k correct) over every transversal of size k.
    correct: runs x columns of bools. Returns (pass_at, pass_hat, number of sets)."""
    c = np.asarray(correct, dtype=bool)
    sets = transversals(a, t, k)
    if not sets:
        n = c.shape[1]
        return np.full(n, np.nan), np.full(n, np.nan), 0
    picks = np.stack([c[s] for s in sets])          # sets x k x columns
    return picks.any(axis=1).mean(axis=0), picks.all(axis=1).mean(axis=0), len(sets)


def permutation_test(values, group, strata=None, n_perm: int = 10000, seed: int = 0) -> dict:
    """Mean of values in group True minus group False, with group labels permuted within strata (e.g. studies).
    Two-sided p with the +1 correction."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(group, dtype=bool)
    s = np.zeros(len(v), dtype=int) if strata is None else np.unique(np.asarray(strata), return_inverse=True)[1]
    if g.all() or not g.any():
        return {"diff": float("nan"), "ratio": float("nan"), "p": float("nan"), "n_true": int(g.sum()),
                "n_false": int((~g).sum())}

    def diff(lab):
        return v[lab].mean() - v[~lab].mean()

    obs = diff(g)
    rng = np.random.default_rng(seed)
    blocks = [np.flatnonzero(s == x) for x in np.unique(s)]
    hits = 0
    for _ in range(n_perm):
        perm = g.copy()
        for b in blocks:
            perm[b] = rng.permutation(g[b])
        if perm.all() or not perm.any():
            continue
        hits += abs(diff(perm)) >= abs(obs) - 1e-12
    mean_false = v[~g].mean()
    return {"diff": float(obs), "ratio": float(v[g].mean() / mean_false) if mean_false else float("inf"),
            "p": (hits + 1) / (n_perm + 1), "n_true": int(g.sum()), "n_false": int((~g).sum()),
            "mean_true": float(v[g].mean()), "mean_false": float(mean_false)}
