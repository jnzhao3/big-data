"""Helpers for the E6 offline analyses: exact majority-vote statistics from answer counts, pairwise disagreement,
pass@k / pass^k, AUC, and gold sets. Pure functions; no I/O except gold_sets()."""

from __future__ import annotations

import csv
import itertools
from collections import Counter
from functools import lru_cache
from math import comb
from pathlib import Path

GT = (Path(__file__).resolve().parents[3] / "datasets/gdc_sm/extracted/data/ground-truth")
NAMES = {"cao": "Cao", "clark": "Clark", "dou": "Dou", "gillette": "Gillette", "huang": "Huang", "krug": "Krug",
         "mcdermott": "McDermott", "satpathy": "Satpathy", "vasaikar": "Vasaikar", "wang": "Wang"}


def gold_sets() -> dict:
    """(study, source column) -> set of GDC-SM gold targets, as written in the GT files (E2's analyze_e2.gold_sets)."""
    g = {}
    for sid, n in NAMES.items():
        for r in csv.DictReader((GT / f"{n}.csv").open()):
            g.setdefault((sid, r["original_paper_variable_names"]), set()).add(r["GDC_format_variable_names"])
    return g


def pair_D(values) -> float:
    """Pairwise disagreement (U-statistic): P(two different runs give different answers)."""
    n = len(values)
    if n < 2:
        return float("nan")
    c = Counter(values)
    return 1 - sum(v * (v - 1) for v in c.values()) / (n * (n - 1))


def pass_at_k(n: int, c: int, k: int) -> float:
    if k > n:
        return float("nan")
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    return comb(c, k) / comb(n, k) if k <= n else float("nan")


def auc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties count 1/2."""
    if not len(pos) or not len(neg):
        return float("nan")
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else 0.5 if a == b else 0.0
    return s / (len(pos) * len(neg))


# ---------------------------------------------------------------------------------------------- majority votes
def _subset_counts(N: tuple, k: int):
    """All count vectors x (x_i <= N_i, sum k) with their hypergeometric weight prod C(N_i, x_i)."""
    ranges = [range(0, min(n, k) + 1) for n in N]
    for x in itertools.product(*ranges):
        if sum(x) == k:
            w = 1
            for n, xi in zip(N, x):
                w *= comb(n, xi)
            yield x, w


def _vote(x: tuple) -> tuple:
    """Outcome distribution of a majority vote over one subset with counts x: the unique maximum wins; a tie is
    broken uniformly at random among the tied answers (hbench's "first seen" under a random run order)."""
    m = max(x)
    tied = [i for i, xi in enumerate(x) if xi == m]
    p = [0.0] * len(x)
    for i in tied:
        p[i] = 1.0 / len(tied)
    return tuple(p)


@lru_cache(maxsize=None)
def vote_stats(N: tuple, k: int) -> dict:
    """Exact statistics of a majority vote of k runs drawn without replacement from n = sum(N) runs whose answers
    have counts N (one entry per distinct answer):
      p_vote[i]  P(the vote outputs answer i)
      tie        P(the subset has no unique maximum)
      agree      P(two votes over disjoint k-subsets output the same answer) (NaN if n < 2k)
    These are U-statistics: unbiased for i.i.d. runs from the answer distribution."""
    n = sum(N)
    if k > n:
        return {"p_vote": None, "tie": float("nan"), "agree": float("nan")}
    tot = comb(n, k)
    p_vote = [0.0] * len(N)
    tie = 0.0
    xs = list(_subset_counts(N, k))
    for x, w in xs:
        v = _vote(x)
        for i, vi in enumerate(v):
            p_vote[i] += w / tot * vi
        if sum(1 for vi in v if vi > 0) > 1:
            tie += w / tot
    agree = float("nan")
    if n >= 2 * k:
        tot2 = comb(n - k, k)
        agree = 0.0
        for x, w in xs:
            vx = _vote(x)
            R = tuple(a - b for a, b in zip(N, x))
            for y, w2 in _subset_counts(R, k):
                vy = _vote(y)
                agree += (w / tot) * (w2 / tot2) * sum(a * b for a, b in zip(vx, vy))
    return {"p_vote": tuple(p_vote), "tie": tie, "agree": agree}


def vote_column(answers: list, k: int, gold: set | None) -> dict:
    """Vote statistics for one column from its answers across runs (order irrelevant)."""
    c = Counter(answers)
    labels = sorted(c)
    N = tuple(c[a] for a in labels)
    s = vote_stats(N, k)
    out = {"n": len(answers), "D_single": pair_D(answers), "tie": s["tie"],
           "D_vote": 1 - s["agree"] if s["agree"] == s["agree"] else float("nan")}
    if gold is not None:
        out["acc_single"] = sum(c[a] for a in labels if a in gold) / len(answers)
        out["acc_vote"] = sum(p for a, p in zip(labels, s["p_vote"]) if a in gold) if s["p_vote"] else float("nan")
    return out


def brute_force_vote(answers: list, k: int, gold: set | None, rng_ties=True) -> dict:
    """Reference implementation by enumerating subsets explicitly (used by the self-check only)."""
    n = len(answers)
    idx = range(n)

    def vote(sub):
        c = Counter(answers[i] for i in sub)
        m = max(c.values())
        tied = sorted(a for a, v in c.items() if v == m)
        return {a: 1 / len(tied) for a in tied}

    subs = list(itertools.combinations(idx, k))
    acc = 0.0
    for s in subs:
        acc += sum(p for a, p in vote(s).items() if gold and a in gold)
    acc /= len(subs)
    agree, cnt = 0.0, 0
    for s in subs:
        rest = [i for i in idx if i not in s]
        for t in itertools.combinations(rest, k):
            vs, vt = vote(s), vote(t)
            agree += sum(vs.get(a, 0) * vt.get(a, 0) for a in set(vs) | set(vt))
            cnt += 1
    return {"acc_vote": acc, "D_vote": 1 - agree / cnt if cnt else float("nan")}
