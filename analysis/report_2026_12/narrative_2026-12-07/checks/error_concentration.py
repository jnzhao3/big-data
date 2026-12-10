"""Are the agent's errors random or tied to columns? E4 grid studies, 48 scored columns.

T=1: 16 runs per study (block D, agent and tool T=1.0). T=0: block Z, first replicate.
Joins the shortlist data (gold rank in Magneto's top 10) from E6 M6.
Usage: python -I error_concentration.py <e4 dir> <m6_columns.csv>
"""
import csv, itertools, sys
from collections import Counter
from pathlib import Path

E4, M6 = Path(sys.argv[1]), Path(sys.argv[2])
studies = ("clark", "mcdermott", "wang")
runs = {r["run_id"]: r for r in csv.DictReader(open(E4 / "runs.csv", encoding="utf-8"))
        if r["study"] in studies and r["task"] == "sm" and r["valid"] == "True" and r["block"] in ("D", "Z")}
pred, corr, ann, gold = {}, {}, {}, {}
for it in csv.DictReader(open(E4 / "items.csv", encoding="utf-8")):
    if it["run_id"] in runs:
        k = (it["study"], it["source_column"])
        pred.setdefault(k, {})[it["run_id"]] = it["pred"]
        corr.setdefault(k, {})[it["run_id"]] = it["correct"] == "True"
        ann[k] = it["annotated"] == "True"
        gold[k] = it["gold"]
scored = sorted(k for k in pred if ann[k])
grid = {s: [r for r in runs.values() if r["study"] == s and r["block"] == "D"] for s in studies}
zero = {s: sorted([r for r in runs.values() if r["study"] == s and r["block"] == "Z"],
                  key=lambda r: r["replicate"]) for s in studies}
assert len(scored) == 48 and all(len(g) == 16 for g in grid.values())

m6 = {(r["study"], r["source_column"]): r for r in csv.DictReader(open(M6, encoding="utf-8"))}
missing = [k for k in scored if k not in m6]
print("scored columns:", len(scored), "| missing from m6:", missing)


def rank_bucket(k):
    g = m6[k]["gold_rank_in_10"].strip()
    if not g or int(g) == 0:  # 0 = gold not in Magneto's top 10 (e6_m6_judge.py: gold_in_10 = rank > 0)
        return "not in top 10"
    return "in top 2" if int(g) <= 2 else "rank 3-10"


rows = []
for k in scored:
    g = grid[k[0]]
    nw = sum(not corr[k][r["run_id"]] for r in g)
    z = zero[k[0]][0]["run_id"]
    preds = [pred[k][r["run_id"]] for r in g]
    mode, mode_n = Counter(preds).most_common(1)[0]
    mode_right = next(corr[k][r["run_id"]] for r in g if pred[k][r["run_id"]] == mode)
    rows.append(dict(k=k, nw=nw, w0=not corr[k][z], nd=len(set(preds)), mode=mode, mode_n=mode_n,
                     mode_right=mode_right, t0_pred=pred[k][z], t0_is_mode=pred[k][z] == mode,
                     rank=rank_bucket(k), rank_raw=m6[k]["gold_rank_in_10"], cls=m6[k]["class"]))

tot_err = sum(r["nw"] for r in rows)
print("T=1 errors:", tot_err, "of", 16 * len(rows))
buckets = {"always right (0/16)": [r for r in rows if r["nw"] == 0],
           "mixed (1-15/16)": [r for r in rows if 0 < r["nw"] < 16],
           "always wrong (16/16)": [r for r in rows if r["nw"] == 16]}
for name, rs in buckets.items():
    print(f"{name:22s} columns={len(rs):2d}  T=1 errors={sum(r['nw'] for r in rs):3d}  "
          f"T=0 wrong={sum(r['w0'] for r in rs)}")
mostly = [r for r in rows if r["nw"] >= 12]
print("columns wrong in >=12 of 16 runs:", len(mostly), "errors on them:", sum(r["nw"] for r in mostly))
print("distribution of wrong-run counts:", sorted(Counter(r["nw"] for r in rows).items()))

# Changed pairs (D_B pairs: agent seed and tool seed both differ), by bucket
chg = Counter()
pairs = 0
for r in rows:
    k = r["k"]
    for a, b in itertools.combinations(grid[k[0]], 2):
        if a["seed"] != b["seed"] and a["tool_seed"] != b["tool_seed"]:
            pairs += 1
            if pred[k][a["run_id"]] != pred[k][b["run_id"]]:
                name = next(n for n, rs in buckets.items() if r in rs)
                chg[name] += 1
print("changed pairs:", sum(chg.values()), "of", pairs, dict(chg))

# Majority vote over 16 T=1 runs vs the T=0 run
print("majority of 16 right:", sum(r["mode_right"] for r in rows), "| T=0 right:", sum(not r["w0"] for r in rows),
      "| T=0 answer == T=1 majority:", sum(r["t0_is_mode"] for r in rows), "of", len(rows))

# Shortlist: where was the gold?
print("\nGold rank in Magneto's list, by T=1 bucket:")
for name, rs in buckets.items():
    print(f"  {name:22s}", dict(Counter(r["rank"] for r in rs)))
print("Gold rank for the T=0 wrong columns:", dict(Counter(r["rank"] for r in rows if r["w0"])))
print("Gold rank for all 48:", dict(Counter(r["rank"] for r in rows)))
err_by_rank = Counter()
for r in rows:
    err_by_rank[r["rank"]] += r["nw"]
print("T=1 errors by gold rank:", dict(err_by_rank))

print("\nT=0 wrong columns:")
for r in rows:
    if r["w0"]:
        print(f"  {r['k'][0]:9s} {r['k'][1]:32s} T=1 wrong {r['nw']:2d}/16  gold rank {r['rank_raw'] or '-':>2s}  "
              f"class={r['cls']}  gold={gold[r['k']]}  T0 pred={r['t0_pred']}")
print("\nAlways-wrong or mostly-wrong columns (>=12/16):")
for r in sorted(mostly, key=lambda r: -r["nw"]):
    print(f"  {r['k'][0]:9s} {r['k'][1]:32s} T=1 wrong {r['nw']:2d}/16  distinct={r['nd']}  gold rank {r['rank_raw'] or '-':>2s}  "
          f"T0 wrong={r['w0']}  class={r['cls']}")
print("\nMixed columns:")
for r in sorted(buckets["mixed (1-15/16)"], key=lambda r: -r["nw"]):
    print(f"  {r['k'][0]:9s} {r['k'][1]:32s} T=1 wrong {r['nw']:2d}/16  distinct={r['nd']}  gold rank {r['rank_raw'] or '-':>2s}  "
          f"T0 wrong={r['w0']}  class={r['cls']}")
