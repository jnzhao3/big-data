"""Self-checks for the E6 numbers (run after e6_offline.py). Exits non-zero on any failure.

    ~/venvs/harmonize/bin/python -I -B selfcheck.py [--out out]

1. the exact vote statistics equal brute-force enumeration (random small cases);
2. E6 recomputations equal the published E4 numbers (D_all, D_B, pass@1 per study and arm; error cells);
3. E2 recomputations equal E2's tables (Magneto D and sampled accuracy, row-order top-1 changes, gold in top 2,
   no-LLM baseline, T=0 ties) and E1's Stage 3 accuracies;
4. the reconstructed row permutations hash to the inputs E4 logged.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e6lib import brute_force_vote, vote_column  # noqa: E402

E4 = Path.home() / "hbench_raw" / "e4_analysis_s1s2"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "out")
    a = ap.parse_args(argv)
    fails = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
        if not ok:
            fails.append(name)

    rnd = random.Random(0)
    worst = 0.0
    for _ in range(60):
        n = rnd.choice([6, 7, 8, 9, 10])
        labels = rnd.choice([["a", "b"], ["a", "b", "c"], ["a", "b", "c", "d"]])
        ans = [rnd.choice(labels) for _ in range(n)]
        gold = set(rnd.sample(labels, rnd.choice([1, 2])))
        e, b = vote_column(ans, 3, gold), brute_force_vote(ans, 3, gold)
        worst = max(worst, abs(e["acc_vote"] - b["acc_vote"]), abs(e["D_vote"] - b["D_vote"]))
    check("exact vote statistics = brute force", worst < 1e-12, f"max diff {worst:.1e}")

    if not (a.out / "e6_results.json").exists():
        print("out/e6_results.json missing: run e6_offline.py first")
        return 1
    R = json.loads((a.out / "e6_results.json").read_text())
    c1 = pd.read_csv(E4 / "c1_stability.csv")
    pub = {(r["study"], r["arm"]): r for r in c1.to_dict("records")}
    for r in R["O1"]["by_study_arm"]:
        p = pub.get((r["study"], r["arm"]))
        if p is None or r["D_single"] is None:
            continue
        check(f"O1 D {r['study']}:{r['arm']} = E4 D_all", abs(r["D_single"] - round(p["D_all"], 4)) < 1e-4,
              f"{r['D_single']} vs {p['D_all']:.4f}")
        check(f"O1 accuracy {r['study']}:{r['arm']} = E4 pass@1", abs(r["acc_single"] - round(p["pass@1"], 4)) < 1e-4,
              f"{r['acc_single']} vs {p['pass@1']:.4f}")
    for s, v in R["O3"]["B"]["by_study"].items():
        check(f"O3 D_B {s} = E4 D_B", abs(v["D_raw_all"] - round(pub[(s, "D")]["D_B"], 4)) < 1e-4,
              f"{v['D_raw_all']} vs {pub[(s, 'D')]['D_B']:.4f}")
    check("O1 pooled D_B = E4 0.1955", abs(R["O1"]["pooled_armD"]["D_B_pooled"] - 0.1955) < 1e-4)
    it = pd.read_csv(E4 / "items.csv")
    runs = pd.read_csv(E4 / "runs.csv")
    dr = runs[(runs.arm == "D") & runs.study.isin(["clark", "mcdermott", "wang"])].run_id
    wrong = int((it.run_id.isin(dr) & it.annotated.astype(bool) & ~it.correct.fillna(True).astype(bool)).sum())
    check("O5 error cells = E4 items", R["O5"]["error_cells_total"] == wrong == R["O4"]["errors_total_D"],
          f"{R['O5']['error_cells_total']} / {wrong} / {R['O4']['errors_total_D']}")
    t2 = R["O4"]["two_run"]["pooled"]
    check("O4 two-run flag = E4 13.1 (14%, 45%, 35%)",
          abs(t2["flag_rate"] - 0.14) < 0.006 and abs(t2["precision"] - 0.45) < 0.006 and abs(t2["recall"] - 0.35) < 0.006,
          f"{t2['flag_rate']}, {t2['precision']}, {t2['recall']}")
    o2 = R["O2"]
    check("O2 Magneto D and accuracy = E2 table", o2["check_D_matches_e2"] and o2["check_acc_matches_e2"])
    check("O2 Magneto T=0 accuracy = E2 0.758", abs(o2["acc_T0"] - 0.7576) < 1e-4)
    o8 = R["O8"]
    check("O8 gold in top 2 = E2 127/165", o8["gold_in_count"]["2"] == 127 and o8["columns"] == 165)
    check("O8 no-LLM baseline = E2 112/165", o8["bp_baseline_correct"] == 112)
    o13 = R["O13"]
    check("O13 BDI-Kit-rule row-order changes = E2 63", o13["bdikit_changes"] == o13["e2_reported_changes"] == 63)
    check("O13 annotated T=0 ties = E2 14", o13["t0_ties_annotated"]["ties"] == 14)
    check("O10 rebuilt permutations hash to E4's logged inputs", all(v["rebuilt_matches_logged"] for v in R["O10"].values()))
    check("O11 E1 Stage 3 accuracy = E1 table", R["O11"]["check_acc_matches_e1"])
    check("E4 'correct' = membership in the logged gold", R["check_e4_correct_equals_gold_membership"])
    f = {(r["scope"], r["config"]): r for r in R["O9"]}
    check("O9 agent T=0 = 40/48, Magneto T=0 = 36/48",
          abs(f[("pooled3", "agent T=0 (Z)")]["acc"] - 40 / 48) < 1e-4 and abs(f[("pooled3", "Magneto T=0")]["acc"] - 36 / 48) < 1e-4)
    check("O12 agent changes only reranked columns (0 otherwise)", R["O12"]["armD_changed_without_rerank"]["changed_not_reranked"] == 0)
    print(f"{len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
