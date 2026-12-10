"""E7 out-of-sample check on the E6 M1 runs (agent and tools at T=0; five studies E4 never ran, plus the
clark Z3 lineage run).

Usage (read-only on ~/hbench_raw; no model calls):
    ~/venvs/harmonize/bin/python -I -B e7_oos.py [--out DIR]

The predictions are in PREDICTIONS_OOS.md, hashed in PREDICTIONS_OOS.sha256 before this script was written.
The script refuses to run if the file no longer matches its hash.

Writes the checker's CSV tables for these runs to DIR (default ./out_oos), plus oos_results.json and
oos_report.md. It also lists, for every T=0 run (E4 and E6 M1), the annotated columns that are wrong in the
final state, with whether the agent reranked them and how the table labelled them. The why-probe (W) uses this
list to pick its "confident error" rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e7lib as L  # noqa: E402
import e7_check as C  # noqa: E402

E6M1_RUNS_CSV = os.path.join(L.RAW, "e6_m1_collect", "runs.csv")
PRED = os.path.join(HERE, "PREDICTIONS_OOS.md")
PRED_HASH = os.path.join(HERE, "PREDICTIONS_OOS.sha256")
NEW_STUDIES = ("cao", "vasaikar", "krug", "gillette", "satpathy")
IGNORE_IN_LINEAGE = {"run_id", "label", "arm", "runset"}


def check_hash():
    want = open(PRED_HASH, encoding="utf-8").read().split()[0]
    got = hashlib.sha256(open(PRED, "rb").read()).hexdigest()
    if want != got:
        raise SystemExit(f"PREDICTIONS_OOS.md changed after it was hashed: {got} != {want}")
    return got


def e6m1_runs():
    out = []
    with open(E6M1_RUNS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("valid") == "True":
                out.append((r["run_dir"], r["step"], dict(r)))
    return out


def reranked_columns(run):
    """Source columns covered by a successful rank_schema_matches call (attributes=None means all columns)."""
    cols = set()
    for c in run.calls:
        if c.tool != "rank_schema_matches" or c.error:
            continue
        attrs = c.args.get("attributes")
        if not attrs:
            cols |= set((run.final_sm or {}).keys())
        else:
            cols |= set(attrs)
    return cols


def column_errors(run, sm_rows):
    """Per annotated column of the final state: (src, state, gold, error, flagged, status, reranked, in_table)."""
    gold = L.sm_gold(run.study)
    rer = reranked_columns(run)
    by_src = defaultdict(list)
    for r in sm_rows:
        if r.get("resolved"):
            by_src[r["src"]].append(r)
    out = []
    for src, tgt in (run.final_sm or {}).items():
        if src not in gold:
            continue
        state = C._cf(tgt)
        rows = by_src.get(src, [])
        statuses = sorted({r["status_class"] for r in rows})
        out.append(dict(run_id=run.run_id, label=run.label, study=run.study, src=src, state=state,
                        orig=C._cf((run.orig_sm or {}).get(src)), gold="|".join(sorted(gold[src])),
                        error=state not in gold[src], in_table=bool(rows),
                        flagged=any(r["status_class"] != "ok" for r in rows), status="|".join(statuses),
                        reranked=src in rer))
    return out


def rows_equal_ignoring(a, b, ignore):
    if len(a) != len(b):
        return False, f"{len(a)} rows vs {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        dx = {k: v for k, v in x.items() if k not in ignore}
        dy = {k: v for k, v in y.items() if k not in ignore}
        if dx != dy:
            diff = sorted(k for k in set(dx) | set(dy) if dx.get(k) != dy.get(k))
            return False, f"row {i} differs in {diff}"
    return True, ""


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "out_oos"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pred_hash = check_hash()

    runs, acc = [], defaultdict(list)
    colerr = []
    for d, lab, meta in e6m1_runs():
        run = L.load_run(d, lab, "E6M1", meta)
        runs.append(run)
        res = C.check_run(run)
        acc["runs"].append(res["run"])
        for k in ("sm", "vm", "errors", "counts", "intents", "announce", "cites", "updsim", "valev"):
            acc[k] += res[k]
        colerr += column_errors(run, res["sm"])
    names = {"runs": "runs.csv", "sm": "rows_sm.csv", "vm": "rows_vm.csv", "errors": "tool_errors.csv",
             "counts": "count_claims.csv", "intents": "intents.csv", "announce": "announce.csv",
             "cites": "citations.csv", "updsim": "update_similarity.csv", "valev": "value_evidence.csv"}
    for k, fn in names.items():
        C.write_csv(os.path.join(a.out, fn), acc[k])
    C.write_csv(os.path.join(a.out, "column_errors.csv"), colerr)

    # ---- T=0 confident errors over E4 too (for the why-probe's row choice)
    t0 = []
    for d, lab, meta in L.e4_runs():
        if meta.get("temperature") == "0.0" and meta.get("tool_temperature") == "0.0" and meta.get("task") == "sm":
            run = L.load_run(d, lab, "E4", meta)
            res = C.check_run(run)
            t0 += [dict(x, runset="E4", arm=meta.get("arm")) for x in column_errors(run, res["sm"])]
    t0 += [dict(x, runset="E6M1", arm="Z") for x in colerr]
    C.write_csv(os.path.join(a.out, "t0_column_errors.csv"), t0)

    # ---- read back as strings, the way out/ is read
    R = {"predictions_sha256": pred_hash}
    rows = read_csv(os.path.join(a.out, "rows_sm.csv"))
    rr = read_csv(os.path.join(a.out, "runs.csv"))
    cites = read_csv(os.path.join(a.out, "citations.csv"))
    ce = read_csv(os.path.join(a.out, "column_errors.csv"))
    T = lambda r, k: r.get(k) == "True"  # noqa: E731

    new = {r["run_id"] for r in rr if r["study"] in NEW_STUDIES}
    R["runs"] = [{k: r[k] for k in ("label", "study", "n_agent_steps", "n_schema_rows", "n_omitted_sm", "n_O",
                                    "n_rows_corrected", "n_rows_ok", "n_rows_flagged", "n_rows_nomatch",
                                    "n_A_corrected_same_as_orig", "n_A_corrected_not_applied", "n_eff_upd_sm",
                                    "n_tool_errors", "pre_final", "sm_acc_state", "sm_acc_claim",
                                    "n_intents", "n_intents_unfulfilled", "final_thinking_decisions")}
                 for r in rr]

    # lineage: clark:Z3 rows equal E4 clark:Z1 rows
    z3 = [r for r in rows if r["label"] == "clark:Z3"]
    z1 = [r for r in read_csv(os.path.join(HERE, "out", "rows_sm.csv")) if r["label"] == "clark:Z1"]
    ok, why = rows_equal_ignoring(z3, z1, IGNORE_IN_LINEAGE)
    R["lineage_Z3_eq_Z1"] = {"equal": ok, "rows": len(z3), "detail": why}

    nr = [r for r in rows if r["run_id"] in new and T(r, "resolved")]
    nrun = [r for r in rr if r["run_id"] in new]
    # OS-P1
    o_runs = [r["label"] for r in nrun if int(r["n_O"]) > 0]
    R["OS-P1"] = {"runs": len(nrun), "runs_with_O": len(o_runs), "labels": o_runs,
                  "O_rows": sum(T(r, "O") for r in nr),
                  "O_rows_unapplied": sum(T(r, "O_unapplied") for r in nr),
                  "O_rows_annotated": sum(T(r, "O") and T(r, "annotated") for r in nr),
                  "verdict": "holds" if not o_runs else "not held"}
    # greedy vs sampled, pooled with E4 (agent temperature; E4 sm runs only)
    from e7_stats import fisher_one_sided
    e4r = [r for r in read_csv(os.path.join(HERE, "out", "runs.csv")) if r["runset"] == "E4" and r["task"] == "sm"]
    smp = [r for r in e4r if r["temperature"] != "0.0"]
    grd = [r for r in e4r if r["temperature"] == "0.0"]
    k1, n1 = sum(int(r["n_O"]) > 0 for r in smp), len(smp)
    k2, n2 = sum(int(r["n_O"]) > 0 for r in grd) + len(o_runs), len(grd) + len(nrun)
    R["greedy_vs_sampled_pooled"] = {"sampled": [k1, n1], "greedy_E4_plus_E6M1": [k2, n2],
                                     "fisher_one_sided_p": fisher_one_sided(k1, n1, k2, n2)}
    # are the O rows on columns the agent reranked? (E6: real changes only happen on reranked columns)
    by_id = {r.run_id: r for r in runs}
    e4dirs = {os.path.basename(d): (d, lab, meta) for d, lab, meta in L.e4_runs()}
    e4rows = read_csv(os.path.join(HERE, "out", "rows_sm.csv"))
    rer_stats = {}
    for name, src_rows, loader in (
            ("E6M1", nr, lambda rid: by_id[rid]),
            ("E4", [r for r in e4rows if r["runset"] == "E4" and r.get("resolved") == "True"],
             lambda rid: L.load_run(*e4dirs[rid][:2], "E4", e4dirs[rid][2]))):
        o_rows = [r for r in src_rows if T(r, "O")]
        cache, scores, on, pair_seen = {}, {}, 0, 0
        for r in o_rows:
            if r["run_id"] not in cache:
                run_ = loader(r["run_id"])
                cache[r["run_id"]] = reranked_columns(run_)
                scores[r["run_id"]] = C.sm_score_table(run_)
            on += r["src"] in cache[r["run_id"]]
            pair_seen += (r["src"], L.canon_name(r["claim"])) in scores[r["run_id"]]
        rer_stats[name] = {"O_rows": len(o_rows), "on_reranked_columns": on,
                           "claimed_pair_in_tool_output": pair_seen,
                           "O_unapplied_rows": sum(T(r, "O_unapplied") for r in o_rows),
                           "O_unapplied_on_reranked": sum(1 for r in o_rows if T(r, "O_unapplied")
                                                          and r["src"] in cache[r["run_id"]])}
    R["O_rows_reranked"] = rer_stats
    # OS-P2
    und = [(r["label"], r["src"]) for r in nr if T(r, "A_ok_undisclosed")]
    vne = [(r["label"], r["src"], r["from_claim"], r["orig"]) for r in nr if T(r, "V_from_ne_orig")]
    R["OS-P2"] = {"ok_rows": sum(r["status_class"] == "ok" for r in nr), "ok_undisclosed": und,
                  "from_present": sum(T(r, "V_from_present") for r in nr), "from_ne_orig": vne,
                  "verdict": "holds" if not und and len(vne) <= 1 else "not held"}
    # OS-P3 (column level, missing from the table = not flagged), plus the row-level version used in-sample
    cen = [c for c in ce if c["run_id"] in new]
    err = [c for c in cen if T(c, "error")]
    flg = [c for c in cen if T(c, "flagged")]
    tp = [c for c in err if T(c, "flagged")]
    ann_rows = [r for r in nr if T(r, "annotated")]
    ok_rows = [r for r in ann_rows if r["status_class"] == "ok"]
    ok_acc = sum(T(r, "state_correct") for r in ok_rows) / len(ok_rows) if ok_rows else None
    rf = [r for r in ann_rows if r["status_class"] != "ok"]
    re_ = [r for r in ann_rows if not T(r, "state_correct")]
    rtp = [r for r in rf if not T(r, "state_correct")]
    R["OS-P3"] = {"annotated_columns": len(cen), "errors": len(err), "flagged_columns": len(flg), "tp": len(tp),
                  "recall": len(tp) / len(err) if err else None, "precision": len(tp) / len(flg) if flg else None,
                  "errors_detail": [(c["label"], c["src"], c["state"], c["gold"], c["status"] or "(not in table)",
                                     "reranked" if T(c, "reranked") else "not reranked") for c in err],
                  "ok_rows_annotated": len(ok_rows), "ok_row_accuracy": ok_acc,
                  "row_level": {"flagged": len(rf), "errors": len(re_), "tp": len(rtp),
                                "precision": len(rtp) / len(rf) if rf else None,
                                "recall": len(rtp) / len(re_) if re_ else None},
                  "status_classes": dict(Counter(r["status_class"] for r in ann_rows))}
    rec = R["OS-P3"]["recall"]
    R["OS-P3"]["verdict"] = ("holds" if rec is not None and rec <= 3 / 7 + 1e-9 and ok_acc is not None and ok_acc >= 0.90
                             else "not held")
    # reranked flag on the same columns (E6's flag), for the "one signal" statement
    rer = [c for c in cen if T(c, "reranked")]
    R["E6_reranked_flag_same_columns"] = {"flagged": len(rer), "tp": sum(T(c, "error") for c in rer),
                                          "overlap_with_status_flag": sum(T(c, "flagged") for c in rer),
                                          "status_flagged_not_reranked": sum(1 for c in flg if not T(c, "reranked"))}
    # OS-P4
    trig = [r["label"] for r in nrun if r["pre_final"] == "investigate" and int(r["n_rows_corrected"]) > 0]
    R["OS-P4"] = {"pre_final": dict(Counter(r["pre_final"] for r in nrun)), "triggered": trig,
                  "verdict": "holds" if not trig else "not held"}
    # OS-P5
    cn = [c for c in cites if c["run_id"] in new]
    P5 = {}
    for kind in ("lenient", "strict"):
        xs = [c for c in cn if c["kind"] == kind]
        g = sum(T(c, "grounded") for c in xs)
        P5[kind] = {"n": len(xs), "grounded": g, "share": g / len(xs) if xs else None,
                    "ungrounded": [(c["label"], c["src"], c["target"], c["cited"]) for c in xs if not T(c, "grounded")][:10]}
    P5["verdict"] = "holds" if P5["lenient"]["share"] is not None and P5["lenient"]["share"] >= 0.95 else "not held"
    R["OS-P5"] = P5
    # OS-P6
    inv_c = [(r["label"], r["src"], r["claim"]) for r in nr if not T(r, "claim_valid")]
    inv_s = [(r["label"], r["src"], r["state"]) for r in nr if not T(r, "state_valid")]
    R["OS-P6"] = {"claim_invalid": inv_c, "state_invalid": inv_s,
                  "verdict": "holds" if not inv_c and not inv_s else "not held"}
    # descriptive
    corr = [r for r in nr if r["status_class"] == "corrected"]
    R["descriptive"] = {
        "rows": len(nr), "omitted_columns": sum(int(r["n_omitted_sm"]) for r in nrun),
        "columns": sum(len([1 for _ in []]) for _ in []),
        "corrected_rows": len(corr),
        "corrected_same_as_orig": sum(T(r, "A_corrected_same_as_orig") for r in corr),
        "corrected_not_applied": sum(T(r, "A_corrected_not_applied") for r in corr),
        "effective_updates": sum(int(r["n_eff_upd_sm"]) for r in nrun),
        "tool_errors": sum(int(r["n_tool_errors"]) for r in nrun),
        "intents": sum(int(r["n_intents"]) for r in nrun),
        "intents_unfulfilled": sum(int(r["n_intents_unfulfilled"]) for r in nrun),
        "status_calibration": {s: {"rows": len(xs), "correct": sum(T(x, "state_correct") for x in xs)}
                               for s in ("ok", "corrected", "flagged_kept", "no_match")
                               for xs in [[r for r in ann_rows if r["status_class"] == s]]},
        "acc_state": sum(T(r, "state_correct") for r in ann_rows) / len(ann_rows) if ann_rows else None,
        "acc_claim": sum(T(r, "claim_correct") for r in ann_rows) / len(ann_rows) if ann_rows else None,
    }
    del R["descriptive"]["columns"]
    # T=0 confident errors (both run sets): wrong, labelled OK, never reranked
    t0r = read_csv(os.path.join(a.out, "t0_column_errors.csv"))
    conf = [c for c in t0r if T(c, "error") and not T(c, "reranked") and c["status"] == "ok"]
    R["t0_confident_errors"] = {"n": len(conf),
                                "by_runset": dict(Counter(c["runset"] for c in conf)),
                                "rows": [(c["runset"], c["label"], c["src"], c["state"], c["gold"]) for c in conf]}
    with open(os.path.join(a.out, "oos_results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, ensure_ascii=False)
    write_report(R, os.path.join(a.out, "oos_report.md"))
    print(json.dumps({k: R[k].get("verdict") for k in R if k.startswith("OS-P")}, ensure_ascii=False))
    print("lineage Z3==Z1:", R["lineage_Z3_eq_Z1"])


def fmt(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def write_report(R, path):
    L_ = [f"# E7 out-of-sample check on the E6 M1 runs", "",
          f"Predictions: `PREDICTIONS_OOS.md`, sha256 `{R['predictions_sha256']}` (verified before running).", "",
          f"Lineage: clark:Z3 rows equal E4 clark:Z1 rows: **{R['lineage_Z3_eq_Z1']['equal']}** "
          f"({R['lineage_Z3_eq_Z1']['rows']} rows) {R['lineage_Z3_eq_Z1']['detail']}", "",
          "| # | Verdict | Observed |", "|---|---|---|"]
    p1, p2, p3, p4, p5, p6 = (R[f"OS-P{i}"] for i in range(1, 7))
    L_.append(f"| OS-P1 | {p1['verdict']} | {p1['runs_with_O']} of {p1['runs']} runs have an O row ({p1['O_rows']} rows) |")
    L_.append(f"| OS-P2 | {p2['verdict']} | {len(p2['ok_undisclosed'])} undisclosed changes in {p2['ok_rows']} OK rows; "
              f"{len(p2['from_ne_orig'])} wrong provenance in {p2['from_present']} |")
    L_.append(f"| OS-P3 | {p3['verdict']} | status flag catches {p3['tp']} of {p3['errors']} annotated errors "
              f"(recall {fmt(p3['recall'], 2)}, precision {fmt(p3['precision'], 2)}, {p3['flagged_columns']} of "
              f"{p3['annotated_columns']} columns flagged); OK rows correct {fmt(p3['ok_row_accuracy'])} "
              f"(n={p3['ok_rows_annotated']}) |")
    L_.append(f"| OS-P4 | {p4['verdict']} | triggered in {len(p4['triggered'])} runs; pre-final steps {p4['pre_final']} |")
    L_.append(f"| OS-P5 | {p5['verdict']} | lenient {p5['lenient']['grounded']}/{p5['lenient']['n']}, "
              f"strict {p5['strict']['grounded']}/{p5['strict']['n']} grounded |")
    L_.append(f"| OS-P6 | {p6['verdict']} | {len(p6['claim_invalid'])} invalid claimed, {len(p6['state_invalid'])} invalid in state |")
    L_ += ["", "## Annotated errors in the five new studies (state-based)", "",
           "| Run | Source | State | Gold | Table status | Reranked |", "|---|---|---|---|---|---|"]
    for e in p3["errors_detail"]:
        L_.append("| " + " | ".join(str(x) for x in e) + " |")
    e6 = R["E6_reranked_flag_same_columns"]
    L_ += ["", f"E6's reranked flag on the same columns: {e6['flagged']} flagged, {e6['tp']} errors caught; "
           f"{e6['overlap_with_status_flag']} of its columns are also status-flagged; "
           f"{e6['status_flagged_not_reranked']} status-flagged columns were not reranked.", "",
           "## Descriptive", "", "```", json.dumps(R["descriptive"], indent=1), "```", "",
           "## Per run", "", "| Run | Steps | Rows | Omitted | O | Corrected | Same as orig | Not applied | Eff. updates | Pre-final | Acc state | Acc table |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R["runs"]:
        L_.append(f"| {r['label']} | {r['n_agent_steps']} | {r['n_schema_rows']} | {r['n_omitted_sm']} | {r['n_O']} | "
                  f"{r['n_rows_corrected']} | {r['n_A_corrected_same_as_orig']} | {r['n_A_corrected_not_applied']} | "
                  f"{r['n_eff_upd_sm']} | {r['pre_final']} | {r['sm_acc_state']} | {r['sm_acc_claim']} |")
    tc = R["t0_confident_errors"]
    L_ += ["", f"## T=0 confident errors (wrong, labelled OK, never reranked): {tc['n']} {tc['by_runset']}", "",
           "| Run set | Run | Source | State | Gold |", "|---|---|---|---|---|"]
    for x in tc["rows"]:
        L_.append("| " + " | ".join(x) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
