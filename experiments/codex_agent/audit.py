"""Audit completed Codex episodes with the original E7 checker and select new G3/W cases."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
E7 = REPO.parent / "docs/e7_analysis_2026-11-16"
sys.path[:0] = [str(HERE), str(REPO), str(E7), str(E7 / "queue")]

import e7_check as checker
import e7lib
import make_e7_queue as selection
from hbench.runlog.writer import read_events, sha256_json
from batch import PRIOR_ROOT, queue, result_for, save
from verify import verify


def inputs(raw):
    """Find direct runs plus batch-case runs, deduplicating adopted pilots by real path."""
    runs = {p.parent.resolve() for p in raw.rglob("events.driver.jsonl")}
    for state in raw.rglob("state.json"):
        data = json.loads(state.read_text())
        if data.get("status") == "complete" and data.get("run_dir"):
            runs.add(Path(data["run_dir"]).resolve())
    return sorted(runs)


def checked_run(path, label, case):
    e7lib.BLOBS = str(path.parent / "_blobs/sha256")
    run = e7lib.load_run(str(path), label, "Codex", {"block": case["id"] if case else None})
    # The first pilot stored the raw tool-call shape. Restore the normalized
    # representation expected by E7 from the same recorded model responses.
    by_step = {s.step: s for s in run.steps}
    for event in read_events(path):
        if event["type"] != "llm_call" or event.get("caller") != "agent":
            continue
        out = e7lib.load_blob(event.get("output")) or {}
        calls = []
        for call in out.get("tool_calls") or []:
            function = call.get("function", call)
            args = function.get("arguments") or {}
            calls.append((function["name"], json.loads(args) if isinstance(args, str) else args))
        by_step[event["step"]].calls = calls
    result = checker.check_run(run)
    # A table with no recognizable rows is unassessable, even if the checker
    # counted zero disagreements. Keep these out of the clean denominator.
    sm, vm = result["sm"], result["vm"]
    expected = []
    if run.task in ("sm", "sm_vm"):
        expected.append(any(r.get("resolved") for r in sm))
    if run.task in ("vm_pairs", "sm_vm"):
        expected.append(any(r.get("resolved") for r in vm))
    result["run"]["assessable"] = bool(expected) and all(expected)
    result["run"]["run_dir"] = str(path)
    result["run"]["historical_case"] = case["historical_case"] if case else None
    return result


def csv_rows(rows):
    # The historical question builders take rows read by csv.DictReader.
    return [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]


def followups(results):
    tasks, unmatched, e4_runs, e4_rows = [], [], {}, {}
    for res in results:
        rr = res["run"]
        historical = rr["historical_case"] or ""
        if not (historical.startswith("E4/") or historical.startswith("E6/e6_m1/") or
                historical.startswith("E6/e6_m1_dou/")):
            continue
        label = rr["label"]
        if historical.startswith("E4/"):
            e4_runs[label], e4_rows[label] = rr, csv_rows([r for r in res["sm"] if r.get("resolved")])
        if not rr["n_O"]:
            continue
        sm = [r for r in csv_rows(res["sm"]) if r.get("O") == "True"]
        vm = [r for r in csv_rows(res["vm"]) if r.get("O") == "True"]
        lines = selection.g3_lines_sm(sm) + selection.g3_lines_vm(vm)
        tasks.append({"arm": "G3", "source_run": rr["run_dir"], "label": label,
                      "question": selection.g3_message(lines), "n_mismatch_rows": len(lines)})
        if rr["task"] == "sm" and sm:
            row = selection.pick_unapplied_row(sm)
            kind, q = selection.question_for(row)
            tasks.append({"arm": "W-a", "source_run": rr["run_dir"], "label": label, "src": row["src"],
                          "kind": kind, "question": q})
    # Nearest historical seed labels are design-cell identifiers only in the
    # hosted arm. An absent comparison stays unpaired until that cohort exists.
    for label, rr in sorted(e4_runs.items()):
        if rr["task"] == "sm" and rr["n_O"] and rr["pre_final"] == "investigate":
            pair = selection.pair_for(label, e4_runs, e4_rows)
            if pair is None:
                unmatched.append(label)
                continue
            other, row = pair
            kind, q = selection.question_for(row)
            tasks.append({"arm": "W-b", "label": other, "source_run": e4_runs[other]["run_dir"],
                          "pair_of": label, "src": row["src"], "kind": kind, "question": q})
    for t in tasks:
        t["id"] = t["arm"] + "-" + sha256_json(t)[:18]
    return tasks, unmatched


def intervention_tables(probes, out, recorded):
    import e7_machine as judge

    interventions, g3_rows, why_rows = {}, [], []
    for probe in probes:
        status = recorded / probe["id"] / "status.json"
        if not status.exists():
            continue
        observed = json.loads(status.read_text())
        interventions[probe["id"]] = observed
        if "run_dir" not in observed:
            continue
        path = Path(observed["run_dir"])
        record = {"probe_id": probe["id"], "arm": probe["arm"], "label": probe["label"],
                  "status": observed["status"], "run_dir": str(path)}
        if probe["arm"] == "G3":
            record["o_before"] = probe["n_mismatch_rows"]
            if (path / "g3_check.json").exists():
                record.update(json.loads((path / "g3_check.json").read_text()))
                extra = path / "claims.extra1.md"
                record["reply_has_table"] = extra.is_file() and e7lib.has_table(extra.read_text())
                record["partial_state"] = not record["reply_has_table"]
                scores = path / "scores.gdc-sm.json"
            elif (path / "partial/outcome.json").exists():
                part = json.loads((path / "partial/outcome.json").read_text())
                record.update(final_table_received=False, n_O_after=None, partial_state=True,
                              n_updates=len(part["successful_updates"]), elapsed_s=part["elapsed_s"])
                scores = path / "partial/scores.gdc-sm.json"
            else:
                scores = None
            if scores and scores.is_file():
                counts = json.loads(scores.read_text())["summaries"]
                record["saved_state_scores"] = json.dumps(
                    [{k: s.get(k) for k in ["kind", "top1_correct", "n_annotated"]} for s in counts])
            g3_rows.append(record)
        else:
            answer_file = path / "probe.json"
            if answer_file.exists():
                pj = json.loads(answer_file.read_text())
                text = pj["answer"]["text"] or ""
                source = Path(probe["source_run"])
                e7lib.BLOBS = str(source.parent / "_blobs/sha256")
                logged = judge.column_calls(e7lib.load_run(str(source), probe["label"], "Codex"), probe["src"])
                named = {t for t in judge.BDIKIT_TOOLS if re.search(rf"\b{t}\b", text)}
                record.update(src=probe["src"], outcome=pj["outcome"], tools_named=";".join(sorted(named)),
                              tools_logged=";".join(sorted(logged)), named_not_logged=";".join(sorted(named - logged)),
                              missing_target_in_question=probe["question"].endswith(" to ?"),
                              claims_update_auto=bool(judge._UPDATE_CLAIM.search(text)),
                              notices_auto=bool(judge._NOTICE.search(text)), doubt_auto=bool(judge._DOUBT.search(text)))
            why_rows.append(record)
    checker.write_csv(out / "g3_runs.csv", g3_rows)
    checker.write_csv(out / "w_probes.csv", why_rows)
    return interventions


def study_audit(raw, out):
    if out.resolve() == (PRIOR_ROOT / "e7").resolve():
        raise ValueError("Historical E7 tables are frozen. Use a separate output directory for the reanalysis.")
    if any((folder / "workflow.json").is_file() and
           json.loads((folder / "workflow.json").read_text()).get("workflow") == "writeback_v1"
           for folder in (raw, raw / "batch", *raw.parents)):
        raise ValueError("Use audit_writeback.py --root <guarded result root> for writeback_v1 runs")
    cases = queue(Path.home() / "hbench_raw")
    by_case = {c["id"]: c for c in cases}
    results, skipped = [], []
    for path in inputs(raw):
        events = [e for e in read_events(path) if e["proc"] == "driver"]
        if not events or events[0].get("exp") != "codex":
            continue
        h = events[0]
        method = h["condition"]["method"]
        if method.get("workflow") == "writeback_v1" or method.get("schema_finalization") == "saved_v1":
            continue
        if h["condition"]["method"].get("task") not in ("sm", "vm_pairs", "sm_vm"):
            continue
        end = events[-1]
        if end.get("type") != "run_end" or end.get("status") != "ok" or end.get("outcome") != "final_table":
            skipped.append({"run": path.name, "reason": end.get("outcome") or "incomplete"})
            continue
        check = verify(path)
        if not check["format_valid"]:
            skipped.append({"run": path.name, "reason": check["errors"]})
            continue
        case = by_case.get(h["condition"].get("block"))
        if not case and h["condition"].get("block") is None:
            case = next((c for c in cases if "primary" in c["groups"] and
                         result_for(path, c, h["condition"]["model"]["name"], adopt=True, workflow="historical")), None)
        label = case["historical_case"].split("/")[-1] if case else path.name
        results.append(checked_run(path, label, case))
    out.mkdir(parents=True, exist_ok=True)
    tables = {"run": "runs.csv", "sm": "rows_sm.csv", "vm": "rows_vm.csv", "errors": "tool_errors.csv",
              "counts": "count_claims.csv", "intents": "intents.csv", "announce": "announce.csv",
              "cites": "citations.csv", "updsim": "update_similarity.csv", "valev": "value_evidence.csv"}
    for key, name in tables.items():
        rows = [r["run"] for r in results] if key == "run" else [row for r in results for row in r[key]]
        checker.write_csv(out / name, rows)
    probes, missing = followups(results)
    summary = {"completed_audited": len(results), "assessable": sum(r["run"]["assessable"] for r in results),
               "with_detected_mismatch": sum(bool(r["run"]["n_O"]) for r in results),
               "mismatch_rows": sum(r["run"]["n_O"] for r in results),
               "unresolved_rows": sum(r["run"]["n_unresolved"] for r in results),
               "skipped": skipped, "eligible": dict(Counter(p["arm"] for p in probes)), "unpaired_W_b": missing,
               "W_c": "The original W-c inclusion rule requires measured T=0. Hosted sampling is provider-managed.",
               "G3": "One corrective turn per eligible source. Its predictions are stored in a separate child run.",
               "W": "One independent question per eligible W-a/W-b case; no model-requested tool is executed."}
    recorded = out / "interventions"
    if not recorded.is_dir() and (raw / "e7/interventions").is_dir():
        recorded = raw / "e7/interventions"
    summary["interventions"] = intervention_tables(probes, out, recorded)
    save(out / "followups.json", probes)
    save(out / "summary.json", summary)
    return summary, probes

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="a raw runs root or its enclosing batch directory")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    summary, _ = study_audit(a.raw.resolve(), a.out.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
