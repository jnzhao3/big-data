"""Plan, run and resume hosted analogues of completed Qwen experiments."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from plan import build


HERE = Path(__file__).resolve().parent
WORKFLOW = "writeback_v1"
PRIOR_ROOT = HERE.parents[2] / "docs/codex_runs_2026-11-19"
DEFAULT_OUTPUT = PRIOR_ROOT / WORKFLOW / "batch"
GUARDED_PILOT = (PRIOR_ROOT.parent / "clark_writeback_2026-11-19" /
                 "codex-bdikit_agent_gpt_6.2_sol_r1-clark-20261119T141819Z-f2d9")
CLARK_PRIMARY = "e4-n1-clark-z1"
PARTIAL_OUTCOMES = {"context_limit", "recursion_limit", "no_final_table", "turn_timeout", "writeback_incomplete"}
GROUPS = ("one-pass", "primary", "e3", "e4", "e4-grid", "e6", "m6", "m7", "e2", "e7-v")
ONE_PASS_DESIGN = {
    "agent_workflow": "writeback_v1. The agent submits changes; a final table is rendered from verified MCP state.",
    "primary": "One schema-matching episode per study, shared by the E4 and E6 accuracy and tool-use comparisons.",
    "oracle_vm": "One Clark E4/E7 vm_pairs episode using the five original attribute pairs.",
    "end_to_end": "One Clark E3 sm_vm episode per original prompt variant. Verbatim uses the complete 3h reference.",
    "standalone": "One E2/M6 Codex reranker run per study, tool, k, ordered source subset and row order.",
    "E7": "Claims-versus-state comparison reuses the new agent episodes.",
    "unmeasured": ["within-agent variance", "agent/tool seed decomposition", "vote accuracy",
                   "bitwise repeatability", "changes across E4 repeated perturbations"],
}


def queue(raw):
    inventory = build(raw, "inventory")
    by_id = {c["case_id"]: c for c in inventory["cases"]}
    primary = inventory["ten_study_reference_cases"]
    # Process the 10 primary studies first. Their E4/E6 labels refer to the
    # very same recordings. Other historical repetitions get fresh episodes.
    preferred = primary + ["E3/published/27b_verbatim_smvm", "E3/published/27b_dropline_1h",
                           "E4/stage2/clark:VZ1"]
    order = preferred + [key for key in by_id if key not in preferred]
    replicates = Counter()
    cases = []
    for key in order:
        ref = by_id[key]
        if ref["cohort"] in ("e7_g3", "e7_w"):
            continue  # These interventions depend on the new agent's actual claims.
        cond = ref["historical_condition"]
        cell = ref["plan_cell"]
        standalone = ref["counterpart"] == "standalone_codex_tool_baseline"
        settings = {
            "task": "magneto" if standalone else ref["task"],
            "study": ref["study"],
            "prompt_variant": cond["method"].get("prompt_variant", "verbatim"),
            "row_order": cond["data"].get("row_order"),
            "hashseed": "random" if cell.get("arm") == "P-hash" else "0",
            "top_k": cond["method"].get("top_k"),
            "columns": ref.get("columns"),
        }
        signature = json.dumps(settings, sort_keys=True)
        replicates[signature] += 1
        groups = [ref["experiment"].lower()]
        if groups == ["e7"]:
            groups = ["e7-v"]
        if key in primary:
            groups.append("primary")
        if ref["cohort"] in ("e6_m6", "e6_m7"):
            groups.append(ref["cohort"].split("_")[1])
        if ref["experiment"] == "E4" and cell.get("arm") == "D":
            groups.append("e4-grid")
        cases.append({
            "id": re.sub(r"[^a-z0-9]+", "-", key.lower()).strip("-"),
            "reference": ref["historical_run_id"], "historical_case": key, "groups": groups,
            "settings": {**settings, "replicate": replicates[signature]},
            "reference_input_sha256": cond["data"].get("input_sha256"),
        })
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Colliding hosted case IDs")
    return cases


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def skipped_cases(root):
    path = root / "scope_decision.json"
    if not path.exists():
        return set()
    decision = read(path)
    retained, skipped = map(set, (decision["retained_e2_case_ids"], decision["skipped_e2_case_ids"]))
    if (decision["workflow"] != WORKFLOW or retained & skipped or
            len(retained | skipped) != decision["original_e2_one_pass_count"]):
        raise ValueError(f"Inconsistent E2 scope decision in {path}")
    return skipped


def one_pass_cases(cases):
    """Project completed protocols onto the requested single-pass study design."""
    cases_by_protocol = {}
    selected = {}
    for case in cases:
        s, groups = case["settings"], case["groups"]
        if "primary" in groups:
            family = "primary"
        elif case["historical_case"] == "E4/stage2/clark:VZ1":
            family = "oracle_vm"
        elif case["historical_case"] in ("E3/published/27b_verbatim_smvm", "E3/published/27b_dropline_1h"):
            family = "end_to_end"
        elif s["task"] == "magneto":
            family = "standalone"
            protocol = (s["study"], s["top_k"], tuple(s["columns"] or ()), s["row_order"])
            duplicate = cases_by_protocol.get(protocol)
            if duplicate:
                selected[duplicate]["historical_cases"].append(case["historical_case"])
                continue
            cases_by_protocol[protocol] = case["id"]
        else:
            continue
        selected[case["id"]] = {"family": family, "historical_cases": [case["historical_case"]]}
    return selected


def save(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def result_for(run, case, model, *, adopt=False, workflow=WORKFLOW):
    """Accept a verified terminal observation with matching conditions, including a captured task limit."""
    required = ["events.driver.jsonl", "scores.gdc-sm.json", "predictions.jsonl", "timing.json"]
    cfg = case["settings"]
    required += ["result.json"] if cfg["task"] == "magneto" else ["claims.md", "transcript.json"]
    if not all((run / filename).is_file() for filename in required):
        return None
    with (run / required[0]).open(encoding="utf-8") as events:
        first = json.loads(next(events))
        last = first
        for line in events:
            if line.strip():
                last = json.loads(line)
    cond = first["condition"]
    if (first.get("type"), last.get("type"), last.get("status")) != ("run_header", "run_end", "ok"):
        return None
    pilot = (workflow == WORKFLOW and adopt and case["id"] == CLARK_PRIMARY and run.resolve() == GUARDED_PILOT
             and cond.get("block") == "clark-writeback-v1" and cond["method"].get("schema_finalization") == "saved_v1"
             and cond["method"].get("workflow") is None and cond["method"].get("prompt_id") == "task_v1")
    if cfg["task"] != "magneto" and not pilot:
        method = cond["method"]
        if method.get("workflow", "historical") != workflow:
            return None
        if workflow == "historical" and method.get("schema_finalization", "historical") != "historical":
            return None
        if workflow == WORKFLOW and last.get("outcome") == "final_table":
            if not all((run / name).is_file() for name in ("claims_raw.md", "writeback.json")):
                return None
    expected = (
        cfg["study"], cfg["task"], cfg["prompt_variant"], cfg["replicate"], cfg["row_order"],
        cfg["top_k"], model, model, "codex_cli",
    )
    actual = (
        cond["data"]["study"], cond["method"]["task"], cond["method"].get("prompt_variant", "verbatim"),
        cond["replicate"], cond["data"].get("row_order"), cond["method"].get("top_k"),
        cond["model"]["name"], cond["model"].get("tool_llm"), cond["engine"]["transport"],
    )
    if actual != expected:
        return None
    if cond["data"].get("columns") != cfg["columns"] or cond["engine"].get("pythonhashseed", "0") != cfg["hashseed"]:
        return None
    columns_sha = None if cfg["columns"] is None else hashlib.sha256(
        json.dumps(cfg["columns"], ensure_ascii=False).encode()).hexdigest()
    if cond["data"].get("columns_sha256") != columns_sha:
        return None
    if not adopt and cond.get("block") != case["id"]:
        return None
    if adopt and not pilot and ("primary" not in case["groups"] or cond.get("block") not in (None, case["id"])):
        return None
    if case["reference_input_sha256"] and cond["data"].get("input_sha256") != case["reference_input_sha256"]:
        return None
    if case["historical_case"] == "E3/published/27b_dropline_1h" and cond["method"].get("turn_timeout") != 3600:
        return None
    from verify import verify
    audit = verify(run.resolve())
    if not audit["format_valid"]:
        raise ValueError(f"Failed independent verification in {run}: {audit['errors']}")
    outcome = last.get("outcome")
    if pilot and outcome != "final_table":
        raise ValueError("Guarded pilot produced no verified final table")
    table = None
    if workflow == WORKFLOW and cfg["task"] != "magneto" and outcome == "final_table":
        from verify_writeback import verify_writeback
        # SM verifies the actual model proposal span and every native receipt.
        table = verify_writeback(run.resolve())
        if not table["valid"]:
            raise ValueError(f"Write-plan, readback or displayed table did not verify: {table['errors']}")
    if outcome in ("final_table", "tool_result"):
        status = "complete"
    elif outcome in PARTIAL_OUTCOMES:
        status = "partial"
    else:
        raise ValueError(f"Unrecognized terminal outcome {outcome!r} in {run}")
    return {"run_dir": str(run.resolve()), "outcome": outcome, "status": status,
            "workflow": "standalone" if cfg["task"] == "magneto" else workflow,
            **({"pilot_protocol": "saved_v1", "raw_intent": "write_plan.json"} if pilot else {}),
            **({"table_verification": table} if table else {}),
            "scores": audit["scores"], "verified": True}


def command(args, case, runs):
    s = case["settings"]
    inputs = args.input_root / ("e2" if s["task"] == "magneto" else "e3")
    cmd = [sys.executable, "-Bs", str(HERE / "run.py"), "--study", s["study"], "--task", s["task"],
           "--model", args.model, "--prompt-variant", s["prompt_variant"], "--hashseed", s["hashseed"],
           "--replicate", str(s["replicate"]), "--case-id", case["id"],
           "--input-root", str(inputs), "--output", str(runs)]
    if s["task"] != "magneto":
        cmd.extend(["--workflow", WORKFLOW])
    for flag, value in [("--top-k", s["top_k"]), ("--row-order", s["row_order"])]:
        if value is not None:
            cmd.extend([flag, str(value)])
    if case["historical_case"] == "E3/published/27b_dropline_1h":
        cmd.extend(["--turn-timeout", "3600"])
    if s["columns"] is not None:
        cmd.extend(["--columns-json", json.dumps(s["columns"], ensure_ascii=False)])
    return cmd


@contextmanager
def case_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "case.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield lock


def run_one(args, case, folder, lock):
    checkpoint = folder / "state.json"
    state = read(checkpoint) if checkpoint.exists() else {}
    workflow = "standalone" if case["settings"]["task"] == "magneto" else WORKFLOW
    if state and (state["model"] != args.model or state["case"] != case or state.get("workflow") != workflow):
        raise ValueError(f"Different model or case already present in {folder}")
    runs = folder / "runs"
    for candidate in ([Path(state["run_dir"])] if state.get("run_dir") else []) + sorted(runs.glob("*/")):
        result = result_for(candidate, case, args.model, adopt=state.get("adopted", False))
        if result:
            save(checkpoint, {**state, "case": case, "model": args.model, **result})
            return result["status"], False
    for candidate in args.adopt_run:
        result = result_for(candidate, case, args.model, adopt=True)
        if result:
            save(checkpoint, {"case": case, "model": args.model, "adopted": True, **result})
            return result["status"], False
    if case["id"] == CLARK_PRIMARY and GUARDED_PILOT.is_dir():
        save(checkpoint, {"case": case, "model": args.model, "workflow": WORKFLOW, "status": "awaiting_pilot",
                          "pilot_dir": str(GUARDED_PILOT)})
        return "awaiting_pilot", False
    if workflow == "standalone" and import_standalone(args, case, folder):
        return "complete", False
    runs.mkdir(exist_ok=True)
    state = {"case": case, "model": args.model, "workflow": workflow, "status": "running", "started": time.time(),
             "attempt": state.get("attempt", 0) + 1}
    save(checkpoint, state)
    print(f"Running {case['id']} (attempt {state['attempt']})", flush=True)
    with (folder / f"attempt-{state['attempt']}.log").open("a") as driver_log:
        rc = subprocess.run(command(args, case, runs), stdout=driver_log, stderr=subprocess.STDOUT,
                            pass_fds=(lock.fileno(),)).returncode
    result = None
    if rc == 0:
        for candidate in sorted(runs.glob("*/"), reverse=True):
            result = result_for(candidate, case, args.model)
            if result:
                break
    status = result["status"] if result else "failed"
    save(checkpoint, {**state, "status": status, "rc": rc, "finished": time.time(), **(result or {})})
    return status, True


def import_standalone(args, case, folder):
    if case["settings"]["task"] != "magneto" or (folder / "state.json").exists():
        return False
    source = args.import_standalone / "cases" / case["id"] / "state.json"
    if not source.exists():
        return False
    prior = read(source)
    if observation_status(prior) != "complete" or prior["case"] != case or prior["model"] != args.model:
        return False
    result = result_for(Path(prior["run_dir"]), case, args.model)
    if not result or result["status"] != "complete":
        return False
    save(folder / "state.json", {"case": case, "model": args.model, "imported_from": str(source),
                                 "adopted": False, **result})
    return True


def check_output(root, *, create=False):
    marker = root / "workflow.json"
    if marker.exists():
        if read(marker).get("workflow") != WORKFLOW:
            raise ValueError(f"Different workflow already present in {root}")
    elif (root / "cases").exists() or root.resolve() == (PRIOR_ROOT / "batch").resolve():
        raise ValueError(f"Existing unversioned batch at {root}. Use the dedicated {WORKFLOW} output root.")
    elif create:
        root.mkdir(parents=True, exist_ok=True)
        save(marker, {"workflow": WORKFLOW, "standalone": "unchanged"})


def observation_status(state):
    # Batches started with the initial driver wrote "complete" for any
    # recorded run_end. The task outcome distinguishes a partial saved state.
    status = state.get("status", "pending")
    if status == "complete" and state.get("outcome") in PARTIAL_OUTCOMES:
        return "partial"
    return status


def hosted_state(root, case):
    if case["id"] in skipped_cases(root):
        return {"status": "skipped_by_scope"}
    path = root / "cases" / case["id"] / "state.json"
    if path.exists():
        return read(path)
    if case["id"] == CLARK_PRIMARY and GUARDED_PILOT.is_dir():
        return {"status": "awaiting_pilot", "workflow": WORKFLOW, "pilot_dir": str(GUARDED_PILOT)}
    return {}


def summary(args, cases):
    rows = []
    for case in cases:
        state = hosted_state(args.output, case)
        rows.append({"id": case["id"], "study": case["settings"]["study"], "groups": case["groups"],
                     "status": observation_status(state), "run_dir": state.get("run_dir"),
                     "outcome": state.get("outcome"), "reference": case["reference"]})
    e1_stop = args.output.parent.parent / "e1/cancellation.json"
    n_skipped = sum(r["status"] == "skipped_by_scope" for r in rows)
    return {"workflow": WORKFLOW, "model": args.model, "scopes": args.scope, "skip_studies": args.skip_study,
            "original_case_count": len(rows), "retained_case_count": len(rows)-n_skipped,
            "skipped_case_count": n_skipped, "e1_cancellation": read(e1_stop) if e1_stop.exists() else None,
            "selected_case_ids": args.case_id,
            **({"design": ONE_PASS_DESIGN} if "one-pass" in args.scope else {}),
            "counts": dict(Counter(r["status"] for r in rows)), "cases": rows}


def process_case(args, case):
    if case["id"] in skipped_cases(args.output):
        return "skipped_by_scope", False
    folder = args.output / "cases" / case["id"]
    with case_lock(folder) as lock:
        if lock is None:
            return "locked", False
        try:
            return run_one(args, case, folder, lock)
        except Exception as exc:
            path = folder / "state.json"
            state = read(path) if path.exists() else {"case": case, "model": args.model}
            if state["model"] == args.model and state["case"] == case:
                save(path, {**state, "status": "failed", "error": str(exc), "finished": time.time()})
            raise


def dispatch(args, cases, report):
    skipped = skipped_cases(args.output)
    remaining = iter(c for c in cases if c["id"] not in skipped)
    attempted = 0
    failure = None
    inflight = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        while True:
            while not failure and len(inflight) < args.jobs:
                if args.limit and attempted + len(inflight) >= args.limit:
                    break
                case = next(remaining, None)
                if case is None:
                    break
                inflight[pool.submit(process_case, args, case)] = case
            if not inflight:
                break
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for job in done:
                case = inflight.pop(job)
                try:
                    status, started = job.result()
                    attempted += int(started)
                    if status == "failed":
                        failure = f"Failed {case['id']}; see {args.output / 'cases' / case['id']}"
                except Exception as exc:
                    failure = f"Failed {case['id']}: {exc}"
            save(report, summary(args, cases))
    if failure:
        raise SystemExit(failure)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "status", "run", "import-standalone"))
    p.add_argument("--scope", choices=(*GROUPS, "all"), nargs="+", default=["one-pass"],
                   help="one-pass measures accuracy and tool behavior; full historical repeat cohorts are opt-in")
    p.add_argument("--raw-dir", type=Path, default=Path.home() / "hbench_raw")
    p.add_argument("--input-root", type=Path, help="Historical _inputs directory containing e2/ and e3/")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--import-standalone", type=Path, default=PRIOR_ROOT / "batch",
                   help="Read verified, workflow-independent Magneto cases from this prior batch")
    p.add_argument("--model", default="gpt-6.2-sol")
    p.add_argument("--skip-study", action="append", choices=(
        "clark", "cao", "dou", "gillette", "huang", "krug", "mcdermott", "satpathy", "vasaikar", "wang",
    ), default=[])
    p.add_argument("--adopt-run", type=Path, action="append", default=[],
                   help="Use a verified completed independent primary pilot")
    p.add_argument("--case-id", action="append", default=[], help="Select an exact hosted case ID (repeatable)")
    p.add_argument("--limit", type=int, help="maximum new run attempts in this invocation")
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1,
                   help="Concurrent episodes. On failure, only episodes already in flight continue.")
    args = p.parse_args()
    args.raw_dir = args.raw_dir.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.import_standalone = args.import_standalone.expanduser().resolve()
    args.input_root = (args.input_root or args.raw_dir / "_inputs").expanduser().resolve()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    cohort = queue(args.raw_dir)
    one_pass = one_pass_cases(cohort) if "one-pass" in args.scope else {}
    cases = [c for c in cohort if ("all" in args.scope or c["id"] in one_pass
                                    or set(c["groups"]).intersection(args.scope))
             and c["settings"]["study"] not in args.skip_study]
    if args.case_id:
        unknown = set(args.case_id) - {c["id"] for c in cases}
        if unknown:
            p.error(f"Requested case outside selected scope/studies: {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in args.case_id]
    if args.action == "plan":
        skipped = skipped_cases(args.output)
        retained = [c for c in cases if c["id"] not in skipped]
        design = {"design": ONE_PASS_DESIGN, "one_pass_cases": {c["id"]: one_pass[c["id"]] for c in retained
                                                              if c["id"] in one_pass}} if one_pass else {}
        print(json.dumps({"workflow": WORKFLOW, "count": len(retained), "original_case_count": len(cases),
                          "skipped_by_scope": [c["id"] for c in cases if c["id"] in skipped],
                          **design, "cases": retained}, ensure_ascii=False, indent=2))
        return
    check_output(args.output, create=args.action != "status")
    if args.action == "import-standalone":
        skipped = skipped_cases(args.output)
        for case in cases:
            if case["id"] not in skipped and case["settings"]["task"] == "magneto":
                folder = args.output / "cases" / case["id"]
                with case_lock(folder) as lock:
                    if lock is not None:
                        import_standalone(args, case, folder)
        print(json.dumps(summary(args, cases)["counts"]))
        return
    if args.action == "status":
        print(json.dumps(summary(args, cases), indent=2))
        return
    for run in args.adopt_run:
        if not any(result_for(run, c, args.model, adopt=True) for c in cases if "primary" in c["groups"]):
            p.error(f"Requested pilot {run} is incomplete or does not match a selected primary case")
    args.output.mkdir(parents=True, exist_ok=True)
    label = "-".join(args.scope) + "".join(f"-without-{s}" for s in args.skip_study)
    if args.case_id:
        key = hashlib.sha256(json.dumps(sorted(set(args.case_id))).encode()).hexdigest()[:16]
        label += "-selection-" + key
    report = args.output / f"summary-{label}.json"
    try:
        dispatch(args, cases, report)
    finally:
        current = summary(args, cases)
        save(report, current)
        print(json.dumps(current["counts"]), flush=True)


if __name__ == "__main__":
    main()
