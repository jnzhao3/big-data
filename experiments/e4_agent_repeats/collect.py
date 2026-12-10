"""Collect E4 runs into tables for the analysis. Read-only on the raw logs; no Ollama.

    HBENCH_DATA=<checkout with datasets>/datasets python -s experiments/e4_agent_repeats/collect.py \
        ~/hbench_raw/e4_plans/n1 ~/hbench_raw/e4_plans/stage1_rest ~/hbench_raw/e4_plans/wang_fill \
        --out ~/hbench_raw/e4_analysis [--no-validate]

Each argument is a run_plan root (plan.json, execution.jsonl). For every run step there that finished ok, the run
dir is read and these files are written under --out:
    runs.csv             one row per run: cell, task, decoding, outcome, timing, tool errors, engine audit and
                         validity (doc §11.2); value-matching runs also carry hbench's VM accuracy (vm_*)
    items.csv            one row per schema-matching run and source column: the final top-1 and its score,
                         Magneto's initial top-1 (the first state snapshot) and what the agent changed between the two
    vm_items.csv         one row per value-matching run and GDC-VM item, scored by hbench's score_vm (oracle mode
                         for vm_pairs runs, which are given the ground-truth attribute pairs)
    trajectories.jsonl   per run: the agent's steps (their LLM call's hashes, the tool calls), the tools' results
                         in server order, and every LLM call's hashes (driver and mcp)
    rank_candidates.csv  every rank_schema_matches row, with the tool temperature of its run (candidate status)
    validate.json        `hbench log validate` problems per run, cached across invocations

A cell found in several roots (a rerun) is taken from the last root given. Steps still running or not run are
absent from execution.jsonl, so a root can be collected while its queue runs.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from hbench.adapters.bdikit import from_bdikit_schema_df  # noqa: E402
from hbench.adapters.bdikit_agent import SM_COLS, _df  # noqa: E402
from hbench.data import Data  # noqa: E402
from hbench.runlog.writer import BlobStore, read_events  # noqa: E402
from hbench.score_sm import score_sm  # noqa: E402
from hbench.score_vm import score_vm  # noqa: E402

sys.path.insert(0, str(REPO / "experiments" / "e3_agent"))
from tasks import VM_PAIRS  # noqa: E402  (the attribute pairs of the E3 driver's vm_pairs prompt)

AUDIT_FAULTS = ("protocol_violations", "batch_mismatches", "sampler_mismatches", "unmatched_calls")
AGENT_OUTCOMES = ("final_table", "no_final_table", "recursion_limit", "turn_timeout")
VM_CATEGORIES = ("categorical", "numeric_identity", "age_conversion", "no_legal_target")   # hbench.data._vm_category


def executions(root: Path) -> dict:
    """The last execution.jsonl record of every step of a run_plan root."""
    out = {}
    f = root / "execution.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["name"]] = rec
    return out


def run_dir_of(rec: dict) -> Path | None:
    """run_agent.py prints its run dir as the last line of its output."""
    lines = [x for x in (rec.get("out") or "").splitlines() if x.strip()]
    if lines:
        p = Path(lines[-1].strip())
        if (p / "events.driver.jsonl").exists():
            return p
    return None


def cell_seeds(cell: dict) -> tuple:
    """(agent seed, tool seed) of a cell where it is a sampled seed, else None. Z, P and VZ runs are T=0 on both
    sides; the T arm samples only the tools (seed k), the A arm only the agent (seed k); the stage-2 sampled arms
    Qp, Q and V sit on the grid's diagonal (both seeds k)."""
    arm = cell["arm"]
    if arm == "D":
        return cell["a"], cell["t"]
    if arm == "T":
        return None, cell["k"]
    if arm == "A":
        return cell["k"], None
    if arm in ("Qp", "Q", "V"):
        return cell["k"], cell["k"]
    return None, None


def vm_run_fields(s: dict) -> dict:
    """Run-level value-matching fields from hbench's score_vm summary: its headline subset (the items that have a
    legal target) and the accuracy of each category (None where the study has no items of it)."""
    head = s.get("all_but_no_legal_target") or {}
    out = {"vm_items": head.get("n_items"), "vm_micro": head.get("micro"),
           "vm_macro_by_task": head.get("macro_by_task"), "vm_coverage": head.get("coverage")}
    for cat in VM_CATEGORIES:
        out[f"vm_micro_{cat}"] = (s.get(cat) or {}).get("micro")
    return out


def vm_task_fields(vdf, pairs) -> dict:
    """Accuracy and coverage over the GDC-VM items of the attribute pairs the task named. A vm_pairs prompt gives
    the agent exactly these pairs (E3 tasks.VM_PAIRS); items of the study's other pairs are never asked for, so
    hbench's study-wide headline counts them as not attempted."""
    sub = vdf[[(s, t) in pairs for s, t in zip(vdf.source_attribute, vdf.target_attribute)]]
    return {"vm_task_items": len(sub), "vm_task_micro": float(sub.correct.mean()) if len(sub) else None,
            "vm_task_coverage": float(sub.attempted.mean()) if len(sub) else None}


def tool_errors(tool_results: list[dict]) -> str:
    """The tool calls that raised, as "tool ErrorType xN", most frequent first; "" when none did."""
    cnt = Counter(f"{r['tool']} {r['error_type']}" for r in tool_results if r.get("error_type"))
    return "; ".join(f"{k} x{n}" for k, n in cnt.most_common())


def parse_result(res, blobs: BlobStore):
    """A tool result as logged: a blob reference, an inline Python repr, or a list."""
    if isinstance(res, dict) and "blob" in res:
        return blobs.get(res)
    if isinstance(res, str):
        try:
            return ast.literal_eval(res)
        except (ValueError, SyntaxError):
            return None
    return res


def sm_change(annotated: bool, c0, c1, p0, p1) -> str:
    """What the agent did to one column between Magneto's initial output and the final state (E3 §10)."""
    if p0 is None:
        return "no_initial"
    if p0 == p1:
        return "unchanged"
    if not annotated:
        return "changed_unannotated"
    return {(False, True): "fixed", (True, False): "broken", (False, False): "wrong_to_wrong",
            (True, True): "correct_to_correct"}[(bool(c0), bool(c1))]


def _latency_s(text: str | None) -> float:
    units = {"h": 3600, "m": 60, "s": 1, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9}
    return sum(float(v) * units[u] for v, u in re.findall(r"([\d.]+)(h|ms|m|s|µs|us|ns)", text or ""))


def _http_end(h: dict) -> datetime | None:
    try:
        return datetime.strptime(f"{h['date']} {h['time']}", "%Y/%m/%d %H:%M:%S")
    except (KeyError, TypeError, ValueError):
        return None


def client_retries(full_audit: dict) -> list[dict]:
    """Foreign tasks that are the run's own client retrying a call: the call ended without HTTP 200 (the client
    timed out), and a task with the same prompt length started within 5 s of that end. BDI-Kit's own
    ChatLiteLLM(max_retries=1) does this, so such a run is kept and flagged instead of counted as an engine fault."""
    out, used = [], set()
    for f in full_audit.get("foreign") or []:
        fh = f.get("http") or {}
        f_end = _http_end(fh)
        if f_end is None or fh.get("status") != 200:
            continue
        f_start = f_end - timedelta(seconds=_latency_s(fh.get("latency")))
        for c in full_audit.get("calls") or []:
            ch = c.get("http") or {}
            c_end = _http_end(ch)
            if c["span_id"] in used or c_end is None or ch.get("status") == 200 or c.get("n_tokens") != f.get("n_tokens"):
                continue
            if abs((f_start - c_end).total_seconds()) <= 5:
                used.add(c["span_id"])
                out.append({"span_id": c["span_id"], "failed_task": c.get("task"), "failed_status": ch.get("status"),
                            "failed_latency": ch.get("latency"), "retry_task": f.get("task"),
                            "retry_latency": fh.get("latency")})
                break
    return out


def validity(audit: dict | None, end: dict, problems: list | None) -> tuple[str, list[str], list[str]]:
    """(class, engine faults, flags) per doc §11.2. Engine faults make a run invalid (rerun with the same seed);
    agent outcomes are data. A timeout or an agent error needs a look at the logs to tell the two apart."""
    faults, flags = [], []
    if not audit:
        faults.append("no engine audit")
    else:
        if audit.get("matched") != audit.get("n_calls"):
            faults.append(f"audit matched {audit.get('matched')}/{audit.get('n_calls')}")
        retries = audit.get("client_retries") or []
        if retries:
            flags.append("client retry after timeout: " + ", ".join(r["span_id"] for r in retries))
        n_foreign = (audit.get("foreign_tasks") or 0) - len(retries)
        if n_foreign:
            faults.append(f"{n_foreign} foreign tasks")
        if problems and retries and n_foreign == 0:       # validate reports the retry as another client's request
            problems = [x for x in problems if f"{len(retries)} request(s) from another client" not in str(x)]
        for k in AUDIT_FAULTS:
            if audit.get(k):
                faults.append(f"{k}: {len(audit[k])}")
        if audit.get("truncated"):
            flags.append(f"truncated: {len(audit['truncated'])}")
    if problems:
        faults.append(f"validate: {len(problems)} problems")
    outcome = end.get("outcome")
    if outcome in ("turn_timeout", "agent_error") or end.get("status") not in (None, "ok"):
        flags.append(f"review: {outcome or end.get('status')}")
    cls = "engine_fault" if faults else (outcome if outcome in AGENT_OUTCOMES else (outcome or "unknown"))
    return cls, faults, flags


def validate_run(rd: Path) -> list:
    p = subprocess.run([sys.executable, "-s", "-m", "hbench", "log", "validate", str(rd)], cwd=REPO,
                       capture_output=True, text=True)
    try:
        return json.loads(p.stdout).get("problems") or []
    except json.JSONDecodeError:
        return [f"unreadable validate output (rc {p.returncode}): {(p.stdout + p.stderr)[-300:]}"]


def summary_validate(root: Path) -> dict:
    """step name -> validate verdict from a finished night's summary.json, when there is one."""
    f = root / "summary.json"
    if not f.exists():
        return {}
    return {s["name"]: s.get("validate") for s in json.loads(f.read_text()).get("steps", []) if s.get("validate")}


def sm_rows(blobs: BlobStore, snap: dict, run_id: str, study: str) -> list[dict]:
    df = _df(blobs.get(snap["schema_matching_results"]), SM_COLS).drop_duplicates("source_attribute", keep="last")
    return from_bdikit_schema_df(df, run_id, study, output_type="top1")


def read_run(rd: Path, data: Data):
    events = read_events(rd)
    blobs = BlobStore(rd.parent / "_blobs")
    header = next(e for e in events if e["type"] == "run_header" and e["proc"] == "driver")
    end = next((e for e in events if e["type"] == "run_end" and e["proc"] == "driver"), {})
    cond = header["condition"]
    study = cond["data"]["study"]
    audit_f = rd / "engine_audit.json"
    audit = None
    if audit_f.exists():
        full = json.loads(audit_f.read_text())
        audit = {**full["summary"], "client_retries": client_retries(full)}
    timing_f = rd / "timing.json"
    timing = json.loads(timing_f.read_text()) if timing_f.exists() else {}

    # final state (predictions.jsonl is written from the last state snapshot) and Magneto's initial output.
    # vm_pairs runs (the V block) get the oracle attribute pairs and do value matching only: no SM items.
    task = cond["method"].get("task") or (header.get("task") or {}).get("task") or "sm"
    recs = [json.loads(x) for x in (rd / "predictions.jsonl").read_text().splitlines() if x.strip()] \
        if (rd / "predictions.jsonl").exists() else []
    items, summ = [], {}
    if task != "vm_pairs":
        final, summ = score_sm([r for r in recs if r.get("kind") == "sm"], data, study)
        snaps = sorted((e for e in events if e["type"] == "state_snapshot" and e.get("schema_matching_results")),
                       key=lambda e: (e["ts_ns"], e["seq"]))
        init = None
        if snaps:
            init, _ = score_sm(sm_rows(blobs, snaps[0], rd.name, study), data, study)
            init = init.set_index("source_column")
        for r in final.itertuples():
            p0 = c0 = None
            if init is not None:
                p0, c0 = init.at[r.source_column, "pred"], init.at[r.source_column, "correct"]
            items.append({"run_id": rd.name, "study": study, "source_column": r.source_column,
                          "annotated": bool(r.annotated), "gold": r.gold, "pred": r.pred,
                          "correct": None if r.correct is None else bool(r.correct), "error": r.error,
                          "initial_pred": p0, "initial_correct": None if c0 is None else bool(c0),
                          "change": sm_change(bool(r.annotated), c0, r.correct, p0, r.pred)})
    vm_items, vm_fields = [], {}
    if task in ("vm_pairs", "sm_vm"):
        vdf, vs = score_vm([r for r in recs if r.get("kind") == "vm"], data, study,
                           "oracle" if task == "vm_pairs" else "end_to_end")
        pairs = set(VM_PAIRS.get(study, ())) if task == "vm_pairs" else set()
        vdf.insert(0, "run_id", rd.name)
        vdf["in_task"] = [(s, t) in pairs for s, t in zip(vdf.source_attribute, vdf.target_attribute)]
        vm_items = vdf.to_dict("records")
        vm_fields = {**vm_task_fields(vdf, pairs), **vm_run_fields(vs)}

    # The agent step's own input hash covers per-run message ids, so steps carry their LLM call's hashes instead:
    # prompt_sha (the context, without sampling settings), request_sha and output_sha (bitwise identity).
    agent_calls = {e.get("step"): e for e in events
                   if e["type"] == "llm_call" and e["proc"] == "driver" and e.get("caller") == "agent"}
    steps = []
    for e in events:
        if e["type"] != "agent_step":
            continue
        call = agent_calls.get(e.get("step")) or {}
        steps.append({"step": e.get("step"), "turn": e.get("turn"), "prompt_sha": call.get("prompt_sha256"),
                      "request_sha": call.get("request_sha256"), "output_sha": call.get("output_sha256"),
                      "calls": [[c.get("name"), json.dumps(c.get("args"), sort_keys=True)]
                                for c in e.get("tool_calls") or []],
                      "finish_reason": e.get("finish_reason"), "error": e.get("error")})
    server = sorted((e for e in events if e["type"] == "tool_call" and e.get("side") == "server"),
                    key=lambda e: e.get("server_seq") or 0)
    tool_results = [{"tool": e.get("tool"), "args_sha": e.get("args_sha256"), "result_sha": e.get("result_sha256"),
                     "result_rows": e.get("result_rows"), "error_type": e.get("error_type"),
                     "duration_s": e.get("duration_s"), "llm_calls": e.get("llm_calls"),
                     "cache": {k: (e.get("bdikit_cache") or {}).get(k) for k in ("hits", "misses", "saves")}}
                    for e in server]
    keys = ("caller", "request_sha256", "output_sha256", "logprobs_sha256")
    llm = {proc: [[e.get(k) for k in keys] + [(e.get("decoding") or {}).get("seed")]
                  for e in events if e["type"] == "llm_call" and e["proc"] == proc] for proc in ("driver", "mcp")}

    dec = cond["decoding"]
    ranks = []
    for e in server:
        if e.get("tool") != "rank_schema_matches" or e.get("error_type"):
            continue
        rows = parse_result(e.get("result"), blobs) or []
        pos: dict[str, int] = {}
        for row in rows:
            col = row.get("source_attribute")
            pos[col] = pos.get(col, 0) + 1
            ranks.append({"run_id": rd.name, "study": study, "tool_temperature": dec.get("tool_llm_temperature"),
                          "server_seq": e.get("server_seq"), "top_k": (e.get("args") or {}).get("top_k"),
                          "source_column": col, "rank": pos[col], "target": row.get("target_attribute"),
                          "similarity": row.get("similarity")})

    run = {"run_id": rd.name, "run_dir": str(rd), "study": study, "condition_id": header.get("condition_id"),
           "git_commit": header.get("code", {}).get("git_commit"), "block": cond.get("block"),
           "replicate": cond.get("replicate"), "temperature": dec.get("temperature"), "top_p": dec.get("top_p"),
           "seed": dec.get("seed"), "tool_temperature": dec.get("tool_llm_temperature"),
           "tool_top_p": dec.get("tool_llm_top_p"), "tool_seed": dec.get("tool_llm_seed"),
           "prompt_variant": cond["method"].get("prompt_variant"), "row_order": cond["data"].get("row_order"),
           "pythonhashseed": cond["engine"].get("pythonhashseed"), "bdikit_cache": cond["engine"].get("bdikit_cache"),
           "input_sha256": cond["data"].get("input_sha256"),
           "run_status": end.get("status"), "outcome": end.get("outcome"), "followups": end.get("followups"),
           "n_agent_steps": end.get("n_agent_steps"), "text_json_tool_calls": end.get("text_json_tool_calls"),
           "wall_s": end.get("wall_s"), "agent_llm_s": timing.get("agent_llm_s"), "tool_s": timing.get("tool_s"),
           "tool_llm_s": timing.get("tool_llm_s"), "tool_llm_calls": timing.get("tool_llm_calls"),
           "n_tool_calls": timing.get("n_tool_calls"), "task": task,
           "n_columns": summ.get("n_columns"), "n_annotated": summ.get("n_annotated"),
           "top1_correct": summ.get("top1_correct"), "unannotated_abstained": summ.get("unannotated_abstained"),
           "unannotated_claims": len(summ["unannotated_claims"]) if summ else None,
           "hallucinated": summ.get("hallucinated"), **vm_fields,
           "first_tool": steps[0]["calls"][0][0] if steps and steps[0]["calls"] else None,
           "tool_errors": tool_errors(tool_results), "n_tool_errors": sum(1 for r in tool_results if r["error_type"]),
           "audit_calls": audit.get("n_calls") if audit else None, "audit_matched": audit.get("matched") if audit else None,
           "audit_foreign": audit.get("foreign_tasks") if audit else None,
           "audit_truncated": len(audit.get("truncated") or []) if audit else None}
    traj = {"run_id": rd.name, "study": study, "steps": steps, "tool_results": tool_results, "llm": llm}
    return run, items, traj, ranks, audit, end, vm_items


def write_csv(path: Path, rows: list[dict]):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("roots", nargs="+", type=Path, help="run_plan roots, in order (later roots win)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-validate", action="store_true",
                    help="skip `hbench log validate` for runs without a verdict (otherwise run, about 0.5 s each, "
                         "and cached in validate.json)")
    a = ap.parse_args(argv)
    data = Data()
    if not data.exists():
        sys.exit(f"benchmark data not found at {data.root}; set HBENCH_DATA")
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    vcache_f = out / "validate.json"
    vcache = json.loads(vcache_f.read_text()) if vcache_f.exists() else {}

    chosen: dict[str, dict] = {}       # cell label -> step record (later roots win)
    for root in a.roots:
        root = root.expanduser()
        plan = json.loads((root / "plan.json").read_text())["plan"]
        done = executions(root)
        from_summary = summary_validate(root)
        for step in plan["steps"]:
            cell = step.get("cell")
            rec = done.get(step["name"])
            if not cell or not rec or rec.get("status") != "ok":
                continue
            rd = run_dir_of(rec)
            if rd is None:
                continue
            chosen[step["name"]] = {"root": root.name, "step": step["name"], "cell": cell, "rd": rd,
                                    "summary_validate": from_summary.get(step["name"])}

    runs, items, trajs, ranks, vm_items = [], [], [], [], []
    for name, c in chosen.items():
        rd = c["rd"]
        problems = None
        if rd.name in vcache:
            problems = vcache[rd.name]
        elif c["summary_validate"] == "ok":
            problems = []
        elif c["summary_validate"]:
            problems = [c["summary_validate"]]
        if problems is None and not a.no_validate:
            problems = vcache[rd.name] = validate_run(rd)
        run, its, traj, rk, audit, end, vits = read_run(rd, data)
        cls, faults, flags = validity(audit, end, problems)
        cell = c["cell"]
        agent_seed, tool_seed = cell_seeds(cell)
        run.update(root=c["root"], step=c["step"], arm=cell["arm"], a=agent_seed, t=tool_seed, k=cell.get("k"),
                   validate="unknown" if problems is None else ("ok" if not problems else "; ".join(map(str, problems))[:300]),
                   validity=cls, valid=cls != "engine_fault", engine_faults="; ".join(faults), flags="; ".join(flags))
        if run["study"] != cell["study"]:
            raise SystemExit(f"{name}: run dir is for {run['study']}, the plan cell for {cell['study']}")
        runs.append(run)
        items += its
        trajs.append(traj)
        ranks += rk
        vm_items += vits
    vcache_f.write_text(json.dumps(vcache, indent=1) + "\n")
    order = {"clark": 0, "mcdermott": 1, "huang": 2, "wang": 3}
    runs.sort(key=lambda r: (order.get(r["study"], 9), r["step"]))
    write_csv(out / "runs.csv", runs)
    write_csv(out / "items.csv", items)
    write_csv(out / "rank_candidates.csv", ranks)
    write_csv(out / "vm_items.csv", vm_items)
    with (out / "trajectories.jsonl").open("w") as f:
        for t in trajs:
            f.write(json.dumps(t) + "\n")
    bad = [r for r in runs if not r["valid"]]
    n_vm = sum(1 for r in runs if r["task"] == "vm_pairs")
    print(f"{out}: {len(runs)} runs ({len(bad)} with engine faults; {n_vm} value-matching), {len(items)} items, "
          f"{len(vm_items)} value-matching items, {len(ranks)} rank rows")
    for r in bad:
        print(f"  engine fault: {r['step']} {r['run_id']}: {r['engine_faults']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
