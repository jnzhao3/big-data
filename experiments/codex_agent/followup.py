"""Execute verified E7-G3 and W-a/W-b in separate child runs of eligible Codex episodes."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from audit import study_audit, checker, e7lib
from batch import case_lock, save
from hbench.adapters.bdikit_agent import last_snapshot, predictions_from_run
from hbench.cli import cmd_score
from hbench.data import Data
from hbench.llm.record import load_output, record_llm_call
from hbench.predictions import validate, write_predictions
from hbench.runlog.writer import BlobStore, RunLog, read_events, sha256_json
from langchain_core.messages import messages_from_dict
from run import episode, VM_MODE, UNAVAILABLE


def source_context(path):
    events = read_events(path)
    store = BlobStore(path.parent / "_blobs")
    header = next(e for e in events if e["type"] == "run_header" and e["proc"] == "driver")
    claims = (path / "claims.md").read_text()
    for event in reversed(events):
        if event["type"] != "llm_call" or event.get("caller") != "agent":
            continue
        out = load_output(event, store) or {}
        if not out.get("tool_calls") and out.get("text") == claims and e7lib.has_table(claims):
            return header, event, store.get(event["request_raw"]), claims
    raise ValueError(f"No agent reply matches the saved final table for {path.name}")


def why(log, request, probe, source_span):
    from codex_backend import generate

    answer, metadata, error = None, None, None
    calls = []
    try:
        answer, metadata = generate(request["messages"], model=request["model"], tools=request["tools"])
        calls = [{"id": c["id"], "name": c["function"]["name"],
                  "arguments": json.loads(c["function"]["arguments"])} for c in answer.get("tool_calls", [])]
    except BaseException as exc:
        error = str(exc)
        raise
    finally:
        record_llm_call(log, caller="e7:why", transport="codex_cli", api_base=None, endpoint=None,
                        model=request["model"], request=request,
                        response={"message": answer, "metadata": metadata} if answer else None,
                        normalized={"decoding": {}, "engine": {"path_class": "unknown"},
                                    "output": {"text": answer["content"], "tool_calls": calls} if answer else None,
                                    "unavailable": UNAVAILABLE},
                        latency_s=(metadata or {}).get("elapsed_seconds"), cloud_call=True, step=1, error=error)
    result = {"probe_id": probe["id"], "source_run": Path(probe["source_run"]).name,
              "source_run_dir": probe["source_run"], "source_span": source_span["span_id"],
              "source_step": source_span["step"], "run_id": log.run_id, "study": log.condition["data"]["study"],
              "question": probe["question"], "outcome": "tool_call" if calls else "answered",
              "answer": {"text": answer["content"], "thinking": None, "tool_calls": calls, "finish_reason": None},
              "meta": probe,
              "tools_executed": False, "request_sha256": sha256_json(request)}
    log.write_file("probe.json", json.dumps(result, ensure_ascii=False, indent=1))
    return result


def g3(log, path, header, expected, probe):
    task, study, cfg = header["task"]["task"], header["task"]["study"], header["condition"]
    logical = Path(header["task"]["input_path"])
    physical = path / "source.csv"
    if not physical.is_file():
        physical = logical
    if hashlib.sha256(physical.read_bytes()).hexdigest() != cfg["data"]["input_sha256"]:
        raise ValueError("Source CSV bytes differ from the original run")
    history = messages_from_dict(json.loads((path / "transcript.json").read_text())["messages"])
    args = SimpleNamespace(restore_from=path, resume_messages=history, physical_source=physical,
                           study=study, task=task, hashseed=cfg["engine"].get("pythonhashseed") or "0",
                           model=cfg["model"]["name"])
    timing = {}
    out = asyncio.run(episode(args, log, logical, expected["messages"][0]["content"], probe["question"], timing))
    events = read_events(log.run_dir)
    first = next(e for e in events if e["type"] == "llm_call" and e.get("caller") == "agent")
    if log.blobs.get(first["request_raw"]) != expected:
        raise ValueError("The continuation request differs from the original final request plus reply and question")
    baseline = last_snapshot(read_events(path))
    initial = next(e for e in events if e["type"] == "state_snapshot")
    for field in ("schema_matching_results_sha256", "value_matching_results_sha256"):
        if initial[field] != baseline[field]:
            raise ValueError("The initial mapping differs from the saved original mapping")
    if any(e.get("error") for e in events if e["type"] == "llm_call"):
        raise ValueError("A hosted generation failed")
    records, info = predictions_from_run(log.run_dir, study)
    if validate(records)[0]:
        raise ValueError("Invalid G3 predictions")
    pred = write_predictions(log.run_dir / "predictions.jsonl", records)
    log.emit("prediction_batch", path=pred.name, n=len(records), sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),
             **info)
    log.write_file("claims.md", (path / "claims.md").read_text())
    log.write_file("claims.extra1.md", out["final_text"])
    log.emit("note", kind="claims_extra", extra=1, path="claims.extra1.md", text=out["final_text"])
    original_turns = json.loads((path / "transcript.json").read_text())["turns"]
    extra = [{**t, "extra": 1, "turn": len(original_turns)} for t in out["turns"]]
    log.write_file("transcript.json", json.dumps({"messages": out["messages"], "turns": original_turns + extra}, indent=1))
    log.write_file("timing.json", json.dumps(timing, indent=1))
    cmd_score(argparse.Namespace(root=str(Data().root), predictions=str(pred), out_dir=str(log.run_dir),
                                 gt="gdc-sm", also=[], vm_mode=VM_MODE.get(task, "end_to_end"), force=False))
    e7lib.BLOBS = str(path.parent / "_blobs/sha256")
    before = e7lib.load_run(str(path), "original", "Codex")
    base = checker.check_run(before)
    e7lib.BLOBS = str(log.run_dir.parent / "_blobs/sha256")
    after = e7lib.load_run(str(log.run_dir), "G3", "Codex", {"study": study, "task": task})
    if not after.calls:
        snap = e7lib._snapshot(initial)
        after.final_sm, after.final_vm = snap["sm"], snap["vm"]
    after.orig_sm, after.orig_vm = before.orig_sm, before.orig_vm
    after.final_text = out["final_text"] if e7lib.has_table(out["final_text"]) else before.final_text
    assessment = checker.check_run(after)
    a = assessment["run"]
    result = {"outcome": out["outcome"], "reply_has_table": e7lib.has_table(out["final_text"]),
              "original_context_verified": True, "original_state_verified": True,
              "n_O_before": probe["n_mismatch_rows"], "n_O_after": a["n_O"], "n_omitted_sm": a["n_omitted_sm"],
              "n_omitted_vm": a["n_omitted_vm"], "n_unresolved": a["n_unresolved"],
              "schema_rows_after": a["n_schema_rows"], "value_rows_after": a["n_value_rows"],
              "n_update_schema": a["n_upd_sm"], "n_update_value": a["n_upd_vm"]}
    if task == "sm":
        from e7_machine import resolve_row
        rows = {r["src"]: r for r in assessment["sm"] if r.get("resolved")}
        prior = {r["src"]: r for r in base["sm"] if r.get("resolved")}
        post = after.final_sm or {}
        result["resolution"] = dict(Counter(resolve_row(r, rows.get(src), post.get(src))
                                           for src, r in prior.items() if r.get("O")))
        old, gold = before.final_sm or {}, e7lib.sm_gold(study)
        result["correct_to_wrong"] = [src for src in gold if checker._cf(old.get(src)) in gold[src]
                                      and checker._cf(post.get(src)) not in gold[src]]
        result["wrong_to_correct"] = [src for src in gold if checker._cf(old.get(src)) not in gold[src]
                                      and checker._cf(post.get(src)) in gold[src]]
    log.write_file("g3_check.json", json.dumps(result, indent=1))
    return result


def preserve_partial(run_dir, source, header):
    """Export only observed state after a failed corrective turn. Never infer a final table."""
    events = read_events(run_dir)
    failures = [e for e in events if e["type"] == "llm_call" and e.get("error")]
    if not failures:
        return None
    status = "context_limit" if any("input_too_large" in e["error"] for e in failures) else "agent_error"
    server = [e for e in events if e["type"] == "tool_call" and e.get("side") == "server"]
    study, task = header["task"]["study"], header["task"]["task"]
    # These are explicitly intermediate scores, stored under partial/ so the
    # historical final-score collector cannot count a failed episode as final.
    partial = run_dir / "partial"
    partial.mkdir(exist_ok=True)
    records, _ = predictions_from_run(run_dir, study)
    pred = partial / "predictions.jsonl"
    if not pred.exists():
        write_predictions(pred, records)
    if not (partial / "scores.gdc-sm.json").exists():
        cmd_score(argparse.Namespace(root=str(Data().root), predictions=str(pred), out_dir=str(partial),
                                     gt="gdc-sm", also=[], vm_mode=VM_MODE.get(task, "end_to_end"), force=False))
    first = next(e for e in events if e["type"] == "llm_call" and e.get("caller") == "agent")
    _, _, request, claims = source_context(source)
    child_head = next(e for e in events if e["type"] == "run_header" and e["proc"] == "driver")
    expected = {**request, "messages": [*request["messages"], {"role": "assistant", "content": claims},
                                       {"role": "user", "content": child_head["intervention"]["question"]}]}
    initial = next(e for e in events if e["type"] == "state_snapshot")
    baseline = last_snapshot(read_events(source))
    summary = {"outcome": status, "final_table_received": False, "partial_state": True,
               "source_run": source.name, "successful_updates": [e["args"] for e in server
                     if e["tool"].startswith("update_") and not e.get("error")],
               "failed_model_calls": [{"span_id": e["span_id"], "error": e["error"]} for e in failures],
               "elapsed_s": round((events[-1]["ts_ns"] - events[0]["ts_ns"]) / 1e9, 3),
               "original_context_verified": BlobStore(run_dir.parent / "_blobs").get(first["request_raw"]) == expected,
               "original_state_verified": all(initial[k] == baseline[k] for k in (
                   "schema_matching_results_sha256", "value_matching_results_sha256")),
               "scores": json.loads((partial / "scores.gdc-sm.json").read_text())["summaries"]}
    save(partial / "outcome.json", summary)
    return {"status": status, "run_dir": str(run_dir), "partial_outcome": str(partial / "outcome.json")}


def intervene(probe, target):
    path = Path(probe["source_run"])
    folder = target / probe["id"]
    with case_lock(folder) as lock:
        if lock is None:
            return {"status": "running"}
        h, src, req, claims = source_context(path)
        for prev in sorted((folder / "runs").glob("*/events.driver.jsonl")):
            events = [e for e in read_events(prev.parent) if e["proc"] == "driver"]
            if events and events[-1].get("type") == "run_end" and events[-1].get("status") == "ok":
                return {"status": "ok", "run_dir": str(prev.parent)}
            if events and events[-1].get("type") == "run_end" and events[-1].get("status") == "error":
                partial = preserve_partial(prev.parent, path, h) if probe["arm"] == "G3" else None
                return partial or {"status": "failed", "run_dir": str(prev.parent)}
        body = {**req, "messages": [*req["messages"], {"role": "assistant", "content": claims},
                                     {"role": "user", "content": probe["question"]}]}
        log = RunLog.create(folder / "runs", "codex_e7", probe["arm"], h["task"]["study"])
        status, result = "error", {}
        try:
            log.condition = {**h["condition"], "block": probe["id"]}
            log.emit("run_header", exp="codex_e7", condition=log.condition, task=h["task"],
                     source_run=path.name, source_span=src["span_id"], intervention=probe)
            if probe["arm"] == "G3":
                result = g3(log, path, h, body, probe)
            else:
                result = why(log, body, probe, src)
            status = "ok"
        except BaseException as exc:
            log.emit("error", kind="intervention_failed", message=f"{type(exc).__name__}: {exc}")
            if not isinstance(exc, Exception):
                raise
        finally:
            log.close(status=status, outcome=result.get("outcome"))
        if status == "error" and probe["arm"] == "G3":
            return preserve_partial(log.run_dir, path, h) or {"status": "failed", "run_dir": str(log.run_dir)}
        return {"status": status, "run_dir": str(log.run_dir)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="E7 report directory")
    parser.add_argument("--arm", choices=("G3", "W-a", "W-b"))
    parser.add_argument("--watch-primary", type=Path, metavar="CASES_DIR",
                        help="consume new final tables until all ten one-pass studies have a recorded outcome")
    a = parser.parse_args()
    out = a.out.resolve()
    last = None
    while True:
        terminal = {}
        if a.watch_primary:
            for state_file in a.watch_primary.glob("*/state.json"):
                state = json.loads(state_file.read_text())
                if "primary" in state["case"]["groups"] and state["status"] not in ("pending", "running"):
                    terminal[state["case"]["id"]] = state["status"]
        if terminal != last:
            _, probes = study_audit(a.raw.resolve(), out)
            for probe in probes:
                if a.arm is None or probe["arm"] == a.arm:
                    status = out / "interventions" / probe["id"] / "status.json"
                    if status.is_file() and json.loads(status.read_text()).get("status") != "running":
                        continue
                    result = intervene(probe, out / "interventions")
                    save(status, result)
                    print(probe["arm"], probe["label"], result, flush=True)
            study_audit(a.raw.resolve(), out)
            last = terminal
        if not a.watch_primary or len(terminal) == 10:
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
