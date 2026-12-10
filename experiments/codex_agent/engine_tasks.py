"""Run the original E1 single-turn and deterministic-tool tasks through the signed-in Codex CLI.

Each invocation runs a full source table (full/shortlist) or one original tool-loop column.
Replicate numbers identify fresh hosted runs. Ollama's seed, temperature, logprobs, KV lineage
and unload/cache interventions have no corresponding controls in this transport.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import json
import runpy
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO), str(REPO / "experiments/e1_noise_floor")]

import hbench.llm
import hbench.runlog.session
from codex_backend import DEFAULT_MODEL, generate
from hbench.cli import cmd_score
from hbench.data import Data
from hbench.design import condition_slug
from hbench.llm.record import record_llm_call
from hbench.predictions import read_predictions, validate
from hbench.runlog.header import collect_run_header
from hbench.runlog.writer import BlobStore, RunLog, read_events, sha256_json
from hbench.score_sm import score_sm
from hbench.studies import STUDIES
import tool_loop

UNAVAILABLE = {"temperature": "provider managed", "seed": "provider managed",
               "logprobs": "not exposed", "lineage": "not exposed", "engine_audit": "not exposed"}


def study_scores(rd, data):
    cmd_score(argparse.Namespace(root=str(data.root), predictions=str(rd / "predictions.jsonl"), out_dir=str(rd),
                                 gt="gdc-sm", also=[], vm_mode="oracle", force=True))


class HostedResult(hbench.llm.LLMResult):
    def evidence(self, key=None, **extra):
        return {"span_id": self.span_id, "prompt_sha256": self.prompt_sha256, "margin": None,
                "margin_found": False, "margin_note": "Codex does not expose token logprobs", **extra}


class HostedE1Client:
    def __init__(self, log, model, **local_options):
        self.log, self.model = log, model

    def chat(self, messages, *, caller, step, tools=None, format=None, decision=None):
        request = {"model": self.model, "messages": messages}
        if tools:
            request["tools"] = tools
        started = time.monotonic()
        msg, meta, normalized, error = None, {}, {}, None
        try:
            msg, meta = generate(messages, model=self.model, tools=tools)
            calls = [{"name": t["function"]["name"], "arguments": json.loads(t["function"]["arguments"])}
                     for t in msg.get("tool_calls", [])]
            normalized = {"output": {"text": msg["content"], "tool_calls": calls}, "decoding": {},
                          "unavailable": UNAVAILABLE}
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            elapsed = time.monotonic() - started
            span = record_llm_call(self.log, caller=caller, step=step, transport="codex_cli", model=self.model,
                                   endpoint="codex exec", api_base=None, request=request,
                                   response={"message": msg, "metadata": meta} if msg is not None else None,
                                   normalized=normalized, latency_s=elapsed, error=error, decision_spec=decision,
                                   requested_format=format, cloud_call=True)
        usage = meta.get("usage") or {}
        return HostedResult(msg["content"], calls, None, None, usage.get("input_tokens"),
                            usage.get("cached_input_tokens"), "unavailable", span, elapsed, request,
                            {"choices": [{"message": msg}]}, normalized, prompt_sha256=sha256_json(messages),
                            transport="codex_cli", caller=caller, decision_spec=decision)


def run(a):
    data = Data(REPO / "datasets")
    raw = a.output.resolve() / "raw"
    opened = []

    def open_hosted(root, exp, condition, *, task, prompts, data, **_local):
        # Strip Ollama defaults assembled by the original runners before recording the hosted condition.
        cond = {**condition, "decoding": {"temperature": None, "seed": None, "reasoning_effort": "low"},
                "engine": {"transport": "codex_cli", "protocol": "natural"},
                "block": "hosted_independent", "replicate": a.replicate}
        log = RunLog.create(raw, "codex_e1", condition_slug(cond), a.study)
        opened.append(log)
        log.condition = cond
        header = collect_run_header("codex_e1", cond, task, prompts=prompts, data=data,
                                    llm={"model": a.model}, unavailable=UNAVAILABLE,
                                    original_workflow=exp, single_turn_json_grammar="prompt_only")
        log.emit("run_header", **header, effective_decoding={})
        print(log.run_dir, flush=True)
        return log

    try:
        if a.mode == "loop":
            if not a.column:
                raise ValueError("loop needs --column")
            # The original E1 loop constructs both objects internally. Scope both substitutions to this call.
            with patch.object(tool_loop, "LLMClient", HostedE1Client), patch.object(tool_loop, "start_run", open_hosted):
                tool_loop.run_episode(a.study, a.column, model=a.model, transport="openai_v1",
                                      temperature=None, seed=None, raw_dir=raw, data=data, replicate=a.replicate,
                                      block="hosted_independent")
        else:
            if a.column:
                raise ValueError("single-turn E1 runs cover every column in the study")
            # clark_match.py is an executable script. Run its parser, prompt construction, parsing,
            # prediction writer and scorer unchanged, replacing just the client and the run opener.
            script = REPO / "experiments/qwen_local/clark_match.py"
            a.output.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=a.output) as staging:
                argv = [str(script), "--study", a.study, "--model", a.model, "--mode", a.mode,
                        "--data-root", str(data.root), "--out-dir", staging, "--raw-dir", str(raw),
                        "--run", str(a.replicate)]
                with patch.object(sys, "argv", argv), patch.object(hbench.llm, "LLMClient", HostedE1Client), \
                     patch.object(hbench.runlog.session, "start_run", open_hosted):
                    runpy.run_path(str(script), run_name="__main__")
                for p in Path(staging).iterdir():
                    p.rename(opened[0].run_dir / p.name)
        rd = opened[0].run_dir
        rows = read_predictions(rd / "predictions.jsonl")
        errs, _warnings = validate(rows)
        if errs:
            raise ValueError(errs)
        if a.mode == "loop":
            # This episode covers one column. Keep its native E1 episode.json as the primary result.
            items, _summary = score_sm(rows, data, a.study)
            items = items[items.source_column == a.column]
            items.to_csv(rd / "items.gdc-sm.csv", index=False)
        else:
            study_scores(rd, data)
        (rd / "verified.json").write_text(json.dumps({"study": a.study, "mode": a.mode, "column": a.column,
                                                     "model": a.model, "replicate": a.replicate,
                                                     "n_predictions": len(rows)}, indent=2))
        return rd
    except BaseException as exc:
        if opened and not opened[0].closed:
            opened[0].close(status="error", error=repr(exc))
        raise


def batch(a):
    """Resume at completed, validated episode/table boundaries. Each worker has its own Python interpreter."""
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source_plan = REPO.parent / "docs/e1_27b_2026-11-11/stage2_plan.json"
    columns = json.loads(source_plan.read_text())["columns"]
    cases = [(study, "loop", col, 1) for study, col in columns]
    cases += [(study, mode, None, 1) for study in STUDIES for mode in ("full", "shortlist")]
    manifest = {
        "model": a.model, "cases": [dict(study=s, mode=m, column=c, replicate=r) for s,m,c,r in cases],
        "source_plan": str(source_plan), "two_single_turn_modes": ["full", "shortlist"],
        "unavailable": UNAVAILABLE, "replicate_design": "One independent hosted episode per distinct original "
        "column/task. Early, already launched pilot repeats are retained separately as supplementary runs.",
        "omitted_original_cells": "Ollama 14B vs 27B, controlled temperatures, seed repeats, lineage and cold/hot "
        "replays, prior-call resampling, margin and transport comparisons cannot be identified with this backend.",
    }
    manifest_path = out / "plan.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("existing E1 plan differs; use the matching model and result root")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    done = set()
    for f in (out / "raw").glob("*/events.driver.jsonl"):
        records = [json.loads(line) for line in f.read_text().splitlines()]
        if not records or records[-1].get("type") != "run_end" or records[-1].get("status") != "ok":
            continue
        cond = records[0]["condition"]
        if cond["model"]["name"] != a.model:
            continue
        mode = cond["method"].get("mode", "loop")
        rd = f.parent
        predictions = rd / "predictions.jsonl"
        if not predictions.is_file() or not (rd / "items.gdc-sm.csv").is_file():
            continue
        if not (rd / ("episode.json" if mode == "loop" else "scores.gdc-sm.json")).is_file():
            continue
        pred = read_predictions(predictions)
        if not pred or validate(pred)[0]:
            continue
        done.add((cond["data"]["study"], mode, cond["data"].get("column"), cond["replicate"]))

    def worker(case):
        s, m, c, r = case
        args = [sys.executable, "-B", str(Path(__file__).resolve()), "--study", s, "--mode", m, "--replicate", str(r),
                "--model", a.model, "--output", str(out)]
        if c is not None:
            args.extend(["--column", c])
        return subprocess.run(args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    remaining = iter(c for c in cases if c not in done)
    print(f"E1 hosted cases {len(cases)}, verified {len(set(cases) & done)}, workers {a.jobs}", flush=True)
    failure = None
    with ThreadPoolExecutor(max_workers=a.jobs) as pool, (out / "execution.jsonl").open("a") as ledger:
        active = {}
        def fill():
            while not failure and len(active) < a.jobs:
                case = next(remaining, None)
                if case is None:
                    break
                active[pool.submit(worker, case)] = case
        fill()
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for handle in finished:
                case = active.pop(handle)
                proc = handle.result()
                record = {"case": case, "returncode": proc.returncode, "output_tail": proc.stdout[-1800:]}
                ledger.write(json.dumps(record) + "\n")
                ledger.flush()
                print(f"{case}: {proc.returncode}", flush=True)
                if proc.returncode:
                    failure = record
            fill()
    if failure:
        raise RuntimeError(f"Batch halted after a failed hosted case: {failure}")


def report(a):
    """Post-run check against original request messages and tables in historical E1 formats."""
    from analyze_stage2 import candidate_status
    out = a.output.resolve()
    data, tables = Data(REPO / "datasets"), {}
    old = REPO.parent / "docs/e1_stage1_2026-11-03/results/1a/raw"
    archived = BlobStore(old / "_blobs")
    blob = BlobStore(out / "raw/_blobs")
    summaries, episodes = [], []
    for rd in sorted((out / "raw").glob("codex_e1-*")):
        if not (rd / "items.gdc-sm.csv").is_file():
            continue
        events = read_events(rd)
        header, end = events[0], events[-1]
        if end.get("type") != "run_end" or end.get("status") != "ok":
            continue
        cond = header["condition"]
        if cond["model"]["name"] != a.model:
            continue
        study, rep = cond["data"]["study"], cond["replicate"]
        calls = [e for e in events if e["type"] == "llm_call"]
        if cond["method"]["name"] == "e1_tool_loop":
            ep = json.loads((rd / "episode.json").read_text())
            col = ep["column"]
            request = blob.get(calls[0]["request_raw"])
            if request["messages"] != [{"role": "system", "content": tool_loop.SYSTEM},
                                       {"role": "user", "content": tool_loop.USER.format(col=col)}] or request["tools"] != tool_loop.TOOLS:
                raise ValueError(f"initial synthetic task drift in {rd.name}")
            episodes.append(dict(run=rd.name, block=cond["block"], order=None, replicate=rep, study=study,
                                 column=col, candidates=candidate_status(study, col, data, tables), protocol="natural",
                                 n_calls=len(calls), loop_status=ep["status"], final=ep["final"],
                                 final_margin=None, lineages=None))
        else:
            mode = cond["method"]["mode"]
            existing_scores = rd / "scores.gdc-sm.json"
            if existing_scores.exists() and "scoring_version" not in json.loads(existing_scores.read_text()):
                study_scores(rd, data)
            prior, = old.glob(f"qwen_local-clark_match_{mode}*-{study}-*")
            old_calls = [e for e in read_events(prior) if e["type"] == "llm_call"]
            prior_inputs = [sha256_json(archived.get(e["request_raw"])["messages"]) for e in old_calls]
            inputs = [sha256_json(blob.get(e["request_raw"])["messages"]) for e in calls]
            if inputs != prior_inputs:
                raise ValueError(f"single-turn prompt drift in {rd.name}")
            summary = json.loads((rd / "summary.jsonl").read_text())
            summaries.append({**summary, "study": study, "mode": mode, "archived_input_matches": len(inputs)})
    for name, records in (("stage1_summary.csv", summaries), ("stage2_episodes.csv", episodes)):
        if not records:
            continue
        temp = out / (name + ".tmp")
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        temp.replace(out / name)
    print(json.dumps({"full_study_passes": len(summaries), "primary_episodes": sum(e["replicate"] == 1 for e in episodes),
                      "supplementary_episodes": sum(e["replicate"] != 1 for e in episodes)}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study")
    ap.add_argument("--mode", required=True, choices=["full", "shortlist", "loop", "batch", "report"])
    ap.add_argument("--column")
    ap.add_argument("--replicate", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--jobs", type=int, choices=[1, 2], default=2, help="batch concurrency")
    ap.add_argument("--output", type=Path, default=REPO.parent / "docs/codex_runs_2026-11-19/e1")
    options = ap.parse_args()
    if options.mode != "report" and (options.output / "cancellation.json").is_file():
        ap.error(f"E1 in {options.output} was stopped by the user; its saved results are available in report mode")
    if options.mode == "batch":
        try:
            batch(options)
        finally:
            report(options)
    elif options.mode == "report":
        report(options)
    elif options.study is None:
        ap.error("--study is required for a single run")
    else:
        run(options)
