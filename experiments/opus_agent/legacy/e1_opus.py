"""Run the original E1 direct-matching and tool-loop tasks with Claude Opus 5.5 (engine_tasks.py unchanged).

experiments/codex_agent/engine_tasks.py is imported after codex_backend.generate is replaced by claude_backend.generate
(engine_tasks binds `generate` at import). Only transport and labels change:
  * run directories and headers use exp "opus_e1"; condition engine says claude_cli; llm_call records say claude_cli;
  * the hosted client reports Claude's total input tokens (input + cache writes + cache reads) as prompt tokens;
  * batch mode runs the 20 original tool-loop columns plus full and shortlist on the 7 studies Codex finished
    (clark, cao, dou, gillette, huang, krug, mcdermott). wang, vasaikar and satpathy need Freya's go: pass
    --extra-study for each approved study.
Usage (from anywhere):
  ~/venvs/harmonize/bin/python -B e1_opus.py --mode batch --jobs 1 --output <opus_runs>/e1
  ~/venvs/harmonize/bin/python -B e1_opus.py --mode report --output <opus_runs>/e1
  ~/venvs/harmonize/bin/python -B e1_opus.py --study clark --mode full --output <opus_runs>/e1   # one case
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(HERE), str(CODEX_AGENT), str(REPO), str(REPO / "experiments/e1_noise_floor")]

import claude_backend  # noqa: E402
import codex_backend  # noqa: E402

codex_backend.generate = claude_backend.generate
codex_backend.DEFAULT_MODEL = claude_backend.DEFAULT_MODEL

import engine_tasks as et  # noqa: E402
from relabel import relabel  # noqa: E402

EXP = "opus_e1"
SEVEN = ("clark", "cao", "dou", "gillette", "huang", "krug", "mcdermott")
NEEDS_GO = ("wang", "vasaikar", "satpathy")
UNAVAILABLE = {"temperature": "provider managed", "seed": "provider managed", "logprobs": "not exposed",
               "lineage": "not exposed", "engine_audit": "not exposed"}


class OpusRunLog(et.RunLog):
    @classmethod
    def create(cls, root, exp, *args, **kwargs):
        log = super().create(root, EXP, *args, **kwargs)
        claude_backend.CALL_LOG = log.run_dir / "claude_calls.jsonl"
        return log


_original_header = et.collect_run_header


def _header(exp, cond, task, **kw):
    # cond is the same dict that open_hosted stores as log.condition, so this relabels both.
    cond["engine"] = {"transport": "claude_cli", "protocol": "natural", "effort": claude_backend.EFFORT,
                      "thinking": claude_backend.THINKING, "cli": claude_backend.cli_version(claude_backend.binary())}
    kw["llm"] = {**(kw.get("llm") or {}), "transport": "claude_cli", "effort": claude_backend.EFFORT}
    return _original_header(EXP, cond, task, **kw)


class OpusE1Client(et.HostedE1Client):
    def chat(self, messages, *, caller, step, tools=None, format=None, decision=None):
        request = {"model": self.model, "messages": messages}
        if tools:
            request["tools"] = tools
        started = time.monotonic()
        msg, meta, normalized, error = None, {}, {}, None
        try:
            msg, meta = claude_backend.generate(messages, model=self.model, tools=tools)
            calls = [{"name": t["function"]["name"], "arguments": json.loads(t["function"]["arguments"])}
                     for t in msg.get("tool_calls", [])]
            normalized = {"output": {"text": msg["content"], "tool_calls": calls}, "decoding": {},
                          "unavailable": UNAVAILABLE}
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            elapsed = time.monotonic() - started
            span = et.record_llm_call(self.log, caller=caller, step=step, transport="claude_cli", model=self.model,
                                      endpoint="claude -p", api_base=None, request=request,
                                      response={"message": msg, "metadata": meta} if msg is not None else None,
                                      normalized=normalized, latency_s=elapsed, error=error, decision_spec=decision,
                                      requested_format=format, cloud_call=True)
        usage = meta.get("usage") or {}
        return et.HostedResult(msg["content"], calls, None, None, meta.get("input_tokens_total"),
                               usage.get("cache_read_input_tokens"), "unavailable", span, elapsed, request,
                               {"choices": [{"message": msg}]}, normalized, prompt_sha256=et.sha256_json(messages),
                               transport="claude_cli", caller=caller, decision_spec=decision)


def install():
    et.RunLog = OpusRunLog
    et.collect_run_header = _header
    et.HostedE1Client = OpusE1Client
    et.UNAVAILABLE = dict(UNAVAILABLE)
    relabel(et, "HostedResult", [('"Codex does not expose token logprobs"',
                                  '"Claude Code CLI does not expose token logprobs"', 1)])
    relabel(et, "report", [('glob("codex_e1-*")', 'glob("opus_e1-*")', 1)])
    return et


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study")
    ap.add_argument("--mode", required=True, choices=["full", "shortlist", "loop", "batch", "report"])
    ap.add_argument("--column")
    ap.add_argument("--replicate", type=int, default=1)
    ap.add_argument("--model", default=claude_backend.DEFAULT_MODEL)
    ap.add_argument("--jobs", type=int, choices=[1, 2], default=1)
    ap.add_argument("--extra-study", action="append", choices=NEEDS_GO, default=[],
                    help="add a study Codex never finished (only with Freya's explicit go)")
    ap.add_argument("--output", type=Path, default=OPUS_ROOT / "e1")
    a = ap.parse_args()
    if a.model != claude_backend.DEFAULT_MODEL:
        ap.error(f"This driver runs {claude_backend.DEFAULT_MODEL} only")
    if not a.output.resolve().is_relative_to(OPUS_ROOT.resolve()):
        ap.error(f"--output must be inside {OPUS_ROOT}")
    install()
    if a.mode == "batch":
        et.STUDIES = [*SEVEN, *a.extra_study]
        os.environ["HBENCH_E1_APPROVED"] = ",".join(a.extra_study)  # inherited by the batch workers
        et.__file__ = str(Path(__file__).resolve())  # workers run this wrapper, not engine_tasks.py
        try:
            et.batch(a)
        finally:
            et.report(a)
    elif a.mode == "report":
        et.report(a)
    elif a.study is None:
        ap.error("--study is required for a single run")
    else:
        approved = set(filter(None, os.environ.get("HBENCH_E1_APPROVED", "").split(",")))
        if a.study in NEEDS_GO and a.mode != "loop" and a.study not in approved:
            ap.error(f"{a.study} needs Freya's go; run it through --mode batch --extra-study {a.study}")
        et.run(a)


if __name__ == "__main__":
    main()
