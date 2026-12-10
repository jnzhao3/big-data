"""Run the experiments/codex_agent harness with another hosted model, without editing any harness file.

A Profile names the model, its transport module (same API as codex_backend.generate) and the labels written into run
folders and records. The installers patch imported harness modules in memory only:
  install_run      run.py episodes: agent, write-plan repair and the matcher mailbox broker
  install_matcher  matcher_server.py records and MCP header
  install_batch    batch.py: episode command, accepted transport, no Codex pilot, optional historical flow
  install_e1       engine_tasks.py: E1 direct matching and tool loops
  install_e7       audit.py and followup.py: E7 audit, G3 and "why?" follow-ups
Codex labels inside harness functions are replaced with relabel(), which asserts the exact number of occurrences, so
a harness change stops the driver instead of silently mislabelling. Installers always wrap the harness originals, so
running one twice in a process does not stack wrappers. Every episode subprocess goes through CLI.
"""
from __future__ import annotations

import importlib
import inspect
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
CLI = HERE / "opus.py"
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
DOCS = REPO.parent / "docs"
CODEX_AGENT = REPO / "experiments/codex_agent"
CODEX_ROOT = DOCS / "codex_runs_2026-11-19"
RAW = Path.home() / "hbench_raw"
E7_DIR = DOCS / "e7_analysis_2026-11-16"
_PATHS = (HERE, CODEX_AGENT, REPO, REPO / "experiments/e3_agent", REPO / "experiments/e1_noise_floor")


def setup_paths():
    for path in reversed(_PATHS):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


@dataclass(frozen=True)
class Profile:
    model: str                      # model id requested from the CLI
    label: str                      # system label in E7 tables
    exp: str                        # run-folder prefix and header exp; E1/E7 use f"{exp}_e1" / f"{exp}_e7"
    transport: str                  # llm_call transport of direct calls
    mailbox: str                    # llm_call transport of matcher (mailbox) calls
    backend_name: str               # module with codex_backend.generate's API
    root: Path                      # output root mirroring codex_runs_2026-11-19
    call_log: str                   # per-run file with one row per model call
    llm_type: str                   # HostedAgent._llm_type
    endpoint: str                   # E1 record endpoint
    unavailable: dict               # agent-side record note
    matcher_unavailable: dict       # matcher-side record note
    e1_unavailable: dict            # E1 record note
    engine: Callable                # backend -> condition engine fields
    llm: Callable                   # backend -> run-header llm fields
    tokens: Callable                # call metadata -> (total input tokens, cached input tokens)

    @property
    def backend(self):
        setup_paths()
        return importlib.import_module(self.backend_name)


def _claude_engine(backend):
    return {"transport": "claude_cli", "effort": backend.EFFORT, "thinking": backend.THINKING,
            "cli": backend.cli_version(backend.binary()),
            "cli_flags": " ".join(repr(f) if f == "" else f for f in backend.FLAGS),
            "structured_output": "CHOICE schema in the system prompt when tools are present (no --json-schema)",
            "client": f"subprocess timeout={backend.TIMEOUT_S}s, no retry"}


OPUS = Profile(
    model="claude-opus-5-5", label="Opus", exp="opus", transport="claude_cli", mailbox="claude_mailbox",
    backend_name="claude_backend", root=DOCS / "opus_runs_2026-11-19", call_log="claude_calls.jsonl",
    llm_type="claude-cli", endpoint="claude -p",
    unavailable={"token_logprobs": "not exposed by Claude Code CLI",
                 "sampler": "provider managed (no temperature or seed; adaptive thinking)",
                 "engine_audit": "hosted engine internals unavailable"},
    matcher_unavailable={"token_logprobs": "not exposed by Claude Code CLI", "sampler": "provider managed",
                         "engine_audit": "provider managed"},
    e1_unavailable={"temperature": "provider managed", "seed": "provider managed", "logprobs": "not exposed",
                    "lineage": "not exposed", "engine_audit": "not exposed"},
    engine=_claude_engine,
    llm=lambda b: {"effort": b.EFFORT, "thinking": b.THINKING},
    tokens=lambda meta: (meta.get("input_tokens_total"), (meta.get("usage") or {}).get("cache_read_input_tokens")),
)

_SOURCES = {}


def original(module, name):
    """The harness object as it was before any installer replaced it."""
    return module.__dict__.setdefault("_hosted_originals", {}).setdefault(name, getattr(module, name))


def relabel(module, name, replacements):
    """Re-execute module.<name> from its original source with each (old, new, count) literal replaced; refuse if a
    count differs. Starting from the cached original keeps repeated installs correct."""
    source = _SOURCES.setdefault((module.__name__, name), inspect.getsource(original(module, name)))
    for old, new, count in replacements:
        if source.count(old) != count:
            raise SystemExit(f"{module.__name__}.{name}: expected {count} x {old!r}, found {source.count(old)}")
        source = source.replace(old, new)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return getattr(module, name)


def logging_runlog(base, profile, exp=None):
    """RunLog subclass that points the backend's call log at each new run (and optionally fixes exp)."""
    backend = profile.backend

    class HostedRunLog(base):
        @classmethod
        def create(cls, root, given_exp, *args, **kwargs):
            log = super().create(root, exp or given_exp, *args, **kwargs)
            backend.CALL_LOG = log.run_dir / profile.call_log
            return log

    return HostedRunLog


def _relabel_record(record_llm_call, transport, unavailable):
    def record(log, **kw):
        kw["transport"] = transport
        kw["normalized"] = {**(kw.get("normalized") or {}), "unavailable": dict(unavailable)}
        return record_llm_call(log, **kw)
    return record


def install_transport(profile):
    setup_paths()
    import codex_backend
    backend = profile.backend
    codex_backend.generate, codex_backend.DEFAULT_MODEL = backend.generate, profile.model
    return backend


def install_run(profile):
    backend = install_transport(profile)
    import run
    make_condition, collect_run_header = original(run, "make_condition"), original(run, "collect_run_header")
    server_params = original(run, "StdioServerParameters")

    def condition(**kw):
        kw["engine"] = {**kw["engine"], **profile.engine(backend)}
        return make_condition(**kw)

    def header(exp, cond, task, llm=None, **kw):
        llm = {**(llm or {}), "transport": profile.transport, **profile.llm(backend),
               "tool_llm": {"model": cond["model"]["tool_llm"], "transport": f"mcp mailbox -> {profile.transport}"}}
        return collect_run_header(profile.exp, cond, task, llm=llm, **kw)

    def params(command, args, env, cwd):
        args = list(args)
        if Path(args[1]).name != "matcher_server.py":
            raise SystemExit(f"Unexpected MCP server command {args[:2]}")
        args[1:2] = [str(CLI), "matcher"]
        return server_params(command=command, args=args, env=env, cwd=cwd)

    run.record_llm_call = _relabel_record(original(run, "record_llm_call"), profile.transport, profile.unavailable)
    run.UNAVAILABLE = dict(profile.unavailable)
    run.HostedAgent._llm_type = property(lambda self: profile.llm_type)
    run.make_condition, run.collect_run_header, run.StdioServerParameters = condition, header, params
    run.RunLog = logging_runlog(original(run, "RunLog"), profile, exp=profile.exp)
    return run


def install_matcher(profile):
    setup_paths()
    import matcher_server

    class HostedRunLog(original(matcher_server, "RunLog")):
        def emit(self, type, **fields):
            if type == "run_header" and isinstance(fields.get("tool_llm"), dict):
                fields["tool_llm"] = {**fields["tool_llm"], "transport": profile.mailbox}
            return super().emit(type, **fields)

    matcher_server.record_llm_call = _relabel_record(original(matcher_server, "record_llm_call"), profile.mailbox,
                                                     profile.matcher_unavailable)
    matcher_server.RunLog = HostedRunLog
    return matcher_server


def install_batch(profile, historical=False, replicate=None):
    """Writeback batch at <root>/writeback_v1/batch, or the historical flow at <root>/batch (marker workflow.json).
    replicate=N re-numbers the primary cases (episodes get --replicate N, result_for expects N) for a repeat pass."""
    setup_paths()
    import batch
    queue = original(batch, "queue")
    batch.queue = queue if replicate is None else (lambda raw: [
        {**c, "settings": {**c["settings"], "replicate": replicate}} if "primary" in c["groups"] else c
        for c in queue(raw)])
    workflow = original(batch, "WORKFLOW")  # record before any change
    batch.WORKFLOW = "historical" if historical else workflow
    batch.PRIOR_ROOT = profile.root
    batch.DEFAULT_OUTPUT = profile.root / ("batch" if historical else "writeback_v1/batch")
    batch.GUARDED_PILOT = profile.root / "writeback_v1/no-guarded-pilot"
    if batch.GUARDED_PILOT.exists():
        raise SystemExit(f"{batch.GUARDED_PILOT} must not exist")
    batch.HOSTED_TRANSPORT = profile.transport
    # Re-executed after WORKFLOW is set, so result_for's default workflow is the selected flow. Its three
    # `workflow == WORKFLOW` tests mean "the write-back flow" (writeback files, pilot, table verification), so they
    # are pinned to that literal; unchanged for the writeback batch, correct for the historical one.
    relabel(batch, "result_for", [('"codex_cli"', "HOSTED_TRANSPORT", 1),
                                  ("workflow == WORKFLOW", 'workflow == "writeback_v1"', 3)])
    design = original(batch, "ONE_PASS_DESIGN")
    batch.ONE_PASS_DESIGN = {**design, "standalone": design["standalone"].replace("Codex reranker",
                                                                                  f"{profile.label} reranker")}
    command, check_output = original(batch, "command"), original(batch, "check_output")

    def episode_command(args, case, runs):
        cmd = command(args, case, runs)
        if Path(cmd[2]).name != "run.py":
            raise SystemExit(f"Unexpected episode command {cmd[:3]}")
        cmd[2:3] = [str(CLI), "episode"]
        return cmd

    def check(root, *, create=False):
        marker = root / "workflow.json"
        if historical and create and not marker.exists() and not (root / "cases").exists():
            root.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"workflow": "historical", "standalone": "imported from "
                                          "writeback_v1/batch when present"}, indent=2) + "\n")
        return check_output(root, create=create)

    batch.command, batch.check_output = episode_command, check
    return batch


def install_e1(profile):
    backend = install_transport(profile)  # before engine_tasks binds `generate`
    import engine_tasks as et
    exp, collect_run_header = f"{profile.exp}_e1", original(et, "collect_run_header")

    def header(_exp, cond, task, **kw):
        # cond is the dict open_hosted keeps as log.condition, so this relabels both.
        cond["engine"] = {"transport": profile.transport, "protocol": "natural", **profile.llm(backend),
                          "cli": profile.engine(backend)["cli"]}
        kw["llm"] = {**(kw.get("llm") or {}), "transport": profile.transport, "effort": profile.llm(backend)["effort"]}
        return collect_run_header(exp, cond, task, **kw)

    class HostedClient(original(et, "HostedE1Client")):
        def chat(self, messages, *, caller, step, tools=None, format=None, decision=None):
            request = {"model": self.model, "messages": messages, **({"tools": tools} if tools else {})}
            started = time.monotonic()
            msg, meta, normalized, error = None, {}, {}, None
            try:
                msg, meta = et.generate(messages, model=self.model, tools=tools)
                calls = [{"name": t["function"]["name"], "arguments": json.loads(t["function"]["arguments"])}
                         for t in msg.get("tool_calls", [])]
                normalized = {"output": {"text": msg["content"], "tool_calls": calls}, "decoding": {},
                              "unavailable": dict(profile.e1_unavailable)}
            except Exception as exc:
                error = repr(exc)
                raise
            finally:
                elapsed = time.monotonic() - started
                span = et.record_llm_call(self.log, caller=caller, step=step, transport=profile.transport,
                                          model=self.model, endpoint=profile.endpoint, api_base=None, request=request,
                                          response={"message": msg, "metadata": meta} if msg is not None else None,
                                          normalized=normalized, latency_s=elapsed, error=error,
                                          decision_spec=decision, requested_format=format, cloud_call=True)
            prompt_tokens, cached_tokens = profile.tokens(meta)
            return et.HostedResult(msg["content"], calls, None, None, prompt_tokens, cached_tokens, "unavailable",
                                   span, elapsed, request, {"choices": [{"message": msg}]}, normalized,
                                   prompt_sha256=et.sha256_json(messages), transport=profile.transport,
                                   caller=caller, decision_spec=decision)

    et.RunLog = logging_runlog(original(et, "RunLog"), profile, exp=exp)
    et.collect_run_header, et.HostedE1Client, et.UNAVAILABLE = header, HostedClient, dict(profile.e1_unavailable)
    et.E1_WORKER = [str(CLI), "e1"]
    relabel(et, "HostedResult", [('"Codex does not expose token logprobs"',
                                  f'"{profile.label} CLI does not expose token logprobs"', 1)])
    relabel(et, "report", [('glob("codex_e1-*")', f'glob("{exp}-*")', 1)])
    relabel(et, "batch", [('[sys.executable, "-B", str(Path(__file__).resolve()),',
                           '[sys.executable, "-B", *E1_WORKER,', 1)])
    return et


def install_e7(profile):
    install_batch(profile, historical=True)
    install_run(profile)
    import audit  # adds the E7 analysis folders to sys.path itself
    import followup
    audit.PRIOR_ROOT = CODEX_ROOT  # keep refusing to write into the frozen Codex E7 folder
    relabel(audit, "study_audit", [('events[0].get("exp") != "codex"', f'events[0].get("exp") != "{profile.exp}"', 1)])
    relabel(audit, "checked_run", [('label, "Codex",', f'label, "{profile.label}",', 1)])
    relabel(audit, "intervention_tables", [('probe["label"], "Codex")', f'probe["label"], "{profile.label}")', 1)])
    relabel(followup, "why", [('transport="codex_cli"', f'transport="{profile.transport}"', 1)])
    relabel(followup, "g3", [('"Codex"', f'"{profile.label}"', 2)])
    relabel(followup, "intervene", [('"codex_e7"', f'"{profile.exp}_e7"', 2)])
    relabel(followup, "preserve_partial", [('any("input_too_large" in e["error"] for e in failures)',
                                            'any(m in e["error"] for e in failures for m in ("input_too_large", '
                                            '"context_length_exceeded"))', 1)])
    followup.study_audit = audit.study_audit
    followup.RunLog = logging_runlog(original(followup, "RunLog"), profile)
    return audit, followup
