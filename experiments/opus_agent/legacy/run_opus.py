"""Run the Codex harness flow (experiments/codex_agent/run.py) with Claude Opus 5.5 through `claude -p`.

Nothing in the flow is edited. Only the model transport and the labels change:
  * codex_backend.generate (used by the agent, the write-plan repair call and the matcher mailbox broker)
    -> claude_backend.generate (Claude Code CLI, claude-opus-5-5, effort low; see claude_backend.py).
  * agent llm_call records say transport claude_cli (api_base None and cloud_call True, as for Codex).
  * the run directory and header use exp "opus" instead of "codex"; the condition's engine says claude_cli.
  * the MCP matcher server is started through server_shim.py, which only relabels its records (claude_mailbox).

Every Claude call (accepted or rejected) is appended to claude_calls.jsonl in the run directory.
Usage: same arguments as run.py, e.g.
  ~/venvs/harmonize/bin/python -Bs run_opus.py --study clark --task sm --model claude-opus-5-5 \
      --prompt-variant verbatim --hashseed 0 --replicate 1 --case-id e4-n1-clark-z1 \
      --input-root ~/hbench_raw/_inputs/e3 --output <runs dir> --workflow writeback_v1
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(HERE), str(CODEX_AGENT), str(REPO), str(REPO / "experiments/e3_agent")]

import claude_backend  # noqa: E402

EXP = "opus"
UNAVAILABLE = {"token_logprobs": "not exposed by Claude Code CLI",
               "sampler": "provider managed (no temperature or seed; adaptive thinking)",
               "engine_audit": "hosted engine internals unavailable"}


def engine_fields():
    path = claude_backend.binary()
    return {"transport": "claude_cli", "effort": claude_backend.EFFORT, "thinking": claude_backend.THINKING,
            "cli": claude_backend.cli_version(path), "cli_flags": " ".join(repr(f) if f == "" else f
                                                                         for f in claude_backend.FLAGS),
            "structured_output": "CHOICE schema in the system prompt when tools are present (no --json-schema)",
            "client": f"subprocess timeout={claude_backend.TIMEOUT_S}s, no retry"}


def install():
    import codex_backend
    codex_backend.generate = claude_backend.generate

    import run
    from hbench.runlog.writer import RunLog

    original_record = run.record_llm_call

    def record(log, **kw):
        kw.update(transport="claude_cli")
        norm = dict(kw.get("normalized") or {})
        norm["unavailable"] = dict(UNAVAILABLE)
        kw["normalized"] = norm
        return original_record(log, **kw)

    run.record_llm_call = record
    run.UNAVAILABLE = dict(UNAVAILABLE)
    run.HostedAgent._llm_type = property(lambda self: "claude-cli")

    original_condition = run.make_condition

    def condition(**kw):
        kw["engine"] = {**kw["engine"], **engine_fields()}
        return original_condition(**kw)

    run.make_condition = condition

    class OpusRunLog(RunLog):
        @classmethod
        def create(cls, root, exp, *args, **kwargs):
            log = super().create(root, EXP, *args, **kwargs)
            claude_backend.CALL_LOG = log.run_dir / "claude_calls.jsonl"
            return log

    run.RunLog = OpusRunLog

    original_header = run.collect_run_header

    def header(exp, cond, task, llm=None, **kw):
        llm = dict(llm or {})
        llm.update(transport="claude_cli", effort=claude_backend.EFFORT, thinking=claude_backend.THINKING,
                   tool_llm={"model": cond["model"]["tool_llm"], "transport": "mcp mailbox -> claude_cli"})
        return original_header(EXP, cond, task, llm=llm, **kw)

    run.collect_run_header = header

    original_params = run.StdioServerParameters

    def params(command, args, env, cwd):
        args = list(args)
        assert Path(args[1]).name == "matcher_server.py", args
        args[1] = str(HERE / "server_shim.py")
        return original_params(command=command, args=args, env=env, cwd=cwd)

    run.StdioServerParameters = params
    return run


if __name__ == "__main__":
    install().main()
