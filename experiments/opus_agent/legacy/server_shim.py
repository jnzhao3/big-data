"""Start experiments/codex_agent/matcher_server.py unchanged, relabelling only its records.

The matcher's completions still travel through the run directory's mailbox; the driver (run_opus.py) answers them
with claude_backend.generate (Claude Code CLI, claude-opus-5-5, effort low), so these records say claude_mailbox.
"""
import sys
from pathlib import Path

REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(CODEX_AGENT), str(REPO)]

import matcher_server  # noqa: E402

TRANSPORT = "claude_mailbox"
UNAVAILABLE = {"token_logprobs": "not exposed by Claude Code CLI", "sampler": "provider managed",
               "engine_audit": "provider managed"}
_original = matcher_server.record_llm_call


def _record(log, **kw):
    kw.update(transport=TRANSPORT)
    norm = dict(kw.get("normalized") or {})
    norm["unavailable"] = dict(UNAVAILABLE)
    kw["normalized"] = norm
    return _original(log, **kw)


class _RunLog(matcher_server.RunLog):
    def emit(self, type, **fields):
        if type == "run_header" and isinstance(fields.get("tool_llm"), dict):
            fields["tool_llm"] = {**fields["tool_llm"], "transport": TRANSPORT}
        return super().emit(type, **fields)


matcher_server.record_llm_call = _record
matcher_server.RunLog = _RunLog

if __name__ == "__main__":
    sys.argv[0] = str(CODEX_AGENT / "matcher_server.py")
    matcher_server.main()
