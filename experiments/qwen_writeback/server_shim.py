"""Start experiments/codex_agent/matcher_server.py unchanged, relabelling only its llm_call records.

The matcher's completions still travel through the run directory's mailbox; the driver (run_qwen.py) answers
them with local Ollama, so these records are local calls at T=0, top_p=1, seed=1.
"""
import sys
from pathlib import Path

REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(CODEX_AGENT), str(REPO)]

import matcher_server  # noqa: E402

_original = matcher_server.record_llm_call


def _record(log, **kw):
    kw.update(transport="mailbox_to_ollama_v1", api_base="http://127.0.0.1:11434/v1", cloud_call=False)
    norm = dict(kw.get("normalized") or {})
    norm["decoding"] = {"temperature": 0.0, "top_p": 1.0, "seed": 1}
    norm["unavailable"] = {"token_logprobs": "not requested", "engine_audit": "not run by this driver"}
    kw["normalized"] = norm
    return _original(log, **kw)


matcher_server.record_llm_call = _record

if __name__ == "__main__":
    sys.argv[0] = str(CODEX_AGENT / "matcher_server.py")
    matcher_server.main()
