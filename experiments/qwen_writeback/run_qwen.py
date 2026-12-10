"""Run the Codex write-back schema flow (experiments/codex_agent/run.py) with local Qwen via Ollama.

Nothing in the flow is edited. Only the model transport is swapped:
  * codex_backend.generate (used by the agent and by the matcher mailbox broker) -> Ollama /v1 chat
    completions at T=0, top_p=1, seed=1, one request at a time.
  * llm_call records say transport ollama_v1, local api_base, cloud_call False, and the stated decoding.
  * the run directory and header use exp "qwenwb" instead of "codex".
  * the MCP matcher server is started through server_shim.py, which only relabels its llm_call records.

Every Ollama attempt (including any retry after a client timeout) is appended to ollama_calls.jsonl in the run
directory. Usage: same arguments as run.py, e.g.
  ~/venvs/harmonize/bin/python -Bs run_qwen.py --study clark --task sm --model qwen3.8-27b-bdikit-nb1024 \
      --prompt-variant verbatim --hashseed 0 --replicate 1 --case-id clark-writeback-v1-qwen \
      --input-root ~/hbench_raw/_inputs/e3 --output ~/hbench_raw --workflow writeback_v1
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(CODEX_AGENT), str(REPO), str(REPO / "experiments/e3_agent")]

OLLAMA_V1 = "http://127.0.0.1:11434/v1"
DECODING = {"temperature": 0.0, "top_p": 1.0, "seed": 1}
# Default 600 s = the cut observed in earlier Qwen runs (10 min, then one retry). The nine-study queue may set
# QWENWB_ATTEMPT_TIMEOUT_S; the value used is written into the condition's engine.client string.
import os  # noqa: E402
ATTEMPT_TIMEOUT_S = int(os.environ.get("QWENWB_ATTEMPT_TIMEOUT_S", "600"))
MAX_ATTEMPTS = 2
STATE = {"run_dir": None, "n": 0}
LOCK = threading.Lock()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _log_attempt(row: dict) -> None:
    run_dir = STATE["run_dir"]
    if run_dir is None:
        return
    with LOCK, (Path(run_dir) / "ollama_calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ollama_generate(messages, *, model=None, tools=None):
    """Drop-in for codex_backend.generate: returns (OpenAI-like assistant message, metadata)."""
    body = {"model": model, "messages": messages, "stream": False, **DECODING}
    if tools:
        body["tools"] = tools
    payload = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with LOCK:
        STATE["n"] += 1
        call_no = STATE["n"]
    attempts, last_error = 0, None
    started = time.monotonic()
    data = None
    while attempts < MAX_ATTEMPTS:
        attempts += 1
        t0 = time.monotonic()
        req = urllib.request.Request(OLLAMA_V1 + "/chat/completions", data=payload.encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=ATTEMPT_TIMEOUT_S) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            _log_attempt({"call": call_no, "attempt": attempts, "ok": True, "wall_s": round(time.monotonic() - t0, 3),
                          "tools": bool(tools), "request_sha256": _sha(payload), "response_sha256": _sha(raw),
                          "usage": data.get("usage"), "finish_reason": data["choices"][0].get("finish_reason"),
                          "ts": time.time()})
            break
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            _log_attempt({"call": call_no, "attempt": attempts, "ok": False, "wall_s": round(time.monotonic() - t0, 3),
                          "tools": bool(tools), "request_sha256": _sha(payload), "error": last_error[:2000],
                          "ts": time.time()})
    if data is None:
        raise RuntimeError(f"Ollama call failed after {attempts} attempts: {last_error}")
    choice = data["choices"][0]
    m = choice["message"]
    message = {"role": "assistant", "content": m.get("content") or ""}
    calls = []
    for i, tc in enumerate(m.get("tool_calls") or []):
        fn = tc["function"]
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append({"type": "function", "id": tc.get("id") or f"call_{call_no}_{i}",
                      "function": {"name": fn["name"], "arguments": args}})
    if calls:
        message["tool_calls"] = calls
    reasoning = m.get("reasoning") or m.get("reasoning_content")
    info = {"transport": "ollama_v1", "api_base": OLLAMA_V1, "model_requested": model,
            "model_returned": data.get("model"), "call_no": call_no, "attempts": attempts,
            "retried": attempts > 1, "usage": data.get("usage"), "finish_reason": choice.get("finish_reason"),
            "elapsed_seconds": round(time.monotonic() - started, 3), "request_sha256": _sha(payload),
            "response_sha256": _sha(json.dumps(m, ensure_ascii=False, sort_keys=True)),
            "reasoning_chars": len(reasoning) if reasoning else 0, "reasoning": reasoning,
            "system_fingerprint": data.get("system_fingerprint"), **DECODING}
    return message, info


def install():
    import codex_backend
    codex_backend.generate = ollama_generate

    import run
    from hbench.runlog.writer import RunLog

    original_record = run.record_llm_call

    def record(log, **kw):
        kw.update(transport="ollama_v1", endpoint="/v1/chat/completions", api_base=OLLAMA_V1, cloud_call=False)
        norm = dict(kw.get("normalized") or {})
        norm["decoding"] = dict(DECODING)
        norm["unavailable"] = {"token_logprobs": "not requested", "engine_audit": "not run by this driver"}
        kw["normalized"] = norm
        return original_record(log, **kw)

    run.record_llm_call = record
    run.UNAVAILABLE = {"token_logprobs": "not requested", "engine_audit": "not run by this driver"}
    run.HostedAgent._llm_type = property(lambda self: "ollama-v1")

    original_condition = run.make_condition

    def condition(**kw):
        kw["decoding"] = {"temperature": 0.0, "seed": 1, "top_p": 1.0,
                          "tool_llm_temperature": 0.0, "tool_llm_top_p": 1.0, "tool_llm_seed": 1}
        kw["engine"] = {**kw["engine"], "transport": "ollama_v1", "protocol": "cold_start",
                        "sampler_control": "request", "api_base": OLLAMA_V1,
                        "client": f"urllib timeout={ATTEMPT_TIMEOUT_S}s attempts<={MAX_ATTEMPTS}"}
        return original_condition(**kw)

    run.make_condition = condition

    class QwenRunLog(RunLog):
        @classmethod
        def create(cls, root, exp, *args, **kwargs):
            log = super().create(root, "qwenwb", *args, **kwargs)
            STATE["run_dir"] = log.run_dir
            return log

    run.RunLog = QwenRunLog

    original_header = run.collect_run_header

    def header(exp, cond, task, llm=None, **kw):
        llm = dict(llm or {})
        llm.update(api_base=OLLAMA_V1, transport="ollama_v1", **DECODING,
                   tool_llm={"model": cond["model"]["tool_llm"], "transport": "mcp mailbox -> ollama_v1", **DECODING})
        kw.setdefault("ollama_models", [cond["model"]["name"]])
        return original_header("qwenwb", cond, task, llm=llm, **kw)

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
