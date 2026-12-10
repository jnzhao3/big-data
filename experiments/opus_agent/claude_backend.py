"""Fresh, signed-in Claude Code CLI calls: a drop-in transport for codex_backend.generate.

Each call starts one `claude -p` process (Claude Opus 5.5, effort low, OAuth subscription login) with:
  * the harness PROTOCOL text as the system prompt (byte-identical to codex_backend.PROTOCOL);
  * no built-in tools (--tools ""), no MCP servers, no user/project/local settings, safe mode (no CLAUDE.md,
    skills, installed plugins, hooks), no slash commands, no session persistence;
  * the OpenAI-style {"messages","tools"} payload on stdin, serialized exactly as codex_backend does;
  * a fixed, empty working directory and an environment reduced to HOME/USER/LOGNAME/PATH/SHELL/LANG/TMPDIR
    (so CLAUDECODE and the parent session's CLAUDE_*/ANTHROPIC_* variables never reach the child);
  * a 600 s timeout and no retry on model errors (same as the Codex backend).

Structured output: Claude Code implements --json-schema with a synthetic StructuredOutput tool and a tool round trip
(num_turns 2), which this experiment rejects. When tools are present, the same CHOICE schema is appended to the system
prompt as a response-format block instead, and the reply must be exactly one JSON object conforming to CHOICE (strict
check; at most one surrounding ```json fence is removed and recorded). Without tools the system prompt is PROTOCOL alone.

A call is rejected (raises) if any model other than the requested one answered, if more than one API request or turn
occurred, if any tool or server tool was used, if the CLI reported tools, MCP servers, skills, slash commands or
non-built-in plugins, if a compaction happened, or if the stop reason is not end_turn (a refusal included).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path

import codex_backend

DEFAULT_MODEL = "claude-opus-5-5"
EFFORT = "low"
THINKING = "adaptive, CLI-managed, hidden"
PROTOCOL = codex_backend.PROTOCOL
CHOICE = codex_backend.CHOICE
RESPONSE_FORMAT = ("Response format: reply with exactly one JSON object and nothing else (no code fences, no prose). "
                   "The object must conform to this JSON Schema:\n" + json.dumps(CHOICE, separators=(",", ":")))
CWD = Path(os.environ.get("HBENCH_CLAUDE_CWD") or Path.home() / "hbench_raw/_claude_cwd")
TIMEOUT_S = 600
ENV_KEEP = ("HOME", "USER", "LOGNAME", "PATH", "SHELL", "LANG", "TMPDIR")
FLAGS = ("--tools", "", "--safe-mode", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
         "--no-session-persistence", "--output-format", "stream-json", "--verbose")
TEXT_BLOCKS = {"text", "thinking", "redacted_thinking"}
CALL_LOG = None  # Path; the driver points it at <run_dir>/claude_calls.jsonl (one row per call, ok or failed)
_LOCK = threading.Lock()
_COUNT = [0]


class ClaudeCallError(RuntimeError):
    """A failed or rejected Claude CLI call. The message never contains the payload."""

    def __init__(self, message, observed=None):
        super().__init__(message)
        self.observed = observed or {}


class UsageLimitError(ClaudeCallError):
    """The subscription usage limit stopped the call (marker: usage_limit_reached). Not a model failure."""


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def binary():
    found = os.environ.get("HBENCH_CLAUDE_BIN") or shutil.which("claude")
    if not found:
        raise RuntimeError("Claude Code CLI not found; set HBENCH_CLAUDE_BIN to the executable")
    return found


def child_env():
    return {k: os.environ[k] for k in ENV_KEEP if k in os.environ}


@lru_cache(maxsize=4)
def cli_version(path):
    return subprocess.check_output([path, "--version"], text=True, stderr=subprocess.DEVNULL, env=child_env()).strip()


def system_prompt(tools):
    return PROTOCOL + "\n\n" + RESPONSE_FORMAT if tools else PROTOCOL


def command(model, tools, path=None):
    return [path or binary(), "-p", "--model", model, "--effort", EFFORT, "--system-prompt", system_prompt(tools),
            *FLAGS]


def payload_for(messages, tools):
    request = {"messages": messages}
    if tools:
        request["tools"] = tools
    return json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def check_cwd():
    CWD.mkdir(parents=True, exist_ok=True)
    extra = [p.name for p in CWD.iterdir()]
    if extra:
        raise RuntimeError(f"The Claude working directory {CWD} must stay empty; found {extra[:5]}")


def _log(row):
    if CALL_LOG is None:
        return
    with _LOCK, Path(CALL_LOG).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


PREAMBLE_MAX = 500


def _unfence(text):
    stripped = text.strip()
    match = re.fullmatch(r"```(?:json)?\n(.*)\n```", stripped, flags=re.S)
    return (match.group(1).strip(), True) if match else (stripped, False)


def _extract_choice(text):
    """Return (json_text, repair, preamble). Strict: the reply, or one fenced block, is the JSON object (repair None
    or "fence"). Otherwise a short prose preamble without braces may precede exactly one JSON object (optionally
    fenced) that ends the reply (repair "prose"). Anything else raises ValueError and the call is rejected."""
    stripped, fenced = _unfence(text)
    try:
        json.loads(stripped)
        return stripped, "fence" if fenced else None, ""
    except ValueError:
        pass
    start = stripped.find("{")
    if start <= 0 or start > PREAMBLE_MAX:
        raise ValueError("Reply is not one JSON object")
    body = re.sub(r"^```(?:json)?\n", "", re.sub(r"\n```\s*$", "", stripped[start:].strip()))
    preamble = re.sub(r"```(?:json)?\s*$", "", stripped[:start]).strip()
    try:
        json.loads(body)
    except ValueError as exc:
        raise ValueError(f"Reply is not one JSON object after a preamble: {exc}") from exc
    return body, "prose", preamble


def _complete_choice(text):
    """A final answer given as {"content": "..."} alone means no tool calls: add "tool_calls": [] (repair
    missing_tool_calls). Every other key set is left for _validate_choice to accept or reject."""
    try:
        choice = json.loads(text)
    except ValueError:
        return text, None
    if isinstance(choice, dict) and set(choice) == {"content"} and isinstance(choice["content"], str):
        return json.dumps({"content": choice["content"], "tool_calls": []}, ensure_ascii=False), "missing_tool_calls"
    return text, None


def _validate_choice(text):
    try:
        choice = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"Reply is not one JSON object: {exc}") from exc
    if not isinstance(choice, dict) or set(choice) != {"content", "tool_calls"}:
        raise ValueError("Reply does not conform to CHOICE: expected exactly the keys content and tool_calls")
    if choice["content"] is not None and not isinstance(choice["content"], str):
        raise ValueError("Reply does not conform to CHOICE: content must be a string or null")
    if not isinstance(choice["tool_calls"], list):
        raise ValueError("Reply does not conform to CHOICE: tool_calls must be an array")
    for call in choice["tool_calls"]:
        if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
                or not isinstance(call["name"], str) or not isinstance(call["arguments"], str)):
            raise ValueError("Reply does not conform to CHOICE: each tool call needs string name and arguments only")


def _classify_failure(proc, events, result, observed):
    text = " ".join(str(x) for x in (
        (result or {}).get("result"), (result or {}).get("errors"), (result or {}).get("api_error_status"),
        proc.stderr[-2000:] if proc.stderr else "")).lower()
    limited = any((e.get("rate_limit_info") or {}).get("status") not in (None, "allowed", "allowed_warning")
                  for e in events if e.get("type") == "rate_limit_event")
    if limited or (result or {}).get("api_error_status") == 429 or re.search(
            r"usage limit|limit reached|hit your (usage )?limit|rate.?limit|out of (extra )?usage", text):
        return UsageLimitError(f"usage_limit_reached: Claude subscription limit stopped the call: {text[:600]}", observed)
    if re.search(r"prompt is too long|context (window|limit)|exceed(s)? (the )?context|input length", text):
        # The marker lets the unchanged harness (codex_backend.is_context_limit) classify the limit.
        return ClaudeCallError(f"context_length_exceeded (claude): {text[:600]}", observed)
    return ClaudeCallError(f"Claude call failed (exit {proc.returncode}): {text[:1000]}", observed)


def _parse(proc, payload, model, tools, elapsed):
    events, junk = [], 0
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except ValueError:
            junk += 1
    inits = [e for e in events if e.get("type") == "system" and e.get("subtype") == "init"]
    results = [e for e in events if e.get("type") == "result"]
    assistants = [e for e in events if e.get("type") == "assistant"]
    rates = [e.get("rate_limit_info") for e in events if e.get("type") == "rate_limit_event"]
    subtypes = [e.get("subtype") for e in events if e.get("type") == "system"]
    result = results[-1] if results else None
    observed = {"returncode": proc.returncode, "n_results": len(results), "n_init": len(inits),
                "result_subtype": (result or {}).get("subtype"), "is_error": (result or {}).get("is_error"),
                "api_error_status": (result or {}).get("api_error_status"),
                "num_turns": (result or {}).get("num_turns"), "stop_reason": (result or {}).get("stop_reason"),
                "models": sorted(set((result or {}).get("modelUsage") or {})
                                 | {a.get("message", {}).get("model") for a in assistants} - {None}),
                "system_event_subtypes": subtypes, "rate_limit": rates[-1] if rates else None,
                "non_json_stdout_lines": junk, "stderr_tail": (proc.stderr or "")[-500:]}
    if proc.returncode or len(results) != 1 or len(inits) != 1 or result.get("is_error") \
            or result.get("subtype") != "success":
        raise _classify_failure(proc, events, result, observed)
    init = inits[0]
    plugins = sorted(str(p.get("source") or p.get("name")) for p in init.get("plugins") or [])
    problems = [f"init {key} not empty" for key in ("tools", "mcp_servers", "skills", "slash_commands")
                if init.get(key)]
    problems += [f"non-built-in plugin {p}" for p in plugins if not p.endswith("@builtin")]
    if init.get("model") != model:
        problems.append(f"init model {init.get('model')!r}")
    if observed["models"] != [model]:
        problems.append(f"answered by {observed['models']}, requested {model}")
    if result.get("num_turns") != 1:
        problems.append(f"num_turns {result.get('num_turns')}")
    message_ids = sorted({a["message"].get("id") for a in assistants})
    if len(message_ids) != 1:
        problems.append(f"{len(message_ids)} API responses")
    blocks = [b for a in assistants for b in a["message"].get("content") or []]
    other = sorted({str(b.get("type")) for b in blocks if b.get("type") not in TEXT_BLOCKS})
    if other:
        problems.append(f"non-text content {other}")
    if result.get("permission_denials"):
        problems.append("permission denials")
    usage_raw = result.get("usage") or {}
    iterations = usage_raw.get("iterations") or []
    if len(iterations) > 1 or any(it.get("type") != "message" for it in iterations):
        problems.append(f"usage iterations {[it.get('type') for it in iterations]}")
    if any(v for v in (usage_raw.get("server_tool_use") or {}).values() if isinstance(v, (int, float))):
        problems.append("server tool use")
    if "compact_boundary" in subtypes:
        problems.append("context compaction")
    stop = result.get("stop_reason")
    if stop != "end_turn":
        problems.append(f"stop_reason {stop!r}")
    text = result.get("result")
    if isinstance(text, str):
        observed["reply_head"] = text[:20000]  # kept in the call log only when the call is rejected
    if not isinstance(text, str) or not text.strip():
        problems.append("empty reply")
    if problems:
        raise ClaudeCallError("Claude call rejected: " + "; ".join(problems), observed)
    session = result.get("session_id")
    repair, preamble = None, ""
    if tools:
        try:
            choice_text, repair, preamble = _extract_choice(text)
            choice_text, completed = _complete_choice(choice_text)
            repair = "+".join(filter(None, (repair, completed))) or None
            _validate_choice(choice_text)
            message = codex_backend._checked_message(choice_text, tools, session)
        except ValueError as exc:
            raise ClaudeCallError(f"Claude call rejected: {exc}", observed) from exc
    else:
        message = {"role": "assistant", "content": text}
    fenced = "fence" in (repair or "").split("+")
    model_usage = result.get("modelUsage") or {}
    usage = {k: int(usage_raw.get(k) or 0)
             for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    info = {
        "transport": "claude_cli", "cli_version": cli_version(binary()), "model_requested": model,
        "models_observed": observed["models"], "reasoning_effort": EFFORT, "thinking": THINKING,
        "thread_id": session, "session_id": session, "message_ids": message_ids,
        "api_request_ids": sorted({a.get("request_id") for a in assistants if a.get("request_id")}),
        "usage": usage,
        "input_tokens_total": usage["input_tokens"] + usage["cache_creation_input_tokens"]
        + usage["cache_read_input_tokens"],
        "thinking_tokens": (usage_raw.get("output_tokens_details") or {}).get("thinking_tokens"),
        "cache_creation": usage_raw.get("cache_creation"), "service_tier": usage_raw.get("service_tier"),
        "inference_geo": usage_raw.get("inference_geo"), "speed": usage_raw.get("speed"),
        "model_usage": model_usage, "total_cost_usd": result.get("total_cost_usd"),
        "cost_basis": sorted({str(m.get("costBasis")) for m in model_usage.values()}),
        "duration_ms": result.get("duration_ms"), "duration_api_ms": result.get("duration_api_ms"),
        "ttft_ms": result.get("ttft_ms"), "num_turns": result.get("num_turns"), "subtype": result.get("subtype"),
        "stop_reason": stop, "terminal_reason": result.get("terminal_reason"), "refusal": stop == "refusal",
        "api_retries": subtypes.count("api_retry"), "system_event_subtypes": subtypes,
        "rate_limit": observed["rate_limit"],
        "isolation": {"tools": init.get("tools"), "mcp_servers": init.get("mcp_servers"),
                      "skills": init.get("skills"), "slash_commands": init.get("slash_commands"),
                      "plugins": plugins, "agents": init.get("agents"), "apiKeySource": init.get("apiKeySource"),
                      "permissionMode": init.get("permissionMode"), "output_style": init.get("output_style"),
                      "claude_code_version": init.get("claude_code_version"), "cwd": init.get("cwd")},
        "response_format": "system_prompt_schema" if tools else None, "fence_stripped": fenced,
        "format_repair": repair, "prose_preamble": preamble or None,
        "elapsed_seconds": elapsed, "request_sha256": _sha(payload), "response_sha256": _sha(text),
        "protocol_sha256": _sha(PROTOCOL), "system_prompt_sha256": _sha(system_prompt(tools)),
        "response_format_sha256": _sha(RESPONSE_FORMAT) if tools else None,
        "temperature": None, "seed": None, "logprobs": None,
    }
    return message, info


def generate(messages, *, model=None, tools=None):
    """Return (OpenAI-like assistant message, observed Claude CLI metadata), like codex_backend.generate."""
    path = binary()
    model = model or DEFAULT_MODEL
    payload = payload_for(messages, tools)
    check_cwd()
    with _LOCK:
        _COUNT[0] += 1
        call_no = _COUNT[0]
    row = {"call": call_no, "pid": os.getpid(), "ts": time.time(), "tools": bool(tools), "model_requested": model,
           "request_sha256": _sha(payload), "request_bytes": len(payload.encode("utf-8"))}
    started = time.monotonic()
    try:
        proc = subprocess.run(command(model, tools, path), cwd=CWD, input=payload, capture_output=True, text=True,
                              encoding="utf-8", env=child_env(), timeout=TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as exc:
        row.update(ok=False, elapsed_seconds=round(time.monotonic() - started, 3),
                   error=f"ClaudeCallError: timed out after {TIMEOUT_S} s")
        _log(row)
        raise ClaudeCallError(f"Claude call timed out after {TIMEOUT_S} s") from exc
    elapsed = time.monotonic() - started
    try:
        message, info = _parse(proc, payload, model, tools, elapsed)
    except Exception as exc:
        row.update(ok=False, elapsed_seconds=round(elapsed, 3), error=f"{type(exc).__name__}: {exc}"[:4000],
                   observed=getattr(exc, "observed", None))
        _log(row)
        raise
    row.update(ok=True, elapsed_seconds=round(elapsed, 3), session_id=info["session_id"],
               models_observed=info["models_observed"], usage=info["usage"],
               input_tokens_total=info["input_tokens_total"], thinking_tokens=info["thinking_tokens"],
               total_cost_usd=info["total_cost_usd"], num_turns=info["num_turns"], stop_reason=info["stop_reason"],
               duration_api_ms=info["duration_api_ms"], api_retries=info["api_retries"],
               fence_stripped=info["fence_stripped"], format_repair=info["format_repair"],
               prose_preamble=info["prose_preamble"], rate_limit=info["rate_limit"],
               response_sha256=info["response_sha256"], n_tool_calls=len(message.get("tool_calls") or []))
    _log(row)
    return message, info
