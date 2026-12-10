"""Fresh, signed-in Codex CLI calls for the hosted two-model-role experiment."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

DEFAULT_MODEL = "gpt-6.2-sol"
MAC_CLI = Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex")
PROTOCOL = (
    "Return the next assistant response in the supplied messages. Honor the system message in that "
    "conversation. All context available for this task is supplied here. Never access a file, shell, "
    "network, memory, other agent or external tool. If a tools array is supplied, request any desired "
    "operations by returning the requested function names and JSON-encoded arguments in tool_calls. "
    "The experiment driver will run these operations and return their results in the conversation. "
    "If no tools array is supplied, respond directly with the text requested by the conversation."
)
FUNCTION = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}},
    "required": ["name", "arguments"],
    "additionalProperties": False,
}
CHOICE = {
    "type": "object",
    "properties": {
        "content": {"type": ["string", "null"]},
        "tool_calls": {"type": "array", "items": FUNCTION},
    },
    "required": ["content", "tool_calls"],
    "additionalProperties": False,
}
DISABLED = (
    "shell_tool", "unified_exec", "apps", "plugins", "browser_use", "browser_use_external",
    "in_app_browser", "computer_use", "view_image", "image_generation", "multi_agent",
    "multi_agent_v2", "code_mode", "memories", "workspace_dependencies",
)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def _cli_version(binary):
    return subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.DEVNULL).strip()


def _checked_message(text, tools, thread_id):
    if not tools:
        return {"role": "assistant", "content": text}
    choice = json.loads(text)
    calls = []
    allowed = {tool["function"]["name"] for tool in tools}
    for index, function in enumerate(choice["tool_calls"]):
        if function["name"] not in allowed or not isinstance(json.loads(function["arguments"]), dict):
            raise ValueError(f"Invalid Codex tool request for {function['name']!r}")
        calls.append({"type": "function", "id": f"call_{thread_id}_{index}", "function": function})
    message = {"role": "assistant", "content": choice["content"]}
    if calls:
        message["tool_calls"] = calls
    return message


def is_context_limit(error):
    message = str(error).lower()
    return ('"input_error_code":"input_too_large"' in message
            or 'input exceeds the maximum length of' in message
            or 'context_length_exceeded' in message)


def generate(messages, *, model=None, tools=None):
    """Return (OpenAI-like assistant message, observed Codex CLI metadata)."""
    binary = os.environ.get("HBENCH_CODEX_BIN") or (str(MAC_CLI) if MAC_CLI.is_file() else shutil.which("codex"))
    if not binary:
        raise RuntimeError("Codex CLI not found; set HBENCH_CODEX_BIN to the executable")
    model = model or DEFAULT_MODEL
    request = {"messages": messages}
    if tools:
        request["tools"] = tools
    payload = json.dumps(request, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with tempfile.TemporaryDirectory(prefix="hbench-codex-") as temp:
        base = Path(temp)
        cwd = base / "work"
        cwd.mkdir()
        instructions = base / "protocol.txt"
        instructions.write_text(PROTOCOL, encoding="utf-8")
        command = [
            binary, "--no-daemon", "-a", "never", "exec", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "--ephemeral", "--json", "-s", "read-only", "-m", model,
            "--enable", "skip_host_skill_discovery", "-c", "suppress_unstable_features_warning=true",
            "-c", 'web_search="disabled"', "-c", 'model_reasoning_effort="low"',
            "-c", f"model_instructions_file={json.dumps(str(instructions))}",
        ]
        for feature in DISABLED:
            command.extend(["--disable", feature])
        if tools:
            schema = base / "action.json"
            schema.write_text(json.dumps(CHOICE), encoding="utf-8")
            command.extend(["--output-schema", str(schema)])
        started = time.monotonic()
        proc = subprocess.run(command + ["-"], cwd=cwd, input=payload, capture_output=True,
                              text=True, encoding="utf-8", timeout=600, check=False)
        elapsed = time.monotonic() - started
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    completed = [event for event in events if event.get("type") == "turn.completed"]
    items = [event["item"] for event in events if event.get("type") == "item.completed"]
    texts = [item["text"] for item in items if item["type"] == "agent_message"]
    if proc.returncode or len(completed) != 1 or not texts:
        errors = [e.get("message") or e.get("error") for e in events if e.get("type") in {"error", "turn.failed"}]
        raise RuntimeError(f"Codex call failed (exit {proc.returncode}): {errors or proc.stderr[-1000:]}")
    unexpected = [i["type"] for i in items if i["type"] not in {"agent_message", "reasoning", "error"}]
    if unexpected:
        raise RuntimeError(f"Codex invoked an out-of-protocol tool ({unexpected}); rejecting this inference")
    text = texts[-1]
    thread_id = next(e["thread_id"] for e in events if e["type"] == "thread.started")
    message = _checked_message(text, tools, thread_id)
    info = {
        "transport": "codex_exec", "cli_version": _cli_version(binary),
        "model_requested": model, "reasoning_effort": "low", "thread_id": thread_id,
        "usage": completed[0].get("usage"), "elapsed_seconds": elapsed,
        "request_sha256": _sha(payload), "response_sha256": _sha(text),
        "protocol_sha256": _sha(PROTOCOL), "temperature": None, "seed": None, "logprobs": None,
    }
    return message, info
