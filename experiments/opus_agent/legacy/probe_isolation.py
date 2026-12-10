"""Isolation and overhead probes for claude_backend, run before any experiment.

1. Wire check: two calls (no tools; tools) with claude_backend's exact argv and environment, except that
   ANTHROPIC_BASE_URL points at an in-process relay on 127.0.0.1 that records request bodies (never headers) and
   forwards them unchanged to api.anthropic.com. The saved structure is redacted: the CLI's account-email reminder
   and metadata.user_id are replaced, and the payload block is replaced by its sha256 and size.
2. Overhead: three calls without tools whose payloads or system prompts differ by known amounts.
3. Real requests: the Codex Clark pilot's first agent request and first matcher request (rebuilt from blobs, so key
   order differs from Codex's in-memory payload) through claude_backend.generate.
Writes probes/isolation_probes.json and probes/wire_request_structure.json under the opus_runs folder.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
CODEX_AGENT = REPO / "experiments/codex_agent"
sys.path[:0] = [str(HERE), str(CODEX_AGENT), str(REPO)]

import claude_backend as cb  # noqa: E402
from hbench.runlog.writer import BlobStore  # noqa: E402

CODEX_PILOT = (OPUS_ROOT.parent / "clark_writeback_2026-11-19" /
               "codex-bdikit_agent_gpt_6.2_sol_r1-clark-20261119T141819Z-f2d9")
OUT = OPUS_ROOT / "probes"
RELAY_BODIES = []


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Relay(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _relay(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else b""
        if self.path.startswith("/v1/messages") and body:
            RELAY_BODIES.append(json.loads(body))
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in {"host", "content-length", "connection", "accept-encoding"}}
        headers["accept-encoding"] = "identity"
        conn = http.client.HTTPSConnection("api.anthropic.com", 443, timeout=600)
        conn.request(self.command, self.path, body=body or None, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in {"transfer-encoding", "connection", "content-length", "content-encoding"}:
                self.send_header(k, v)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _relay


def redact_text(text, payload):
    if text == payload:
        return {"payload_block": True, "sha256": sha(text), "bytes": len(text.encode("utf-8"))}
    text = re.sub(r"(# userEmail\n).*?(\n\n\s*Claude Code attached)", r"\1<redacted account email sentence>\2",
                  text, flags=re.S)
    return text


def redact(body, payload):
    body = json.loads(json.dumps(body))
    if isinstance(body.get("metadata"), dict):
        body["metadata"] = {k: "<redacted>" for k in body["metadata"]}
    for message in body.get("messages", []):
        for block in message.get("content") if isinstance(message.get("content"), list) else []:
            if block.get("type") == "text":
                block["text"] = redact_text(block["text"], payload)
    for block in body.get("system", []):
        block["chars"] = len(block.get("text", ""))
        block["sha256"] = sha(block.get("text", ""))
    return body


def wire_check(messages, tools):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Relay)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cb.check_cwd()
        payload = cb.payload_for(messages, tools)
        env = {**cb.child_env(), "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_address[1]}"}
        before = len(RELAY_BODIES)
        proc = subprocess.run(cb.command(cb.DEFAULT_MODEL, tools), cwd=cb.CWD, input=payload, capture_output=True,
                              text=True, encoding="utf-8", env=env, timeout=cb.TIMEOUT_S, check=False)
        message, info = cb._parse(proc, payload, cb.DEFAULT_MODEL, tools, 0.0)
        bodies = RELAY_BODIES[before:]
        return {"tools": bool(tools), "n_api_requests": len(bodies), "accepted": True,
                "reply": message, "usage": info["usage"], "isolation": info["isolation"],
                "request_body_redacted": redact(bodies[0], payload) if bodies else None}
    finally:
        server.shutdown()


def raw_call(system, payload):
    """Same argv and environment as claude_backend, with a chosen system prompt (overhead probes only)."""
    cmd = cb.command(cb.DEFAULT_MODEL, None)
    cmd[cmd.index("--system-prompt") + 1] = system
    cb.check_cwd()
    proc = subprocess.run(cmd, cwd=cb.CWD, input=payload, capture_output=True, text=True, encoding="utf-8",
                          env=cb.child_env(), timeout=cb.TIMEOUT_S, check=False)
    _, info = cb._parse(proc, payload, cb.DEFAULT_MODEL, None, 0.0)
    return {"system_chars": len(system), "payload_chars": len(payload), "usage": info["usage"],
            "input_tokens_total": info["input_tokens_total"], "output_tokens": info["usage"]["output_tokens"],
            "total_cost_usd": info["total_cost_usd"], "rate_limit": info["rate_limit"]}


def codex_first_requests():
    blobs = BlobStore(CODEX_PILOT.parent / "_blobs")
    driver = [json.loads(line) for line in open(CODEX_PILOT / "events.driver.jsonl")]
    mcp = [json.loads(line) for line in open(CODEX_PILOT / "events.mcp.jsonl")]
    agent = next(e for e in driver if e["type"] == "llm_call" and e["caller"] == "agent")
    matcher = next(e for e in mcp if e["type"] == "llm_call")
    a_req, a_resp = blobs.get(agent["request_raw"]), blobs.get(agent["response_raw"])
    m_req, m_resp = blobs.get(matcher["request_raw"]), blobs.get(matcher["response_raw"])
    return ({"messages": a_req["messages"], "tools": a_req["tools"], "codex_reply": a_resp["message"],
             "codex_usage": a_resp["metadata"]["usage"]},
            {"messages": m_req["messages"], "codex_reply": m_resp["content"],
             "codex_usage": m_resp["metadata"]["usage"]})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    agent, matcher = codex_first_requests()
    tiny = [{"role": "user", "content": "Reply with the single word: ok"}]
    wire = [wire_check(tiny, None), wire_check(agent["messages"], agent["tools"])]
    envelope = lambda content: json.dumps({"messages": [{"role": "user", "content": content}]},  # noqa: E731
                                          ensure_ascii=False, separators=(",", ":"))
    pad = " ok" * 399
    overhead = {"S1_protocol_ok": raw_call(cb.PROTOCOL, envelope("ok")),
                "S2_protocol_ok_plus_399x_ok": raw_call(cb.PROTOCOL, envelope("ok" + pad)),
                "S3_dot_ok": raw_call(".", envelope("ok"))}
    t1, t2, t3 = (overhead[k]["input_tokens_total"] for k in overhead)
    derived = {"added_chars_S2_minus_S1": len(pad), "added_tokens_S2_minus_S1": t2 - t1,
               "protocol_tokens_estimate": t1 - t3 + 1,
               "fixed_input_tokens_with_protocol_and_tiny_payload": t1,
               "fixed_input_tokens_with_dot_system_and_tiny_payload": t3}
    real = {}
    for name, req in (("agent_first_request", agent), ("matcher_first_request", matcher)):
        message, info = cb.generate(req["messages"], tools=req.get("tools"))
        real[name] = {"opus_reply": message, "codex_reply": req["codex_reply"], "opus_usage": info["usage"],
                      "opus_input_tokens_total": info["input_tokens_total"], "codex_usage": req["codex_usage"],
                      "total_cost_usd": info["total_cost_usd"], "thinking_tokens": info["thinking_tokens"],
                      "fence_stripped": info["fence_stripped"], "models_observed": info["models_observed"],
                      "num_turns": info["num_turns"], "rate_limit": info["rate_limit"]}
    report = {"started_unix": started, "finished_unix": time.time(), "cli": cb.cli_version(cb.binary()),
              "argv_without_prompt": [a for a in cb.command(cb.DEFAULT_MODEL, None) if a != cb.PROTOCOL],
              "child_env_keys": sorted(cb.child_env()), "cwd": str(cb.CWD),
              "protocol_sha256": sha(cb.PROTOCOL), "response_format_sha256": sha(cb.RESPONSE_FORMAT),
              "wire": [{k: v for k, v in w.items() if k != "request_body_redacted"} for w in wire],
              "overhead": overhead, "overhead_derived": derived, "real_requests": real}
    (OUT / "isolation_probes.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    (OUT / "wire_request_structure.json").write_text(json.dumps(
        [w["request_body_redacted"] for w in wire], ensure_ascii=False, indent=1))
    print(json.dumps({"wire": [(w["tools"], w["n_api_requests"]) for w in wire], "overhead": derived,
                      "real": {k: (v["opus_reply"], v["opus_input_tokens_total"]) for k, v in real.items()}},
                     ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
