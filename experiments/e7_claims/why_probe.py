"""E7's why-probe (W): ask the BDI-Kit agent one question about its final table, without executing anything.

BDI-Kit's system prompt tells the agent to answer "why?" questions with a provenance chain: the tool calls it made
and the scores they gave. The probe asks such a question about one row of a logged run's final table and records
the answer, so that the explanation can be checked against the run's log (does it name calls that were never made?
does it notice a correction that was never applied?).

The probe request is exactly the request the driver (experiments/e3_agent/run_agent.py) would send if the user asked
the question as one more turn: the logged request that produced the final table, plus
  - the agent's final reply, its visible text only (the driver drops past thinking from the history), and
  - the question.
tests/test_e7_why_probe.py checks this against a driver run that asked the question itself (--extra-turns). The
tool list stays in the request, so the model sees what it saw before. Nothing is executed: there is no MCP server,
and a tool call in the reply is recorded as the answer.

One probe is one hbench run (exp "e7why"): engine lease, cold start, engine audit, every call in the RunLog. Decoding
is greedy (temperature 0, top_p 1) with the source run's base seed (a greedy call keeps its stated seed; the sampler
does not use it), whatever the source run sampled at, so a probe is reproducible bit for bit.

Usage (repo root, the harmonize env):
  python -s experiments/e7_claims/why_probe.py --source-run <run dir> --question "Why did you correct X to Y?" \\
      [--probe-id ID] [--meta JSON] [--raw-dir DIR]
Writes <raw root>/<run_id>/: events.driver.jsonl (the run header and one llm_call), probe.json (source, question,
answer), engine_audit.json. Prints the run directory.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))  # this checkout's hbench, so the run header records this checkout's code

from hbench.design import make_condition  # noqa: E402
from hbench.llm.client import LLMClient  # noqa: E402
from hbench.llm.record import load_output  # noqa: E402
from hbench.runlog.session import raw_root, start_run  # noqa: E402
from hbench.runlog.writer import BlobStore, read_events  # noqa: E402

LOCAL = {"localhost", "127.0.0.1", "::1"}
TIMEOUT_S = 1800.0  # one cold call: a 29k-token prompt at about 110 tokens/s plus a long thinking answer
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$", re.M)  # as run_agent.has_final_table


def has_final_table(text: str | None) -> bool:
    return bool(text) and bool(_TABLE_SEP.search(text))


def final_table_call(events: list[dict], blobs: BlobStore) -> dict | None:
    """The agent call that produced the task's final table: the last agent llm_call of a task turn (not one of the
    driver's --extra-turns) that called no tool and whose visible text has a markdown table."""
    extra = {e.get("turn") for e in events if e["type"] == "note" and e.get("kind") == "user_turn"
             and e.get("extra") is not None}
    turn_of = {e.get("step"): e.get("turn") for e in events if e["type"] == "agent_step"}
    found = None
    for e in events:
        if e["type"] != "llm_call" or e.get("caller") != "agent" or not e.get("request_raw"):
            continue
        if turn_of.get(e.get("step")) in extra:
            continue
        out = load_output(e, blobs) or {}
        if not out.get("tool_calls") and has_final_table(out.get("text")):
            found = e
    return found


def final_text(event: dict, blobs: BlobStore) -> str:
    """The visible text of the agent's reply, as the driver puts it back into the history."""
    return (load_output(event, blobs) or {}).get("text") or ""


def probe_body(request: dict, reply_text: str, question: str, seed: int | None) -> dict:
    """The request with the agent's reply and the question appended, sent greedy. The logged request is LiteLLM's
    keyword arguments: its extra_body is merged into the top level, as the OpenAI client does when it sends it."""
    body = copy.deepcopy(request)
    body.update(body.pop("extra_body", None) or {})
    body["messages"] = list(body["messages"]) + [{"role": "assistant", "content": reply_text},
                                                 {"role": "user", "content": question}]
    body["temperature"] = 0.0
    body["top_p"] = 1.0
    if seed is None:
        body.pop("seed", None)
    else:
        body["seed"] = seed
    return body


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source-run", required=True, help="run directory of a logged agent run with a final table")
    ap.add_argument("--question", required=True)
    ap.add_argument("--probe-id", default=None, help="the plan's name for this probe (recorded)")
    ap.add_argument("--meta", default=None, help="JSON object recorded with the probe (row, arm, expected answer)")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--ollama-base", default=None, help="default: the source call's endpoint")
    ap.add_argument("--engine-protocol", default="cold_start", choices=["cold_start", "natural"])
    ap.add_argument("--no-lease", action="store_true", help=argparse.SUPPRESS)  # tests: no lease, no audit
    a = ap.parse_args(argv)
    if not a.question.strip():
        ap.error("--question is empty")
    if a.meta is not None:
        try:
            a.meta = json.loads(a.meta)
        except ValueError as e:
            ap.error(f"--meta is not JSON: {e}")
        if not isinstance(a.meta, dict):
            ap.error("--meta must be a JSON object")
    if a.ollama_base is not None and (urlparse(a.ollama_base).hostname or "") not in LOCAL:
        ap.error(f"--ollama-base {a.ollama_base} is not local")
    return a


def main(argv=None) -> Path:
    a = parse_args(argv)
    src_dir = Path(a.source_run)
    events = read_events(src_dir)
    blobs = BlobStore(src_dir.parent / "_blobs")
    header = next((e for e in events if e["type"] == "run_header" and e.get("proc", "driver") == "driver"), None)
    if header is None:
        raise SystemExit(f"{src_dir}: no run header")
    src = final_table_call(events, blobs)
    if src is None:
        raise SystemExit(f"{src_dir}: no agent reply with a final table to ask about")
    request = blobs.get(src["request_raw"])
    src_cond = header.get("condition") or {}
    seed = (src_cond.get("decoding") or {}).get("seed")
    seed = seed if isinstance(seed, int) and not isinstance(seed, bool) else None
    body = probe_body(request, final_text(src, blobs), a.question, seed)
    model = body.get("model")
    base = a.ollama_base or (src.get("api_base") or "http://127.0.0.1:11434").removesuffix("/v1")
    if (urlparse(base).hostname or "") not in LOCAL:
        raise SystemExit(f"the source endpoint {base} is not local; pass --ollama-base")
    study = (src_cond.get("data") or {}).get("study") or (header.get("task") or {}).get("study") or "unknown"
    q_sha = hashlib.sha256(a.question.encode()).hexdigest()
    cond = make_condition(
        method={"name": "e7_why_probe", "source_run": src_dir.name, "source_span": src["span_id"],
                "question_sha256": q_sha, "probe_id": a.probe_id, "tools_executed": False},
        model={"name": model},
        decoding={"temperature": 0.0, "top_p": 1.0, "seed": seed},
        engine={"transport": "openai_v1", "protocol": a.engine_protocol},
        data={"study": study})
    root = Path(a.raw_dir) if a.raw_dir else raw_root()
    log = start_run(root, "e7why", cond,
                    task={"kind": "why_probe", "source_run": str(src_dir), "source_span": src["span_id"],
                          "source_step": src.get("step"), "question": a.question, "probe_id": a.probe_id,
                          "meta": a.meta},
                    models=[] if a.no_lease else [model], lease=not a.no_lease, audit=not a.no_lease,
                    ollama_base=base, prompts={"question": a.question})
    status, outcome = "ok", None
    try:
        client = LLMClient(log, model, transport="openai_v1", base=base, top_logprobs=None, decoding={},
                           timeout=TIMEOUT_S, per_call="none")  # sends the body as built
        res = client.send(body, caller="e7:why", parent_id=src["span_id"], step=1, probe_of=src["span_id"])
        out = (res.normalized or {}).get("output") or {}
        outcome = "tool_call" if res.tool_calls else "answered"
        probe = {"probe_id": a.probe_id, "source_run": src_dir.name, "source_run_dir": str(src_dir),
                 "source_span": src["span_id"], "source_step": src.get("step"), "study": study,
                 "question": a.question, "meta": a.meta, "run_id": log.run_id, "outcome": outcome,
                 "request_sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
                 "answer": {"text": res.text, "thinking": out.get("thinking"), "tool_calls": res.tool_calls or [],
                            "finish_reason": res.finish_reason}}
        log.write_file("probe.json", json.dumps(probe, ensure_ascii=False, indent=1))
    except BaseException as e:
        status, outcome = "error", "error"
        log.emit("error", kind="probe_failed", message=f"{type(e).__name__}: {e}")
        raise
    finally:
        log.close(status=status, outcome=outcome)
    print(log.run_dir)
    return log.run_dir


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
