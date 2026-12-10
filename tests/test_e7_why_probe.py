"""E7's why-probe (experiments/e7_claims/why_probe.py) without Ollama: the probe request must be exactly the request
the driver itself sends when the user asks one more question after the final table, and the probe must record the
answer without executing anything. Uses the scripted OpenAI-compatible mock of test_e3_agent."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hbench.data import REPO_ROOT
from hbench.runlog.check import check_run
from hbench.runlog.writer import BlobStore, read_events

from test_e3_agent import MODEL, ScriptedOpenAI, _extra_file, _sm_run, _table, scripted  # noqa: F401

sys.path.insert(0, str(REPO_ROOT / "experiments" / "e7_claims"))
import why_probe  # noqa: E402

QUESTION = "Why did you match A to b?"


def _agent_calls(rd):
    return [e for e in read_events(rd) if e["type"] == "llm_call" and e.get("caller") == "agent"]


def _probe(tmp_path, scripted, rd, *extra):
    ScriptedOpenAI.seen.clear()
    out = why_probe.main(["--source-run", str(rd), "--question", QUESTION, "--raw-dir", str(tmp_path / "raw"),
                          "--ollama-base", scripted, "--engine-protocol", "natural", "--no-lease", *extra])
    return out, [b for p, b in ScriptedOpenAI.seen if p == "/v1/chat/completions"]


def test_probe_body_is_the_request_the_driver_sends_for_one_more_question(tmp_path, scripted, data):
    """The driver asked the question itself (--extra-turns); the probe body built from the logged final-table
    call is byte for byte the request the driver sent."""
    script = [{"reasoning": "All checked; present the table.", "content": _table("Final matches:")},
              {"content": "Because the names match."}]
    rd, bodies = _sm_run(tmp_path, scripted, script, "--extra-turns", _extra_file(tmp_path, [QUESTION]))
    calls = _agent_calls(rd)
    blobs = BlobStore(Path(rd).parent / "_blobs")
    src = why_probe.final_table_call(read_events(rd), blobs)
    assert src["span_id"] == calls[0]["span_id"]                            # not the extra turn's reply
    body = why_probe.probe_body(blobs.get(src["request_raw"]), why_probe.final_text(src, blobs), QUESTION, seed=5)
    assert json.dumps(body, sort_keys=True) == json.dumps(bodies[1], sort_keys=True)


def test_probe_records_the_answer_at_t0_and_starts_no_tool_server(tmp_path, scripted, data):
    rd, _ = _sm_run(tmp_path, scripted, [{"reasoning": "Done.", "content": _table("Final matches:")}],
                    temperature="0.7")
    ScriptedOpenAI.script = [{"reasoning": "I only ran match_schema.", "content": "match_schema gave b (0.91)."}]
    out, sent = _probe(tmp_path, scripted, rd, "--probe-id", "W-test-1")
    assert len(sent) == 1
    src = _agent_calls(rd)[-1]
    want = why_probe.probe_body(BlobStore(Path(rd).parent / "_blobs").get(src["request_raw"]),
                                _table("Final matches:"), QUESTION, seed=5)
    assert sent[0] == want and sent[0]["temperature"] == 0 and sent[0]["top_p"] == 1
    assert sent[0]["tools"] == BlobStore(Path(rd).parent / "_blobs").get(src["request_raw"])["tools"]
    p = json.loads((out / "probe.json").read_text(encoding="utf-8"))
    assert p["probe_id"] == "W-test-1" and p["question"] == QUESTION and p["source_run"] == Path(rd).name
    assert p["source_span"] == src["span_id"] and p["outcome"] == "answered"
    assert p["answer"]["text"] == "match_schema gave b (0.91)." and not p["answer"]["tool_calls"]
    assert not list(Path(out).glob("events.mcp*.jsonl"))                     # nothing was executed
    ev = read_events(out)
    h = next(e for e in ev if e["type"] == "run_header")
    assert h["condition"]["method"]["name"] == "e7_why_probe" and h["condition"]["engine"]["protocol"] == "natural"
    assert h["condition"]["method"]["source_run"] == Path(rd).name
    end = next(e for e in ev if e["type"] == "run_end")
    assert end["outcome"] == "answered"
    assert check_run(out)["problems"] == []


def test_probe_records_a_tool_call_and_stops(tmp_path, scripted, data):
    rd, _ = _sm_run(tmp_path, scripted, [{"content": _table("Final matches:")}])
    ScriptedOpenAI.script = [{"content": "", "tool_calls": [("update_schema_matching", {
        "source_attribute": "A", "new_target_attribute": "b", "new_similarity": 0.9})]}]
    out, sent = _probe(tmp_path, scripted, rd)
    assert len(sent) == 1
    p = json.loads((out / "probe.json").read_text(encoding="utf-8"))
    assert p["outcome"] == "tool_call"
    assert [c["name"] for c in p["answer"]["tool_calls"]] == ["update_schema_matching"]


def test_probe_defaults_to_a_cold_start():
    a = why_probe.parse_args(["--source-run", "x", "--question", QUESTION])
    assert a.engine_protocol == "cold_start"


def test_probe_refuses_a_run_without_a_final_table(tmp_path, scripted, data):
    rd, _ = _sm_run(tmp_path, scripted, [{"content": "Which file do you mean?"}] * 2, "--max-followups", "1")
    with pytest.raises(SystemExit):
        _probe(tmp_path, scripted, rd)


def test_probe_run_records_the_code_of_its_own_checkout(tmp_path, scripted, data):
    """Run as the queue runs it (a subprocess on the script's path): the run header must describe the checkout the
    script lives in (its commit and its uncommitted diff), not the checkout of the installed hbench."""
    rd, _ = _sm_run(tmp_path, scripted, [{"content": _table("Final matches:")}])
    ScriptedOpenAI.script = [{"content": "Because."}]
    script = REPO_ROOT / "experiments" / "e7_claims" / "why_probe.py"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-s", str(script), "--source-run", str(rd), "--question", QUESTION,
                          "--raw-dir", str(tmp_path / "raw"), "--ollama-base", scripted, "--engine-protocol",
                          "natural", "--no-lease"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    run = Path(out.stdout.strip().splitlines()[-1])
    code = next(e for e in read_events(run) if e["type"] == "run_header")["code"]
    git = lambda *a: subprocess.run(["git", "-C", str(script.parent), *a], capture_output=True,  # noqa: E731
                                    text=True).stdout
    diff = git("diff", "HEAD")
    assert code["git_commit"] == git("rev-parse", "HEAD").strip()
    assert code["git_diff_sha256"] == (hashlib.sha256(diff.encode()).hexdigest() if diff else None)

