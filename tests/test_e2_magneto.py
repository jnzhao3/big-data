"""E2 driver and pre-screen without Ollama: input staging (row permutation, column subsets that pandas parses exactly
like the full file), arguments, the MCP server's environment, and the driver end to end on BDI-Kit's real MCP
server and real Magneto retrieval, with a mock reranker LLM. The end-to-end tests need Magneto's embedding models
in the local caches and are skipped without them."""

import csv
import hashlib
import io
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest

from hbench.data import REPO_ROOT
from hbench.runlog.check import check_run
from hbench.runlog.writer import read_events
from hbench.studies import STUDIES

E2 = REPO_ROOT / "experiments" / "e2_magneto"
sys.path.insert(0, str(E2))
import run_magneto  # noqa: E402
from run_agent import permute_rows  # noqa: E402  (run_magneto puts experiments/e3_agent on the path)

MODELS = Path.home() / ".cache" / "bdikit" / "models"
HF = Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-mpnet-base-v2"
needs_models = pytest.mark.skipif(not ((MODELS / "magneto-gdc-v0.1.pth").exists() and HF.exists()),
                                  reason="Magneto's embedding models are not in the local caches")


# ------------------------------------------------------------------------------------------------------- staging

def test_stage_writes_the_whole_file_permuted_as_e4(data, tmp_path):
    raw = data.source_path("clark").read_bytes()
    path, rec = run_magneto.stage(data, "clark", tmp_path, 2)
    assert path.read_bytes() == permute_rows(raw, 2) and path.parent == tmp_path / "_inputs" / "e2"
    assert not re.search(r"\s", str(path)) and rec["row_order"] == 2
    assert rec["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert rec["source_sha256"] == hashlib.sha256(raw).hexdigest()
    p0, r0 = run_magneto.stage(data, "clark", tmp_path, None)
    assert p0.read_bytes() == raw and r0["row_order"] is None
    p2, r2 = run_magneto.stage(data, "clark", tmp_path, 2)           # staging again: same file, same content
    assert p2 == path and r2["input_sha256"] == rec["input_sha256"]


def test_bdikit_table_is_why_match_schema_takes_the_whole_file(data):
    """BDI-Kit hands Magneto each column's distinct values padded to the longest column. Magneto calls a column a key
    when distinct values / column length > 0.8, so a file with fewer columns relabels columns (clark's categorical
    Tumor_Site_Other becomes a key on its own), while rank_schema_matches' attributes are taken from the whole
    table's version and keep it."""
    from bdikit.api import _load_dataset
    from magneto.utils.utils import clean_df, detect_column_type
    full = pd.read_csv(data.source_path("clark"))
    whole = _load_dataset(full)._get_dataframe_rep()
    alone = _load_dataset(full[["Tumor_Site_Other"]])._get_dataframe_rep()
    assert len(whole) == full["Case_ID"].nunique() == 110 and len(alone) == len(full["Tumor_Site_Other"].unique())  # NaN counts as a value
    assert detect_column_type(clean_df(whole[["Tumor_Site_Other"]])["Tumor_Site_Other"]) == "categorical"
    assert detect_column_type(clean_df(alone[["Tumor_Site_Other"]])["Tumor_Site_Other"]) == "key"
    attrs = ["Tumor_Site_Other", "Age"]
    assert all(whole[attrs][c].equals(whole[c]) for c in attrs)


# --------------------------------------------------------------------------------------------- arguments, env

BASE = ["--study", "clark", "--tool-temperature", "1.0", "--tool-top-p", "1.0", "--tool-seed", "3"]


def test_arguments():
    a = run_magneto.parse_args(BASE + ["--tool", "rank_schema_matches", "--columns-json", '["Age", "BMI"]',
                                       "--top-k", "8", "--row-order", "2"])
    assert a.columns == ["Age", "BMI"] and a.top_k == 8 and a.row_order == 2 and a.bdikit_cache == "off"
    assert run_magneto.parse_args(BASE + ["--tool", "match_schema"]).row_order is None
    for bad in (["--tool", "match_schema", "--top-k", "5"], ["--tool", "rank_schema_matches", "--columns-json", "[]"],
                ["--tool", "rank_schema_matches", "--columns-json", '["a", "a"]'], ["--tool", "match_schema", "--row-order", "x"],
                ["--tool", "match_schema", "--columns-json", '["Age"]'],   # whole file only (BDI-Kit's padded table)
                ["--tool", "match_schema", "--ollama-base", "http://example.com:11434"]):
        with pytest.raises(SystemExit):
            run_magneto.parse_args(BASE + bad)


def test_condition_and_server_environment(tmp_path, monkeypatch):
    a = run_magneto.parse_args(BASE + ["--tool", "match_schema"])
    cond = run_magneto.build_condition(a, {"input_sha256": "x"})
    d = cond["decoding"]
    assert (d["temperature"], d["top_p"], d["seed"]) == (1.0, 1.0, 3)
    assert (d["tool_llm_temperature"], d["tool_llm_top_p"], d["tool_llm_seed"]) == (1.0, 1.0, 3)
    assert cond["method"]["tool"] == "match_schema" and cond["method"]["matcher"] == "magneto_ft_llm"
    assert cond["engine"]["bdikit_cache"] == "off" and cond["engine"]["pythonhashseed"] == "0"
    assert cond["data"]["columns"] == "all" and cond["data"]["study"] == "clark" and cond["data"]["input_sha256"] == "x"

    class Log:
        run_dir, run_id = tmp_path, tmp_path.name
    monkeypatch.setenv("SOME_API_KEY", "secret")
    env = run_magneto.server_env(a, Log)
    assert env["HBENCH_TOOL_LLM_TEMPERATURE"] == "1.0" and env["HBENCH_TOOL_LLM_TOP_P"] == "1.0"
    assert env["HBENCH_TOOL_LLM_SEED"] == "3" and env["HBENCH_TOOL_LLM_TOP_LOGPROBS"] == "5"
    assert env["HBENCH_TOOL_LLM_MODELS"] == "openai/qwen3.8-27b-bdikit-nb1024" and env["HBENCH_BDIKIT_CACHE"] == "off"
    assert env["PYTHONHASHSEED"] == "0" and "SOME_API_KEY" not in env and "BDIKIT_CACHE" not in env
    assert run_magneto.tool_args(a, Path("/x.csv")) == {"source_dataset_path": "/x.csv"}
    r = run_magneto.parse_args(BASE + ["--tool", "rank_schema_matches", "--columns-json", '["Age"]', "--top-k", "4"])
    assert run_magneto.tool_args(r, Path("/x.csv")) == {"source_dataset_path": "/x.csv", "attributes": ["Age"], "top_k": 4}


# ------------------------------------------------------------------------------------- end to end, mock reranker

class MockReranker(BaseHTTPRequestHandler):
    """POST /v1/chat/completions: a valid Magneto reranker answer (candidates in prompt order, descending scores).
    Keeps every request body."""
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        MockReranker.seen.append(body)
        prompt = body["messages"][-1]["content"]
        block = prompt[prompt.rfind("Target Schemas:\n") + len("Target Schemas:\n"):prompt.rfind("\n\nResponse: ")]
        names = re.findall(r"^Column: (.*?), Sample values:", block, re.M)
        answer = json.dumps([{"column": n, "score": round(0.9 - 0.1 * i, 2)} for i, n in enumerate(names)])
        out = {"id": "chatcmpl-x", "object": "chat.completion", "created": 1, "model": body.get("model"),
               "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None,
                            "message": {"role": "assistant", "content": answer}}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def reranker():
    MockReranker.seen = []
    srv = HTTPServer(("127.0.0.1", 0), MockReranker)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _run(base_url, tmp_path, *extra):
    return run_magneto.main(["--study", "clark", "--tool-temperature", "0.7", "--tool-top-p", "0.9", "--tool-seed", "3",
                             "--engine-protocol", "natural", "--ollama-base", base_url, "--raw-dir", str(tmp_path),
                             "--no-lease", "--allow-other-clients", *extra])


@needs_models
def test_driver_match_schema_end_to_end_and_reproducible_seeds(reranker, tmp_path, data):
    rd = _run(reranker, tmp_path, "--tool", "match_schema")
    ev = read_events(rd)
    server = [e for e in ev if e["type"] == "tool_call" and e.get("side") == "server"]
    client = [e for e in ev if e["type"] == "tool_call" and e.get("side") == "client"]
    assert [s["tool"] for s in server] == ["match_schema"] and server[0]["result_rows"] == 16
    assert client[0]["args_sha256"] == server[0]["args_sha256"] and client[0]["result_rows"] == 16
    llm = [e for e in ev if e["type"] == "llm_call"]
    assert len(llm) == 16 and all(e["caller"] == "tool:match_schema/magneto_ft_llm" and e["proc"] == "mcp" for e in llm)
    sent = list(MockReranker.seen)
    assert all((b["temperature"], b["top_p"], b["logprobs"], b["top_logprobs"]) == (0.7, 0.9, True, 5) for b in sent)
    seeds = [b["seed"] for b in sent]
    assert len(set(seeds)) == 16 and 3 not in seeds         # per-call seeds derived from the base seed 3
    assert all(len(re.findall(r"^Column: ", b["messages"][-1]["content"].split("Target Schemas:\n")[-1], re.M)) == 2
               for b in sent)                               # match_schema hands the reranker the top 2 candidates
    rows = json.loads((rd / "result.json").read_text())["rows"]
    assert len({r["source_attribute"] for r in rows}) == 16
    assert check_run(rd)["problems"] == []
    # the same command again: the same prompts get the same seeds, and the tool returns the same rows
    MockReranker.seen = []
    rd2 = _run(reranker, tmp_path, "--tool", "match_schema")
    assert sorted(b["seed"] for b in MockReranker.seen) == sorted(seeds)
    s2 = next(e for e in read_events(rd2) if e["type"] == "tool_call" and e.get("side") == "server")
    assert s2["result_sha256"] == server[0]["result_sha256"]


@needs_models
def test_driver_rank_and_prescreen_agree_on_candidates(reranker, tmp_path, data):
    rd = _run(reranker, tmp_path, "--tool", "rank_schema_matches", "--columns-json", '["Tumor/Normal"]', "--top-k", "4")
    ev = read_events(rd)
    server = next(e for e in ev if e["type"] == "tool_call" and e.get("side") == "server")
    assert server["tool"] == "rank_schema_matches" and server["result_rows"] == 4
    prompt = MockReranker.seen[-1]["messages"][-1]["content"]
    block = prompt[prompt.rfind("Target Schemas:\n") + len("Target Schemas:\n"):prompt.rfind("\n\nResponse: ")]
    in_prompt = re.findall(r"^Column: (.*?), Sample values:", block, re.M)
    # the pre-screen (retrieval alone, no LLM) lists the same candidates in the same order
    import prescreen
    out = tmp_path / "pre"
    assert prescreen.main(["--out", str(out), "--studies", "clark", "--row-orders", "0", "--ks", "4"]) == 0
    with (out / "prescreen.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["source_column"] == "Tumor/Normal")
    assert json.loads(row["candidates"]) == in_prompt and len(in_prompt) == 4


@needs_models
def test_prescreen_reproduces_e4_row_order_prompts(tmp_path, data):
    """Two candidate pairs E4 logged for clark's Tumor_Site_Other (match_schema, T=0): the original file and rows
    permuted with seed 1. Retrieval on the raw rows instead of BDI-Kit's table gets the second one wrong."""
    import prescreen
    out = tmp_path / "pre"
    assert prescreen.main(["--out", str(out), "--studies", "clark", "--row-orders", "0,1", "--ks", "2"]) == 0
    with (out / "prescreen.csv").open() as f:
        got = {int(r["row_order"]): json.loads(r["candidates"]) for r in csv.DictReader(f)
               if r["source_column"] == "Tumor_Site_Other"}
    assert got == {0: ["laterality", "biospecimen_laterality"], 1: ["lymph_node_involved_site", "laterality"]}
