"""E2 driver: BDI-Kit's Magneto tool exactly as the agent's MCP server runs it, without the agent.

One run = one hbench run = a fresh hbench.runlog.mcp_logged server (BDI-Kit's MCP server wrapped for logging, the
server E3 and E4 ran) and exactly one tool call, match_schema or rank_schema_matches, with the default matcher
magneto_ft_llm. The server gives the reranker's LLM calls the stated temperature, top_p, top_logprobs and base
seed, and derives each sampled call's seed from the process ("mcp"), the caller ("tool:<tool>/magneto_ft_llm"),
the prompt and its occurrence (hbench.seeds), as in E4. So the same prompt and base seed give E4's output, and
E4's analysis reads these runs unchanged.

Input: the study's whole source.csv, staged at a whitespace-free path under <raw dir>/_inputs/e2/:
  --row-order <seed>   rows permuted with the E3 driver's permute_rows (as E4's row-order runs);
  --columns-json [..]  rank_schema_matches only: its attributes argument, in this order. BDI-Kit builds the table
                       Magneto sees from the whole file first (BaseStandard._get_dataframe_rep: each column's distinct
                       values in order of first appearance, padded with NaN to the longest column) and only then
                       takes the attributes, so a column gets the same candidates as in match_schema on the whole
                       table; with --top-k 2 its reranker prompt is the same as match_schema's. A file with fewer
                       columns would change that padding, and with it Magneto's column-type detection
                       (distinct values / column length), so match_schema always gets the whole file.
Usage (repo root, the harmonize env):
  python -s experiments/e2_magneto/run_magneto.py --study clark --tool match_schema \\
      --tool-temperature 0 --tool-top-p 1 --tool-seed 1
Writes <raw dir>/<run_id>/: events.driver.jsonl, events.mcp.jsonl, mcp_server.stderr.log, result.json (the rows
the tool returned), engine_audit.json. Prints the run directory as the last line.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))  # this checkout's hbench (its commit is in the run header)
sys.path.insert(0, str(REPO / "experiments" / "e3_agent"))

from hbench.data import Data  # noqa: E402
from hbench.design import make_condition  # noqa: E402
from hbench.runlog.session import raw_root, start_run  # noqa: E402
from hbench.runlog.writer import sha256_json  # noqa: E402
from run_agent import clean_env, other_ollama_clients, permute_rows, SECRET_MARKERS  # noqa: E402

DEFAULT_MODEL = "qwen3.8-27b-bdikit-nb1024"
TOOLS = ("match_schema", "rank_schema_matches")
MATCHER = "magneto_ft_llm"  # BDI-Kit 0.11.0's default for both tools (mcp_server.py)
LOCAL = {"localhost", "127.0.0.1", "::1"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--study", required=True)
    ap.add_argument("--tool", choices=TOOLS, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model of the reranker (the server gets openai/<model>)")
    ap.add_argument("--tool-temperature", type=float, required=True)
    ap.add_argument("--tool-top-p", type=float, required=True)
    ap.add_argument("--tool-seed", type=int, required=True, help="base seed (stated at T=0 too, as E4 did)")
    ap.add_argument("--tool-top-logprobs", type=int, default=5, help="0: request no logprobs")
    ap.add_argument("--columns-json", default=None, help='JSON list of source columns, e.g. \'["Age", "BMI"]\'')
    ap.add_argument("--top-k", type=int, default=None, help="rank_schema_matches only (BDI-Kit's default: 10)")
    ap.add_argument("--row-order", default="none", help="integer: rows permuted with this seed; none: original order")
    ap.add_argument("--engine-protocol", default="cold_start", choices=["cold_start", "natural"])
    ap.add_argument("--bdikit-cache", choices=["off", "run"], default="off",
                    help="off: never read or write results (the cache key ignores model and temperature)")
    ap.add_argument("--bdikit-shared", default=None, help="shared BDI-Kit cache with models/ and embeddings/")
    ap.add_argument("--hashseed", default="0", help="PYTHONHASHSEED of the MCP server, as in E4")
    ap.add_argument("--call-timeout", type=float, default=10800.0, help="seconds for the one tool call")
    ap.add_argument("--block", default=None)
    ap.add_argument("--replicate", type=int, default=1)
    ap.add_argument("--ollama-base", default="http://127.0.0.1:11434")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--no-lease", action="store_true", help=argparse.SUPPRESS)  # tests: no lease, no audit
    ap.add_argument("--allow-other-clients", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.row_order == "none":
        a.row_order = None
    else:
        try:
            a.row_order = int(a.row_order)
        except ValueError:
            ap.error(f"--row-order must be an integer or none, not {a.row_order!r}")
    a.columns = None
    if a.columns_json is not None:
        cols = json.loads(a.columns_json)
        if not isinstance(cols, list) or not cols or not all(isinstance(c, str) for c in cols):
            ap.error("--columns-json must be a non-empty JSON list of column names")
        if len(set(cols)) != len(cols):
            ap.error("--columns-json lists a column twice")
        a.columns = cols
    if a.top_k is not None and a.tool != "rank_schema_matches":
        ap.error("--top-k applies to rank_schema_matches only")
    if a.columns is not None and a.tool != "rank_schema_matches":
        ap.error("--columns-json applies to rank_schema_matches only (as its attributes; use --top-k 2 for "
                 "match_schema's prompts): a file with fewer columns changes the table BDI-Kit gives Magneto")
    if (urlparse(a.ollama_base).hostname or "") not in LOCAL:
        ap.error(f"--ollama-base {a.ollama_base} is not local")
    return a


def stage(data: Data, study: str, root: Path, row_order: int | None) -> tuple[Path, dict]:
    """Write the run's input, the whole source file (rows permuted with the E3 driver's algorithm when row_order is
    given), under <root>/_inputs/e2/ atomically, and return its path and record."""
    src = data.source_path(study)
    raw = src.read_bytes()
    content = raw if row_order is None else permute_rows(raw, row_order)
    dst = root / "_inputs" / "e2" / f"{study}.rows-{'none' if row_order is None else row_order}.csv"
    if any(ch.isspace() for ch in str(dst)):
        raise SystemExit(f"input path {dst} contains whitespace; set --raw-dir to a path without spaces")
    want = hashlib.sha256(content).hexdigest()
    if not dst.exists() or hashlib.sha256(dst.read_bytes()).hexdigest() != want:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
        tmp.write_bytes(content)
        os.replace(tmp, dst)
    if hashlib.sha256(dst.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{dst} does not hold the content expected after staging")
    return dst, {"row_order": row_order, "input_sha256": want, "source_sha256": hashlib.sha256(raw).hexdigest()}


def build_condition(a, staged: dict) -> dict:
    return make_condition(
        method={"name": "e2_magneto", "tool": a.tool, "matcher": MATCHER, "top_k": a.top_k, "bdikit": "0.11.0",
                "mcp_server": "hbench.runlog.mcp_logged", "agent": None},
        model={"name": a.model, "tool_llm": a.model},
        # the run's only LLM calls are the tool's: the driver-level decoding states the same values
        decoding={"temperature": a.tool_temperature, "top_p": a.tool_top_p, "seed": a.tool_seed,
                  "tool_llm_temperature": a.tool_temperature, "tool_llm_top_p": a.tool_top_p,
                  "tool_llm_seed": a.tool_seed},
        engine={"transport": "litellm/openai", "protocol": a.engine_protocol, "top_logprobs": a.tool_top_logprobs or None,
                "bdikit_cache": a.bdikit_cache, "pythonhashseed": None if a.hashseed == "random" else a.hashseed},
        data={"study": a.study, "row_order": a.row_order, "input_sha256": staged.get("input_sha256"),
              "columns": "all" if a.columns is None else len(a.columns),
              "columns_sha256": None if a.columns is None else hashlib.sha256(
                  json.dumps(a.columns, ensure_ascii=False).encode()).hexdigest()},
        replicate=a.replicate, block=a.block)


def tool_args(a, path: Path) -> dict:
    """The tool's arguments as the agent would pass them: the matcher left to its default."""
    args = {"source_dataset_path": str(path)}
    if a.tool == "rank_schema_matches":
        if a.columns is not None:
            args["attributes"] = list(a.columns)
        if a.top_k is not None:
            args["top_k"] = a.top_k
    return args


def server_env(a, log) -> dict:
    """The MCP server's environment: E3's driver's (run_agent.drive), with the tool parameters of this run."""
    v1 = a.ollama_base.rstrip("/") + "/v1"
    env = clean_env(os.environ, OPENAI_API_KEY="ollama", OPENAI_BASE_URL=v1, LITELLM_LOCAL_MODEL_COST_MAP="True",
                    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", BDIKIT_DEVICE=os.environ.get("BDIKIT_DEVICE", "cpu"),
                    HBENCH_RUN_DIR=log.run_dir, HBENCH_RUN_ID=log.run_id, HBENCH_TOOL_LLM_API_BASE=v1,
                    HBENCH_TOOL_LLM_MODELS=f"openai/{a.model}",
                    HBENCH_TOOL_LLM_TEMPERATURE=a.tool_temperature, HBENCH_TOOL_LLM_TOP_P=a.tool_top_p,
                    HBENCH_TOOL_LLM_SEED=a.tool_seed, HBENCH_TOOL_LLM_TOP_LOGPROBS=a.tool_top_logprobs or "default",
                    HBENCH_BDIKIT_CACHE=a.bdikit_cache, HBENCH_BDIKIT_SHARED=a.bdikit_shared,
                    PYTHONPATH=os.pathsep.join([str(REPO)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
    env.pop("BDIKIT_CACHE", None)  # mcp_logged sets it per run
    if a.hashseed == "random":
        env.pop("PYTHONHASHSEED", None)
    else:
        env["PYTHONHASHSEED"] = a.hashseed
    return env


async def call_tool(a, log, path: Path) -> dict:
    """Start the MCP server, make the one tool call, return what came back."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=sys.executable, args=["-s", "-m", "hbench.runlog.mcp_logged", "--llm",
                                                                 f"openai/{a.model}"],
                                   env=server_env(a, log), cwd=str(REPO))
    args = tool_args(a, path)
    out = {"args": args}
    errlog = open(log.run_dir / "mcp_server.stderr.log", "x", encoding="utf-8")
    t0 = time.perf_counter()
    try:
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), timeout=300)
                out["mcp_startup_s"] = round(time.perf_counter() - t0, 3)
                start = log.emit("note", kind="tool_request", tool=a.tool, args=args, args_sha256=sha256_json(args))
                t1 = time.perf_counter()
                res = await asyncio.wait_for(session.call_tool(a.tool, args), timeout=a.call_timeout)
                texts = [getattr(c, "text", None) for c in (res.content or [])]
                rows = None
                structured = getattr(res, "structuredContent", None)
                if isinstance(structured, dict) and isinstance(structured.get("result"), list):
                    rows = structured["result"]
                elif len(texts) == 1 and texts[0] is not None:
                    try:
                        parsed = json.loads(texts[0])
                        rows = parsed if isinstance(parsed, list) else None
                    except json.JSONDecodeError:
                        rows = None
                elif texts and all(t is not None for t in texts):
                    try:
                        rows = [json.loads(t) for t in texts]
                    except json.JSONDecodeError:
                        rows = None
                out.update(is_error=bool(res.isError), call_s=round(time.perf_counter() - t1, 3), rows=rows,
                           error_text=(texts[0] if res.isError and texts else None))
                log.emit("tool_call", side="client", tool=a.tool, args=args, args_sha256=sha256_json(args),
                         parent_id=start, is_error=bool(res.isError), duration_s=out["call_s"],
                         result_rows=None if rows is None else len(rows),
                         result_sha256=None if rows is None else sha256_json(rows),
                         error=(out["error_text"] or "")[:4000] if res.isError else None)
    finally:
        errlog.close()
        out["wall_s"] = round(time.perf_counter() - t0, 3)
    return out


def main(argv=None) -> Path:
    a = parse_args(argv)
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    for k in [k for k in os.environ if any(m in k.upper() for m in SECRET_MARKERS)]:
        del os.environ[k]
    if not a.allow_other_clients:
        others = other_ollama_clients()
        if others:
            raise SystemExit("other Ollama clients are running (the engine audit would fail):\n  " + "\n  ".join(others))
    data = Data(a.data_root) if a.data_root else Data()
    root = Path(a.raw_dir) if a.raw_dir else raw_root()
    path, staged = stage(data, a.study, root, a.row_order)
    cond = build_condition(a, staged)
    t0 = time.perf_counter()
    log = start_run(root, "e2", cond, task={"study": a.study, "kind": "sm", "tool": a.tool, "input_path": str(path),
                                            "input": staged},
                    models=[] if a.no_lease else [a.model], data=data, lease=not a.no_lease, audit=not a.no_lease,
                    ollama_base=a.ollama_base,
                    llm={"tool_llm": {"model": f"openai/{a.model}", "api_base": a.ollama_base.rstrip("/") + "/v1",
                                      "temperature": a.tool_temperature, "top_p": a.tool_top_p, "seed": a.tool_seed,
                                      "top_logprobs": a.tool_top_logprobs or None, "matcher": MATCHER}})
    status, out = "ok", {}
    try:
        out = asyncio.run(call_tool(a, log, path))
        log.write_file("result.json", json.dumps({"args": out.get("args"), "is_error": out.get("is_error"),
                                                  "rows": out.get("rows"), "error_text": out.get("error_text")},
                                                 ensure_ascii=False, indent=1, default=str))
        if out.get("is_error") or out.get("rows") is None:
            status = "error"
    except BaseException as e:
        status = "error"
        log.emit("error", kind="driver_failed", message=f"{type(e).__name__}: {e}")
        raise
    finally:
        log.close(status=status, tool=a.tool, result_rows=None if out.get("rows") is None else len(out["rows"]),
                  is_error=out.get("is_error"), mcp_startup_s=out.get("mcp_startup_s"), call_s=out.get("call_s"),
                  wall_s=round(time.perf_counter() - t0, 3))
    print(log.run_dir)
    if status != "ok":
        raise SystemExit(f"the tool call failed: {out.get('error_text') or 'no rows returned'}")
    return log.run_dir


if __name__ == "__main__":
    main()
