"""Run a fresh Codex agent and Codex-powered BDI-Kit matchers on the historical GDC tasks."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO), str(REPO / "experiments/e3_agent")]
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_openai_messages, messages_to_dict
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from hbench.cli import cmd_score
from hbench.data import Data
from hbench.design import make_condition, condition_slug
from hbench.llm.record import record_llm_call
from hbench.predictions import validate, write_predictions
from hbench.runlog.header import collect_run_header
from hbench.runlog.langchain_cb import AgentStepLogger, non_ascii_share, text_json_tool_call
from hbench.runlog.writer import RunLog, read_events, sha256_json
from hbench.studies import STUDIES
from hbench.adapters.bdikit_agent import predictions_from_run
from run_agent import (apply_prompt_variant, chatbot_prompt, clean_env, drop_block_ids, has_final_table,
                       permute_rows, renumber_tool_call_ids, server_tool_timing, summarize_timing)
from codex_backend import is_context_limit
from tasks import FOLLOWUP, TASK_VERSION, TASKS, VM_MODE, task_text

UNAVAILABLE = {"token_logprobs": "not exposed by Codex CLI", "sampler": "provider managed",
               "engine_audit": "hosted engine internals unavailable"}

SCHEMA_REVIEW_TOOLS = {"get_available_schema_matching_algorithms", "match_schema",
                       "rank_schema_matches", "preview_domain"}


def compact_domain_previews(history):
    """Keep large domain dictionaries in the MCP log and send representative values to the reviewer."""
    for message in history:
        if message.get("role") != "tool" or message.get("name") != "preview_domain":
            continue
        blocks = message.get("content")
        if not isinstance(blocks, list) or len(json.dumps(blocks, ensure_ascii=False)) < 16000:
            continue
        count = len(blocks)
        n = min(count, 24)
        examples = []
        description = ""
        for i in range(n):
            block = blocks[i * (count - 1) // max(1, n - 1)]
            raw = block.get("text", "") if isinstance(block, dict) else str(block)
            try:
                row = json.loads(raw)
            except ValueError:
                row = None
            if isinstance(row, dict) and "value_name" in row:
                examples.append(str(row["value_name"])[:240])
                description = description or str(row.get("attribute_description") or "")[:480]
            else:
                examples.append(raw[:240])
        message["content"] = json.dumps({"domain_rows": count, "sample_values": examples,
                                         "attribute_description": description}, ensure_ascii=False)


class HostedAgent(BaseChatModel):
    model_name: str
    run_log: object
    compact_previews: bool = False
    caller: str = "agent"

    @property
    def _llm_type(self):
        return "codex-cli"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, *, tools=None, **kwargs):
        from codex_backend import generate

        history = convert_to_openai_messages(messages, text_format="block")
        # Preserve BDI-Kit's multi-block tool output but keep simple text messages simple.
        for m in history:
            c = m.get("content")
            if isinstance(c, list) and len(c) == 1 and c[0].get("type") == "text":
                m["content"] = c[0]["text"]
        history, _ = drop_block_ids(history)
        history, _ = renumber_tool_call_ids(history)
        if self.compact_previews:
            compact_domain_previews(history)
        request = {"model": self.model_name, "messages": history, "tools": tools}
        t0 = time.monotonic()
        msg, meta, err = None, {}, None
        try:
            msg, meta = generate(history, model=self.model_name, tools=tools)
            calls = [{"id": t["id"], "name": t["function"]["name"],
                      "args": json.loads(t["function"]["arguments"])} for t in msg.get("tool_calls", [])]
            ai = AIMessage(content=msg.get("content") or "", tool_calls=calls, response_metadata=meta)
            return ChatResult(generations=[ChatGeneration(message=ai)])
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record_llm_call(self.run_log, caller=self.caller, transport="codex_cli", endpoint=None, api_base=None,
                            model=self.model_name, request=request, response={"message": msg, "metadata": meta},
                            latency_s=round(time.monotonic()-t0, 3), error=err,
                            step=self.run_log.counts.get("llm_call", 0) + 1, cloud_call=True,
                            normalized={"decoding": {}, "engine": {"path_class": "unknown"},
                                        "output": None if msg is None else {"text": msg.get("content"),
                                                                            "tool_calls": [{"name": c["function"]["name"],
                                            "arguments": json.loads(c["function"]["arguments"]), "id": c["id"]}
                                            for c in msg.get("tool_calls", [])]},
                                        "token_logprobs": None, "unavailable": UNAVAILABLE})


async def match_requests(log, model):
    from codex_backend import generate

    req_dir = log.run_dir / "matcher_requests"
    replies = log.run_dir / "matcher_responses"
    async def answer(req_file):
        req = json.loads(req_file.read_text())
        try:
            if req["model"] != model:
                raise ValueError(f"Unexpected model {req['model']}")
            message, metadata = await asyncio.to_thread(generate, req["messages"], model=model)
            result = {"id": req["id"], "content": message["content"], "metadata": metadata}
        except Exception as e:
            result = {"id": req["id"], "error": f"{type(e).__name__}: {e}"}
        path = replies / req_file.name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False))
        tmp.replace(path)
    while True:
        for f in sorted(req_dir.glob("*.json")):
            if not (replies / f.name).exists():
                await answer(f)
        await asyncio.sleep(0.1)


async def episode(a, log, src, prompt, task, timing):
    env = clean_env(os.environ, PYTHONHASHSEED=a.hashseed, BDIKIT_DEVICE="cpu", HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1", LITELLM_LOCAL_MODEL_COST_MAP="True")
    if a.hashseed == "random":
        env.pop("PYTHONHASHSEED", None)
    server_args = ["-Bs", str(HERE / "matcher_server.py"), "--run-dir", str(log.run_dir), "--model", a.model,
                   "--source-path", str(src), "--read-source-from", str(a.physical_source),
                   "--cache-mode", "off" if a.task == "magneto" else "run"]
    if getattr(a, "restore_from", None):
        server_args.extend(["--restore-from", str(a.restore_from)])
    params = StdioServerParameters(command=sys.executable, args=server_args, env=env, cwd=str(REPO))
    t0 = time.monotonic()
    handler = AgentStepLogger(log)
    out = {"steps": handler.steps, "client_tools": handler.tools, "turns": [], "followups": 0,
           "messages": [], "outcome": None, "final_text": ""}
    broker = asyncio.create_task(match_requests(log, a.model))
    try:
        with (log.run_dir / "mcp_server.stderr.log").open("x") as stderr:
            async with stdio_client(params, errlog=stderr) as (reader, writer), ClientSession(reader, writer) as session:
                await asyncio.wait_for(session.initialize(), 300)
                tools = await load_mcp_tools(session)
                timing["mcp_startup_s"] = round(time.monotonic()-t0, 3)
                log.emit("note", kind="tools_loaded", tools=[t.name for t in tools],
                         tools_schema=log.blobs.put([t.model_dump(mode="json") for t in (await session.list_tools()).tools]))
                if a.task == "magneto":
                    from standalone import standalone
                    records, info = await standalone(session, log, src, a.study, top_k=a.top_k, columns=a.columns)
                    out.update(outcome="tool_result", standalone_records=records, adapter_info=info)
                    return out
                if getattr(a, "workflow", None) == "writeback_v1" and a.task in ("vm_pairs", "sm_vm"):
                    from guarded_vm import review_values
                    return await review_values(a, log, session, tools, prompt, task, handler, out)
                saved_schema = getattr(a, "schema_finalization", None) == "saved"
                if saved_schema:
                    tools = [tool for tool in tools if tool.name in SCHEMA_REVIEW_TOOLS]
                graph = create_react_agent(HostedAgent(model_name=a.model, run_log=log,
                                                       compact_previews=saved_schema), tools,
                                           prompt=prompt, checkpointer=InMemorySaver())
                config = {"configurable": {"thread_id": "1"}, "recursion_limit": 25, "callbacks": [handler]}
                for turn in range(1 if getattr(a, "restore_from", None) else 3):
                    handler.turn = turn
                    message = task if turn == 0 else FOLLOWUP
                    log.emit("note", kind="user_turn", turn=turn, text=message)
                    t = time.monotonic()
                    end = "answered"
                    try:
                        inputs = [*getattr(a, "resume_messages", []), message] if turn == 0 else message
                        await asyncio.wait_for(graph.ainvoke({"messages": inputs}, config), getattr(a, "turn_timeout", 10800))
                    except GraphRecursionError:
                        end = "recursion_limit"
                    except asyncio.TimeoutError:
                        end = "turn_timeout"
                    except Exception as exc:
                        end = "context_limit" if is_context_limit(exc) else "agent_error"
                        log.emit("error", kind=end, message=repr(exc))
                    history = (await graph.aget_state(config)).values.get("messages", [])
                    last = next((m for m in reversed(history) if isinstance(m, AIMessage)), None)
                    text = last.content if last and isinstance(last.content, str) else ""
                    info = {"turn": turn, "user": message, "end": end, "wall_s": round(time.monotonic()-t, 3),
                            "final_table": has_final_table(text), "asked_question": "?" in text[-300:],
                            "text_json_tool_call": text_json_tool_call(text) is not None and not (last and last.tool_calls),
                            "non_ascii_share": non_ascii_share(text), "n_messages": len(history), "last_text": text,
                            "last_reasoning_chars": None}
                    log.emit("note", kind="turn_end", **info)
                    out["turns"].append(info)
                    out.update(final_text=text if end in ("answered", "recursion_limit") else "",
                               messages=messages_to_dict(history), followups=turn)
                    if end in ("agent_error", "turn_timeout", "context_limit"):
                        out["outcome"] = end
                        break
                    if saved_schema:
                        if end != "answered":
                            raise RuntimeError(f"Schema review ended before a write plan was submitted: {end}")
                        from saved_result import PlanError, finalize, repair_messages

                        try:
                            final, audit = await finalize(session, log, a.physical_source, text)
                        except PlanError as error:
                            repair = HostedAgent(model_name=a.model, run_log=log, caller="write_plan_repair")
                            retry_messages = repair_messages(log, a.physical_source, text, error)
                            corrected = await repair.ainvoke(retry_messages)
                            final, audit = await finalize(session, log, a.physical_source, corrected.content)
                        log.emit("note", kind="saved_table_rendered", artifact="writeback.json")
                        out.update(outcome="final_table", final_text=final, raw_text=text)
                        break
                    if info["final_table"]:
                        out["outcome"] = "final_table"
                        break
                if not out["outcome"]:
                    out["outcome"] = "recursion_limit" if end == "recursion_limit" else "no_final_table"
                return out
    finally:
        broker.cancel()
        try:
            await broker
        except asyncio.CancelledError:
            pass
        timing["agent_wall_s"] = round(time.monotonic()-t0, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--task", choices=(*TASKS, "magneto"), required=True)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--model", default="gpt-6.2-sol")
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--turn-timeout", type=float, default=10800)
    parser.add_argument("--prompt-variant", choices=["verbatim", "no_json_format"], default="verbatim")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, help="Historical staged task directory; defaults to e3 or e2")
    parser.add_argument("--row-order", type=int)
    parser.add_argument("--columns-json", help="Ordered original E2/M6 list of source column names")
    parser.add_argument("--hashseed", choices=("0", "random"), default="0")
    parser.add_argument("--case-id", help="Coordinator case identifier; never sent to the agent")
    parser.add_argument("--workflow", choices=("writeback_v1", "historical"),
                        help="Persist the agent's changes and render its matches from the MCP snapshot.")
    parser.add_argument("--schema-finalization", choices=("saved", "historical"),
                        help="Schema matching defaults to writeback and rendering from saved state. "
                             "Historical benchmark queues preserve the original reply protocol.")
    a = parser.parse_args()
    if a.workflow == "writeback_v1" and a.task not in ("sm", "vm_pairs", "sm_vm"):
        parser.error("writeback_v1 applies to stateful SM/VM agent tasks")
    if a.workflow is not None and a.task == "sm":
        schema_mode = "saved" if a.workflow == "writeback_v1" else "historical"
        if a.schema_finalization is not None and a.schema_finalization != schema_mode:
            parser.error("--workflow and --schema-finalization disagree")
        a.schema_finalization = schema_mode
    if a.schema_finalization == "saved" and a.task != "sm":
        parser.error("saved schema finalization requires --task sm")
    if a.schema_finalization is None and a.task == "sm":
        # An already-running historical coordinator may predate the explicit CLI switch.
        state = a.output.parent / "state.json"
        case = json.loads(state.read_text()).get("case", {}) if a.case_id and state.is_file() else {}
        historical = case.get("id") == a.case_id and bool(case.get("historical_case"))
        a.schema_finalization = "historical" if historical else "saved"
    if a.turn_timeout <= 0:
        parser.error("--turn-timeout must be positive")
    if a.top_k is not None and (a.task != "magneto" or a.top_k < 1):
        parser.error("--top-k requires --task magneto and a positive integer")
    if a.task == "vm_pairs" and a.study != "clark":
        parser.error("the original oracle task defines attribute pairs only for Clark")
    a.columns = json.loads(a.columns_json) if a.columns_json else None
    if a.columns is not None and (a.task != "magneto" or not isinstance(a.columns, list) or
                                  not a.columns or not all(isinstance(c, str) for c in a.columns)):
        parser.error("--columns-json requires --task magneto and a nonempty list of column names")
    data = Data()
    staged = Path.home() / "hbench_raw/_inputs"
    if a.task == "magneto":
        src = (a.input_root or staged / "e2") / f"{a.study}.rows-{a.row_order if a.row_order is not None else 'none'}.csv"
    else:
        src = (a.input_root or staged / "e3") / (a.study + ".csv")
    src = src.resolve()
    raw = data.source_path(a.study).read_bytes()
    expected = raw if a.row_order is None else permute_rows(raw, a.row_order)
    digest = hashlib.sha256(expected).hexdigest()
    cols_sha = hashlib.sha256(json.dumps(a.columns, ensure_ascii=False).encode()).hexdigest() if a.columns else None
    system, _, chatbot_sha = chatbot_prompt()
    system = apply_prompt_variant(system, a.prompt_variant)
    task = task_text(a.task, str(src), a.study) if a.task != "magneto" else ""
    if a.schema_finalization == "saved":
        from saved_result import REVIEW_INSTRUCTIONS
        system += "\n\n" + REVIEW_INSTRUCTIONS
        task = task.removesuffix("Finish with the final matches table.") + (
            "Finish the review by submitting the complete JSON write plan described in the system "
            "instructions. The workflow will apply it and produce the final table from saved state.")
    cond = make_condition(method={"name": "magneto" if a.task == "magneto" else "bdikit_agent",
                                  "task": a.task, "top_k": a.top_k, "prompt_variant": a.prompt_variant, "turn_timeout": a.turn_timeout,
                                  "prompt_id": TASK_VERSION}, model={"name": a.model,"tool_llm": a.model},
                          decoding={"temperature": None, "seed": None, "top_p": None},
                          engine={"transport": "codex_cli", "protocol": "natural", "bdikit_cache": "off" if a.task == "magneto" else "run",
                                  "pythonhashseed": a.hashseed, "sampler_control": "provider_managed"},
                          data={"study": a.study, "input_sha256": digest, "row_order": a.row_order,
                                "columns": a.columns, "columns_sha256": cols_sha}, replicate=a.replicate, block=a.case_id)
    if a.schema_finalization == "saved":
        cond["method"]["schema_finalization"] = "saved_v1"
    if a.workflow == "writeback_v1" or a.schema_finalization == "saved":
        cond["method"]["workflow"] = "writeback_v1"
    if a.workflow == "writeback_v1" and a.task in ("vm_pairs", "sm_vm"):
        from guarded_vm import REVIEW_INSTRUCTIONS
        system += "\n\n" + REVIEW_INSTRUCTIONS
        task = task.split("Finish with the final")[0] + "Submit your verified update list as described above."
    started = time.monotonic()
    timing = {"t0_unix": time.time()}
    log = RunLog.create(a.output.resolve(), "codex", condition_slug(cond), a.study)
    print(log.run_dir, flush=True)
    log.condition = cond
    status, outcome, scores, out = "error", "driver_failed", [], {}
    try:
        # The model sees the historical path; reads always use the hashed, private copy.
        a.physical_source = log.run_dir / "source.csv"
        with a.physical_source.open("xb") as source_copy:
            source_copy.write(expected)
        header = collect_run_header("codex", cond, {"study": a.study, "task": a.task, "prompt_id": TASK_VERSION,
                                    "input_path": str(src), "input": {"input_sha256": digest}, "followup": FOLLOWUP},
                                    llm={"agent_model": a.model if task else None, "tool_llm": {"model": a.model}},
                                    prompts={"system": system, "task": task, "followup": FOLLOWUP}, data=data)
        log.emit("run_header", **header, chatbot_py_sha256=chatbot_sha, effective_decoding={}, unavailable=UNAVAILABLE)
        out = asyncio.run(episode(a, log, src, system, task, timing))
        if "standalone_records" in out:
            records, info = out["standalone_records"], out["adapter_info"]
        else:
            records, info = predictions_from_run(log.run_dir, a.study)
        errors, warnings = validate(records)
        if errors:
            raise ValueError(errors)
        pred = write_predictions(log.run_dir / "predictions.jsonl", records)
        log.emit("prediction_batch", path=pred.name, n=len(records), sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),
                 warnings=warnings, **info)
        if task:
            if cond["method"].get("workflow") == "writeback_v1":
                log.write_file("claims_raw.md", out.get("raw_text") or "")
            log.write_file("claims.md", out["final_text"])
            log.emit("note", kind="claims", path="claims.md", text=out["final_text"])
            log.write_file("transcript.json", json.dumps({"messages": out["messages"], "turns": out["turns"]}, indent=1))
        timing["total_wall_s"] = round(time.monotonic()-started, 3)
        log.write_file("timing.json", json.dumps(summarize_timing(timing, out, server_tool_timing(log.run_dir)), indent=1))
        cmd_score(argparse.Namespace(root=str(data.root), predictions=str(pred), out_dir=str(log.run_dir),
                                    gt="gdc-sm", also=[], vm_mode=VM_MODE.get(a.task, "end_to_end"), force=False))
        scores = json.loads((log.run_dir / "scores.gdc-sm.json").read_text())["summaries"]
        for score in scores:
            log.emit("score", gt=score["gt"], summary=score)
        outcome = out["outcome"]
        failures = [e["error"] for e in read_events(log.run_dir) if e["type"] == "llm_call" and e.get("error")]
        if failures and not (outcome == "context_limit" and all(is_context_limit(e) for e in failures)):
            raise RuntimeError("A model request failed; inspect run events before analysis.")
        if outcome in ("agent_error", "turn_timeout"):
            raise RuntimeError(f"Episode ended with {outcome}; partial outputs retained.")
        status = "ok"
    except BaseException as e:
        log.emit("error", kind="driver_failed", message=repr(e))
        raise
    finally:
        log.close(status=status, outcome=outcome, followups=out.get("followups"),
                  n_agent_steps=len(out.get("steps", [])), wall_s=round(time.monotonic()-started, 3),
                  scores=[{k: s.get(k) for k in ("kind","gt","top1_correct","n_annotated")} for s in scores])


if __name__ == "__main__":
    main()
