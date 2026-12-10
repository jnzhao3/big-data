"""Close a value-matching episode with verified native writes and a saved-state table."""
from __future__ import annotations

import asyncio
import json
import time
from langchain_core.messages import AIMessage, messages_to_dict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent

from codex_backend import is_context_limit
from writeback import persist, render_rows, saved_rows, snapshot

REVIEW_INSTRUCTIONS = """
Before reviewing values, initialize the requested matching task with the BDI-Kit tools.
For end-to-end matching, apply schema corrections using update_schema_matching before
matching the corresponding categorical values. Use the real saved schema. For an
oracle task, use only the given source and target attribute pairs.
Complete your review by returning exactly one JSON object with schema_updates and
value_updates arrays. Include every intended correction that still needs writing.
For schema updates supply source_attribute, target_attribute and similarity.
For value updates supply source_attribute, target_attribute, source_value,
target_value and similarity. Use exact existing keys and valid GDC targets. Specify
a numeric similarity from 0 to 1. An empty array confirms the saved items need no
further edits. The driver performs the native tool writes on your behalf, checks
their saved values, and displays the resulting tables directly from BDI-Kit.
""".strip()


def parse_edits(text):
    text = text.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("\n```"):
        text = text.split("\n", 1)[1].rsplit("\n", 1)[0]
    return json.loads(text)


async def review_values(a, log, session, tools, prompt, task_msg, handler, out):
    from run import HostedAgent
    from tasks import VM_PAIRS

    reviewer = HostedAgent(model_name=a.model, run_log=log, compact_previews=True)
    graph = create_react_agent(reviewer, tools, prompt=prompt, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "1"}, "recursion_limit": 25, "callbacks": [handler]}
    history, text, proposals, attempts = [], "", [], []
    end = "no_final_table"
    # Follow-up count and turn limits match the original E3 driver.
    for turn in range(3):
        handler.turn = turn
        message = task_msg if turn == 0 else "Continue the requested matching workflow and finish with your write plan."
        log.emit("note", kind="user_turn", turn=turn, text=message)
        t0 = time.monotonic()
        try:
            await asyncio.wait_for(graph.ainvoke({"messages": message}, config), a.turn_timeout)
            end = "answered"
        except GraphRecursionError:
            end = "recursion_limit"
        except asyncio.TimeoutError:
            end = "turn_timeout"
        except Exception as exc:
            end = "context_limit" if is_context_limit(exc) else "agent_error"
            log.emit("error", kind=end, message=repr(exc))
        history = (await graph.aget_state(config)).values.get("messages", [])
        last = next((m for m in reversed(history) if isinstance(m, AIMessage)), None)
        text = last.content if end == "answered" and last and isinstance(last.content, str) else ""
        out["turns"].append({"turn": turn, "user": message, "end": end, "last_text": text,
                             "final_table": False, "wall_s": round(time.monotonic()-t0, 3)})
        log.emit("note", kind="turn_end", **out["turns"][-1])
        out["followups"] = turn
        if end != "recursion_limit":
            break
    out.update(messages=messages_to_dict(history), raw_text=text)
    saved = snapshot(log)
    initialized = bool(saved["span_id"] and saved["value"]) and (a.task != "sm_vm" or bool(saved["schema"]))
    if a.task == "vm_pairs" and initialized:
        actual = {(r["source_attribute"], r["target_attribute"]) for r in saved["value"]}
        initialized = actual == set(VM_PAIRS[a.study])
    if end == "answered" and initialized:
        for attempt in range(2):
            try:
                plan = parse_edits(text)
            except ValueError as e:
                audit = {"ok": False, "errors": [str(e)], "operations": [], "counts": {}}
            else:
                proposals.append(plan)
                audit = await persist(session, log, a.task, plan)
            attempts.append(audit)
            if audit["ok"]:
                end = "final_table"
                break
            end = "writeback_incomplete"
            if attempt == 0:
                # This generation receives the persisted mapping and pending intent only.
                repair = HostedAgent(model_name=a.model, run_log=log, caller="write_plan_repair")
                payload = {"saved_state": snapshot(log), "submitted_plan": text, "validation": audit}
                reply = await repair.ainvoke([{"role": "system", "content": REVIEW_INSTRUCTIONS},
                                              {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
                text = reply.content
    elif end == "answered":
        end = "writeback_incomplete"
    final = snapshot(log)
    log.write_file("write_plan.json", json.dumps(proposals, ensure_ascii=False, indent=1))
    display = saved_rows(log, a.task)
    log.write_file("saved_result.json", json.dumps(display, ensure_ascii=False, indent=1))
    log.write_file("writeback.json", json.dumps({"ok": end == "final_table", "outcome": end,
                   "attempts": attempts, "initial_snapshot": saved["span_id"], "final_snapshot": final["span_id"],
                   "required_state_initialized": initialized, "final_llm_calls": 0}, ensure_ascii=False, indent=1))
    out.update(outcome=end, final_text=render_rows(display))
    log.emit("note", kind="saved_table_rendered", artifact="writeback.json", status=end)
    return out
