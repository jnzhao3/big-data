"""BDI-Kit MCP over stdio with matcher generations supplied by a Codex controller.

Each original matcher completion publishes matcher_requests/<id>.json, then waits for
matcher_responses/<id>.json. The controller publishes replies by atomic rename. Both
directories live under the run directory. Only the completion transport changes.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from hbench.llm.record import record_llm_call
from hbench.runlog import mcp_logged
from hbench.runlog.writer import BlobStore, RunLog, read_events, sha256_json


def restore_state(server, prior_run: Path, log: RunLog) -> None:
    """Restore the saved mapping before a separate E7-G3 intervention."""
    import pandas as pd
    from hbench.adapters.bdikit_agent import last_snapshot, SM_COLS, VM_COLS

    snapshot = last_snapshot(read_events(prior_run))
    if snapshot is None:
        raise ValueError(f"No matching state to restore from {prior_run.name}")
    store = BlobStore(prior_run.parent / "_blobs")
    for field, cols in [("schema_matching_results", SM_COLS), ("value_matching_results", VM_COLS)]:
        if snapshot[field] is None:
            continue
        frame = pd.DataFrame(store.get(snapshot[field]), columns=cols)
        if sha256_json(mcp_logged.df_records(frame)) != snapshot[f"{field}_sha256"]:
            raise ValueError(f"Cannot exactly restore {field} for {prior_run.name}")
        setattr(server, field, frame)
    cache = prior_run / "bdikit_cache/runs"
    if cache.is_dir():
        shutil.copytree(cache, log.run_dir / "bdikit_cache/runs", dirs_exist_ok=True)
    log.emit("note", kind="restored_state", source_run=prior_run.name, source_span=snapshot["span_id"])
    mcp_logged.emit_snapshot(log, server, parent_id=None, server_seq=0)


def bind_inputs(server, logical: str, physical: Path) -> None:
    """Restrict BDI-Kit's dataset arguments while retaining the original MCP tool schemas."""
    for tool in server._tool_manager.list_tools():
        original = tool.fn

        @functools.wraps(original)
        async def bound(*args, _original=original, _name=tool.name, **kwargs):
            if _name == "materialize_mapping":
                raise ValueError("The task does not allow materializing data.")
            if "source_dataset_path" in kwargs:
                if kwargs["source_dataset_path"] != logical:
                    raise ValueError("Use the source dataset path given in the task.")
                kwargs["source_dataset_path"] = str(physical)
            if kwargs.get("target_dataset_path", "gdc") != "gdc":
                raise ValueError("Use the GDC target specified in the task.")
            if "dataset_path" in kwargs and kwargs["dataset_path"] != "gdc":
                if kwargs["dataset_path"] != logical:
                    raise ValueError("Only the source dataset and the GDC target are available.")
                kwargs["dataset_path"] = str(physical)
            return await _original(*args, **kwargs)

        tool.fn = bound


def install_provider(log: RunLog, model_name: str, timeout: float) -> None:
    import litellm
    import litellm.main as lm
    from hbench.runlog.litellm_cb import CALLER, PARENT_SPAN

    requests = log.run_dir / "matcher_requests"
    responses = log.run_dir / "matcher_responses"
    for path in (requests, responses):
        path.mkdir(exist_ok=True)

    def completion(model, messages, **parameters):
        if model != model_name:
            raise ValueError(f"Unexpected matcher model {model!r}, expected {model_name!r}")
        # BDI-Kit's value matcher sometimes forwards top_k. Record requested sampler
        # settings separately from effective decoding, which the hosted runtime owns.
        unknown = set(parameters) - {"temperature", "top_p", "top_k", "seed", "logprobs", "top_logprobs"}
        if unknown:
            raise ValueError(f"Matcher requested unsupported parameters: {sorted(unknown)}")
        request_id = uuid.uuid4().hex
        request = {"id": request_id, "model": model, "messages": messages, "parameters": parameters}
        pending = requests / f"{request_id}.tmp"
        reply_path = responses / f"{request_id}.json"
        started = time.monotonic()
        reply, content, error = None, None, None
        current_tool = mcp_logged.CURRENT.get()
        if current_tool is not None:
            current_tool["llm_calls"] += 1
        try:
            pending.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
            pending.replace(requests / f"{request_id}.json")
            while not reply_path.exists():
                if time.monotonic() - started >= timeout:
                    raise TimeoutError(f"Timed out waiting for matcher response {request_id}")
                time.sleep(0.1)
            reply = json.loads(reply_path.read_text(encoding="utf-8"))
            if reply.get("id") != request_id:
                raise ValueError(f"Mismatched matcher response id for {request_id}")
            if "error" in reply:
                raise RuntimeError(f"Matcher controller failed: {reply['error']}")
            content = reply["content"]
            if not isinstance(content, str):
                raise TypeError("A matcher completion must contain a text string")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed = time.monotonic() - started
            if current_tool is not None:
                current_tool["llm_s"] += elapsed
            record_llm_call(
                log, caller=CALLER.get() or "tool", parent_id=PARENT_SPAN.get(),
                transport="codex_mailbox", endpoint=None, api_base=None, model=model,
                request=request, response=reply, latency_s=round(elapsed, 3), error=error,
                cloud_call=True, matcher_request_id=request_id,
                normalized={
                    "decoding": {}, "engine": {"path_class": "unknown"},
                    "output": {"text": content, "tool_calls": None} if error is None else None,
                    "token_logprobs": None,
                    "unavailable": {
                        "token_logprobs": "not exposed by the controller",
                        "sampler": "provider managed", "engine_audit": "provider managed",
                    },
                },
            )

    async def acompletion(*args, **kwargs):
        return await asyncio.to_thread(completion, *args, **kwargs)

    # BDI-Kit and Magneto bind completion at import time. Install before loading either.
    litellm.completion = lm.completion = completion
    litellm.acompletion = lm.acompletion = acompletion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source-path", required=True, help="absolute source path as given in the task")
    parser.add_argument("--read-source-from", type=Path, help="physical CSV backing the task's source path")
    parser.add_argument("--restore-from", type=Path, help="G3 continuation from a prior run's final tool state")
    parser.add_argument("--cache-mode", choices=("run", "off"), default="run")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per matcher generation")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not Path(args.source_path).is_absolute():
        parser.error("--source-path must be absolute")
    source = (args.read_source_from or Path(args.source_path)).resolve(strict=True)
    if not source.is_file():
        parser.error("source must be a regular CSV file")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    run_dir = args.run_dir.resolve(strict=True)
    rpc_fd = mcp_logged.claim_stdout()
    for key in list(os.environ):
        if any(word in key.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")):
            del os.environ[key]
    os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP="True", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.setdefault("BDIKIT_DEVICE", "cpu")
    shared = Path(os.environ.get("HBENCH_BDIKIT_SHARED") or Path.home() / ".cache/bdikit")
    config = {"run_dir": run_dir, "cache_shared": shared, "cache_mode": args.cache_mode}
    log = RunLog.attach(run_dir, proc="mcp")
    status = "error"
    try:
        from hbench.runlog.header import env_info, package_info, python_info

        log.emit("run_header", role="mcp_server", argv=sys.argv[1:], llm=args.model,
                 tool_llm={"model": args.model, "transport": "codex_mailbox"},
                 input={"path": args.source_path, "read_from": str(source), "sha256": source_hash},
                 bdikit_cache=mcp_logged.setup_cache(config), python=python_info(),
                 packages=package_info(), env=env_info())
        install_provider(log, args.model, args.timeout)
        import anyio
        import bdikit.api as api
        import bdikit.download as download
        from bdikit import mcp_server

        models_dir = mcp_logged.pin_models_dir(download, shared)
        mcp_logged.patch_cache(api, args.cache_mode)
        server = mcp_server.server
        server.kwargs = {"llm": args.model}
        bind_inputs(server, args.source_path, source)
        if args.restore_from is not None:
            restore_state(server, args.restore_from, log)
        names = mcp_logged.wrap_tools(server, log)
        log.emit("note", kind="mcp_ready", tools=names, models_dir=models_dir)
        anyio.run(mcp_logged.serve, server, rpc_fd)
        status = "ok"
    except BaseException as exc:
        log.emit("error", kind="mcp_server_failed", message=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        log.close(status=status, tool_llm_calls=log.counts.get("llm_call", 0))


if __name__ == "__main__":
    main()
