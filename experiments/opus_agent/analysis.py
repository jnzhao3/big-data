"""Offline checks and reports for the Opus runs. Only `probe` calls the model. Entry point: opus.py <command>.

  probe            isolation, wire and overhead probes of claude_backend           -> probes/
  check-pilot      verify and compare the Clark write-back pilot                   -> writeback_v1/pilot_clark/
  estimate         Phase 2 machine time, tokens and cost from Codex's call records -> writeback_v1/pilot_clark/
  attribution      paired_column_attribution.csv (--validate-codex rebuilds the Codex file cell for cell)
  initial-magneto  k=2 first pass from each primary run's first match_schema      -> writeback_v1/e2_k2_agent_initial*.csv
  verify-all       verify.py / verify_writeback.py / verify_saved_table.py on every run, plus call-log checks
  report           Codex-format summary tables and READMEs (writeback_v1/ and the historical root)
  compare          three-model per-column tables, runs inventory, prompt identity and headline numbers
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosted  # noqa: E402

hosted.setup_paths()
from hbench.data import Data  # noqa: E402
from hbench.normalize import NONE, canon_target_col  # noqa: E402
from hbench.runlog.writer import BlobStore, is_blob_ref, read_events  # noqa: E402

P = hosted.OPUS
ROOT, RAW, DOCS, CODEX = P.root, hosted.RAW, hosted.DOCS, hosted.CODEX_ROOT
WB, HIST, E1, E7 = ROOT / "writeback_v1", ROOT / "batch", ROOT / "e1", ROOT / "e7"
CODEX_PILOT = DOCS / "clark_writeback_2026-11-19/codex-bdikit_agent_gpt_6.2_sol_r1-clark-20261119T141819Z-f2d9"
QWEN_CLARK_NEW = RAW / "qwenwb-bdikit_agent_qwen3.8_27b_bdikit_nb1024_T0.0_s1_r1-clark-20261119T143526Z-8fac"
DATA = Data()


# ------------------------------------------------------------------------------------------------ shared helpers

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=1, default=str) + "\n")


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_text(path, stream.getvalue())


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def canon(value):
    target = canon_target_col(value)
    return "NONE" if target is NONE else target


def right(study, col, pred):
    return pred not in (None, "", "NONE") and canon(pred) in DATA.sm_gold(study).get(col, ())


def rename(row, old="codex", new=P.exp):
    return {k.replace(old, new): v for k, v in row.items()}


def call_log(run):
    path = Path(run) / P.call_log
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


def summarize_calls(rows):
    ok = [r for r in rows if r.get("ok")]
    util = [((r.get("rate_limit") or {}).get("unifiedWindows") or {}).get("seven_day", {}).get("utilization")
            for r in sorted(ok, key=lambda r: r["ts"])]
    util = [u for u in util if u is not None]
    keys = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")
    return {"calls": len(rows), "accepted": len(ok), "rejected_or_failed": len(rows) - len(ok),
            "failures": [r.get("error") for r in rows if not r.get("ok")],
            "usage": {k: sum(r["usage"][k] for r in ok) for k in keys},
            "input_tokens_total": sum(r["input_tokens_total"] for r in ok),
            "thinking_tokens": sum(r.get("thinking_tokens") or 0 for r in ok),
            "api_equivalent_cost_usd": round(sum(r.get("total_cost_usd") or 0 for r in ok), 4),
            "fence_stripped": sum(bool(r.get("fence_stripped")) for r in ok),
            "prose_repairs": sum(r.get("format_repair") == "prose" for r in ok),
            "api_retries": sum(r.get("api_retries") or 0 for r in ok),
            "models_observed": sorted({m for r in ok for m in r["models_observed"]}),
            "seven_day_utilization_first_last": [util[0], util[-1]] if util else None,
            "call_wall_s": round(sum(r.get("elapsed_seconds") or 0 for r in rows), 1)}


def state(batch_dir, case_id):
    path = batch_dir / "cases" / case_id / "state.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def state_run(batch_dir, case_id):
    s = state(batch_dir, case_id)
    return Path(s["run_dir"]) if s.get("status") in ("complete", "partial") and s.get("run_dir") else None


def cohort():
    import batch
    return batch.queue(RAW)


class Run:
    """Read-only view of one run folder (events, snapshots, server tool calls, saved state, claims)."""

    def __init__(self, path):
        self.dir = Path(path)
        self.events = read_events(self.dir)
        self.blobs = BlobStore(self.dir.parent / "_blobs")
        self.snaps = {e["span_id"]: e for e in self.events if e["type"] == "state_snapshot" and e["proc"] == "mcp"}
        self.calls = [e for e in self.events if e["type"] == "tool_call" and e.get("side") == "server"]
        end = next((e for e in reversed(self.events) if e["proc"] == "driver" and e["type"] == "run_end"), {})
        self.outcome = end.get("outcome", end.get("status"))
        self.wall_s = end.get("wall_s")

    def value(self, v):
        return self.blobs.get(v) if is_blob_ref(v) else v

    @cache
    def snapshot(self, span):
        return {r["source_attribute"]: canon(r.get("target_attribute"))
                for r in self.blobs.get(self.snaps[span]["schema_matching_results"])}

    @cache
    def initial(self):
        for e in self.calls:
            if e["tool"] == "match_schema" and not (e.get("error") or e.get("is_error")):
                rows = self.value(e["result"])
                if isinstance(rows, list) and rows:
                    return {r["source_attribute"]: canon(r.get("target_attribute")) for r in rows}
        return {}

    @cache
    def saved(self):
        return predictions_top1(self.dir)

    @cache
    def ranks(self):
        out = {}
        for e in self.calls:
            if e["tool"] != "rank_schema_matches" or e.get("error") or e.get("is_error"):
                continue
            rows = self.value(e["result"])
            for r in rows if isinstance(rows, list) else []:
                entry = out.setdefault(r["source_attribute"], {"spans": [], "targets": set()})
                if e["span_id"] not in entry["spans"]:
                    entry["spans"].append(e["span_id"])
                entry["targets"].add(canon(r.get("target_attribute")))
        return out

    @cache
    def claims(self, study):
        """Final-table claims resolved to source columns with E7's tested parser ({} without a final table)."""
        path = self.dir / "claims.md"
        if not path.is_file() or self.outcome != "final_table":
            return {}
        e7lib = _e7lib()
        sources, valid, out = DATA.source_columns(study), e7lib.valid_targets(), {}
        for head, rows, _ in e7lib.parse_tables(path.read_text(encoding="utf-8")):
            if e7lib.table_kind(head) != "schema":
                continue
            roles = e7lib.header_roles(head)
            si, ti = roles["src_attr"], roles["tgt_attr"]
            for row in rows:
                col = e7lib.resolve_source(row[si], sources)[0] if max(si, ti) < len(row) else None
                if col and col not in out:
                    kind, value = e7lib.target_claim(row[ti], valid)
                    out[col] = "NONE" if kind == "none" else "|".join(sorted(value)) if kind == "set" else value
        return out


def _e7lib():
    if str(hosted.E7_DIR) not in sys.path:
        sys.path.insert(0, str(hosted.E7_DIR))
    import e7lib
    return e7lib


def predictions_top1(run):
    run = Path(run)
    path = run / "predictions.jsonl"
    if not path.is_file():  # standalone Qwen Magneto runs keep only result.json (ranked rows)
        best = {}
        for i, r in enumerate(json.loads((run / "result.json").read_text())["rows"]):
            key = (-(r.get("similarity") or 0.0), i)
            if r["source_attribute"] not in best or key < best[r["source_attribute"]][0]:
                best[r["source_attribute"]] = (key, canon(r.get("target_attribute")))
        return {k: v[1] for k, v in best.items()}
    out = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line) if line.strip() else {}
        if rec.get("kind") == "sm":
            out[rec["source_column"]] = canon((rec.get("targets") or [None])[0])
    return out


# ------------------------------------------------------------------------------------------------ probe

class _Relay(BaseHTTPRequestHandler):
    """Verification-only relay: records /v1/messages request bodies (never headers), forwards them unchanged."""
    bodies = []

    def log_message(self, *args):
        pass

    def _relay(self):
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else b""
        if self.path.startswith("/v1/messages") and body:
            self.bodies.append(json.loads(body))
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in {"host", "content-length", "connection", "accept-encoding"}}
        conn = http.client.HTTPSConnection("api.anthropic.com", 443, timeout=600)
        conn.request(self.command, self.path, body=body or None, headers={**headers, "accept-encoding": "identity"})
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


def _redact(body, payload):
    body = json.loads(json.dumps(body))
    body["metadata"] = {k: "<redacted>" for k in body.get("metadata") or {}}
    for message in body.get("messages", []):
        for block in message["content"] if isinstance(message.get("content"), list) else []:
            text = block.get("text")
            if text == payload:
                block["text"] = {"payload_block": True, "sha256": sha(text), "bytes": len(text.encode())}
            elif isinstance(text, str):
                block["text"] = re.sub(r"(# userEmail\n).*?(\n\n\s*Claude Code attached)",
                                       r"\1<redacted account email sentence>\2", text, flags=re.S)
    for block in body.get("system", []):
        block.update(chars=len(block.get("text", "")), sha256=sha(block.get("text", "")))
    return body


def _raw_call(backend, payload, tools=None, system=None, env=None):
    cmd = backend.command(backend.DEFAULT_MODEL, tools)
    if system is not None:
        cmd[cmd.index("--system-prompt") + 1] = system
    backend.check_cwd()
    proc = subprocess.run(cmd, cwd=backend.CWD, input=payload, capture_output=True, text=True, encoding="utf-8",
                          env=env or backend.child_env(), timeout=backend.TIMEOUT_S, check=False)
    return backend._parse(proc, payload, backend.DEFAULT_MODEL, tools, 0.0)


def probe(argv):
    backend = P.backend
    blobs = BlobStore(CODEX_PILOT.parent / "_blobs")
    first = lambda events, pred: next(e for e in events if pred(e))  # noqa: E731
    agent = first(read_events(CODEX_PILOT), lambda e: e["type"] == "llm_call" and e["caller"] == "agent")
    matcher = first([json.loads(x) for x in open(CODEX_PILOT / "events.mcp.jsonl")], lambda e: e["type"] == "llm_call")
    agent_req, matcher_req = blobs.get(agent["request_raw"]), blobs.get(matcher["request_raw"])
    tiny = [{"role": "user", "content": "Reply with the single word: ok"}]
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Relay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {**backend.child_env(), "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{server.server_address[1]}"}
    wire = []
    try:
        for messages, tools in ((tiny, None), (agent_req["messages"], agent_req["tools"])):
            payload, before = backend.payload_for(messages, tools), len(_Relay.bodies)
            message, info = _raw_call(backend, payload, tools, env=env)
            bodies = _Relay.bodies[before:]
            wire.append({"tools": bool(tools), "n_api_requests": len(bodies), "reply": message, "usage": info["usage"],
                         "isolation": info["isolation"], "request_body_redacted": _redact(bodies[0], payload)})
    finally:
        server.shutdown()
    envelope = lambda c: json.dumps({"messages": [{"role": "user", "content": c}]}, separators=(",", ":"))  # noqa
    pad = " ok" * 399
    overhead = {}
    for name, system, content in (("S1_protocol_ok", backend.PROTOCOL, "ok"),
                                  ("S2_protocol_ok_plus_399x_ok", backend.PROTOCOL, "ok" + pad),
                                  ("S3_dot_ok", ".", "ok")):
        _, info = _raw_call(backend, envelope(content), system=system)
        overhead[name] = {"usage": info["usage"], "input_tokens_total": info["input_tokens_total"],
                          "total_cost_usd": info["total_cost_usd"], "rate_limit": info["rate_limit"]}
    t1, t2, t3 = (overhead[k]["input_tokens_total"] for k in overhead)
    real = {}
    for name, req, reply in (("agent_first_request", agent_req, blobs.get(agent["response_raw"])["message"]),
                             ("matcher_first_request", matcher_req, blobs.get(matcher["response_raw"])["content"])):
        message, info = backend.generate(req["messages"], tools=req.get("tools"))
        real[name] = {"opus_reply": message, "codex_reply": reply, "opus_usage": info["usage"],
                      "opus_input_tokens_total": info["input_tokens_total"], "total_cost_usd": info["total_cost_usd"]}
    write_json(ROOT / "probes/isolation_probes.json", {
        "cli": backend.cli_version(backend.binary()), "child_env_keys": sorted(backend.child_env()),
        "argv_without_prompt": [a for a in backend.command(backend.DEFAULT_MODEL, None) if a != backend.PROTOCOL],
        "cwd": str(backend.CWD), "protocol_sha256": sha(backend.PROTOCOL),
        "response_format_sha256": sha(backend.RESPONSE_FORMAT),
        "wire": [{k: v for k, v in w.items() if k != "request_body_redacted"} for w in wire], "overhead": overhead,
        "overhead_derived": {"added_chars_S2_minus_S1": len(pad), "added_tokens_S2_minus_S1": t2 - t1,
                             "protocol_tokens_estimate": t1 - t3 + 1, "fixed_input_tokens_with_protocol": t1,
                             "fixed_input_tokens_with_dot_system": t3}, "real_requests": real})
    write_json(ROOT / "probes/wire_request_structure.json", [w["request_body_redacted"] for w in wire])
    print(json.dumps({"wire": [(w["tools"], w["n_api_requests"]) for w in wire], "fixed_tokens": t3 - 14}))


# ------------------------------------------------------------------------------------------------ pilot check

def _rank_summary(run, gold):
    ranked, top_k, previewed = {}, [], set()
    for e in run.calls:
        if e.get("error"):
            continue
        args = run.value(e["args"])
        if isinstance(args, str):
            args = json.loads(args) if args.strip().startswith("{") else {}
        if e["tool"] == "rank_schema_matches":
            top_k.append(args.get("top_k"))
            by_src = defaultdict(list)
            for r in run.value(e["result"]) or []:
                by_src[r["source_attribute"]].append(r)
            for src, rows in by_src.items():
                targets = [r["target_attribute"] for r in sorted(rows, key=lambda r: -r["similarity"])]
                pos = next((i + 1 for i, t in enumerate(targets) if canon(t) in gold.get(src, ())), None)
                ranked[src] = {"n": len(targets), "gold_rank": pos}
        elif e["tool"] == "preview_domain" and args.get("dataset_path") != "gdc":
            previewed.add(args.get("attribute"))
    updates = sum(e["tool"] == "update_schema_matching" and not e.get("error") for e in run.calls)
    return ranked, top_k, previewed, updates


def check_pilot(argv):
    from verify import verify
    from verify_saved_table import verify_saved_table
    from verify_writeback import verify_writeback
    from initial_magneto import lookup
    from hbench.score_sm import score_sm
    hosted.install_batch(P)
    run_dir = Path(argv[0]) if argv else state_run(WB / "batch", "e4-n1-clark-z1")
    qwen_old = RAW / next(c for c in cohort() if c["id"] == "e4-n1-clark-z1")["reference"]
    out, study = WB / "pilot_clark", "clark"
    gold = DATA.sm_gold(study)
    checks = {"verify": verify(run_dir), "verify_writeback": verify_writeback(run_dir),
              "verify_saved_table": verify_saved_table(run_dir)}
    for name, result in checks.items():
        write_json(out / f"{name}.json", result)
    runs = {"opus": run_dir, "codex": CODEX_PILOT, "qwen_new": QWEN_CLARK_NEW, "qwen_old": qwen_old}
    views = {k: Run(v) for k, v in runs.items()}
    prompts = {k: lookup(runs[k], "match_schema", study) for k in ("opus", "codex", "qwen_new")}
    rows, summary = [], {}
    for col in DATA.source_columns(study):
        g = gold.get(col, set())
        row = {"source_column": col, "annotated": bool(g), "gold": "|".join(sorted(g))}
        for name, view in views.items():
            ranked = _rank_summary(view, gold)[0].get(col)
            row.update({f"{name}_initial": view.initial().get(col, ""), f"{name}_saved": view.saved().get(col, ""),
                        f"{name}_ranked": ranked is not None,
                        f"{name}_gold_rank_in_candidates": (ranked or {}).get("gold_rank") or ""})
            for stage in ("initial", "saved"):
                row[f"{name}_{stage}_correct"] = right(study, col, row[f"{name}_{stage}"]) if g else None
        hashes = {k: [p["hash"] for p in prompts[k][1].get(col, [])] for k in prompts}
        row.update(opus_reranker_prompt_sha256=(hashes["opus"] or [""])[-1],
                   codex_reranker_prompt_sha256=(hashes["codex"] or [""])[-1],
                   reranker_prompt_identical_opus_codex=bool(hashes["opus"]) and hashes["opus"] == hashes["codex"],
                   reranker_prompt_identical_opus_qwen=bool(hashes["opus"]) and hashes["opus"] == hashes["qwen_new"])
        rows.append(row)
    write_csv(out / "clark_per_column.csv", rows)
    header = lambda r: next(e for e in read_events(r) if e["proc"] == "driver" and e["type"] == "run_header")  # noqa
    first_req = lambda r: Run(r).blobs.get(next(e for e in read_events(r) if e["type"] == "llm_call"  # noqa: E731
                                                and e.get("caller") == "agent")["response_raw"])["metadata"]["request_sha256"]
    h_opus, h_codex = header(run_dir), header(CODEX_PILOT)
    for name, view in views.items():
        ranked, top_k, previewed, updates = _rank_summary(view, gold)
        summary[name] = {"initial_correct": sum(bool(r[f"{name}_initial_correct"]) for r in rows),
                         "saved_correct": sum(bool(r[f"{name}_saved_correct"]) for r in rows),
                         "annotated": len(gold), "n_updates": updates, "server_tool_calls": len(view.calls),
                         "ranked_columns": sorted(ranked), "rank_top_k_args": top_k,
                         "previewed_source_columns": sorted(previewed)}
    first_pass = {}
    for name, (event, _, recs) in prompts.items():
        frame, _ = score_sm(recs, DATA, study, "gdc-sm")
        first_pass[name] = {"first_pass_correct": int(frame[frame.annotated].correct.sum()),
                            "reranker_calls": event["llm_calls"], "tool_span": event["span_id"]}
    summary.update({
        "opus_run": str(run_dir), "checks_valid": {k: v.get("format_valid", v.get("valid")) for k, v in checks.items()},
        "check_errors": {k: v.get("errors") for k, v in checks.items()},
        "prompt_hashes_equal": {k: h_opus["prompts"].get(k) == h_codex["prompts"].get(k) for k in h_opus["prompts"]},
        "first_agent_request_sha256": {"opus": first_req(run_dir), "codex": first_req(CODEX_PILOT)},
        "first_match_schema": first_pass,
        "reranker_prompt_columns_identical_opus_codex": sum(r["reranker_prompt_identical_opus_codex"] for r in rows),
        "reranker_prompt_columns_identical_opus_qwen": sum(r["reranker_prompt_identical_opus_qwen"] for r in rows),
        "timing": {k: json.loads((run_dir / "timing.json").read_text()).get(k) for k in ("total_wall_s", "agent_wall_s")},
        "claude_calls": summarize_calls(call_log(run_dir)),
        "saved_differs_from_codex": [r["source_column"] for r in rows if r["opus_saved"] != r["codex_saved"]]})
    write_json(out / "clark_summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("checks_valid", "first_agent_request_sha256", "first_match_schema")}))


# ------------------------------------------------------------------------------------------------ estimate

def estimate(argv):
    """Opus input = fixed CLI overhead + k x (Codex input - Codex's 6,272-token prefix), k measured on identical
    requests in the Clark pilot (agent requests 1.46 / overhead 794; tool-less 0.78 / 685); output x1.19; latency
    x0.66; tool compute unchanged; cost without cache reuse ($8/M input writes, $20/M output). Upper bound."""
    wb = CODEX / "writeback_v1/batch"
    skipped = set(json.loads((wb / "scope_decision.json").read_text())["skipped_e2_case_ids"])

    def runs(batch_dir, keep):
        found = []
        for f in sorted((batch_dir / "cases").glob("*/state.json")):
            s = json.loads(f.read_text())
            if s.get("status") == "complete" and s.get("run_dir") and keep(s["case"]):
                found.append(Path(s["run_dir"]))
        return found

    vm_e2e = ("E4/stage2/clark:VZ1", "E3/published/27b_verbatim_smvm", "E3/published/27b_dropline_1h")
    parts = {"P1 write-back SM agent runs (9 left)": [r for r in runs(wb, lambda c: "primary" in c["groups"])
                                                    if r.resolve() != CODEX_PILOT.resolve()],
             "P2 M6 standalone k=10 (10)": runs(wb, lambda c: "m6" in c["groups"]),
             "P3 E2 standalone kept (13)": runs(wb, lambda c: "e2" in c["groups"] and c["id"] not in skipped),
             "P4 Clark oracle VM + 2 end-to-end (3)": runs(wb, lambda c: c["historical_case"] in vm_e2e),
             "P5a historical flow (9 + E2 match-t0)": runs(CODEX / "batch", lambda c: True),
             "P5b E7 follow-ups (Codex count)": sorted((CODEX / "e7/interventions").glob("*/runs/codex_e7-*")),
             "P6 E1 direct + tool loops": [p for p in sorted((CODEX / "e1/raw").glob("codex_e1-*")) if "satpathy" not in p.name]}
    table = []
    for name, run_dirs in parts.items():
        t = Counter()
        for run in run_dirs:
            blobs, timing = BlobStore(run.parent / "_blobs"), run / "timing.json"
            llm_s = 0.0
            for e in read_events(run):
                if e["type"] != "llm_call" or e.get("error"):
                    continue
                usage = (blobs.get(e["response_raw"]).get("metadata") or {}).get("usage") or {}
                cin, cout = usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
                agent = bool((blobs.get(e["request_raw"]) or {}).get("tools"))
                k, over = (1.46, 794) if agent else (0.78, 685)
                t.update(calls=1, codex_in=cin, codex_out=cout, opus_in=over + k * max(0, cin - 6272), opus_out=1.19 * cout)
                llm_s += e.get("latency_s") or 0
            wall = json.loads(timing.read_text()).get("total_wall_s") if timing.is_file() else None
            wall = wall if wall is not None else llm_s
            t.update(codex_wall_s=wall, opus_wall_s=wall - llm_s + 0.66 * llm_s)
        table.append({"part": name, "runs": len(run_dirs), "codex_calls": t["calls"],
                      "codex_wall_h": round(t["codex_wall_s"] / 3600, 2), "codex_input_M": round(t["codex_in"] / 1e6, 2),
                      "codex_output_k": round(t["codex_out"] / 1e3, 1), "opus_input_M_est": round(t["opus_in"] / 1e6, 2),
                      "opus_output_k_est": round(t["opus_out"] / 1e3, 1),
                      "opus_wall_h_est_jobs1": round(t["opus_wall_s"] / 3600, 2),
                      "opus_cost_usd_est": round(t["opus_in"] * 8e-6 + t["opus_out"] * 20e-6, 1)})
    total = {k: round(sum(r[k] for r in table), 2) for k in table[0] if k != "part"}
    write_json(WB / "pilot_clark/queue_estimate.json", {"model": estimate.__doc__, "parts": table, "total": total})
    for r in table + [{"part": "total", **total}]:
        print(" | ".join(str(v) for v in r.values()))


# ------------------------------------------------------------------------------------------------ attribution

ATTRIBUTION_FIELDS = [
    "study", "column", "gold", "q_initial", "c_initial", "q_saved", "c_saved", "c_before_commit", "q_claim",
    "q_claim_score", "old_c_saved", "old_c_claim", "old_c_claim_score", "old_c_saved_score", "q_run", "c_run",
    "old_c_run", "c_pre_span", "q_initial_ok", "c_initial_ok", "q_saved_ok", "c_saved_ok", "c_before_commit_ok",
    "q_ranked", "q_rank_returned_final", "q_rank_spans", "c_ranked", "c_rank_returned_final", "c_rank_spans",
    "c_k10", "q_k10", "c_k10_ok", "q_k10_ok", "q_outcome"]


def attribution_fields(letter):
    return [f"{letter}{f[1:]}" if f.startswith("c_") else f"old_{letter}{f[5:]}" if f.startswith("old_c_") else f
            for f in ATTRIBUTION_FIELDS]


def attribution_rows(letter, wb_batch, old_batch):
    """One row per annotated column; field meanings in README (c_ = hosted model, q_ = Qwen, old_ = historical flow)."""
    cases = cohort()
    primary = {c["settings"]["study"]: c for c in cases if "primary" in c["groups"]}
    m6 = {c["settings"]["study"]: c for c in cases if "m6" in c["groups"]}
    rows = []
    for study, case in primary.items():
        gold, q = DATA.sm_gold(study), Run(RAW / case["reference"])
        h_dir, old_dir = state_run(wb_batch, case["id"]), state_run(old_batch, case["id"])
        h, old = Run(h_dir) if h_dir else None, Run(old_dir) if old_dir else None
        pre = json.loads((h_dir / "writeback.json").read_text()).get("initial_snapshot") \
            if h_dir and (h_dir / "writeback.json").is_file() else None
        m6_dir = state_run(wb_batch, m6[study]["id"])
        v = {"q_init": q.initial(), "q_saved": q.saved(), "q_claims": q.claims(study), "q_ranks": q.ranks(),
             "h_init": h.initial() if h else {}, "h_saved": h.saved() if h else {},
             "h_pre": h.snapshot(pre) if h and pre else {}, "h_ranks": h.ranks() if h else {},
             "h_k10": predictions_top1(m6_dir) if m6_dir else {}, "q_k10": predictions_top1(RAW / m6[study]["reference"]),
             "old_saved": old.saved() if old else {}, "old_claims": old.claims(study) if old else {}}
        L = letter
        for col in (c for c in DATA.source_columns(study) if c in gold):
            qc, oc = v["q_claims"].get(col), v["old_claims"].get(col)
            r = {"study": study, "column": col, "gold": "|".join(sorted(gold[col])),
                 "q_initial": v["q_init"].get(col, ""), f"{L}_initial": v["h_init"].get(col, ""),
                 "q_saved": v["q_saved"].get(col, ""), f"{L}_saved": v["h_saved"].get(col, ""),
                 f"{L}_before_commit": v["h_pre"].get(col, ""), "q_claim": "" if qc in (None, "NONE") else qc,
                 "q_claim_score": "" if qc is None else right(study, col, qc),
                 f"old_{L}_saved": v["old_saved"].get(col, ""), f"old_{L}_claim": "" if oc in (None, "NONE") else oc,
                 f"old_{L}_claim_score": "" if oc is None else right(study, col, oc),
                 f"old_{L}_saved_score": right(study, col, v["old_saved"].get(col)) if old else "",
                 "q_run": q.dir.name, f"{L}_run": h.dir.name if h else "", f"old_{L}_run": old.dir.name if old else "",
                 f"{L}_pre_span": pre or "", f"{L}_before_commit_ok": int(right(study, col, v["h_pre"].get(col))),
                 f"{L}_k10": v["h_k10"].get(col, ""), "q_k10": v["q_k10"].get(col, ""),
                 f"{L}_k10_ok": int(right(study, col, v["h_k10"].get(col))),
                 "q_k10_ok": int(right(study, col, v["q_k10"].get(col))), "q_outcome": q.outcome}
            for who, init, saved, ranks in (("q", v["q_init"], v["q_saved"], v["q_ranks"]),
                                            (L, v["h_init"], v["h_saved"], v["h_ranks"])):
                entry = ranks.get(col)
                r.update({f"{who}_initial_ok": int(right(study, col, init.get(col))),
                          f"{who}_saved_ok": int(right(study, col, saved.get(col))), f"{who}_ranked": entry is not None,
                          f"{who}_rank_returned_final": entry is not None and saved.get(col) in entry["targets"],
                          f"{who}_rank_spans": ";".join(entry["spans"]) if entry else ""})
            rows.append(r)
    return rows


def attribution(argv):
    if "--validate-codex" in argv:
        rows = {(r["study"], r["column"]): r for r in attribution_rows("c", CODEX / "writeback_v1/batch", CODEX / "batch")}
        original = read_csv(CODEX / "writeback_v1/paired_column_attribution.csv")
        diffs = [(o["study"], o["column"], k, o[k], str(rows[o["study"], o["column"]].get(k, "")))
                 for o in original for k in ATTRIBUTION_FIELDS if str(rows[o["study"], o["column"]].get(k, "")) != o[k]]
        print(json.dumps({"rows": len(original), "cells": len(original) * len(ATTRIBUTION_FIELDS),
                          "cell_differences": len(diffs), "examples": diffs[:10]}, ensure_ascii=False))
        raise SystemExit(1 if diffs else 0)
    hosted.install_batch(P)
    rows = attribution_rows("o", WB / "batch", HIST)
    write_csv(WB / "paired_column_attribution.csv", rows, attribution_fields("o"))
    print(json.dumps({"rows": len(rows)}))


# ------------------------------------------------------------------------------------------------ k=2 first pass

def initial_magneto(argv):
    hosted.install_batch(P)
    import initial_magneto as im

    def locate(case, base):
        s = im.hosted_state(base, case)
        dirs = [Path(s["run_dir"])] if s.get("run_dir") else sorted((base / "cases" / case["id"] / "runs").glob(f"{P.exp}-*"))
        return dirs[-1] if dirs else None

    im.locate = locate
    studies, items = im.build((WB / "batch").resolve(), RAW.resolve())
    studies, items = [rename(r) for r in studies], [rename(r) for r in items]
    write_csv(WB / "e2_k2_agent_initial.csv", studies)
    write_csv(WB / "e2_k2_agent_initial_items.csv", items)
    done = [s for s in studies if s["status"] == "verified_initial_tool_result"]
    print(json.dumps({"studies": len(done), "annotated": sum(s["covered_annotated"] for s in done),
                      f"{P.exp}_k2": sum(s[f"{P.exp}_initial_top1_correct"] for s in done),
                      "identical_qwen_prompt_columns": sum(s["identical_qwen_prompt_columns"] for s in done),
                      "matched_source_columns": sum(s["matched_source_columns"] for s in done)}))


# ------------------------------------------------------------------------------------------------ verify all

def _run_dirs_e1_e7():
    e1 = sorted((E1 / "raw").glob(f"{P.exp}_e1-*")) if (E1 / "raw").is_dir() else []
    e7 = sorted(E7.glob(f"interventions/*/runs/{P.exp}_e7-*")) if E7.is_dir() else []
    return e1, e7


def _end(run):
    return next((e for e in reversed(read_events(run)) if e["type"] == "run_end"), {})


def verify_all(argv):
    """Every run folder with its role: accepted (the batch's registered run, or the latest ok E1/E7 run),
    superseded_attempt (a failed attempt that a later run replaced) or in_progress. Validity is judged on accepted
    runs; rejected calls are counted over all attempts."""
    from verify import verify
    from verify_saved_table import verify_saved_table
    from verify_writeback import verify_writeback
    only = Path(argv[argv.index("--batch") + 1]).resolve() if "--batch" in argv else None
    replicate = int(argv[argv.index("--replicate") + 1]) if "--replicate" in argv else None
    hosted.install_batch(P, replicate=replicate)
    rows = []
    for flow, batch_dir in ((("writeback_v1", only),) if only else (("writeback_v1", WB / "batch"), ("historical", HIST))):
        for f in sorted((batch_dir / "cases").glob("*/state.json")) if batch_dir.is_dir() else []:
            s, case_dir = json.loads(f.read_text()), f.parent
            task, accepted = s["case"]["settings"]["task"], Path(s["run_dir"]).resolve() if s.get("run_dir") else None
            runs = sorted(p.parent.resolve() for p in case_dir.glob("runs/*/events.driver.jsonl"))
            for run in sorted(set(runs) | ({accepted} if accepted else set())):  # imported runs live elsewhere
                end = _end(run)
                role = "accepted" if run == accepted and s.get("status") in ("complete", "partial") else \
                    "in_progress" if not end else "superseded_attempt"
                row = {"flow": flow, "case": s["case"]["id"], "task": task, "role": role, "status": end.get("status"),
                       "outcome": end.get("outcome"), "run": short(run), "imported_from": s.get("imported_from") or ""}
                if role == "accepted":
                    v = verify(run)
                    row.update(verify=v["format_valid"], verify_errors=";".join(map(str, v["errors"])))
                    if flow == "writeback_v1" and task != "magneto" and end.get("outcome") == "final_table":
                        row["verify_writeback"] = verify_writeback(run)["valid"]
                        if task == "sm":
                            row["verify_saved_table"] = verify_saved_table(run)["valid"]
                c = summarize_calls(call_log(run))
                row.update(calls=c["calls"], failed_calls=c["rejected_or_failed"], prose_repairs=c["prose_repairs"],
                           models=";".join(c["models_observed"]), cost_usd=c["api_equivalent_cost_usd"])
                rows.append(row)
    e1_runs, e7_runs = _run_dirs_e1_e7() if not only else ([], [])
    latest = {}
    for run in e1_runs + e7_runs:
        cond, end = read_events(run)[0]["condition"], _end(run)
        key = (run.parent.parent.name, cond.get("block")) if run in e7_runs else (
            cond["data"]["study"], cond["method"].get("mode", "loop"), cond["data"].get("column"), cond["replicate"])
        if end.get("status") == "ok":
            latest[key] = run
    for flow, runs in (("e1", e1_runs), ("e7", e7_runs)):
        for run in runs:
            end, c = _end(run), summarize_calls(call_log(run))
            role = "accepted" if run in latest.values() else "in_progress" if not end else "superseded_attempt"
            rows.append({"flow": flow, "case": run.parent.parent.name if flow == "e7" else run.name.split("-")[1],
                         "task": flow, "role": role, "status": end.get("status"), "outcome": end.get("outcome"),
                         "run": short(run), "verify": None if role != "accepted" else (
                             flow != "e1" or (run / "verified.json").is_file()),
                         "calls": c["calls"], "failed_calls": c["rejected_or_failed"], "prose_repairs": c["prose_repairs"],
                         "models": ";".join(c["models_observed"]), "cost_usd": c["api_equivalent_cost_usd"]})
    accepted = [r for r in rows if r["role"] == "accepted"]
    summary = {"runs": len(rows), "accepted": len(accepted),
               "superseded_attempts": sum(r["role"] == "superseded_attempt" for r in rows),
               "in_progress": sum(r["role"] == "in_progress" for r in rows),
               "all_accepted_valid": all(r.get(k) is not False for r in accepted
                                         for k in ("verify", "verify_writeback", "verify_saved_table")),
               "rejected_calls_all_attempts": sum(r["failed_calls"] for r in rows),
               "prose_repairs": sum(r["prose_repairs"] for r in rows),
               "models": sorted({m for r in rows for m in r["models"].split(";") if m}),
               "by_flow": {f: dict(Counter(r["role"] for r in rows if r["flow"] == f)) for f in ("writeback_v1",
                                                                                                "historical", "e1", "e7")}}
    out = only.parent / "verification" if only else ROOT / "verification"
    write_csv(out / "verify_all.csv", rows)
    write_json(out / "verify_all.json", summary)
    print(json.dumps(summary))


# ------------------------------------------------------------------------------------------------ compare

MODELS = ("qwen", "codex", P.exp)
PREFIX = {"qwen": "q", "codex": "c", P.exp: P.exp[0]}
QWEN_M6 = DOCS / "e6_analysis_2026-11-16/out_m6/m6_columns.csv"
QWEN_E2 = DOCS / "e2_analysis_2026-11-15/e2results/out/e2_magneto_columns.csv"


def reranker_prompts(run, tool):
    """{source column: [(sha256 of the reranker messages, [candidate targets in prompt order]), ...]} for the first
    successful server call of `tool` (Magneto reranker requests are children of that call's start span)."""
    if str(DOCS / "e2_analysis_2026-11-15") not in sys.path:
        sys.path.insert(0, str(DOCS / "e2_analysis_2026-11-15"))
    from extract_magneto import parse_prompt
    from hbench.runlog.writer import sha256_json
    r = Run(run)
    event = next((e for e in r.calls if e["tool"] == tool and not (e.get("error") or e.get("is_error"))), None)
    out = defaultdict(list)
    for e in r.events if event else []:
        if e["type"] == "llm_call" and e.get("parent_id") == event["start_span"] and not e.get("error"):
            messages = [r.blobs.get(m) for m in e["messages"]]
            col, _, candidates = parse_prompt(messages[-1]["content"])
            out[col].append((sha256_json(messages), [c for c, _ in candidates]))
    return out


def short(path):
    if path is None:
        return ""
    path = Path(path)
    return str(path.relative_to(DOCS)) if path.is_relative_to(DOCS) else "~/" + str(path.relative_to(Path.home()))


def _sources(study, case_ids):
    """Run folders per model and condition for one study (None where the condition does not exist)."""
    primary, m6 = case_ids
    return {
        "qwen": {"agent": RAW / primary["reference"], "writeback": QWEN_CLARK_NEW if study == "clark" else None,
                 "historical": RAW / primary["reference"], "m6": RAW / m6["reference"]},
        "codex": {"agent": state_run(CODEX / "writeback_v1/batch", primary["id"]),
                  "writeback": state_run(CODEX / "writeback_v1/batch", primary["id"]),
                  "historical": state_run(CODEX / "batch", primary["id"]),
                  "m6": state_run(CODEX / "writeback_v1/batch", m6["id"])},
        P.exp: {"agent": state_run(WB / "batch", primary["id"]), "writeback": state_run(WB / "batch", primary["id"]),
                "historical": state_run(HIST, primary["id"]), "m6": state_run(WB / "batch", m6["id"])}}


def compare(argv):
    hosted.install_batch(P)
    cases = cohort()
    primary = {c["settings"]["study"]: c for c in cases if "primary" in c["groups"]}
    m6 = {c["settings"]["study"]: c for c in cases if "m6" in c["groups"]}
    qwen_m6 = {(r["study"], r["source_column"]): r for r in read_csv(QWEN_M6)}
    qwen_e2 = {(r["study"], r["source_column"]): r for r in read_csv(QWEN_E2) if r["model"] == "qwen3.8-27b-bdikit-nb1024"}
    long, wide, k2_identity, m6_identity, checks = [], [], [], [], []
    for study in primary:
        gold, src = DATA.sm_gold(study), _sources(study, (primary[study], m6[study]))
        views = {m: {k: Run(v) if v else None for k, v in s.items()} for m, s in src.items()}
        first = {m: reranker_prompts(src[m]["agent"], "match_schema") if src[m]["agent"] else {} for m in MODELS}
        k10 = {m: reranker_prompts(src[m]["m6"], "rank_schema_matches") if src[m]["m6"] else {} for m in MODELS}
        init = {m: views[m]["agent"].initial() if views[m]["agent"] else {} for m in MODELS}
        top10 = {m: predictions_top1(src[m]["m6"]) if src[m]["m6"] else {} for m in MODELS}
        for col in DATA.source_columns(study):
            hashes = {m: [h for h, _ in first[m].get(col, [])] for m in MODELS}
            k2_identity.append({"study": study, "source_column": col, "annotated": col in gold,
                                **{f"{m}_sha256": (hashes[m] or [""])[-1] for m in MODELS},
                                **{f"{m}_retries_consistent": len(set(hashes[m])) <= 1 for m in MODELS},
                                "opus_eq_codex": bool(hashes[P.exp]) and set(hashes[P.exp]) == set(hashes["codex"]),
                                "opus_eq_qwen": bool(hashes[P.exp]) and set(hashes[P.exp]) == set(hashes["qwen"]),
                                "codex_eq_qwen": bool(hashes["codex"]) and set(hashes["codex"]) == set(hashes["qwen"])})
            if col not in gold:
                continue
            w = {"study": study, "column": col, "gold": "|".join(sorted(gold[col]))}
            m6_hash = {m: [h for h, _ in k10[m].get(col, [])] for m in MODELS}
            m6_identity.append({"study": study, "source_column": col,
                                **{f"{m}_sha256": (m6_hash[m] or [""])[-1] for m in MODELS},
                                "opus_eq_codex": bool(m6_hash[P.exp]) and set(m6_hash[P.exp]) == set(m6_hash["codex"]),
                                "opus_eq_qwen": bool(m6_hash[P.exp]) and set(m6_hash[P.exp]) == set(m6_hash["qwen"]),
                                "codex_eq_qwen": bool(m6_hash["codex"]) and set(m6_hash["codex"]) == set(m6_hash["qwen"])})
            for m in MODELS:
                q = PREFIX[m]
                cands = (k10[m].get(col) or [(None, [])])[-1][1]
                rank = next((i + 1 for i, t in enumerate(cands) if canon(t) in gold[col]), 0) if cands else ""
                hist = views[m]["historical"]
                claims = hist.claims(study) if hist else {}
                conds = {
                    "first_pass_k2": (init[m].get(col), src[m]["agent"], (hashes[m] or [""])[-1], "", "ok" if init[m] else "not_run"),
                    "m6_k10": (top10[m].get(col), src[m]["m6"], (m6_hash[m] or [""])[-1], rank, "ok" if src[m]["m6"] else "not_run"),
                    "agent_saved_writeback": (views[m]["writeback"].saved().get(col) if views[m]["writeback"] else None,
                                              src[m]["writeback"], "", "",
                                              views[m]["writeback"].outcome if views[m]["writeback"] else "not_run"),
                    "agent_saved_historical": (hist.saved().get(col) if hist else None, src[m]["historical"], "", "",
                                               hist.outcome if hist else "not_run"),
                    "agent_claimed_historical": (claims.get(col) if hist else None, src[m]["historical"], "", "",
                                                 ("no_final_table" if not claims else "ok") if hist else "not_run")}
                for cond, (pred, run, prompt, gold_rank, status) in conds.items():
                    long.append({"study": study, "source_column": col, "gold": w["gold"], "model": m, "condition": cond,
                                 "prediction": pred or "", "correct": "" if pred is None else right(study, col, pred),
                                 "gold_rank_in_10": gold_rank if cond == "m6_k10" else "", "status": status,
                                 "run_folder": short(run), "reranker_prompt_sha256": prompt})
                w.update({f"{q}_initial": init[m].get(col, ""), f"{q}_initial_ok": int(right(study, col, init[m].get(col))),
                          f"{q}_k2_prompt_sha256": (hashes[m] or [""])[-1],
                          f"{q}_k10": top10[m].get(col, ""), f"{q}_k10_ok": int(right(study, col, top10[m].get(col))),
                          f"{q}_gold_rank_in_10": rank, f"{q}_k10_prompt_sha256": (m6_hash[m] or [""])[-1]})
                saved_wb = views[m]["writeback"].saved().get(col) if views[m]["writeback"] else None
                saved_hist = hist.saved().get(col) if hist else None
                if m == "qwen":  # attribution names: q_saved = Qwen's (historical-flow) agent; writeback only on Clark
                    w.update(q_saved=saved_hist or "", q_saved_ok=int(right(study, col, saved_hist)),
                             q_claim=claims.get(col, "") if claims.get(col) != "NONE" else "",
                             q_claim_score="" if claims.get(col) is None else right(study, col, claims.get(col)),
                             q_saved_writeback=saved_wb or "", q_outcome=hist.outcome if hist else "")
                else:
                    w.update({f"{q}_saved": saved_wb or "", f"{q}_saved_ok": int(right(study, col, saved_wb)),
                              f"old_{q}_saved": saved_hist or "",
                              f"old_{q}_saved_score": right(study, col, saved_hist) if hist else "",
                              f"old_{q}_claim": claims.get(col, "") if claims.get(col) != "NONE" else "",
                              f"old_{q}_claim_score": "" if claims.get(col) is None else right(study, col, claims.get(col))})
                w.update({f"{q}_run": short(src[m]["writeback"] if m != "qwen" else src[m]["agent"]),
                          f"{q}_k10_run": short(src[m]["m6"])})
                if m != "qwen":
                    w[f"old_{q}_run"] = short(src[m]["historical"])
            ref_m6, ref_e2 = qwen_m6.get((study, col), {}), qwen_e2.get((study, col), {})
            checks.append({"study": study, "column": col,
                           "qwen_m6_top1_matches_m6_columns": canon(ref_m6.get("m6_top1")) == w["q_k10"],
                           "qwen_gold_rank_matches_m6_columns": str(ref_m6.get("gold_rank_in_10", "")) == str(w["q_gold_rank_in_10"]),
                           "qwen_k2_matches_e2_T0_top1": canon(ref_e2.get("T0_top1")) == w["q_initial"]})
            wide.append(w)
    write_csv(ROOT / "three_model_per_column.csv", long)
    write_csv(ROOT / "three_model_per_column_wide.csv", wide)
    write_csv(ROOT / "prompt_identity_first_pass.csv", k2_identity)
    write_csv(ROOT / "prompt_identity_m6.csv", m6_identity)
    identity = {"first_pass_k2": {"source_columns": len(k2_identity),
                                  **{k: sum(r[k] for r in k2_identity) for k in ("opus_eq_codex", "opus_eq_qwen", "codex_eq_qwen")}},
                "m6_k10": {"annotated_columns": len(m6_identity),
                           **{k: sum(r[k] for r in m6_identity) for k in ("opus_eq_codex", "opus_eq_qwen", "codex_eq_qwen")}},
                "qwen_reference_checks": {k: sum(r[k] for r in checks) for k in checks[0] if k not in ("study", "column")},
                "qwen_reference_check_failures": [r for r in checks if not all(v for k, v in r.items() if k not in ("study", "column"))]}
    write_json(ROOT / "prompt_identity.json", identity)
    heads = headlines(long)
    write_json(ROOT / "headlines.json", heads)
    inventory = runs_inventory()
    write_json(ROOT / "runs_inventory.json", inventory)
    print(json.dumps({"long_rows": len(long), "wide_rows": len(wide), "identity": {k: v for k, v in identity.items()
                      if k != "qwen_reference_check_failures"}, "headlines": heads["table"]}, indent=1, default=str))


def headlines(long):
    """Headline numbers recomputed from the per-column table (itself built from raw run folders)."""
    by = defaultdict(dict)
    for r in long:
        by[(r["model"], r["condition"])][(r["study"], r["source_column"])] = r
    table, transitions = [], []
    for m in MODELS:
        for cond in ("first_pass_k2", "m6_k10", "agent_saved_writeback", "agent_saved_historical", "agent_claimed_historical"):
            cells = [r for r in by[(m, cond)].values() if r["status"] != "not_run"]
            studies = sorted({r["study"] for r in cells})
            table.append({"model": m, "condition": cond, "studies": len(studies), "annotated": len(cells),
                          "correct": sum(r["correct"] is True for r in cells),
                          "partial_runs": sorted({r["study"] for r in cells if r["status"] not in ("ok", "final_table",
                                                                                                  "tool_result")})})
        base = {k: r for k, r in by[(m, "first_pass_k2")].items() if r["status"] != "not_run"}
        for cond in ("agent_saved_writeback", "agent_saved_historical", "m6_k10"):
            pairs = [(base[k], r) for k, r in by[(m, cond)].items() if r["status"] != "not_run" and k in base]
            if pairs:
                transitions.append({"model": m, "from": "first_pass_k2", "to": cond, "paired_columns": len(pairs),
                                    "first_pass_correct": sum(a["correct"] is True for a, _ in pairs),
                                    "after_correct": sum(b["correct"] is True for _, b in pairs),
                                    "wrong_to_right": sum(a["correct"] is not True and b["correct"] is True for a, b in pairs),
                                    "right_to_wrong": sum(a["correct"] is True and b["correct"] is not True for a, b in pairs)})
    return {"table": table, "fixes_and_breaks": transitions,
            "note": "Recomputed from run folders via three_model_per_column.csv, not from report.py output. Qwen's "
                    "write-back agent exists only for Clark; hosted historical-flow runs cover 9 studies (no dou)."}


def runs_inventory():
    """Each condition: the Opus run with its Codex and Qwen counterparts, status, timing, tokens and cost."""
    entries = []
    for flow, out, codex_csv in (("writeback_v1", WB, CODEX / "writeback_v1/one_pass_results.csv"),
                                 ("historical", ROOT, CODEX / "one_pass_results.csv")):
        opus_rows = {r["case"]: r for r in read_csv(out / "one_pass_results.csv")} if (out / "one_pass_results.csv").is_file() else {}
        batch_dir = WB / "batch" if flow == "writeback_v1" else HIST
        for c in read_csv(codex_csv):
            o = opus_rows.get(c["case"], {})
            run = (out / o[f"{P.exp}_run_folder"]).resolve() if o.get(f"{P.exp}_run_folder") else None
            calls = summarize_calls(call_log(run)) if run else {}
            case_dir = batch_dir / "cases" / c["case"]
            failed_runs = [short(r) for r in sorted(case_dir.glob("runs/*/events.driver.jsonl"))
                           if (lambda ev: ev and ev[-1].get("type") == "run_end" and ev[-1].get("status") != "ok")(
                               read_events(r.parent)) and r.parent.resolve() != run]
            entries.append({
                "flow": flow, "case": c["case"], "family": c["family"], "study": c["study"], "task": c["task"],
                P.exp: {"status": o.get("status", "pending"), "run": short(run), "outcome": o.get(f"{P.exp}_outcome"),
                        "wall_seconds": o.get(f"{P.exp}_wall_seconds"), "sm_correct": o.get(f"{P.exp}_sm_correct"),
                        "sm_denominator": o.get(f"{P.exp}_sm_denominator"), "model_calls": calls.get("calls"),
                        "failed_calls": calls.get("rejected_or_failed"), "input_tokens": calls.get("input_tokens_total"),
                        "cached_input_tokens": (calls.get("usage") or {}).get("cache_read_input_tokens"),
                        "output_tokens": (calls.get("usage") or {}).get("output_tokens"),
                        "api_equivalent_cost_usd": calls.get("api_equivalent_cost_usd"),
                        "attempts": len(list(case_dir.glob("attempt-*.log"))),
                        "failed_attempt_runs": failed_runs, "imported_from": short(Path(s)) if (
                            s := state(batch_dir, c["case"]).get("imported_from")) else None},
                "codex": {"status": c["status"], "run": c.get("codex_run_id") or "", "outcome": c.get("codex_outcome"),
                          "wall_seconds": c.get("codex_wall_seconds"), "sm_correct": c.get("codex_sm_correct"),
                          "input_tokens": c.get("codex_input_tokens"), "output_tokens": c.get("codex_output_tokens"),
                          "model_calls": sum(int(c.get(k) or 0) for k in ("codex_agent_llm_calls", "codex_tool_llm_calls"))},
                "qwen": {"run": c.get("qwen_run_id"), "outcome": c.get("qwen_outcome"), "wall_seconds": c.get("qwen_wall_seconds"),
                         "sm_correct": c.get("qwen_sm_correct"), "input_tokens": c.get("qwen_input_tokens"),
                         "output_tokens": c.get("qwen_output_tokens")}})
    e1_runs, e7_runs = _run_dirs_e1_e7()
    for run in e1_runs:
        header = read_events(run)[0]["condition"]
        calls = summarize_calls(call_log(run))
        entries.append({"flow": "e1", "case": "/".join(str(x) for x in (header["data"]["study"], header["method"].get("mode", "loop"),
                                                                       header["data"].get("column")) if x),
                        P.exp: {"run": short(run), "model_calls": calls["calls"], "failed_calls": calls["rejected_or_failed"],
                                "input_tokens": calls["input_tokens_total"], "output_tokens": calls["usage"]["output_tokens"],
                                "api_equivalent_cost_usd": calls["api_equivalent_cost_usd"]}})
    for run in e7_runs:
        calls = summarize_calls(call_log(run))
        entries.append({"flow": "e7", "case": run.parent.parent.name, P.exp: {
            "run": short(run), "model_calls": calls["calls"], "failed_calls": calls["rejected_or_failed"],
            "input_tokens": calls["input_tokens_total"], "output_tokens": calls["usage"]["output_tokens"],
            "api_equivalent_cost_usd": calls["api_equivalent_cost_usd"]}})
    return {"generated": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
            "note": "Codex and Qwen numbers come from Codex's one_pass_results.csv files (their own published counts); "
                    "Opus numbers from this folder's one_pass_results.csv and each run's call log.", "entries": entries}


# ------------------------------------------------------------------------------------------------ report

TRANSPORTS = (P.transport, P.mailbox)


def _fraction(n, d):
    return f"{n}/{d} ({n / d:.1%})" if d else "—"


def _minutes(values):
    values = sorted(float(v) / 60 for v in values if v not in (None, ""))
    return (len(values), f"{values[len(values) // 2]:.2f}" if values else "—", f"{values[0]:.2f}" if values else "—",
            f"{values[-1]:.2f}" if values else "—")


def token_usage(rows, stamp):
    """Codex token_usage.csv columns, counted once per CLI session; plus cache writes and API-equivalent cost."""
    physical = {"historical flow agent and standalone runs": [HIST], "E7 follow-ups": [E7],
                "E1 all runs": [E1 / "raw"], "write-back flow runs": [WB / "batch"]}
    analytical = {(WB / r[f"{P.exp}_run_folder"]).resolve(): ("main batch verified partial results" if r["status"] == "partial"
                                                            else "main batch verified complete results")
                  for r in rows if r.get(f"{P.exp}_run_folder")}
    e1_keys = {(c["study"], c["mode"], c["column"], c["replicate"]) for c in
               json.loads((E1 / "plan.json").read_text())["cases"]} if (E1 / "plan.json").is_file() else set()
    for run in _run_dirs_e1_e7()[0]:
        cond = read_events(run)[0]["condition"]
        if (cond["data"]["study"], cond["method"].get("mode", "loop"), cond["data"].get("column"), cond["replicate"]) in e1_keys:
            analytical[run.resolve()] = "E1 planned single runs"
    keys = ("metered_calls", "input_tokens", "cached_input_tokens", "uncached_input_tokens", "output_tokens",
            "events_without_usage", "cache_creation_input_tokens", "api_equivalent_cost_usd")
    totals = {"physical": defaultdict(Counter), "analysis": defaultdict(Counter)}
    seen = {"physical": set(), "analysis": set()}
    for group, roots in physical.items():
        for root in roots:
            for path in sorted(root.rglob("events.*.jsonl")) if root.is_dir() else []:
                blobs = BlobStore(path.parent.parent / "_blobs")
                views = [("physical", group)] + ([("analysis", analytical[path.parent.resolve()])]
                                                 if path.parent.resolve() in analytical else [])
                for line in path.read_text(encoding="utf-8").splitlines():
                    event = json.loads(line) if line.endswith("}") else {}
                    if event.get("type") != "llm_call" or event.get("transport") not in TRANSPORTS:
                        continue
                    meta = (blobs.get(event["response_raw"]) or {}).get("metadata") or {} if event.get("response_raw") else {}
                    usage, key = meta.get("usage") or {}, meta.get("session_id") or (event["run_id"], event["span_id"])
                    for view, name in views:
                        if key in seen[view]:
                            continue
                        seen[view].add(key)
                        c = totals[view][name]
                        if not usage:
                            c["events_without_usage"] += 1
                            continue
                        c.update(metered_calls=1, input_tokens=meta["input_tokens_total"],
                                 cached_input_tokens=usage["cache_read_input_tokens"],
                                 uncached_input_tokens=usage["input_tokens"] + usage["cache_creation_input_tokens"],
                                 output_tokens=usage["output_tokens"],
                                 cache_creation_input_tokens=usage["cache_creation_input_tokens"])
                        c["api_equivalent_cost_usd"] += meta.get("total_cost_usd") or 0
    out = []
    for view in ("physical", "analysis"):
        groups = list(physical) if view == "physical" else ["main batch verified complete results",
                                                             "main batch verified partial results", "E1 planned single runs"]
        for name in [*groups, "total"]:
            c = sum(totals[view].values(), Counter()) if name == "total" else totals[view][name]
            out.append({"snapshot_ny": stamp, "view": view, "group": name,
                        **{k: round(c[k], 4) if k == "api_equivalent_cost_usd" else c[k] for k in keys}})
    write_csv(WB / "token_usage.csv", out)
    return out


def _cohorts(rows):
    return {"Ten-study schema matching": [r for r in rows if r["family"] == "primary"],
            "Clark oracle VM": [r for r in rows if r["family"] == "oracle_vm"],
            "Clark end-to-end SM/VM": [r for r in rows if r["family"] == "end_to_end"],
            "E2 standalone Magneto": [r for r in rows if r["family"] == "standalone" and r["case"].startswith("e2-")],
            "M6 standalone Magneto k=10": [r for r in rows if r["family"] == "standalone" and r["case"].startswith("e6-")]}


def _status_table(rows):
    statuses = ("complete", "partial", "running", "failed", "pending", "skipped_by_scope")
    lines = ["| Experiment | " + " | ".join(statuses) + " |", "|---|" + "---:|" * len(statuses)]
    for name, members in _cohorts(rows).items():
        counts = Counter(r["status"] for r in members)
        lines.append(f"| {name} | " + " | ".join(str(counts[s]) for s in statuses) + " |")
    return lines


def _primary_table(rows, label):
    lines = [f"| Study | Annotated | Qwen correct | {label} correct | Qwen tool calls | {label} tool calls | "
             f"{label} minutes | Status |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in (r for r in rows if r["family"] == "primary"):
        minutes = f"{float(r[f'{P.exp}_wall_seconds']) / 60:.2f}" if r.get(f"{P.exp}_wall_seconds") not in (None, "") else "—"
        note = r["status"] + (f" · Qwen {r['qwen_outcome']} (saved at interruption)" if r["qwen_state_stage"] == "partial" else "")
        lines.append(f"| {r['study']} | {r['qwen_sm_denominator']} | {r['qwen_sm_correct']} | {r.get(f'{P.exp}_sm_correct', '—')} | "
                     f"{r['qwen_tool_calls']} | {r.get(f'{P.exp}_tool_calls', '—')} | {minutes} | {note} |")
    return lines


def report(argv):
    """Codex-format tables. Default: writeback_v1/; --historical: the historical-flow root (batch/)."""
    historical = "--historical" in argv
    hosted.install_batch(P, historical)
    import batch
    import report as rep
    rep.WORKFLOW = hosted.original(batch, "WORKFLOW")  # in report.py WORKFLOW means the write-back flow
    metrics = hosted.original(rep, "metrics")

    def hosted_metrics(run, settings, data, audit=None):
        result = metrics(run, settings, data, audit)
        usage = (audit or {}).get("usage") or {}
        if "cache_read_input_tokens" in usage:  # Claude: input_tokens excludes cache writes and reads
            result.update(input_tokens=sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                                     "cache_read_input_tokens")),
                          cached_input_tokens=usage["cache_read_input_tokens"])
        return result

    rep.metrics = hosted_metrics
    out = ROOT if historical else WB
    rows = [rename(r) for r in rep.build_rows(RAW, out, historical)]
    for name, subset in (("one_pass_results.csv", rows), ("primary_comparison.csv", [r for r in rows if r["family"] == "primary"])):
        with open((CODEX if historical else CODEX / "writeback_v1") / name, encoding="utf-8") as f:
            codex_fields = [k.replace("codex", P.exp) for k in next(csv.reader(f))]
        write_csv(out / name, subset, codex_fields + list(dict.fromkeys(k for r in subset for k in r if k not in codex_fields)))
    direct = [rename(r) for r in rep.direct_comparison(E1, out)] if (E1 / "stage1_summary.csv").is_file() else []
    if direct:
        write_csv(out / "paired_direct.csv", direct)
    stamp = datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")
    if historical:
        _historical_readme(rows, direct, stamp)
    else:
        _writeback_readme(rows, direct, token_usage(rows, stamp), stamp)
    print(json.dumps({"rows": len(rows), "status": dict(Counter(r["status"] for r in rows)), "direct": len(direct)}))


def _writeback_readme(rows, direct, tokens, stamp):
    label, status = P.label, Counter(r["status"] for r in rows)
    primary = [r for r in rows if r["family"] == "primary"]
    paired = [r for r in primary if r["status"] == "complete" and r["qwen_state_stage"] == "final"]
    den = sum(int(r["qwen_sm_denominator"]) for r in paired)
    lines = [f"# {label} vs Qwen: write-back flow (writeback_v1)", "", f"Snapshot (New York) {stamp}.", "",
             f"Same layout and columns as codex_runs_2026-11-19/writeback_v1, with every codex_ column named {P.exp}_. "
             f"{label} (claude-opus-5-5, effort low, through `claude -p`) is the agent and answers every tool-internal "
             "LLM request. The Qwen side is the archived Qwen agent's saved mapping. Settings: "
             "[opus_vs_codex_settings.md](../opus_vs_codex_settings.md).", "",
             f"{len(rows)} planned single-pass conditions, {status['skipped_by_scope']} skipped by the same "
             f"scope_decision.json; {status['complete']} complete and verified, {status['partial']} partial, "
             f"{status['failed']} failed, {status['pending'] + status['running']} pending.", "", *_status_table(rows), "",
             "## Ten-study schema matching", ""]
    if paired:
        lines += [f"Paired on {len(paired)}/10 studies ({den} annotated columns): {label} saved "
                  f"{_fraction(sum(int(r[f'{P.exp}_sm_correct']) for r in paired), den)}, Qwen "
                  f"{_fraction(sum(int(r['qwen_sm_correct']) for r in paired), den)}.", ""]
    lines += [*_primary_table(rows, label), "", "Tool calls are server-side executions, errors included. "
              "[Ten-study table](primary_comparison.csv) · [All single-pass results](one_pass_results.csv)", ""]
    k2 = WB / "e2_k2_agent_initial.csv"
    if k2.is_file():
        done = [r for r in read_csv(k2) if r["status"] == "verified_initial_tool_result"]
        n = sum(int(r["covered_annotated"]) for r in done)
        lines += ["## First tool match, agent saved state and standalone M6", "",
                  f"k=2 first pass recovered from {len(done)}/10 primary runs' first successful `match_schema`: {label} "
                  f"{_fraction(sum(int(r[f'{P.exp}_initial_top1_correct']) for r in done), n)}, archived Qwen "
                  f"{_fraction(sum(int(r['qwen_e2_t0_correct']) for r in done), n)}.", "",
                  "| Comparison | Paired studies | Paired columns | k=2 correct | Condition correct | wrong→right | right→wrong | Net |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for stage, name in (("agent_final", "agent saved"), ("m6", "M6 standalone k=10")):
            pair = [r for r in done if r[f"{stage}_annotated"] not in ("", None)]
            m = sum(int(r[f"{stage}_annotated"]) for r in pair)
            first, after = (sum(int(r[f"{P.exp}_initial_top1_correct"]) for r in pair),
                            sum(int(r[f"{stage}_correct"]) for r in pair))
            up, down = (sum(int(r[f"k2_to_{stage}_wrong_to_right"]) for r in pair),
                        sum(int(r[f"k2_to_{stage}_right_to_wrong"]) for r in pair))
            lines.append(f"| {name} | {len(pair)}/10 | {m} | {_fraction(first, m)} | {_fraction(after, m)} | {up} | {down} | {up - down:+d} |")
        lines += ["", f"Reranker prompts: {sum(int(r['identical_qwen_prompt_columns']) for r in done)} of "
                  f"{sum(int(r['matched_source_columns']) for r in done)} source columns are identical to Qwen's "
                  "messages. Codex/Opus/Qwen sha256 per prompt: ../prompt_identity_first_pass.csv. "
                  "[Per study](e2_k2_agent_initial.csv) · [Per column](e2_k2_agent_initial_items.csv)", ""]
    if direct:
        lines += ["## E1 direct matching", ""]
        for mode in ("full", "shortlist"):
            cohort_rows = [r for r in direct if r["mode"] == mode]
            n = sum(int(r["annotated"]) for r in cohort_rows)
            lines.append(f"- {mode}: {len(cohort_rows)} studies; {label} "
                         f"{_fraction(sum(int(r[f'{P.exp}_correct']) for r in cohort_rows), n)}, Qwen 14B "
                         f"{_fraction(sum(int(r['qwen_correct']) for r in cohort_rows), n)}.")
        lines += ["", "[E1 pairs](paired_direct.csv) · [E1 results](../e1/stage1_summary.csv) · "
                  "[tool loops](../e1/stage2_episodes.csv)", ""]
    lines += [f"## {label} wall time", "", "| Task | Timed | Median (min) | Min | Max |", "|---|---:|---:|---:|---:|"]
    for name, members in _cohorts(rows).items():
        n, med, lo, hi = _minutes(r.get(f"{P.exp}_wall_seconds") for r in members if r["status"] == "complete")
        lines.append(f"| {name} | {n} | {med} | {lo} | {hi} |")
    lines += ["", f"## {label} tokens and API-equivalent cost", "",
              "Input includes cache writes and cache reads; uncached = input + cache writes. Cost is Claude Code's "
              "`total_cost_usd` (list prices); the runs draw on the Max subscription.", "",
              "| Source | Calls | Input | Cached (reads) | Uncached | Output | Cost (USD) |", "|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['group']} | {r['metered_calls']:,} | {r['input_tokens']:,} | {r['cached_input_tokens']:,} | "
              f"{r['uncached_input_tokens']:,} | {r['output_tokens']:,} | {r['api_equivalent_cost_usd']:.2f} |"
              for r in tokens if r["view"] == "physical"]
    lines += ["", "[Token counts](token_usage.csv)", "", "## Saved state and raw claims", "",
              "`claims_raw.md` keeps the model's raw JSON write intent, `writeback.json` the native writes and readback, "
              "`claims.md` the table rendered from saved state. [Write-back audit](writeback_audit/cases.csv) · "
              "[summary](writeback_audit/summary.json)", "", "## Commands", "", "See ../README.md.", ""]
    write_text(WB / "README.md", "\n".join(lines))


def _historical_readme(rows, direct, stamp):
    """Historical-flow section; the root README is assembled by write_root_readme()."""
    write_json(ROOT / "historical_summary.json", {"snapshot": stamp, "status": dict(Counter(r["status"] for r in rows)),
                                                  "primary": [{k: r.get(k) for k in ("study", "status", "qwen_sm_correct",
                                                               f"{P.exp}_sm_correct", "qwen_sm_denominator",
                                                               f"{P.exp}_tool_calls", f"{P.exp}_wall_seconds")}
                                                              for r in rows if r["family"] == "primary"]})


# ------------------------------------------------------------------------------------------------ status

def status(argv):
    """Progress across every flow: batch case states, E1 ledger, E7 children, failed calls, cost and quota."""
    out = {}
    for flow, batch_dir in (("writeback_v1", WB / "batch"), ("historical", HIST)):
        states = [json.loads(f.read_text()) for f in sorted((batch_dir / "cases").glob("*/state.json"))] \
            if batch_dir.is_dir() else []
        out[flow] = {"status": dict(Counter(s.get("status") for s in states)),
                     "running": [s["case"]["id"] for s in states if s.get("status") == "running"],
                     "failed": [s["case"]["id"] for s in states if s.get("status") == "failed"]}
    ledger = [json.loads(x) for x in (E1 / "execution.jsonl").read_text().splitlines()] \
        if (E1 / "execution.jsonl").is_file() else []
    latest = {tuple(r["case"]): r["returncode"] for r in ledger}  # a later success replaces an earlier failure
    out["e1"] = {"cases": len(latest), "ok": sum(v == 0 for v in latest.values()),
                 "failed_now": [k for k, v in latest.items() if v], "failed_attempts": sum(r["returncode"] != 0 for r in ledger)}
    calls = [r for f in ROOT.glob("**/" + P.call_log) if "_out_of_scope" not in f.parts for r in call_log(f.parent)]
    out["calls"] = {k: v for k, v in summarize_calls(calls).items() if k in ("calls", "rejected_or_failed",
                    "api_equivalent_cost_usd", "models_observed", "seven_day_utilization_first_last")}
    out["rejections"] = [{"error": (r.get("error") or "")[:160], "reply_head": ((r.get("observed") or {}).get("reply_head")
                          or "")[:200]} for r in calls if not r.get("ok")]
    print(json.dumps(out, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------ root README

DICTIONARY = {
    "three_model_per_column.csv": [
        ("study, source_column, gold", "GDC-SM v1.0 annotated column and its accepted targets ('|'-joined)"),
        ("model", "qwen | codex | opus"),
        ("condition", "first_pass_k2 (first successful match_schema, Magneto k=2) | m6_k10 (standalone Magneto k=10 "
                      "top-1) | agent_saved_writeback (write-back flow saved state; Qwen only Clark) | "
                      "agent_saved_historical (historical flow saved state; Qwen = archived E4/E6 runs) | "
                      "agent_claimed_historical (historical flow final table, E7 parser)"),
        ("prediction", "canonical GDC target; NONE = no match; empty when the condition did not run"),
        ("correct", "True/False against any gold target; empty when not run"),
        ("gold_rank_in_10", "m6_k10 only: 1-based rank of the first gold target among the 10 reranker candidates "
                            "(0 = gold not among the candidates, as in e6 m6_columns.csv; empty = no M6 prompt)"),
        ("status", "ok / final_table / tool_result, or agent_error etc. for partial runs, not_run, no_final_table"),
        ("run_folder", "run directory relative to docs/ (or ~/hbench_raw/...)"),
        ("reranker_prompt_sha256", "sha256 of the Magneto reranker messages for this column (first_pass_k2, m6_k10)")],
    "three_model_per_column_wide.csv": [
        ("q_* / c_* / o_*", "Qwen / Codex / Opus, names as in paired_column_attribution.csv: *_initial (k=2), "
                            "*_k10, *_saved (Qwen: historical agent; Codex/Opus: write-back), old_c_* / old_o_* "
                            "(hosted historical flow saved state and claims), q_claim, *_ok / *_score correctness, "
                            "*_gold_rank_in_10, *_k2_prompt_sha256, *_k10_prompt_sha256, *_run, *_k10_run, "
                            "q_saved_writeback (Clark only), q_outcome")],
    "prompt_identity_first_pass.csv / prompt_identity_m6.csv": [
        ("<model>_sha256", "last reranker request for the column in the first match_schema / the M6 call"),
        ("opus_eq_codex, opus_eq_qwen, codex_eq_qwen", "the sets of request hashes are identical"),
        ("<model>_retries_consistent", "every parse retry repeated the same messages")],
    "runs_inventory.json": [
        ("entries[]", "one per condition: flow (writeback_v1 | historical | e1 | e7), case, and per model the run, "
                      "status/outcome, wall seconds, SM correct, calls, tokens and (Opus) API-equivalent cost")],
    "headlines.json": [("table", "correct/annotated per model and condition, recomputed from run folders"),
                       ("fixes_and_breaks", "wrong->right and right->wrong from the k=2 first pass")],
    "writeback_v1/, batch/, e1/, e7/": [
        ("all CSV/JSON", "same files and columns as codex_runs_2026-11-19; every codex_ column is named opus_, "
                         "paired_column_attribution.csv uses o_ / old_o_ instead of c_ / old_c_")],
}


def readme(argv):
    stamp = datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")
    load = lambda p: json.loads(p.read_text()) if p.is_file() else {}  # noqa: E731
    heads, identity, checks = load(ROOT / "headlines.json"), load(ROOT / "prompt_identity.json"), \
        load(ROOT / "verification/verify_all.json")
    tokens = read_csv(WB / "token_usage.csv") if (WB / "token_usage.csv").is_file() else []
    lines = [f"# {P.label} runs of the Codex/Qwen experiments (claude-opus-5-5, effort low)", "",
             f"Snapshot (New York) {stamp}. Same harness, prompts, tools, scorer and inputs as "
             "codex_runs_2026-11-19; only the model transport and labels differ "
             "([settings](opus_vs_codex_settings.md)). Every number below is recomputed from run folders.", ""]
    if heads:
        lines += ["## Headline numbers (annotated GDC-SM columns, top-1)", "",
                  "| Model | Condition | Studies | Annotated | Correct |", "|---|---|---:|---:|---:|"]
        lines += [f"| {r['model']} | {r['condition']} | {r['studies']} | {r['annotated']} | {_fraction(r['correct'], r['annotated'])}"
                  + (f" (partial: {', '.join(r['partial_runs'])})" if r["partial_runs"] else "") + " |"
                  for r in heads["table"] if r["annotated"]]
        lines += ["", "| Model | From → to | Paired columns | Before | After | wrong→right | right→wrong |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {t['model']} | k=2 → {t['to']} | {t['paired_columns']} | {t['first_pass_correct']} | "
                  f"{t['after_correct']} | {t['wrong_to_right']} | {t['right_to_wrong']} |" for t in heads["fixes_and_breaks"]]
        lines += ["", heads.get("note", ""), ""]
    if identity:
        fp, m6 = identity["first_pass_k2"], identity["m6_k10"]
        lines += ["## Prompt identity at the tool layer", "",
                  f"- First-pass reranker prompts ({fp['source_columns']} source columns): Opus = Codex on "
                  f"{fp['opus_eq_codex']}, Opus = Qwen on {fp['opus_eq_qwen']}, Codex = Qwen on {fp['codex_eq_qwen']}.",
                  f"- M6 reranker prompts ({m6['annotated_columns']} annotated columns): Opus = Codex on "
                  f"{m6['opus_eq_codex']}, Opus = Qwen on {m6['opus_eq_qwen']}, Codex = Qwen on {m6['codex_eq_qwen']}.",
                  "- Columns: prompt_identity_first_pass.csv, prompt_identity_m6.csv; Qwen reference checks in "
                  "prompt_identity.json.", ""]
    if checks:
        lines += ["## Verification", "", f"verify_all: {checks['accepted']} accepted runs, all valid = "
                  f"{checks['all_accepted_valid']}; {checks['superseded_attempts']} superseded failed attempts, "
                  f"{checks['in_progress']} in progress; rejected calls over all attempts = "
                  f"{checks['rejected_calls_all_attempts']}, prose-preamble repairs = {checks['prose_repairs']}; "
                  f"models = {', '.join(checks['models'])}. [verification/verify_all.csv](verification/verify_all.csv)", ""]
    lines += ["## Status and exceptions", "", *_exceptions(), ""]
    physical = [r for r in tokens if r["view"] == "physical"]
    if physical:
        lines += ["## Calls, tokens and API-equivalent cost", "",
                  "| Source | Calls | Input | Cache reads | Output | USD |", "|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {r['group']} | {int(r['metered_calls']):,} | {int(r['input_tokens']):,} | "
                  f"{int(r['cached_input_tokens']):,} | {int(r['output_tokens']):,} | {float(r['api_equivalent_cost_usd']):.2f} |"
                  for r in physical]
        lines += ["", "Costs are Claude Code's `total_cost_usd` at list prices; the runs used the claude.ai Max "
                  "subscription (the same quota as Freya's own Claude use). Probe and equivalence-test calls outside "
                  "the run folders are listed in probes/ and are not in these totals.", ""]
    lines += ["## Comparability notes", "",
              "- The Claude CLI adds about 534 tokens per call (billing line, Agent SDK identity line, an account-email "
              "reminder, an environment block with model identity and the date); Codex added its own ~6.3k.",
              "- Calls with tools carry the CHOICE schema in the system prompt (Claude Code's --json-schema uses a tool "
              "and two turns); replies are checked strictly. A non-conforming reply fails the call (no retry), the run "
              "fails, and the batch's resume re-runs that condition from scratch; rejected calls are counted in "
              "verification/ and status.",
              "- Adaptive thinking cannot be disabled; effort low. No temperature or seed (as for Codex).",
              "- Two out-of-scope E2 repeat conditions were started by a wrong batch scope and moved to "
              "_out_of_scope/ (not used anywhere).", ""]
    lines += ["## Layout", "", "| Path | Content |", "|---|---|",
              "| writeback_v1/ | write-back flow: batch/cases/*/runs, one_pass_results.csv, primary_comparison.csv, "
              "paired_column_attribution.csv, e2_k2_agent_initial*.csv, paired_direct.csv, token_usage.csv, "
              "writeback_audit/, pilot_clark/, README.md |",
              "| batch/ | historical flow (agent calls update_schema_matching itself): 9 studies + E2 clark match-t0 "
              "(imported from writeback_v1/batch); one_pass_results.csv and primary_comparison.csv at this root |",
              "| e7/ | E7 audit of the historical runs and G3 / \"why?\" follow-ups (interventions/) |",
              "| e1/ | E1 direct matching (full, shortlist; 7 studies) and 20 synthetic tool loops (raw/, plan.json, "
              "execution.jsonl, stage1_summary.csv, stage2_episodes.csv) |",
              "| probes/ | isolation, wire and overhead probes |", "| manifests/ | protected-folder and harness sha256 |",
              "| verification/ | verify_all.csv / .json |", "| opus_driver/ | transport, harness adapter, CLI, analysis |",
              "| three_model_*, prompt_identity_*, runs_inventory.json, headlines.json | comparison-ready outputs |", "",
              "## Data dictionary", ""]
    for name, fields in DICTIONARY.items():
        lines += [f"**{name}**", "", "| Field | Meaning |", "|---|---|", *[f"| {k} | {v} |" for k, v in fields], ""]
    lines += ["## Commands", "", "Run from `opus_driver/` with `PY=~/venvs/harmonize/bin/python`. Every `run` resumes: "
              "completed, verified conditions are skipped, failed or interrupted ones start again from scratch.", "",
              "```bash", "PY=~/venvs/harmonize/bin/python", 'cd "$HOME/Desktop/Big Data/final project/docs/opus_runs_2026-11-19/opus_driver"',
              '"$PY" -Bs opus.py status',
              '"$PY" -Bs opus.py batch run --scope one-pass --jobs 3',
              '"$PY" -Bs opus.py batch run --historical --scope one-pass --jobs 2',
              '"$PY" -Bs opus.py e7 audit --raw ../batch --out ../e7',
              '"$PY" -Bs opus.py e7 followup --raw ../batch --out ../e7',
              '"$PY" -Bs opus.py e1 --mode batch --jobs 2 --output ../e1',
              '"$PY" -Bs opus.py verify-all',
              '"$PY" -Bs opus.py initial-magneto', '"$PY" -Bs opus.py audit-writeback', '"$PY" -Bs opus.py attribution',
              '"$PY" -Bs opus.py report', '"$PY" -Bs opus.py report --historical', '"$PY" -Bs opus.py compare',
              '"$PY" -Bs opus.py readme', "```", "",
              "Single run check: `\"$PY\" -Bs ../../../big-data/experiments/codex_agent/verify.py <run_dir>` (also "
              "verify_writeback.py, verify_saved_table.py). E1 for wang, vasaikar or satpathy only with Freya's go: "
              "`opus.py e1 --mode batch --extra-study wang ...`.", ""]
    write_text(ROOT / "README.md", "\n".join(lines))
    print(f"README.md written ({len(lines)} lines)")


def _exceptions():
    """Partial conditions with their reasons, superseded attempts with the rejected call, and open items."""
    out = []
    for flow, batch_dir in (("writeback_v1", WB / "batch"), ("historical", HIST)):
        for f in sorted((batch_dir / "cases").glob("*/state.json")):
            s = json.loads(f.read_text())
            if s.get("status") == "partial":
                wb = json.loads((Path(s["run_dir"]) / "writeback.json").read_text()) if s.get("run_dir") else {}
                errors = [e for a in wb.get("attempts", []) for e in a.get("errors", [])]
                out.append(f"- Partial ({flow}): {s['case']['id']}, outcome `{s.get('outcome')}`, attempt {s.get('attempt')}; "
                           f"writer errors: {'; '.join(map(str, errors))[:300] or 'n/a'}. Scores: "
                           + ", ".join(f"{x['kind']} {x.get('top1_correct')}/{x.get('n_annotated')}" for x in s.get("scores") or []))
    for row in read_csv(ROOT / "verification/verify_all.csv"):
        if row["role"] == "superseded_attempt":
            failures = [r.get("error", "") for r in call_log((DOCS / row["run"]) if not row["run"].startswith("~") else
                                                             Path.home() / row["run"][2:]) if not r.get("ok")]
            out.append(f"- Superseded failed attempt ({row['flow']} {row['case']}): {row['run'].split('/')[-1]}; "
                       f"rejected call: {(failures or ['none recorded'])[0][:160]}")
    out.append("- E1 for wang, vasaikar and satpathy is not run (Codex has no E1 result for them); it needs Freya's go.")
    return out


# ------------------------------------------------------------------------------------------------ repeat pass

R1_DRIVER = {"pilot_clark.console.log": "legacy (batch_opus.py -> run_opus.py)",
             "run_primary.console.log": "legacy (batch_opus.py -> run_opus.py)"}
# Backend reply repairs became available during r1 (EST 2026-11-19): prose preamble ~22:28, missing tool_calls ~22:50.
MISSING_TOOL_CALLS_FROM = datetime(2026, 11, 20, 3, 50, tzinfo=ZoneInfo("UTC")).timestamp()


def _repairs(rows):
    """Repairs by kind in accepted calls, and which repairs the run's backend offered (call-log field and start time)."""
    kinds = Counter(k for r in rows if r.get("ok") for k in (r.get("format_repair") or "").split("+") if k)
    if not any("format_repair" in r for r in rows):
        offered = "none (strict format)"
    else:
        offered = "prose" if min(r["ts"] for r in rows) < MISSING_TOOL_CALLS_FROM else "prose+missing_tool_calls"
    return {"prose": kinds["prose"], "missing_tool_calls": kinds["missing_tool_calls"], "fence": kinds["fence"],
            "offered": offered}


def _r1_driver(case_id, attempt):
    for log in sorted((WB / "batch").glob("*.console.log")):
        if f"Running {case_id} (attempt {attempt})" in log.read_text():
            return R1_DRIVER.get(log.name, "refactored (opus.py)")
    return "unknown"


def _calls_meta(run):
    blobs = BlobStore(run.parent / "_blobs")
    return [(e, (blobs.get(e["response_raw"]) or {}).get("metadata") or {} if e.get("response_raw") else {})
            for e in read_events(run) if e["type"] == "llm_call"]


def check_repeat(argv):
    """r1 vs a repeat pass of the ten primary write-back cases (default root writeback_v1_r2/batch): per study the
    first agent request and every first-pass match_schema reranker prompt by message sha256, status, saved SM, rejected
    calls, format repairs, tokens, cost, wall time, CLI versions, injected (local) call dates, driver and quota."""
    from initial_magneto import lookup
    hosted.install_batch(P)
    r2_batch = Path(argv[argv.index("--batch") + 1]).resolve() if "--batch" in argv else ROOT / "writeback_v1_r2/batch"
    tz, rows = ZoneInfo("America/New_York"), []
    for case in (c for c in cohort() if "primary" in c["groups"]):
        study, cid = case["settings"]["study"], case["id"]
        s1, s2 = state(WB / "batch", cid), state(r2_batch, cid)
        row = {"study": study, "case": cid, "r1_run": Path(s1["run_dir"]).name, "r1_attempt": s1.get("attempt"),
               "r1_driver": _r1_driver(cid, s1.get("attempt")), "r2_status": s2.get("status", "pending"),
               "r2_outcome": s2.get("outcome"), "r2_attempt": s2.get("attempt")}
        attempts = sorted(p.parent for p in (r2_batch / "cases" / cid).glob("runs/*/events.driver.jsonl"))
        r2_calls = [r for a in attempts for r in call_log(a)]
        row.update(r2_attempt_runs=len(attempts), r2_rejected_calls=sum(not r.get("ok") for r in r2_calls),
                   r2_rejections=" | ".join((r.get("error") or "")[:120] for r in r2_calls if not r.get("ok")),
                   r2_format_repairs=";".join(r["format_repair"] for r in r2_calls if r.get("ok") and r.get("format_repair")))
        if s2.get("status") in ("complete", "partial"):
            r1, r2 = Path(s1["run_dir"]), Path(s2["run_dir"])
            m1, m2 = _calls_meta(r1), _calls_meta(r2)
            first = lambda m: next(meta.get("request_sha256") for e, meta in m if e.get("caller") == "agent")  # noqa
            p1, p2 = lookup(r1, "match_schema", study)[1], lookup(r2, "match_schema", study)[1]
            same = [c for c in p1 if {h["hash"] for h in p1[c]} == {h["hash"] for h in p2.get(c, [])}]
            sc1, sc2 = (next(x for x in s["scores"] if x["kind"] == "sm") for s in (s1, s2))
            ok2 = [r for r in call_log(r2) if r.get("ok")]
            rep1, rep2 = _repairs(call_log(r1)), _repairs(call_log(r2))
            row.update({f"r{n}_{k}_repairs" if k != "offered" else f"r{n}_repairs_offered": v
                        for n, rep in ((1, rep1), (2, rep2)) for k, v in rep.items()})
            row.update(r2_run=r2.name, first_agent_request_same=first(m1) == first(m2),
                       first_pass_prompt_columns=len(p1), first_pass_prompt_columns_same=len(same),
                       first_pass_prompts_same=len(same) == len(p1) == len(p2),
                       r1_saved_sm=sc1["top1_correct"], r2_saved_sm=sc2["top1_correct"], annotated=sc2["n_annotated"],
                       r2_wall_s=json.loads((r2 / "timing.json").read_text()).get("total_wall_s"),
                       r2_calls=len(call_log(r2)), r2_input_tokens=sum(r["input_tokens_total"] for r in ok2),
                       r2_cached_input_tokens=sum(r["usage"]["cache_read_input_tokens"] for r in ok2),
                       r2_output_tokens=sum(r["usage"]["output_tokens"] for r in ok2),
                       r2_cost_usd=round(sum(r.get("total_cost_usd") or 0 for r in ok2), 4),
                       r1_call_dates=";".join(sorted({datetime.fromtimestamp(r["ts"], tz).date().isoformat() for r in call_log(r1)})),
                       r2_call_dates=";".join(sorted({datetime.fromtimestamp(r["ts"], tz).date().isoformat() for r in call_log(r2)})),
                       r2_cli_versions=";".join(sorted({meta.get("cli_version") for _, meta in m2 if meta.get("cli_version")})))
        rows.append(row)
    all_calls = sorted((r for f in r2_batch.glob("cases/*/runs/*/" + P.call_log) for r in call_log(f.parent)),
                       key=lambda r: r["ts"])
    util = [((r.get("rate_limit") or {}).get("unifiedWindows") or {}).get("seven_day", {}).get("utilization")
            for r in all_calls if r.get("ok")]
    done = [r for r in rows if "r2_saved_sm" in r]
    summary = {"r2_batch": str(r2_batch), "studies_done": len(done),
               "hash_checks_passed": sum(bool(r["first_agent_request_same"] and r["first_pass_prompts_same"]) for r in done),
               "r1_saved_sm_total": sum(r["r1_saved_sm"] for r in done), "r2_saved_sm_total": sum(r["r2_saved_sm"] for r in done),
               "annotated": sum(r["annotated"] for r in done), "rejected_calls": sum(r["r2_rejected_calls"] for r in rows),
               "calls": len(all_calls), "cost_usd": round(sum(r.get("total_cost_usd") or 0 for r in all_calls if r.get("ok")), 2),
               "seven_day_utilization_first_last": [util[0], util[-1]] if util else None}
    write_csv(r2_batch.parent / "repeat_check.csv", rows)
    write_json(r2_batch.parent / "repeat_check.json", {"summary": summary, "studies": rows})
    print(json.dumps(summary))
    for r in rows:
        print({k: r.get(k) for k in ("study", "r2_status", "first_agent_request_same", "first_pass_prompts_same",
                                     "r1_saved_sm", "r2_saved_sm", "r2_rejected_calls")})
