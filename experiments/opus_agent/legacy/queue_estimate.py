"""Extrapolate Phase 2 machine time, tokens and API-equivalent cost from Codex's recorded calls (no model calls).

For every Codex call of each queued part, the Opus call is modelled from the Clark pilot, where the same requests
were sent to both models:
  * input tokens: fixed CLI overhead + k x (Codex input - Codex's fixed 6,272-token prefix), with k measured on the
    identical requests (agent requests with tools: k = 1.46, overhead 794; tool-less requests: k = 0.78,
    overhead 685);
  * output tokens: x 1.19 (pilot ratio); latency: x 0.66 (pilot median ratio); tool compute time unchanged.
This "same behaviour" estimate assumes Opus makes the same calls as Codex. In the Clark pilot Opus made 27 calls
instead of 34 and used 0.19x Codex's input tokens, so the estimate is an upper bound for runs like Clark.
API-equivalent cost assumes no cache reuse (all input billed as 1-hour cache writes, $8/M) and $20/M output.
Writes <opus_runs>/writeback_v1/pilot_clark/queue_estimate.json and prints a Markdown table.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPUS_ROOT = HERE.parent
REPO = Path.home() / "Desktop/Big Data/final project/big-data"
sys.path[:0] = [str(REPO)]
from hbench.runlog.writer import BlobStore, read_events  # noqa: E402

CODEX = OPUS_ROOT.parent / "codex_runs_2026-11-19"
CODEX_PREFIX = 6272
K_AGENT, OVER_AGENT = 1.46, 794
K_TEXT, OVER_TEXT = 0.78, 685
OUT_RATIO, LAT_RATIO = 1.19, 0.66
PRICE_IN, PRICE_OUT = 8e-6, 20e-6


def state_runs(batch_root, select):
    runs = []
    for state_file in sorted((batch_root / "cases").glob("*/state.json")):
        state = json.loads(state_file.read_text())
        case = state.get("case", {})
        if state.get("status") == "complete" and state.get("run_dir") and select(case):
            runs.append((case["id"], Path(state["run_dir"])))
    return runs


def run_stats(run):
    blobs = BlobStore(run.parent / "_blobs")
    s = defaultdict(float)
    for e in read_events(run):
        if e["type"] != "llm_call" or e.get("error"):
            continue
        meta = blobs.get(e["response_raw"]).get("metadata") or {}
        usage = meta.get("usage") or {}
        cin, cout = usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
        request = blobs.get(e["request_raw"]) or {}
        agent = bool(request.get("tools"))
        payload = max(0, cin - CODEX_PREFIX)
        s["calls"] += 1
        s["agent_calls"] += agent
        s["codex_in"] += cin
        s["codex_out"] += cout
        s["codex_llm_s"] += e.get("latency_s") or 0
        s["opus_in"] += (OVER_AGENT + K_AGENT * payload) if agent else (OVER_TEXT + K_TEXT * payload)
        s["opus_out"] += OUT_RATIO * cout
    timing = run / "timing.json"
    wall = json.loads(timing.read_text()).get("total_wall_s") if timing.is_file() else None
    s["codex_wall_s"] += wall if wall is not None else s["codex_llm_s"]
    return s


def main():
    wb = CODEX / "writeback_v1/batch"
    scope = json.loads((wb / "scope_decision.json").read_text())
    skipped = set(scope["skipped_e2_case_ids"])
    pilot = OPUS_ROOT.parent / ("clark_writeback_2026-11-19/"
                                "codex-bdikit_agent_gpt_6.2_sol_r1-clark-20261119T141819Z-f2d9")
    parts = {
        "P1 write-back SM agent runs (9 left; Clark done)":
            [r for r in state_runs(wb, lambda c: "primary" in c["groups"]) if r[1].resolve() != pilot.resolve()],
        "P2 M6 standalone k=10 (10)": state_runs(wb, lambda c: "m6" in c["groups"]),
        "P3 E2 standalone kept (13)":
            state_runs(wb, lambda c: "e2" in c["groups"] and c["id"] not in skipped),
        "P4 Clark oracle VM + 2 end-to-end (3)":
            state_runs(wb, lambda c: c["historical_case"] in ("E4/stage2/clark:VZ1", "E3/published/27b_verbatim_smvm",
                                                             "E3/published/27b_dropline_1h")),
        "P5a historical flow (9 studies + E2 clark match-t0)": state_runs(CODEX / "batch", lambda c: True),
        "P5b E7 follow-ups (G3 + why?, Codex count)":
            [(p.parent.parent.name, p) for p in sorted((CODEX / "e7/interventions").glob("*/runs/codex_e7-*"))],
        "P6 E1 direct full+shortlist (7 studies) + tool loops":
            [(p.name, p) for p in sorted((CODEX / "e1/raw").glob("codex_e1-*")) if "satpathy" not in p.name],
    }
    table = []
    for name, runs in parts.items():
        total = defaultdict(float)
        for _, run in runs:
            for k, v in run_stats(run).items():
                total[k] += v
        opus_wall = total["codex_wall_s"] - total["codex_llm_s"] + LAT_RATIO * total["codex_llm_s"]
        table.append({"part": name, "runs": len(runs), "codex_calls": int(total["calls"]),
                      "codex_agent_calls": int(total["agent_calls"]),
                      "codex_wall_h": round(total["codex_wall_s"] / 3600, 2),
                      "codex_input_M": round(total["codex_in"] / 1e6, 2), "codex_output_k": round(total["codex_out"] / 1e3, 1),
                      "opus_input_M_est": round(total["opus_in"] / 1e6, 2),
                      "opus_output_k_est": round(total["opus_out"] / 1e3, 1),
                      "opus_wall_h_est_jobs1": round(opus_wall / 3600, 2),
                      "opus_cost_usd_est": round(total["opus_in"] * PRICE_IN + total["opus_out"] * PRICE_OUT, 1)})
    sums = {k: round(sum(r[k] for r in table), 2) for k in table[0] if k not in ("part",)}
    report = {"model": __doc__, "parts": table, "total": sums}
    out = OPUS_ROOT / "writeback_v1/pilot_clark/queue_estimate.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    cols = ["part", "runs", "codex_calls", "codex_wall_h", "codex_input_M", "codex_output_k", "opus_input_M_est",
            "opus_output_k_est", "opus_wall_h_est_jobs1", "opus_cost_usd_est"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in table + [{"part": "total", **sums}]:
        print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
