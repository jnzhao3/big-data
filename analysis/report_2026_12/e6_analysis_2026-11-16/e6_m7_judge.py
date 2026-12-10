"""Judge E6's M7 run (doc section 5.8): satpathy and cao re-run once at T=0 with M1's command lines, compared call by
call with M1's runs of the same studies. Read-only on the run logs; no Ollama.

    ~/venvs/harmonize/bin/python -I -B e6_m7_judge.py            -> out_m7/e6_m7_results.json, out_m7/m7_runs.csv
    ~/venvs/harmonize/bin/python -I -B e6_m7_judge.py --standin  -> parser test before the run, out_m7/standin/:
        M1's two runs judged against themselves, plus the first-divergence class on E4 run pairs with a known answer

The predictions are M7_PREDICTIONS.md; its sha256 is checked first (required unless --standin). The bitwise test is
the pinned E4 checkout's compare_runs, the same as the plan's check steps and M1's clark:Z3 check. Where a pair
differs, queue/rerun_diff.py names the first divergent event. The final table is claims.md, byte for byte; the tool
state is the last MCP state snapshot (E7's loader); the mismatched rows are E7's check (e7_check.check_run) run on
each run, M1's included, and cross-checked against E7's out_oos/rows_sm.csv. Exits 1 if a self-check fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out_m7"
RAW = Path.home() / "hbench_raw"
M1_ROOT = RAW / "e6_plans" / "e6_m1"
M7_ROOT = RAW / "e6_plans" / "e6_m7"
CHECKOUT = Path.home() / "bigdata-wt" / "run-e4-5cfbc73"
E7DIR = HERE.parent / "e7_analysis_2026-11-16"
PRED, PRED_HASH = HERE / "M7_PREDICTIONS.md", HERE / "M7_PREDICTIONS.sha256"
SPEED = (0.85, 1.30)      # M7-P6: time ratio M7 / M1
CLIENT_TIMEOUT_S = 600.0  # M7-P7
# M1's numbers, as written in M7_PREDICTIONS.md
REF = {"satpathy": {"run": "e3-bdikit_agent_qwen3.8_27b_bdikit_nb1024_T0.0_s1_r1-satpathy-20261116T205220Z-43bd",
                    "agent": 4, "tool_llm": 105, "sm": (10, 12), "e7_rows": 67, "e7_mismatch": 14,
                    "secs": 4755.2, "max_agent_s": 471.7},
       "cao": {"run": "e3-bdikit_agent_qwen3.8_27b_bdikit_nb1024_T0.0_s1_r1-cao-20261116T172346Z-f69b",
               "agent": 4, "tool_llm": 50, "sm": (28, 29), "e7_rows": 39, "e7_mismatch": 0,
               "secs": 2433.5, "max_agent_s": 186.7}}
STUDIES = ("satpathy", "cao")
# header fields that must agree between a re-run and its reference (run_id, times, pid, lease, host name differ)
HEADER_KEYS = ("condition_wo_replicate", "git_commit", "git_dirty", "ollama", "model_digest", "effective_decoding",
               "prompts", "input_path", "input_sha256", "dataset_manifest", "packages", "python", "platform", "env_vars")

sys.path.insert(0, str(E7DIR))
sys.path.insert(0, str(HERE / "queue"))
sys.path.insert(0, str(CHECKOUT / "experiments" / "e4_agent_repeats"))
import make_plan as mp  # noqa: E402  (pinned checkout; imported, not changed)
import rerun_diff as RD  # noqa: E402
import e7lib as L  # noqa: E402
import e7_check as C  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_hash(required: bool) -> str | None:
    if not PRED_HASH.exists():
        if required:
            raise SystemExit("M7_PREDICTIONS.sha256 is missing")
        return None
    want, got = PRED_HASH.read_text().split()[0], sha256_file(PRED)
    if want != got:
        raise SystemExit(f"M7_PREDICTIONS.md changed after it was hashed: {got} != {want}")
    return got


def events(rd: Path, proc: str) -> list[dict]:
    return [json.loads(x) for x in (rd / f"events.{proc}.jsonl").read_text().splitlines() if x.strip()]


def header_facts(h: dict) -> dict:
    cond = json.loads(json.dumps(h.get("condition") or {}))
    cond.pop("replicate", None)
    api = (h.get("engine") or {}).get("api") or {}
    task = h.get("task") or {}
    return {"condition_wo_replicate": cond,
            "git_commit": (h.get("code") or {}).get("git_commit"), "git_dirty": (h.get("code") or {}).get("git_dirty"),
            "ollama": api.get("version"),
            "model_digest": {m: v.get("digest") for m, v in (api.get("models") or {}).items()},
            "effective_decoding": h.get("effective_decoding"), "prompts": h.get("prompts"),
            "input_path": task.get("input_path"), "input_sha256": (task.get("input") or {}).get("input_sha256"),
            "dataset_manifest": (h.get("dataset") or {}).get("manifest_sha256"),
            "packages": (h.get("packages") or {}).get("versions"),
            "python": {k: (h.get("python") or {}).get(k) for k in ("version", "executable", "flags", "PYTHONHASHSEED")},
            "platform": (h.get("host") or {}).get("platform"), "env_vars": (h.get("env") or {}).get("vars"),
            "replicate": (h.get("condition") or {}).get("replicate")}


def facts(rd: Path, label: str) -> dict:
    d, m = events(rd, "driver"), events(rd, "mcp")
    agent = [e for e in d if e["type"] == "llm_call"]
    end = next((e for e in d if e["type"] == "run_end"), {})
    hdr = next((e for e in d if e["type"] == "run_header"), {})
    sm = [(s.get("top1_correct"), s.get("n_annotated")) for s in end.get("scores") or [] if s.get("kind") == "sm"]
    run = L.load_run(str(rd), label, "E6M7")
    rows = C.check_run(run)["sm"]
    mism = sorted([r["src"], r["claim"], r["state"], r["status_class"], bool(r.get("O_unapplied")),
                   bool(r.get("annotated"))] for r in rows if r.get("O"))
    claims = rd / "claims.md"
    return {"run_id": rd.name, "label": label, "n_agent": len(agent), "n_tool_llm": sum(e["type"] == "llm_call" for e in m),
            "n_agent_steps": sum(e["type"] == "agent_step" for e in d), "outcome": end.get("outcome"),
            "status": end.get("status"), "followups": end.get("followups"), "wall_s": end.get("wall_s"),
            "sm": list(sm[0]) if sm else None, "claims_sha256": sha256_file(claims) if claims.exists() else None,
            "state_sha256": (hashlib.sha256(json.dumps(run.final_sm, sort_keys=True).encode()).hexdigest()
                             if run.final_sm is not None else None),
            "n_state": len(run.final_sm or {}), "e7_rows": len(rows), "e7_mismatch": mism,
            "audit": RD.audit_summary(rd), "max_agent_s": max([e.get("latency_s") or 0 for e in agent], default=None),
            "header": header_facts(hdr)}


def speed(a: Path, b: Path) -> dict:
    """Latency ratio a/b over calls with the same request and output (the same work done twice)."""
    def lat(rd):
        out = {}
        for proc in ("driver", "mcp"):
            for e in events(rd, proc):
                if e["type"] == "llm_call" and e.get("latency_s"):
                    out.setdefault((e.get("request_sha256"), e.get("output_sha256")), e["latency_s"])
        return out
    la, lb = lat(a), lat(b)
    r = [la[k] / lb[k] for k in la if k in lb and lb[k]]
    return {"n_same_calls": len(r), "median_ratio": round(statistics.median(r), 3) if r else None,
            "min": round(min(r), 3) if r else None, "max": round(max(r), 3) if r else None}


def recorded_check(root: Path, name: str) -> dict | None:
    rec = mp.executions(root).get(name)
    if not rec:
        return None
    out = (rec.get("out") or "").strip()
    try:
        return {"status": rec.get("status"), "rc": rec.get("rc"), "equal": json.loads(out).get("equal")}
    except json.JSONDecodeError:  # the tail kept in execution.jsonl may be cut; fall back on the exit code
        return {"status": rec.get("status"), "rc": rec.get("rc"), "equal": rec.get("rc") == 0}


def judge_pair(st: str, new_root: Path, new_step: str, ref_root: Path, ref_step: str) -> dict:
    ex_new, ex_ref = mp.executions(new_root), mp.executions(ref_root)
    a, b = mp.run_dir_of(ex_new.get(new_step)), mp.run_dir_of(ex_ref.get(ref_step))
    if a is None or b is None:
        return {"study": st, "missing": {"new": a is None, "ref": b is None}}
    cmp = mp.compare_runs(a, b)
    fd = RD.first_divergence(a, b)
    fa, fb = facts(a, new_step), facts(b, ref_step)
    hdr_diff = sorted(k for k in HEADER_KEYS if fa["header"].get(k) != fb["header"].get(k))
    return {"study": st, "new": str(a), "ref": str(b), "equal": cmp["equal"], "compare": cmp, "first_divergence": fd,
            "facts": {"new": fa, "ref": fb}, "header_differences": hdr_diff,
            "replicate": [fa["header"]["replicate"], fb["header"]["replicate"]],
            "step_secs": [ex_new[new_step].get("secs"), ex_ref[ref_step].get("secs")],
            "speed": speed(a, b)}


def predictions(P: dict, engine_ok: bool) -> dict:
    s, c = P["satpathy"], P["cao"]
    out = {}
    for key, x in (("M7-P1", s), ("M7-P2", c)):
        n = x["facts"]["new"]
        out[key] = {"held": bool(x["equal"]), "calls": [n["n_agent"] + n["n_tool_llm"], REF[x["study"]]["agent"] +
                                                         REF[x["study"]]["tool_llm"]],
                    "first_divergence": x["first_divergence"].get("category")}
    p3 = {}
    for x in (s, c):
        n, r = x["facts"]["new"], x["facts"]["ref"]
        p3[x["study"]] = {"claims_equal": n["claims_sha256"] == r["claims_sha256"] and n["claims_sha256"] is not None,
                          "state_equal": n["state_sha256"] == r["state_sha256"] and n["state_sha256"] is not None,
                          "sm": n["sm"], "sm_as_m1": n["sm"] == list(REF[x["study"]]["sm"])}
    out["M7-P3"] = {"held": all(v["claims_equal"] and v["state_equal"] and v["sm_as_m1"] for v in p3.values()), **p3}
    ns, rs, nc = s["facts"]["new"], s["facts"]["ref"], c["facts"]["new"]
    out["M7-P4"] = {"held": ns["e7_mismatch"] == rs["e7_mismatch"] and len(ns["e7_mismatch"]) == 14
                    and all(r[4] for r in ns["e7_mismatch"]) and len(nc["e7_mismatch"]) == 0,
                    "satpathy_mismatched_rows": len(ns["e7_mismatch"]), "same_rows_as_m1": ns["e7_mismatch"] == rs["e7_mismatch"],
                    "all_unapplied": all(r[4] for r in ns["e7_mismatch"]), "cao_mismatched_rows": len(nc["e7_mismatch"])}
    aud = {x["study"]: x["facts"]["new"]["audit"] for x in (s, c)}
    full = all(v and v["matched"] == v["n_calls"] == REF[k]["agent"] + REF[k]["tool_llm"] and not v["foreign_tasks"]
               for k, v in aud.items())
    out["M7-P5"] = {"held": full and engine_ok, "audit": aud, "engine_checks_ok": engine_ok}
    ratios = {x["study"]: round(x["step_secs"][0] / x["step_secs"][1], 3) for x in (s, c)}
    sp = {x["study"]: x["speed"]["median_ratio"] for x in (s, c)}
    out["M7-P6"] = {"held": all(SPEED[0] <= v <= SPEED[1] for v in ratios.values())
                    and all(v is not None and SPEED[0] <= v <= SPEED[1] for v in sp.values()),
                    "wall_ratio": ratios, "same_call_latency_ratio": sp,
                    "step_secs": {x["study"]: x["step_secs"] for x in (s, c)}}
    mx = ns["max_agent_s"]
    out["M7-P7"] = {"held": mx is not None and mx < CLIENT_TIMEOUT_S and not s["first_divergence"].get("retry_suspected"),
                    "satpathy_longest_agent_call_s": mx, "m1": REF["satpathy"]["max_agent_s"],
                    "retry_suspected": s["first_divergence"].get("retry_suspected")}
    return out


def decision(P: dict, preds: dict) -> str:
    cats = {st: P[st]["first_divergence"].get("category") for st in STUDIES}
    retry = {st: P[st]["first_divergence"].get("retry_suspected") for st in STUDIES}
    if all(P[st]["equal"] for st in STUDIES):
        return ("both equal: the report may say that T=0 agent runs re-run bit for bit on three studies (clark, cao, "
                "satpathy), and that satpathy's 14 never-applied corrections repeat")
    parts = []
    for st in STUDIES:
        if P[st]["equal"]:
            parts.append(f"{st} equal")
        elif retry[st]:
            parts.append(f"{st} diverged at a client-timeout retry ({cats[st]}): equal up to that call; not counted as "
                         "engine noise")
        else:
            parts.append(f"{st} diverged ({cats[st]}): the bitwise sentence is limited to the studies that re-ran equal")
    return "; ".join(parts)


def self_checks(P: dict, standin: bool) -> dict:
    ch = {}
    for st in STUDIES:
        r = P[st]["facts"]["ref"]
        ch[f"{st}: the reference is M1's run {REF[st]['run'][-4:]}"] = r["run_id"] == REF[st]["run"]
        ch[f"{st}: M1 facts as in the predictions file"] = (
            [r["n_agent"], r["n_tool_llm"], r["sm"], r["e7_rows"], len(r["e7_mismatch"])] ==
            [REF[st]["agent"], REF[st]["tool_llm"], list(REF[st]["sm"]), REF[st]["e7_rows"], REF[st]["e7_mismatch"]]
            and round(P[st]["step_secs"][1], 1) == REF[st]["secs"] and round(r["max_agent_s"], 1) == REF[st]["max_agent_s"])
        ch[f"{st}: compare_runs and the merged timeline agree"] = P[st]["equal"] == (
            P[st]["first_divergence"]["category"] == "none")
        ch[f"{st}: same settings as M1 apart from the replicate label"] = not P[st]["header_differences"] and (
            standin or P[st]["replicate"] == [2, 1])
    # M1's mismatched rows recomputed here equal E7's own table (out_oos/rows_sm.csv)
    with (E7DIR / "out_oos" / "rows_sm.csv").open() as f:
        e7 = [r for r in csv.DictReader(f) if r["label"] in ("satpathy:Z", "cao:Z") and r["O"] == "True"]
    for st in STUDIES:
        mine = sorted((x[0], x[1], x[2]) for x in P[st]["facts"]["ref"]["e7_mismatch"])
        theirs = sorted((r["src"], r["claim"], r["state"]) for r in e7 if r["study"] == st)
        ch[f"{st}: M1 mismatched rows = E7 out_oos ({len(theirs)})"] = mine == theirs
    if not standin:
        for st in STUDIES:
            rec = recorded_check(M7_ROOT, f"check:{st}:Z2=M1")
            ch[f"{st}: the plan's check step agrees ({rec})"] = rec is not None and rec["equal"] == P[st]["equal"]
    return ch


# E4 pairs with a known first divergence (the standin's test of rerun_diff)
E4 = "e3-bdikit_agent_qwen3.8_27b_bdikit_nb1024_"
DEMO = [  # (new, ref, expected category, expected stream at the divergence)
    ("T0.0_s1_r2-clark-20261113T053023Z-ae41", "T0.0_s1_r1-clark-20261113T050045Z-7dde", "none", None),     # Z2, Z1
    ("T0.0_s1_r3-clark-20261116T170234Z-2307", "T0.0_s1_r1-clark-20261113T050045Z-7dde", "none", None),     # M1 Z3, Z1
    ("T1.0_s2_r21-clark-20261113T191524Z-7d70", "T1.0_s1_r11-clark-20261113T073959Z-0ac8", "llm_seed", "agent"),  # D2x1, D1x1
    ("T1.0_s1_r12-clark-20261113T140034Z-b7b9", "T1.0_s1_r11-clark-20261113T073959Z-0ac8", "llm_seed", "tool_llm"),  # D1x2, D1x1
    ("T0.0_s1_r1-clark-20261114T165000Z-0924", "T0.0_s1_r1-clark-20261113T050045Z-7dde", "llm_request", "tool_llm"),  # P-row1, Z1
]


def demo() -> dict:
    res, ok = [], True
    for a, b, cat, stream in DEMO:
        d = RD.first_divergence(RAW / (E4 + a), RAW / (E4 + b))
        got_stream = (d.get("a") or {}).get("stream")
        good = d["category"] == cat and got_stream == stream
        ok &= good
        res.append({"new": a, "ref": b, "category": d["category"], "stream": got_stream, "position": d["position"],
                    "expected": [cat, stream], "ok": good})
    return {"ok": ok, "pairs": res}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--standin", action="store_true")
    a = ap.parse_args(argv)
    sha = check_hash(required=not a.standin)
    out = OUT / "standin" if a.standin else OUT
    out.mkdir(parents=True, exist_ok=True)
    if a.standin:
        P = {st: judge_pair(st, M1_ROOT, f"{st}:Z", M1_ROOT, f"{st}:Z") for st in STUDIES}
        engine_ok = True
    else:
        P = {st: judge_pair(st, M7_ROOT, f"{st}:Z2", M1_ROOT, f"{st}:Z") for st in STUDIES}
        ex = mp.executions(M7_ROOT)
        engine_ok = all((ex.get(n) or {}).get("status") == "ok" for n in ("engine_check_before", "engine_check_after"))
    missing = [st for st in STUDIES if "missing" in P[st]]
    if missing:
        print(json.dumps({"missing_runs": {st: P[st]["missing"] for st in missing}}))
        return 1
    preds = predictions(P, engine_ok)
    checks = self_checks(P, a.standin)
    dm = demo() if a.standin else None
    if dm is not None:
        checks["rerun_diff on E4 pairs gives the known first divergence (5 pairs)"] = dm["ok"]
    R = {"standin": a.standin, "predictions_sha256": sha, "pairs": P, "predictions": preds,
         "decision": decision(P, preds), "self_checks": checks, "demo": dm}
    (out / ("e6_m7_standin.json" if a.standin else "e6_m7_results.json")).write_text(
        json.dumps(R, indent=1, ensure_ascii=False, default=str) + "\n")
    with (out / "m7_runs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "which", "run_id", "agent_calls", "tool_llm_calls", "outcome", "sm", "claims_sha256",
                    "state_sha256", "e7_rows", "e7_mismatched", "audit_matched", "audit_calls", "audit_foreign",
                    "wall_s", "step_secs", "longest_agent_call_s"])
        for st in STUDIES:
            for i, which in enumerate(("new", "ref")):
                x = P[st]["facts"][which]
                au = x["audit"] or {}
                w.writerow([st, which, x["run_id"], x["n_agent"], x["n_tool_llm"], x["outcome"],
                            "/".join(map(str, x["sm"] or [])), x["claims_sha256"][:16] if x["claims_sha256"] else "",
                            x["state_sha256"][:16] if x["state_sha256"] else "", x["e7_rows"], len(x["e7_mismatch"]),
                            au.get("matched"), au.get("n_calls"), au.get("foreign_tasks"), x["wall_s"],
                            P[st]["step_secs"][i], x["max_agent_s"]])
    for k, v in preds.items():
        print(f"{k}: {'held' if v['held'] else 'NOT held'}  " +
              json.dumps({kk: vv for kk, vv in v.items() if kk != 'held'}, ensure_ascii=False, default=str)[:300])
    print("decision:", R["decision"])
    if dm is not None:
        for p in dm["pairs"]:
            print(f"demo {p['new'][-4:]} vs {p['ref'][-4:]}: {p['category']} at {p['stream']} (position "
                  f"{p['position']}), expected {p['expected']}: {'ok' if p['ok'] else 'WRONG'}")
    bad = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(f"{len(checks)} checks, {len(bad)} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
