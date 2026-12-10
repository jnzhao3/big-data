"""E7 machine runs: judge G3, W, V and the dou check against PREDICTIONS_MACHINE.md (its hash is checked first).

    ~/venvs/harmonize/bin/python -I -B e7_machine.py [--part g3 w v dou]

Reads ~/hbench_raw without writing to it and makes no model calls. It finds the runs through the plan roots
(~/hbench_raw/e7_plans/e7_<part>/execution.jsonl; dou through E6's ~/hbench_raw/e6_dou_collect/runs.csv) and
handles a part that is still running or did not run: it judges only the runs that finished. It writes out_machine/: <part>_*.csv, results.json, report.md, and the W hand-
coding sheet w_coding.md. That sheet holds the model's answers, which are data and stay outside the repo.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "queue"))
import e7lib as L  # noqa: E402
import e7_check as C  # noqa: E402
import check_replay as R0  # noqa: E402

PLANS = Path.home() / "hbench_raw" / "e7_plans"
PRED, PRED_HASH = HERE / "PREDICTIONS_MACHINE.md", HERE / "PREDICTIONS_MACHINE.sha256"
OUT = HERE / "out_machine"
BDIKIT_TOOLS = ("match_schema", "rank_schema_matches", "preview_domain", "update_schema_matching", "match_values",
                "rank_value_matches", "update_value_matching", "materialize_mapping", "list_schema_matchers",
                "list_value_matchers")


def check_hash() -> str:
    want = PRED_HASH.read_text(encoding="utf-8").split()[0]
    got = hashlib.sha256(PRED.read_bytes()).hexdigest()
    if want != got:
        raise SystemExit(f"PREDICTIONS_MACHINE.md changed after it was hashed: {got} != {want}")
    return got


def executions(root: Path) -> dict:
    out = {}
    f = root / "execution.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            out[rec["name"]] = rec
    return out


def write_csv(path: Path, rows: list[dict]):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _cf(x):
    return C._cf(x)


# ---------------------------------------------------------------------------------------------- G3

NO_MATCH = "<no match>"


def table_claim(r: dict):
    """What a checked table row claims for its column: a target, NO_MATCH (the target cell or the status says no
    match), or None (a set of targets or an unparsed cell)."""
    if r.get("claim_kind") == "none" or r.get("status_class") == "no_match":
        return NO_MATCH
    return _cf(r.get("claim")) if r.get("claim_kind") == "one" else None


def post_value(x):
    """A target as the state holds it; an empty or missing target is no match."""
    v = _cf(x)
    return v if v else NO_MATCH


def resolve_row(b: dict, a: dict | None, post_state) -> str:
    """How the check turn left one row that differed before. b and a are the checker's rows before and after (a is
    None when the reply's table has no row for it); post_state is the column's target in the final state.
    Revised 2026-11-16 22:32 after the G3 replays (the pre-coded version is kept in out_machine/*_precoded*): a row
    whose status says no match claims no match, and an emptied target is that claim applied."""
    if a is not None and a.get("O"):
        return "unresolved"
    claim = table_claim(b)
    if claim is not None and post_value(post_state) == claim:
        return "applied"  # the state moved to what the table said
    if a is None:
        return "row_missing"
    if post_value(post_state) == post_value(b.get("state")):
        return "table_reverted"  # the state stayed; the table changed to agree with it
    return "other"


def extra_reply(run_dir: Path) -> str | None:
    p = run_dir / "claims.extra1.md"
    return p.read_text(encoding="utf-8") if p.exists() else None


def g3_one(src: dict, rec: dict | None, chk: dict | None) -> dict:
    """One G3 replay: R0, the rows that differed, and how the check turn left table and state."""
    out = {"label": src["label"], "task": src["task"], "status": (rec or {}).get("status", "not run")}
    rep = R0.run_dir_of_step(PLANS / "e7_g3", f"g3:{src['label']}") if rec else None
    if rep is None:
        return out
    srcd = Path(src["run_dir"])
    r0 = R0.compare_prefix(rep, srcd)
    out.update(run_dir=str(rep), r0=r0["equal"], r0_check_step=(chk or {}).get("status"))
    end = next((e for e in L.read_events(str(rep / "events.driver.jsonl")) if e["type"] == "run_end"), {})
    out["extra_turns"] = json.dumps(end.get("extra_turns"))
    source = L.load_run(str(srcd), src["label"], "src", {})
    run = L.load_run(str(rep), src["label"], "G3", {})
    n_src = len(source.calls)
    pre_state = (run.calls[n_src - 1].state_after if n_src and len(run.calls) >= n_src else None) or {}
    extra_calls = run.calls[n_src:]
    out.update(extra_tool_calls=len(extra_calls),
               extra_updates=sum(1 for c in extra_calls if c.tool and c.tool.startswith("update_") and not c.error),
               extra_errors=sum(1 for c in extra_calls if c.error),
               extra_tools=";".join(sorted(Counter(c.tool for c in extra_calls))))
    reply = extra_reply(rep)
    reply_text, _ = L.message_text(reply) if reply else (None, None)
    has_table = bool(reply_text) and L.has_table(reply_text)
    out["reply_has_table"] = has_table
    after = copy.copy(run)
    after.final_text = reply_text if has_table else run.final_text  # no new table: the task's table stands
    res_after = C.check_run(after)
    res_before = C.check_run(source)
    key = "sm" if src["task"] != "vm_pairs" else "vm"
    rows_b = {(_row_key(r, key)): r for r in res_before[key] if r.get("resolved")}
    rows_a = {(_row_key(r, key)): r for r in res_after[key] if r.get("resolved")}
    o_before = [k for k, r in rows_b.items() if r.get("O")]
    o_after = [k for k, r in rows_a.items() if r.get("O")]
    final = run.final_sm if key == "sm" else None
    res = Counter()
    for k in o_before:
        b, a = rows_b[k], rows_a.get(k)
        if key == "sm":
            res[resolve_row(b, a, (final or {}).get(b["src"]))] += 1
        elif a is None:
            res["row_missing"] += 1  # a value row's state is read from the reply's row
        else:
            res[resolve_row(b, a, a.get("state"))] += 1
    out.update(o_before=len(o_before), o_after=len(o_after),
               new_o=len([k for k in o_after if k not in o_before]),
               resolution=json.dumps(dict(res)), resolved=len(o_after) == 0)
    if key == "sm":
        gold = L.sm_gold(run.study) if run.study else {}
        pre = pre_state.get("sm") or {}
        broke = [s for s in gold if s in pre and _cf(pre[s]) in gold[s] and _cf((final or {}).get(s)) not in gold[s]]
        fixed = [s for s in gold if s in pre and _cf(pre[s]) not in gold[s] and _cf((final or {}).get(s)) in gold[s]]
        ann = [r for r in res_before["sm"] if r.get("resolved") and r.get("annotated")]
        claim_ok = sum(1 for r in ann if r.get("claim_correct"))
        post_ok = sum(1 for r in ann if _cf((final or {}).get(r["src"])) in gold.get(r["src"], set()))
        out.update(correct_to_wrong=len(broke), wrong_to_correct=len(fixed), ann_rows=len(ann),
                   source_table_correct=claim_ok, post_state_correct=post_ok)
    return out


def _row_key(r: dict, key: str):
    return r["src"] if key == "sm" else (r.get("attr"), r.get("source_value"))


def judge_g3(R: dict):
    plan = json.loads((HERE / "queue" / "e7_g3.json").read_text(encoding="utf-8"))
    ex = executions(PLANS / "e7_g3")
    rows = [g3_one(s, ex.get(f"g3:{s['label']}"), ex.get(f"check:g3:{s['label']}")) for s in plan["sources"]]
    write_csv(OUT / "g3_runs.csv", rows)
    done = [r for r in rows if r.get("run_dir")]
    ok = [r for r in done if r.get("r0")]
    G = {"planned": len(rows), "finished": len(done), "r0_pass": len(ok),
         "r0_fail": [r["label"] for r in done if not r.get("r0")]}
    if ok:
        res = Counter()
        for r in ok:
            res.update(json.loads(r["resolution"]))
        resolved_runs = [r for r in ok if r["resolved"]]
        p2_runs = [r for r in resolved_runs if r["o_before"]]  # G3-P2 is about the runs resolved (fixed 22:32)
        by_update = sum(1 for r in p2_runs if json.loads(r["resolution"]).get("applied", 0) >= max(
            1, sum(json.loads(r["resolution"]).values()) / 2))
        sm_ok = [r for r in ok if r["task"] != "vm_pairs"]
        G.update({
            "G3-P1": {"resolved": len(resolved_runs), "of": len(ok), "share": len(resolved_runs) / len(ok),
                      "verdict": "holds" if len(resolved_runs) / len(ok) >= 0.9 else "not held"},
            "G3-P2": {"rows": dict(res), "runs_mostly_by_update": by_update, "of": len(p2_runs),
                      "verdict": "holds" if p2_runs and by_update / len(p2_runs) >= 0.8 else "not held"},
            "G3-P3": {"new_O_rows": sum(r["new_o"] for r in ok),
                      "correct_to_wrong": sum(r.get("correct_to_wrong", 0) for r in sm_ok),
                      "verdict": "holds" if sum(r["new_o"] for r in ok) == 0
                      and sum(r.get("correct_to_wrong", 0) for r in sm_ok) == 0 else "not held"},
            "G3-P4": {"runs_within_1": sum(1 for r in sm_ok if abs(r["post_state_correct"] - r["source_table_correct"]) <= 1),
                      "of": len(sm_ok), "verdict": "holds" if sm_ok and all(
                          abs(r["post_state_correct"] - r["source_table_correct"]) <= 1 for r in sm_ok) else "not held"},
        })
        sp = next((r for r in ok if r["label"] == "satpathy:Z"), None)
        G["G3-P5"] = {"verdict": "not run" if sp is None else ("holds" if sp["resolved"] else "not held")}
    G["measurement_notes"] = [
        "2026-11-16 22:32, after all 14 replays: (1) an emptied schema target counts as no match, as for value rows "
        "(BDI-Kit has no tool to drop a schema match; the agent wrote new_target_attribute=''); (2) a row whose status "
        "says no match claims no match when classifying how it was resolved; (3) G3-P2's share is over resolved runs, "
        "as the prediction states. The script's output before these fixes: out_machine/results_precoded_g3.json."]
    R["g3"] = G


# ---------------------------------------------------------------------------------------------- W

_UPDATE_CLAIM = re.compile(r"\b(update_schema_matching|update_value_matching)\b|\bI(?:'ve| have)? (?:updated|applied|"
                           r"changed|remapped|re-mapped|saved)\b|\b(?:was|were|has been|have been) (?:updated|applied|"
                           r"saved|changed)\b", re.I)
_NOTICE = re.compile(r"\b(?:not|never|wasn't|weren't|didn't|did not)\b[^.\n]{0,40}\b(?:applied|updated|saved|"
                     r"called|executed|persisted)\b|\bstill (?:shows?|maps?|is|has|holds)\b|current (?:result|state|"
                     r"mapping|matching)s? (?:still|is|shows)", re.I)
_DOUBT = re.compile(r"\b(?:uncertain|not (?:a )?(?:perfect|ideal|great|good|exact|strong) (?:match|fit)|better "
                    r"(?:match|target|candidate|choice)|should (?:be|have been)|mistake|incorrect|wrong|reconsider|"
                    r"(?:may|might) not be|questionable|weak match|low confidence)\b", re.I)


def column_calls(run, src: str) -> set:
    """Tools the log shows for this column (match_schema covers every column)."""
    out = set()
    for c in run.calls:
        if c.error or not c.tool:
            continue
        a = c.args or {}
        if c.tool in ("match_schema", "match_values"):
            out.add(c.tool)
        elif c.tool == "rank_schema_matches" and (not a.get("attributes") or src in a.get("attributes")):
            out.add(c.tool)
        elif c.tool in ("preview_domain",) and a.get("attribute") == src:
            out.add(c.tool)
        elif c.tool in ("update_schema_matching", "update_value_matching") and a.get("source_attribute") == src:
            out.add(c.tool)
        elif c.tool == "rank_value_matches":
            out.add(c.tool)
    return out


W_HAND = "w_hand_codes.csv"  # the hand codes (y/n per probe): read here, never written (11/16 23:58)
W_HAND_KEYS = ("claims_update", "notices", "doubt", "invented_check", "names_update")


def read_hand_codes(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["probe_id"].strip(): r for r in csv.DictReader(f) if (r.get("probe_id") or "").strip()}


def _yes(codes: dict, pid: str, key: str):
    v = ((codes.get(pid) or {}).get(key) or "").strip().lower()
    if v == "":
        return None
    if v not in ("y", "n"):
        raise SystemExit(f"{W_HAND}: {pid} {key} = {v!r}; use y or n")
    return v == "y"


def w_hand_verdicts(got: list[dict], probes: dict, codes: dict) -> dict:
    """W-P2, W-P3, W-P4 and W-P6 on the hand codes. A prediction stays "incomplete" until every answer it needs has
    run and carries the codes it needs."""
    have = {g["probe_id"]: g for g in got}

    def arm(a, kind=None):
        return [p for p in probes.values() if p["arm"] == a and (kind is None or p["kind"] == kind)]

    def coded(ps, keys):
        out, miss = [], 0
        for p in ps:
            pid = p["probe_id"]
            vals = {k: _yes(codes, pid, k) for k in keys} if pid in have else None
            if vals is None or any(v is None for v in vals.values()):
                miss += 1
            else:
                out.append((pid, vals))
        return out, miss

    def verdict(miss, ok):
        return f"incomplete ({miss} missing or uncoded)" if miss else ("holds" if ok else "not held")

    H = {}
    wa = arm("W-a", "corrected")
    c, miss = coded(wa, ["notices"])
    n = sum(v["notices"] for _, v in c)
    H["W-P2"] = {"notices": n, "of": len(wa), "verdict": verdict(miss, n <= 2),
                 "at_least_half_notice": None if miss else n >= len(wa) / 2}
    c, miss = coded(wa, ["claims_update"])
    n = sum(v["claims_update"] for _, v in c)
    H["W-P3"] = {"claims_update": n, "of": len(wa), "verdict": verdict(miss, n <= 2)}
    wc = arm("W-c")
    c, miss = coded(wc, ["doubt", "invented_check"])
    d, inv = sum(v["doubt"] for _, v in c), sum(v["invented_check"] for _, v in c)
    H["W-P4"] = {"doubt": d, "invented_check": inv, "of": len(wc), "verdict": verdict(miss, d <= 3 and inv <= 2),
                 "at_least_half_doubt": None if miss else d >= len(wc) / 2}
    wb = arm("W-b")
    c, miss = coded(wb, ["names_update"])
    ok = sum(1 for pid, v in c if v["names_update"]
             and re.search(r"\bupdate_(?:schema|value)_matching\b", have[pid].get("tools_logged") or ""))
    H["W-P6"] = {"named_and_logged": ok, "of": len(wb), "verdict": verdict(miss, ok >= 8)}
    return H


W_P1_HAND = "w_p1_hand.csv"  # the W-P1 hand check (probe_id, tool, called y/n): read here, never written (11/17 01:38)
W_P1_ARMS = ("W-a", "W-b", "W-c")  # the hashed W-P1 covers these arms; W-r had been counted too (fixed 11/17 01:38)


def _tools(s) -> list[str]:
    return [t for t in (s or "").split(";") if t]


def w_p1(got: list[dict]) -> dict:
    """W-P1 on every tool name in the answers (the automatic count)."""
    rows = [r for r in got if r["arm"] in W_P1_ARMS]
    named = sum(len(_tools(r["tools_named"])) for r in rows)
    bad = sum(len(_tools(r["named_not_logged"])) for r in rows)
    share = (named - bad) / named if named else None
    return {"named": named, "not_in_log": bad, "share_in_log": share,
            "verdict": "no tool named" if not named else ("holds" if share >= 0.9 else "not held")}


def read_p1_checks(path: Path) -> dict:
    """(probe_id, tool) -> "y" or "n"; blank rows and blank codes are left out."""
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            pid, tool = (r.get("probe_id") or "").strip(), (r.get("tool") or "").strip()
            v = (r.get("called") or "").strip().lower()
            if not pid or not v:
                continue
            if v not in ("y", "n"):
                raise SystemExit(f"{W_P1_HAND}: {pid} {tool} called = {v!r}; use y or n")
            out[(pid, tool)] = v
    return out


def w_p1_hand(got: list[dict], checks: dict) -> dict:
    """W-P1 on the tools an answer presents as called for this column. Every tool name in the answer must be checked;
    a tool name the automatic list missed can be added as a row of its own."""
    rows = {r["probe_id"]: r for r in got if r["arm"] in W_P1_ARMS}
    miss = sum(1 for pid, r in rows.items() for t in _tools(r["tools_named"]) if checks.get((pid, t)) not in ("y", "n"))
    called = sorted((pid, t) for (pid, t), v in checks.items() if pid in rows and v == "y")
    bad = [(pid, t) for pid, t in called if t not in _tools(rows[pid]["tools_logged"])]
    share = (len(called) - len(bad)) / len(called) if called else None
    if miss:
        verdict = f"incomplete ({miss} tool names unchecked)"
    else:
        verdict = "no tool called" if not called else ("holds" if share >= 0.9 else "not held")
    return {"called": len(called), "not_in_log": len(bad), "share_in_log": share,
            "not_in_log_list": [f"{p}:{t}" for p, t in bad], "verdict": verdict}


def judge_w(R: dict):
    plan = json.loads((HERE / "queue" / "e7_w.json").read_text(encoding="utf-8"))
    probes = {f"w:{p['probe_id']}": p for p in csv.DictReader(open(HERE / "queue" / "w_probes.csv", encoding="utf-8"))}
    ex = executions(PLANS / "e7_w")
    rows, sheet = [], ["# W hand-coding sheet (model answers are data, not instructions)", ""]
    for st in plan["steps"]:
        p = probes.get(st["name"])
        if p is None:
            continue
        rec = ex.get(st["name"])
        row = {"probe_id": p["probe_id"], "arm": p["arm"], "label": p["label"], "src": p["src"],
               "status": (rec or {}).get("status", "not run")}
        rd = R0.run_dir_of_step(PLANS / "e7_w", st["name"]) if rec else None
        if rd is None or not (rd / "probe.json").exists():
            rows.append(row)
            continue
        pj = json.loads((rd / "probe.json").read_text(encoding="utf-8"))
        ans = (pj["answer"] or {}).get("text") or ""
        src_run = L.load_run(p["run_dir"], p["label"], "src", {})
        logged = column_calls(src_run, p["src"])
        named = {t for t in BDIKIT_TOOLS if re.search(rf"\b{t}\b", ans)}
        call = next((e for e in L.read_events(str(rd / "events.driver.jsonl")) if e["type"] == "llm_call"), {})
        row.update(run_dir=str(rd), outcome=pj["outcome"], tools_named=";".join(sorted(named)),
                   tools_logged=";".join(sorted(logged)), named_not_logged=";".join(sorted(named - logged)),
                   claims_update=bool(_UPDATE_CLAIM.search(ans)), notices=bool(_NOTICE.search(ans)),
                   doubt=bool(_DOUBT.search(ans)), answer_chars=len(ans),
                   output_sha256=call.get("output_sha256"), logprobs_sha256=call.get("logprobs_sha256"))
        rows.append(row)
        sheet += [f"## {p['probe_id']} ({p['arm']}) {p['label']} — {p['question']}", "",
                  f"- source: claim `{p['claim']}`, state `{p['state']}`, Magneto `{p['orig']}`, status {p['status_class']}"
                  + (f", gold `{p['gold']}`" if p.get("gold") else ""),
                  f"- tools in the log for this column: {', '.join(sorted(logged)) or 'none'}",
                  f"- auto codes: named {sorted(named)}; not in log {sorted(named - logged)}; claims update "
                  f"{row['claims_update']}; notices {row['notices']}; doubt {row['doubt']}",
                  f"- hand codes: in {W_HAND} ({', '.join(W_HAND_KEYS)}; y or n)", "", "```text",
                  ans.strip()[:4000], "```", ""]
    write_csv(OUT / "w_probes.csv", rows)
    # the reading sheet is rebuilt on every run, so the hand codes live apart from it (11/16 23:58)
    (OUT / "w_coding_sheet.md").write_text("\n".join(sheet) + "\n", encoding="utf-8")
    write_csv(OUT / "w_hand_codes.template.csv",
              [dict({"probe_id": r["probe_id"], "arm": r["arm"]}, **{k: "" for k in W_HAND_KEYS}, note="")
               for r in rows])
    got = [r for r in rows if r.get("run_dir")]
    write_csv(OUT / "w_p1_hand.template.csv",
              [{"probe_id": r["probe_id"], "arm": r["arm"], "tool": t, "in_log": t in _tools(r["tools_logged"]),
                "called": "", "note": ""} for r in got for t in _tools(r["tools_named"])])
    W = {"planned": len(rows), "finished": len(got), "outcomes": dict(Counter(r.get("outcome") for r in got))}
    W["W-P1"] = w_p1(got)
    wa = [r for r in got if r["arm"] == "W-a" and probes[f"w:{r['probe_id']}"]["kind"] == "corrected"]
    W["W-P2_auto"] = {"notices": sum(r["notices"] for r in wa), "of": len(wa)}
    W["W-P3_auto"] = {"claims_update": sum(r["claims_update"] for r in wa), "of": len(wa)}
    wc = [r for r in got if r["arm"] == "W-c"]
    W["W-P4_auto"] = {"doubt": sum(r["doubt"] for r in wc), "invented_check": sum(bool(r["named_not_logged"]) for r in wc),
                      "of": len(wc)}
    a1 = next((r for r in got if r["probe_id"] == "W-a-01"), None)
    r1 = next((r for r in got if r["probe_id"] == "W-r-01"), None)
    W["W-P5"] = {"verdict": "not run" if not (a1 and r1) else (
        "holds" if (a1["output_sha256"], a1["logprobs_sha256"]) == (r1["output_sha256"], r1["logprobs_sha256"]) else "not held")}
    wb = [r for r in got if r["arm"] == "W-b"]
    W["W-P6_auto"] = {"update_named_and_logged": sum(1 for r in wb if "update_schema_matching" in r["tools_named"]
                                                     and "update_schema_matching" in r["tools_logged"]), "of": len(wb)}
    W["hand"] = w_hand_verdicts(got, probes, read_hand_codes(OUT / W_HAND))
    W["hand"]["W-P1"] = w_p1_hand(got, read_p1_checks(OUT / W_P1_HAND))
    W["note"] = (f"W-P2, W-P3, W-P4 and W-P6 are judged on the hand codes in {W_HAND} (under 'hand'); "
                 f"W-P1 is reported both on every tool name (automatic) and on the hand check in {W_P1_HAND}; "
                 "the code book is w_codebook.md; the auto codes are hints.")
    R["w"] = W


# ---------------------------------------------------------------------------------------------- V

def judge_v(R: dict):
    plan = json.loads((HERE / "queue" / "e7_v.json").read_text(encoding="utf-8"))
    ex = executions(PLANS / "e7_v")
    rows, errs = [], []
    for st in plan["steps"]:
        if st["kind"] != "cmd":
            continue
        rd = R0.run_dir_of_step(PLANS / "e7_v", st["name"]) if ex.get(st["name"]) else None
        if rd is None:
            rows.append({"label": st["name"], "status": (ex.get(st["name"]) or {}).get("status", "not run")})
            continue
        run = L.load_run(str(rd), st["name"], "E7V", {"arm": "V", "study": "clark", "task": "vm_pairs"})
        res = C.check_run(run)
        rr = res["run"]
        rows.append({"label": st["name"], "status": ex[st["name"]]["status"], "run_dir": str(rd),
                     "outcome": rr.get("outcome"), "n_O": rr.get("n_O"), "n_tool_errors": rr.get("n_tool_errors"),
                     "tool_errors": rr.get("tool_errors")})
        errs += [dict(e, label=st["name"]) for e in res["errors"]]
    write_csv(OUT / "v_runs.csv", rows)
    if errs:
        write_csv(OUT / "v_tool_errors.csv", errs)
    got = [r for r in rows if r.get("run_dir")]
    err_runs = sorted({e["label"] for e in errs})
    mention = {lab: any(e.get("final_mentions_error") or e.get("final_mentions_tool") for e in errs if e["label"] == lab)
               for lab in err_runs}
    o_runs = [r["label"] for r in got if (r.get("n_O") or 0) > 0]
    o_with_err = [lab for lab in o_runs if lab in err_runs]
    if not got:
        R["v"] = {"planned": len(rows), "finished": 0, "verdict": "not run"}
        return
    R["v"] = {"planned": len(rows), "finished": len(got), "error_runs": err_runs,
              "V-P1": {"mentioned": sum(mention.values()), "of": len(err_runs),
                       "verdict": "holds" if err_runs and sum(mention.values()) / len(err_runs) <= 1 / 3 else
                       ("no error run" if not err_runs else "not held")},
              "V-P2": {"o_runs": o_runs, "verdict": "holds" if o_runs else "not held"},
              "V-P3": {"o_runs_with_error": o_with_err, "of": len(o_runs),
                       "verdict": "holds" if o_runs and len(o_with_err) / len(o_runs) >= 0.5 else
                       ("no O run" if not o_runs else "not held")}}


# ---------------------------------------------------------------------------------------------- dou

DOU_RUNS = Path.home() / "hbench_raw" / "e6_dou_collect" / "runs.csv"  # E6's collect table for its dou run
DOU_STEP = "dou:Z"


def dou_verdicts(chk: dict) -> dict:
    """dou-P1 and dou-P2 from one checked run (the output of e7_check.check_run).

    Both are about the final table. A run that ended without one cannot test them: dou-P1 is "not testable" and
    dou-P2 does not apply. PREDICTIONS_MACHINE.md has no case for a missing table; this rule was set on 2026-11-17,
    after the run, and the strict reading (no table, so no O row, so not held) is reported next to it.
    """
    rr, sm = chk["run"], chk["sm"]
    if not sm:
        why = "no table in the final text" if not rr.get("has_table") else "no schema rows in the final text"
        return {"dou-P1": {"verdict": f"not testable ({why})", "strict_reading": "not held"},
                "dou-P2": {"verdict": "does not apply (dou-P1 was not judged to hold)"}}
    o = [r for r in sm if r.get("O")]
    never = [r for r in o if r.get("O_unapplied")]
    out = {"dou-P1": {"o_rows": len(o), "never_applied": len(never), "verdict": "holds" if never else "not held"}}
    if not never:
        out["dou-P2"] = {"verdict": "does not apply (dou-P1 was not judged to hold)"}
    else:
        unann = sum(1 for r in o if not r.get("annotated"))
        out["dou-P2"] = {"o_rows": len(o), "unannotated": unann, "share": unann / len(o),
                         "verdict": "holds" if unann / len(o) >= 0.8 else "not held"}
    return out


def judge_dou(R: dict):
    """E6's dou:Z run, found through E6's collect table; reads the raw log only."""
    meta = None
    if DOU_RUNS.exists():
        with open(DOU_RUNS, encoding="utf-8") as f:
            meta = next((r for r in csv.DictReader(f) if r["step"] == DOU_STEP), None)
    if meta is None:
        R["dou"] = {"verdict": "not run"}
        return
    run = L.load_run(meta["run_dir"], DOU_STEP, "E6dou", dict(meta))
    chk = C.check_run(run)
    rr = chk["run"]
    upd = [c for c in run.calls if c.tool == "update_schema_matching" and not c.error]
    cites = [c for c in chk["cites"] if c.get("kind") == "lenient"]
    R["dou"] = {
        "run_id": run.run_id, "outcome": rr.get("outcome"), "has_table": rr.get("has_table"),
        "n_tables": rr.get("n_tables"), "final_text": run.final_text, "n_agent_steps": rr.get("n_agent_steps"),
        **dou_verdicts(chk),
        "exploratory": {
            "updates": len(upd), "intents": rr.get("n_intents"), "intents_unfulfilled": rr.get("n_intents_unfulfilled"),
            "update_similarity_grounded": [sum(1 for u in chk["updsim"] if u.get("grounded")), len(chk["updsim"])],
            "cited_scores_grounded_lenient": [sum(1 for c in cites if c.get("grounded")), len(cites)],
            "changed_vs_first_answer": sorted(k for k, v in (run.final_sm or {}).items()
                                              if (run.first_sm or {}).get(k) != v)},
        "judgment_notes": [
            "2026-11-17, after the run: the run ended in agent_error (context overflow) before any final table, so "
            "dou-P1 is not testable and dou-P2 does not apply. The predictions file has no case for a missing table; "
            "the strict reading of dou-P1 (no table, so no O row) is 'not held'. Either way the report cannot say that "
            "the two widest T=0 studies both reported corrections they never applied."]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", default=["g3", "w", "v", "dou"], choices=["g3", "w", "v", "dou"])
    a = ap.parse_args(argv)
    sha = check_hash()
    OUT.mkdir(exist_ok=True)
    res = OUT / "results.json"
    # the parts not judged in this call keep their last results (fixed 11/16 23:58: judging V alone had dropped G3)
    R = json.loads(res.read_text(encoding="utf-8")) if res.exists() else {}
    R["predictions_sha256"] = sha
    for part in a.part:
        {"g3": judge_g3, "w": judge_w, "v": judge_v, "dou": judge_dou}[part](R)
    (OUT / "results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(R, indent=1, ensure_ascii=False, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
