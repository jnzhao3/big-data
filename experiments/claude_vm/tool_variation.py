#!/usr/bin/env python3
"""How the tool calls of repeated runs of one configuration vary.

Usage:
  python tool_variation.py --clean-open [--out FILE]   every finished open oracle run launched with the fixed
                                                       environment (entrypoint sdk-cli, recorded launch_env, no probe prompt)
  python tool_variation.py ID [ID ...] [--out FILE]    chosen runs: full session ids or unique prefixes
  [--root DIR]                                         log root (default: $MATCH_EVAL_LOG_ROOT or ~/hbench_raw/claude_vm)

Per run it reads transcripts/<id>/main.jsonl (what the model wrote and saw), server/<id>.jsonl (the matcher's own log,
with default arguments filled in), runs/<id>/items.vm.csv (scored answers) and runs/<id>/stream.jsonl (plugins loaded
at startup, cost, tokens). It prints a Markdown report.

Thinking blocks are left out of every comparison: the transcript holds only a summary of them.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import re
import statistics
from pathlib import Path

import pandas as pd

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
LOOKUPS = ("describe_study", "list_values", "profile_column", "sample_rows", "list_permissible", "search_permissible",
           "describe_attribute")
MATCHER = LOOKUPS + ("submit_value_matches", "get_progress")
# One letter per kind of step: Tool loading, Describe study, source Values, Lookups in the GDC model, Bash,
# Submit, proGress. A turn's label lists the kinds of all its calls.
PHASE = {"ToolSearch": "T", "describe_study": "D", "list_values": "V", "profile_column": "V", "sample_rows": "V",
         "list_permissible": "L", "search_permissible": "L", "describe_attribute": "L", "Bash": "B",
         "submit_value_matches": "S", "get_progress": "G",
         "Read": "F", "Write": "F", "Edit": "F", "MultiEdit": "F", "Glob": "F", "Grep": "F"}
PHASE_ORDER = "TDVLBFSG"
FILE_TOOLS = ("Read", "Write", "Edit", "MultiEdit", "Glob", "Grep")


def mask(s: str) -> str:
    return UUID.sub("<id>", s)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) and b.get("type") == "text"
                         else json.dumps(b, sort_keys=True) for b in content)
    return json.dumps(content, sort_keys=True)


def _json(s: str):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None


# ---------------------------------------------------------------------------------------------------------- loading

def load_index(root: Path) -> dict:
    idx = json.loads((root / "session_index.json").read_text())
    return idx.get("sessions", idx) if isinstance(idx, dict) else {v["session_id"]: v for v in idx}


def clean_open_runs(idx: dict) -> list[str]:
    ok = [s for s, e in idx.items()
          if e.get("mode") == "oracle" and e.get("open_tools") and e.get("entrypoint") == "sdk-cli"
          and e.get("launch_env") and not e.get("prompt_file") and e.get("status") == "finished"
          and e.get("claude_exit_code") == 0 and (e.get("calibration_all") or {}).get("n")]
    return sorted(ok, key=lambda s: idx[s].get("start_time") or "")


def start_context(path: Path) -> list[tuple[str, str]]:
    """Everything the model is given before its first reply (prompt, attachments, system prompt and tools),
    with session ids masked."""
    parts = []
    for line in path.open():
        x = json.loads(line)
        if x.get("type") == "assistant":
            break
        if x.get("attachment"):
            parts.append(("attachment " + x["attachment"].get("type", "?"), json.dumps(x["attachment"], sort_keys=True)))
        m = x.get("message")
        if isinstance(m, dict) and x.get("type") == "user":
            parts.append(("prompt", json.dumps(m.get("content"), sort_keys=True)))
        if x.get("type") == "api-request-shape":
            parts.append(("system prompt and tools", json.dumps(x.get("shape"), sort_keys=True)))
    return [(k, mask(v)) for k, v in parts]


def parse_transcript(path: Path) -> list[dict]:
    """One entry per assistant reply (turn): its blocks in order, and its tool calls with their results."""
    turns, order, results, errors, seen = {}, [], {}, set(), set()
    for line in path.open():
        x = json.loads(line)
        m = x.get("message") if isinstance(x.get("message"), dict) else {}
        content = m.get("content") if isinstance(m.get("content"), list) else []
        if x.get("type") == "assistant":
            mid = m.get("id") or x.get("uuid")
            for b in content:
                kind = b.get("type")
                # Replies are logged as they stream, so blocks repeat; tool calls repeat with the same id.
                key = b.get("id") if kind == "tool_use" else (mid, kind, b.get("text") or b.get("thinking")
                                                              or b.get("signature", ""))
                if key in seen:
                    continue
                seen.add(key)
                if mid not in turns:
                    turns[mid] = {"blocks": [], "calls": []}
                    order.append(mid)
                t = turns[mid]
                if kind == "text":
                    t["blocks"].append(("text", b["text"]))
                elif kind in ("thinking", "redacted_thinking"):
                    t["blocks"].append(("thinking", b.get("thinking", "")))
                elif kind == "tool_use":
                    c = {"id": b["id"], "name": b["name"].replace("mcp__matcher__", ""), "input": b.get("input") or {}}
                    t["blocks"].append(("call", c))
                    t["calls"].append(c)
        elif x.get("type") == "user":
            for b in content:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    results.setdefault(b.get("tool_use_id"), _text(b.get("content")))
                    if b.get("is_error"):
                        errors.add(b.get("tool_use_id"))
    out = []
    for i, mid in enumerate(order):
        t = turns[mid]
        t["index"] = i
        for c in t["calls"]:
            c["turn"] = i
            c["result"] = results.get(c["id"], "")
            c["error"] = c["id"] in errors
        out.append(t)
    return out


def attach_server(turns: list[dict], path: Path | None) -> int:
    """Pair each matcher call with its server log event. Returns the number of server events left unpaired."""
    events = [e for e in map(json.loads, path.open()) if e.get("event") == "tool_call"] if path else []
    used = set()
    for t in turns:
        for c in t["calls"]:
            if c["name"] not in MATCHER:
                continue
            cand = [i for i, e in enumerate(events) if i not in used and e.get("tool") == c["name"]]
            exact = [i for i in cand
                     if all((events[i].get("arguments") or {}).get(k, v) == v for k, v in c["input"].items())]
            pick = (exact or cand or [None])[0]
            if pick is not None:
                used.add(pick)
                c["server"] = events[pick]
    return len(events) - len(used)


def load_run(root: Path, sid: str, entry: dict) -> dict:
    turns = parse_transcript(root / "transcripts" / sid / "main.jsonl")
    start = start_context(root / "transcripts" / sid / "main.jsonl")
    server = next(iter(sorted((root / "server").glob(f"{sid}*.jsonl"))), None)
    unpaired = attach_server(turns, server)
    init, result = {}, {}
    stream = root / "runs" / sid / "stream.jsonl"
    if stream.exists():
        for line in stream.open():
            x = _json(line)
            if not isinstance(x, dict):
                continue
            if x.get("type") == "system" and x.get("subtype") == "init" and not init:
                init = x
            elif x.get("type") == "result":
                result = x
    items = pd.read_csv(root / "runs" / sid / "items.vm.csv", dtype=str, keep_default_na=False)
    items["confidence"] = pd.to_numeric(items["confidence"], errors="coerce")
    items["correct"] = items["correct"].str.lower().eq("true")
    items["pair"] = items.source_attribute + " → " + items.target_attribute
    usage = result.get("usage") or {}
    ws = root / "runs" / sid / "workspace"
    harness_files = {"CLAUDE.md", ".mcp.json", ".claude"}
    left = sorted(x.name for x in ws.iterdir() if x.name not in harness_files) if ws.is_dir() else None
    return {"sid": sid, "workspace_files": left, "start": start, "id": sid[:8], "entry": entry, "turns": turns, "calls": [c for t in turns for c in t["calls"]],
            "unpaired_server_events": unpaired,
            "plugins": sorted(p.get("name", "") if isinstance(p, dict) else str(p) for p in init.get("plugins") or []),
            "cost": result.get("total_cost_usd"), "minutes": (result.get("duration_ms") or 0) / 60000,
            "output_tokens": usage.get("output_tokens"),
            "thinking_tokens": (usage.get("output_tokens_details") or {}).get("thinking_tokens"), "items": items}


# ---------------------------------------------------------------------------------------------------------- helpers

def table(rows: list[dict]) -> str:
    if not rows:
        return "(none)\n"
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)).replace("|", "\\|").replace("\n", " ")
                                     for c in cols) + " |")
    return "\n".join(out) + "\n"


def call_sig(c: dict) -> str:
    return c["name"] + json.dumps(c["input"], sort_keys=True)


def lookup_key(c: dict) -> str:
    """What a lookup asks about, ignoring limits and search wording."""
    a, n = c["input"], c["name"]
    if n in ("list_values", "profile_column", "sample_rows"):
        k = f"{n} {a.get('column', '')}"
    elif n in ("list_permissible", "describe_attribute", "search_permissible"):
        k = f"{n} {a.get('attribute', '')}"
    else:
        k = n
    return k + (f" (from {a['offset']})" if a.get("offset") else "")


def arg_variant(c: dict) -> str:
    a = {k: v for k, v in c["input"].items() if k not in ("column", "attribute", "offset")}
    return ", ".join(f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}" for k, v in sorted(a.items())) or "defaults"


def failure(c: dict) -> str:
    """A failed call, named with its reason."""
    res = c["result"]
    if "has been denied" in res:
        why = "permission denied"
    elif "sandbox" in res.lower() or "operation not permitted" in res.lower():
        why = "blocked by the sandbox"
    else:
        why = res.strip().splitlines()[0][:50] if res.strip() else "error"
    target = c["input"].get("file_path") or c["input"].get("command", "")[:40]
    return f"{c['name']} {target} ({why})".replace("  ", " ")


def counts(c: collections.Counter, sep: str = "; ") -> str:
    return sep.join(f"{k} ×{n}" for k, n in c.most_common())


def same_value(a, b) -> bool:
    if str(a) == str(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def printed_matches(out: str) -> list[dict]:
    """Answers a script printed as JSON."""
    i = out.find("[")
    if i < 0:
        return []
    try:
        v, _ = json.JSONDecoder().raw_decode(out[i:])
    except json.JSONDecodeError:
        return []
    return [m for m in v if isinstance(m, dict) and "source_attribute" in m] if isinstance(v, list) else []


def printed_pair(out: str, source, target) -> bool:
    """Whether a script's output shows this source value followed closely by this target value, in any format
    (JSON fields, 'source target' tables). Numbers match as 4, 4.0 or 4.00."""
    tv = {str(target)}
    try:
        f = float(target)
        tv |= {repr(f), str(int(f))} if f.is_integer() else {repr(f)}
    except (TypeError, ValueError):
        pass
    s = re.escape(str(source))
    return any(re.search(rf"(?<![\w.]){s}(?![\w.])[^\n\d]{{0,40}}?(?<![\w.]){re.escape(t)}(?![\w.])", out)
               for t in tv)


def submit_matches(c: dict) -> list[dict]:
    ms = c["input"].get("matches", [])
    return ms if isinstance(ms, list) else []


# ---------------------------------------------------------------------------------------------------------- sections

def runs_section(runs: list[dict]) -> str:
    rows = []
    for r in runs:
        it = r["items"]
        cat = it[it.category == "categorical"]
        names = collections.Counter(c["name"] for c in r["calls"])
        rows.append({
            "run": r["id"], "start (UTC)": (r["entry"].get("start_time") or "")[11:16],
            "Claude Code": r["entry"].get("claude_version"),
            "chart plugin": "yes" if any("easel" in p for p in r["plugins"]) else "no",
            "turns with calls": sum(1 for t in r["turns"] if t["calls"]),
            "matcher calls": sum(v for k, v in names.items() if k in MATCHER),
            "lookups": sum(v for k, v in names.items() if k in LOOKUPS),
            "Bash": names.get("Bash", 0),
            "other tools": ", ".join(f"{k} {v}" for k, v in names.items()
                                     if k not in MATCHER and k not in ("Bash", "ToolSearch")) or "-",
            "submits": names.get("submit_value_matches", 0),
            "failed or refused": ", ".join(failure(c) for c in r["calls"] if c["error"]) or "-",
            "correct": f"{int(it.correct.sum())}/{len(it)}", "categorical": f"{int(cat.correct.sum())}/{len(cat)}",
            "Brier": (r["entry"].get("calibration_all") or {}).get("brier"),
            "cost": f"${r['cost']:.2f}" if r["cost"] else None, "minutes": f"{r['minutes']:.1f}",
            "output tokens": r["output_tokens"], "thinking tokens": r["thinking_tokens"]})
    unpaired = {r["id"]: r["unpaired_server_events"] for r in runs if r["unpaired_server_events"]}
    note = f"\nServer events not paired with a transcript call: {unpaired}\n" if unpaired else ""
    groups = collections.defaultdict(list)
    for r in runs:
        groups[repr(r["start"])].append(r)
    ordered = sorted(groups.values(), key=len, reverse=True)
    lines = [f"\nStarting input (prompt, attachments, system prompt and tools; session ids masked): "
             f"{len(groups)} distinct version(s)."]
    base = ordered[0][0]["start"]
    for g in ordered:
        diff = sorted({k for (k, a), (_, b) in zip(base, g[0]["start"]) if a != b}) if g is not ordered[0] else []
        if len(base) != len(g[0]["start"]):
            diff.append("number of parts")
        lines.append(f"- {', '.join(r['id'] for r in g)}" + (f": differs from the first group in {', '.join(diff)}"
                                                              if diff else ""))
    return "## 1. Runs\n\n" + table(rows) + note + "\n".join(lines) + "\n"


def determinism_section(runs: list[dict]) -> str:
    groups = collections.defaultdict(list)
    for r in runs:
        for c in r["calls"]:
            if c["name"] in LOOKUPS:
                args = (c.get("server") or {}).get("arguments") or c["input"]
                groups[(c["name"], json.dumps(args, sort_keys=True))].append((r["id"], mask(c["result"])))
    repeated = {k: v for k, v in groups.items() if len({rid for rid, _ in v}) > 1}
    differing = {k: v for k, v in repeated.items() if len({res for _, res in v}) > 1}
    out = ["## 2. Does the matcher answer the same call the same way?\n",
           f"- {len(groups)} distinct lookup calls (tool + arguments after defaults); {len(repeated)} of them were made "
           f"in more than one run.",
           f"- Calls whose results differ between runs: {len(differing)}."]
    for (name, args), v in list(differing.items())[:10]:
        out.append(f"  - {name} {args}: {len({res for _, res in v})} different results")
    return "\n".join(out) + "\n"


def lookups_section(runs: list[dict]) -> str:
    n = len(runs)
    per_run = {r["id"]: collections.Counter(lookup_key(c) for c in r["calls"] if c["name"] in LOOKUPS) for r in runs}
    variants = collections.defaultdict(collections.Counter)
    for r in runs:
        for c in r["calls"]:
            if c["name"] in LOOKUPS:
                variants[lookup_key(c)][arg_variant(c)] += 1
    keys = sorted(set().union(*per_run.values()), key=lambda k: (-sum(k in v for v in per_run.values()), k))
    rows = []
    for k in keys:
        made = [v[k] for v in per_run.values() if k in v]
        rows.append({"lookup": k, "runs": f"{len(made)}/{n}",
                     "calls per run": counts(collections.Counter(made), ", ") if set(made) != {1} else "1",
                     "arguments (calls)": counts(variants[k])})
    core = [k for k in keys if all(k in v for v in per_run.values())]
    sizes = [sum(v.values()) for v in per_run.values()]
    out = ["## 3. What each run looked up\n",
           f"- {len(core)} lookups are made by every run; {len(keys) - len(core)} by only some.",
           f"- Lookup calls per run: {min(sizes)}–{max(sizes)} (median {statistics.median(sizes)}).\n", table(rows)]
    return "\n".join(out)


def values_seen(r: dict) -> dict[str, set]:
    seen = collections.defaultdict(set)
    for c in r["calls"]:
        if c["name"] in ("list_permissible", "search_permissible"):
            res = _json(c["result"])
            if isinstance(res, dict):
                for v in (res.get("values") or []) + (res.get("results") or []):
                    if isinstance(v, dict) and "value" in v:
                        seen[res.get("attribute") or c["input"].get("attribute")].add(v["value"])
    return seen


def gold_seen_section(runs: list[dict]) -> str:
    rows = collections.defaultdict(lambda: collections.Counter())
    for r in runs:
        seen = values_seen(r)
        it = r["items"]
        for _, x in it[(it.category == "categorical") & ~it.correct].iterrows():
            golds = [g for g in x.gold.split("|") if g]
            shown = any(g in seen.get(x.target_attribute, ()) for g in golds)
            rows[(x.pair, x.key, x.gold)]["shown" if shown else "never shown"] += 1
    out = [{"wrong item": f"{p} | {k!r}", "answer key": g, "runs where a key value was shown": c["shown"],
            "runs where it never was": c["never shown"]} for (p, k, g), c in sorted(rows.items())]
    return ("### Did the run ever see the answer key's value?\n\nFor each categorical item a run got wrong: whether "
            "any value the answer key accepts appeared in that run's lookup results for the target attribute.\n\n"
            + table(out))


def order_section(runs: list[dict]) -> str:
    rows, firsts = [], []
    for r in runs:
        labels = []
        for t in r["turns"]:
            if t["calls"]:
                labels.append("".join(sorted({PHASE.get(c["name"], "?") for c in t["calls"]},
                                             key=PHASE_ORDER.find)))
        enc = " ".join(k if (m := len(list(g))) == 1 else f"{k}×{m}" for k, g in itertools.groupby(labels))
        first_submit = next((i for i, c in enumerate(r["calls"]) if c["name"] == "submit_value_matches"), len(r["calls"]))
        later = r["calls"][first_submit:]
        rows.append({"run": r["id"], "turn kinds": enc,
                     "calls per turn": " ".join(str(len(t["calls"])) for t in r["turns"] if t["calls"]),
                     "lookups after first submit": sum(c["name"] in LOOKUPS for c in later),
                     "Bash after first submit": sum(c["name"] == "Bash" for c in later)})
        first = {}
        for c in r["calls"]:
            first.setdefault(PHASE.get(c["name"], "?"), c["turn"] + 1)
        firsts.append({"run": r["id"], **{f"first {k}": first.get(k) for k in "VLBSG"}})
    # pairwise similarity of the lookups: shared lookups (Jaccard) and agreement on their order (by turn)
    jac, conc = [], []
    pos = {r["id"]: {} for r in runs}
    for r in runs:
        for c in r["calls"]:
            if c["name"] in LOOKUPS:
                pos[r["id"]].setdefault(lookup_key(c), c["turn"])
    for a, b in itertools.combinations(pos, 2):
        sa, sb = set(pos[a]), set(pos[b])
        jac.append(len(sa & sb) / len(sa | sb))
        agree = disagree = 0
        for x, y in itertools.combinations(sorted(sa & sb), 2):
            da, db = pos[a][x] - pos[a][y], pos[b][x] - pos[b][y]
            if da * db > 0:
                agree += 1
            elif da * db < 0:
                disagree += 1
        if agree + disagree:
            conc.append(agree / (agree + disagree))
    out = ["## 4. Order and grouping\n",
           "Turn kinds, one label per turn with calls: T tool loading, D describe study, V source values, "
           "L lookups in the GDC model, B Bash, F file tools (Read, Write, ...), S submit, G progress check; "
           "×n repeats.\n", table(rows),
           "\nTurn of the first call of each kind:\n", table(firsts)]
    if jac:
        out.append(f"\nPairs of runs: shared lookups (Jaccard) {min(jac):.2f}–{max(jac):.2f}, mean "
                   f"{statistics.mean(jac):.2f}. Order agreement for shared lookups made in different turns: "
                   f"{min(conc):.2f}–{max(conc):.2f}, mean {statistics.mean(conc):.2f} (1 = same order).\n")
    return "\n".join(out)


def bash_section(runs: list[dict]) -> str:
    rows, prov_rows = [], []
    for r in runs:
        family = dict(zip(r["items"].pair, r["items"].category))
        printed, outputs = {}, []
        prov = collections.Counter()
        for c in r["calls"]:
            if c["name"] == "Read":
                outputs.append(c["result"])
            if c["name"] == "Bash":
                cmd = c["input"].get("command", "")
                if "python" in cmd:
                    outputs.append(c["result"])
                tags = [t for t, p in (("ages", r"365\.25"), ("BMI", r"\bbmi\b"),
                                       ("tumor size", r"tumor_(length|width)|greatest_tumor|Tumor_Size"),
                                       ("categories", r"ethnicity|tumor_grade|ajcc|tissue_type")) if re.search(p, cmd, re.I)]
                if re.match(r"\s*ls\b", cmd):
                    tags.append("ls")
                writes = sorted(set(re.findall(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]w", cmd)
                                    + re.findall(r">\s*([^\s;|&<>]+\.json)", cmd)))
                reads = sorted(set(re.findall(r"(?:json\.load\(\s*)?open\(\s*['\"]([^'\"]+)['\"]\s*\)", cmd)))
                ms = printed_matches(c["result"])
                for m in ms:
                    printed[(m.get("source_attribute"), m.get("target_attribute"), str(m.get("source_value")))] = \
                        m.get("target_value")
                res = c["result"].strip()
                if "ls" in tags:
                    shown = "directory listing"
                elif res.startswith("<persisted-output>"):
                    shown = "too large: Claude Code saved it to a file and showed a preview"
                elif ms:
                    shown = f"{len(ms)} answers as JSON"
                else:
                    shown = res[:50] or "-"
                rows.append({"run": r["id"], "turn": c["turn"] + 1, "covers": ", ".join(tags) or "-",
                             "writes": ", ".join(writes) or "-", "reads": ", ".join(reads) or "-", "output": shown})
            elif c["name"] == "submit_value_matches":
                for m in submit_matches(c):
                    k = (m.get("source_attribute"), m.get("target_attribute"), str(m.get("source_value")))
                    fam = family.get(f"{k[0]} → {k[1]}", "other")
                    copied = (k in printed and same_value(printed[k], m.get("target_value"))) or \
                        any(printed_pair(o, k[2], m.get("target_value")) for o in outputs)
                    prov[(fam, "copied" if copied else "written")] += 1
        fams = sorted({f for f, _ in prov})
        prov_rows.append({"run": r["id"], **{f: f"{prov[(f, 'copied')]} copied / {prov[(f, 'written')]} written"
                                             for f in fams}})
    return ("## 5. What the runs did with Bash\n\n" + table(rows)
            + "\nHow each submitted answer got into the submit call: copied from output the model had seen (a "
              "script's printout as JSON or a plain 'source target' list, or a file opened with Read), or written "
              "by the model directly. A numeric answer equal to its source value counts as copied only if it was "
              "printed. Copied categorical answers were still decided by the model, in the script it wrote.\n\n"
            + table(prov_rows))


def submissions_section(runs: list[dict]) -> str:
    rows = []
    for r in runs:
        cat_sources = set(r["items"].loc[r["items"].category == "categorical", "source_attribute"])
        batches, errors, seen, resubmitted, changed = [], [], {}, 0, 0
        for c in r["calls"]:
            if c["name"] != "submit_value_matches":
                continue
            ms = submit_matches(c)
            pairs = collections.Counter((m.get("source_attribute"), m.get("target_attribute")) for m in ms)
            srcs = sorted({s for s, _ in pairs})
            if len(srcs) == 1:
                label = srcs[0] + (f" ×{len(pairs)} targets" if len(pairs) > 1 else "")
            elif set(srcs) >= cat_sources:
                label = "all categorical columns"
            elif len(set(srcs) & cat_sources) > len(cat_sources) / 2:
                label = "categorical columns except " + ", ".join(sorted(cat_sources - set(srcs)))
            else:
                label = " + ".join(srcs)
            batches.append(f"{label} ({len(ms)})")
            res = _json(c["result"]) or {}
            for e in res.get("errors") or []:
                i = e.get("index")
                m = ms[i] if isinstance(i, int) and i < len(ms) else {}
                errors.append(f"{m.get('source_attribute')} {m.get('source_value')!r}: {e.get('error')}")
            for m in ms:
                k = (m.get("source_attribute"), m.get("target_attribute"), str(m.get("source_value")))
                if k in seen:
                    resubmitted += 1
                    changed += not same_value(seen[k], m.get("target_value"))
                seen[k] = m.get("target_value")
        rows.append({"run": r["id"], "submit calls, in order (answers)": " → ".join(batches),
                     "rejected": "; ".join(errors) or "-", "resubmitted (changed)": f"{resubmitted} ({changed})"})
    return "## 6. How the answers were submitted\n\n" + table(rows)


def turn_sig(t: dict) -> str:
    parts = []
    for kind, v in t["blocks"]:
        if kind == "text":
            parts.append("text:" + mask(v))
        elif kind == "call":
            parts.append("call:" + call_sig(v))
    parts += ["result:" + mask(c["result"]) for c in t["calls"]]
    return "\n".join(parts)


def calls_sig(t: dict) -> str:
    return "\n".join(sorted(call_sig(c) for c in t["calls"]))


def first_difference(a: dict, b: dict):
    """The first thing the two runs wrote or saw differently: (turn, kind, detail). Thinking is not compared."""
    for k, (ta, tb) in enumerate(zip(a["turns"], b["turns"])):
        ba = [x for x in ta["blocks"] if x[0] != "thinking"]
        bb = [x for x in tb["blocks"] if x[0] != "thinking"]
        for (ka, va), (kb, vb) in itertools.zip_longest(ba, bb, fillvalue=(None, None)):
            if ka != kb:
                kinds = {ka, kb}
                if kinds == {"text", "call"}:
                    kind = "text in one run, tool call in the other"
                elif None in kinds:
                    extra = kb if ka is None else ka
                    kind = "one run adds a call to the turn" if extra == "call" else "one run adds text to the turn"
                else:
                    kind = f"{ka} vs {kb}"
                show = lambda x, v: "(nothing)" if x is None else (call_sig(v) if x == "call" else str(v))[:70]
                return k, kind, (show(ka, va), show(kb, vb))
            if ka == "text" and mask(va) != mask(vb):
                return k, "wording of text", (va[:70], vb[:70])
            if ka == "call" and call_sig(va) != call_sig(vb):
                if calls_sig(ta) == calls_sig(tb):
                    kind = "same calls in the turn, different order"
                elif va["name"] != vb["name"]:
                    kind = "different tool"
                elif lookup_key(va) != lookup_key(vb):
                    kind = "same tool, different column/attribute"
                else:
                    kind = "same lookup, different arguments"
                return k, kind, (call_sig(va)[:70], call_sig(vb)[:70])
        for ca, cb in zip(ta["calls"], tb["calls"]):
            if mask(ca["result"]) != mask(cb["result"]):
                return k, "tool result", (ca["result"][:70], cb["result"][:70])
    if len(a["turns"]) != len(b["turns"]):
        return min(len(a["turns"]), len(b["turns"])), "one run ended", ("", "")
    return None


def divergence_section(runs: list[dict]) -> str:
    K = max(len(r["turns"]) for r in runs)

    def profile(sig):
        out = []
        for k in range(K):
            out.append(len({tuple(sig(t) for t in r["turns"][:k + 1]) + (("<ended>",) if len(r["turns"]) <= k else ())
                            for r in runs}))
        return out

    exact, calls = profile(turn_sig), profile(calls_sig)
    cols = range(min(K, 20))
    prof = [{"": "distinct histories, text + calls + results", **{str(k + 1): exact[k] for k in cols}},
            {"": "distinct histories, call sets only", **{str(k + 1): calls[k] for k in cols}}]
    diffs = {}
    for a, b in itertools.combinations(runs, 2):
        diffs[(a["id"], b["id"])] = first_difference(a, b)
    kinds = collections.Counter(d[1] for d in diffs.values() if d)
    at = collections.Counter(d[0] + 1 for d in diffs.values() if d)
    longest = {r["id"]: max((d[0] for (x, y), d in diffs.items() if d and r["id"] in (x, y)), default=0) for r in runs}
    rows = [{"run pair": f"{x} / {y}", "first difference in turn": d[0] + 1, "kind": d[1],
             "first run": d[2][0], "second run": d[2][1]} for (x, y), d in diffs.items() if d]
    rows.sort(key=lambda r: (r["first difference in turn"], r["run pair"]))
    out = ["## 7. Where the runs part ways\n",
           f"Number of distinct histories after each turn, across {len(runs)} runs (1 = all runs identical so far):\n",
           table(prof),
           f"\nFirst difference between each pair of runs ({len(diffs)} pairs). Kinds: {counts(kinds)}. "
           f"Turn of the first difference: {', '.join(f'turn {k}: {n}' for k, n in sorted(at.items()))}.\n",
           "Turns each run shares with its closest run before they differ: "
           + ", ".join(f"{k} {v}" for k, v in longest.items()) + ".\n", table(rows)]
    same = [p for p, d in diffs.items() if d is None]
    if same:
        out.append(f"\nIdentical pairs (apart from thinking): {same}\n")
    return "\n".join(out)


def answers_section(runs: list[dict]) -> str:
    allit = pd.concat([r["items"].assign(run=r["id"]) for r in runs], ignore_index=True)
    rows, flips = [], set()
    for (pair, key), d in allit.groupby(["pair", "key"], sort=True):
        c = collections.Counter(d.pred)
        if len(c) > 1:
            flips.add((pair, key))
            rows.append({"item": f"{pair} | {key!r}", "answers": counts(collections.Counter(
                {(p or "(empty)"): n for p, n in c.items()})), "answer key": d.gold.iloc[0],
                "runs correct": f"{int(d.correct.sum())}/{len(d)}", "mean confidence": round(d.confidence.mean(), 2)})
    cat = allit[allit.category == "categorical"]
    m = cat.groupby(["pair", "key"]).confidence.mean()
    flipped = m[[k in flips for k in m.index]]
    stable = m[[k not in flips for k in m.index]]
    conf = allit.groupby(["pair", "run"]).confidence.mean().unstack()[[r["id"] for r in runs]]
    spread = []
    for pair, row in conf.iterrows():
        vals = row.dropna()
        if vals.max() - vals.min() >= 0.15:
            spread.append({"pair": pair, "lowest": round(vals.min(), 2), "highest": round(vals.max(), 2),
                           "per run": " ".join(f"{v:.2f}" for v in vals)})
    out = [f"## 8. Answers and confidence\n",
           f"{len(rows)} of {allit.groupby(['pair', 'key']).ngroups} items get more than one answer.\n",
           table(rows)]
    if len(flipped):
        out.append(f"\nCategorical items: those that change have mean confidence {flipped.min():.2f}–"
                   f"{flipped.max():.2f}; the {len(stable)} that never change average {stable.mean():.2f} "
                   f"(lowest {stable.min():.2f}).\n")
    out += [f"\nAttribute pairs whose mean confidence differs by 0.15 or more between runs (columns in run order):\n",
            table(spread)]
    return "\n".join(out)


def deviations_section(runs: list[dict]) -> str:
    allit = pd.concat([r["items"].assign(run=r["id"]) for r in runs], ignore_index=True)
    modal = allit.groupby(["pair", "key"]).pred.agg(lambda s: s.value_counts().index[0])
    rows = []
    for r in runs:
        it = r["items"].set_index(["pair", "key"])
        dev = it[it.pred != modal.reindex(it.index)]
        by_pair = collections.Counter(p for p, _ in dev.index)
        lookups = [c for c in r["calls"] if c["name"] in LOOKUPS]
        submits = [c for c in r["calls"] if c["name"] == "submit_value_matches"]
        last = {s for c in submits[-1:] for s in {m.get("source_attribute") for m in submit_matches(c)}}
        rows.append({"run": r["id"], "chart plugin": "yes" if any("easel" in p for p in r["plugins"]) else "no",
                     "lookups": len(lookups),
                     "described": ", ".join(sorted(lookup_key(c).split(" ", 1)[1] for c in lookups
                                                   if c["name"] == "describe_attribute")) or "-",
                     "vocabulary searches": sum(c["name"] == "search_permissible" for c in lookups),
                     "Bash": sum(c["name"] == "Bash" for c in r["calls"]), "submits": len(submits),
                     "last submit covers": ", ".join(sorted(last)) if len(last) <= 2 else f"{len(last)} columns",
                     "answers unlike most runs": counts(by_pair, ", ") or "-",
                     "correct": int(r["items"].correct.sum())})
    return ("## 9. Process next to outcome\n\nFor each run: some process features, and the answers where it "
            "differs from the most common answer across runs.\n\n" + table(rows))


def age_method(it: pd.DataFrame) -> str:
    """How a run turned ages in years into days, read off its answers."""
    a = it[(it.source_attribute == "Age") & it.key.str.fullmatch(r"\d+")]
    if a.empty:
        return "-"
    exact = a.key.astype(int) * 365.25
    pred = pd.to_numeric(a.pred, errors="coerce")
    half = exact % 1 == 0.5
    if (pred == exact.apply(math.floor)).all():
        return "truncate"
    if (pred == exact.apply(round)).all():          # Python's round: .5 to the nearest even number
        return "round, .5 to even (Python round)"
    if (pred[half] == exact[half].apply(math.ceil)).all() and (pred[~half] == exact[~half].round()).all():
        return "round, .5 up"
    return "other"


def choices_section(runs: list[dict]) -> str:
    """Each discrete choice on which the runs differ, with how many runs made each choice."""
    made = [{lookup_key(c) for c in r["calls"] if c["name"] in LOOKUPS} for r in runs]
    common = {k for k in set().union(*made) if sum(k in m for m in made) > len(runs) / 2}
    feats = []
    for r in runs:
        it, calls, turns = r["items"], r["calls"], [t for t in r["turns"] if t["calls"]]
        family = dict(zip(it.pair, it.category))
        first_values = next((t for t in r["turns"] if any(c["name"] == "list_values" for c in t["calls"])), None)
        submits = [c for c in calls if c["name"] == "submit_value_matches"]
        scripts = [c for c in calls if c["name"] == "Bash" and "python" in c["input"].get("command", "")]
        fam = lambda c: {"categorical" if family.get(f"{m.get('source_attribute')} → {m.get('target_attribute')}")
                         == "categorical" else "numbers" for m in submit_matches(c)}
        size_calls = sum(any(m.get("source_attribute") == "Tumor_Size_cm" for m in submit_matches(c)) for c in submits)
        eth_alone = any({m.get("source_attribute") for m in submit_matches(c)} == {"Ethnicity_Self_Identify"}
                        for c in submits)
        mine = {lookup_key(c) for c in calls if c["name"] in LOOKUPS}
        race_like = it[(it.pair == "Ethnicity_Self_Identify → ethnicity")
                       & ~it.key.str.contains("Hispanic|not|record|interview", case=False) & (it.key != "")]

        def conf_of(pair, where=True):
            v = it.loc[(it.pair == pair) & where, "confidence"]
            return round(v.mean(), 2) if len(v) else "-"
        feats.append({
            "chart plugin loaded": "yes" if any("easel" in p for p in r["plugins"]) else "no",
            "first turn": " + ".join(c["name"] for c in turns[0]["calls"]) if turns else "-",
            "text before listing values": next((mask(v)[:60] for k, v in (first_values or {}).get("blocks", [])
                                                if k == "text"), "(none)"),
            "turns with calls": len(turns),
            "common lookups skipped": ", ".join(sorted(common - mine)) or "(none)",
            "rare lookups made": ", ".join(sorted(mine - common)) or "(none)",
            "diagnosis searches": sum(c["name"] == "search_permissible"
                                      and c["input"].get("attribute") == "primary_diagnosis" for c in calls),
            "Python scripts": len(scripts),
            "file tools used": ", ".join(sorted({c["name"] for c in calls if c["name"] in FILE_TOOLS})) or "(none)",
            "failed or refused calls": ", ".join(failure(c) for c in calls if c["error"]) or "(none)",
            "a script's output was too large": "yes" if any(c["result"].strip().startswith("<persisted-output>")
                                                            for c in scripts) else "no",
            "files left in the workspace": "(not archived)" if r["workspace_files"] is None
            else ", ".join(r["workspace_files"]) or "(none)",
            "submitted first": " + ".join(sorted(fam(submits[0]))) if submits else "-",
            "submit calls": len(submits),
            "tumor-size submit calls": size_calls,
            "ethnicity submitted on its own": "yes" if eth_alone else "no",
            "ethnicity answer for race-like values": counts(collections.Counter(race_like.pred), ", ") or "-",
            "confidence of those answers": round(race_like.confidence.mean(), 2) if len(race_like) else "-",
            "empty Race cell": ", ".join(it.loc[(it.pair == "Race → race") & (it.key == ""), "pred"]) or "-",
            "age conversion (years × 365.25)": age_method(it),
            "age confidence (ages under 90)": conf_of("Age → age_at_diagnosis", it.key != ">=90"),
            "tumor length confidence": conf_of("Tumor_Size_cm → tumor_length_measurement"),
            "tumor width confidence": conf_of("Tumor_Size_cm → tumor_width_measurement"),
            "correct": int(it.correct.sum())})
    rows = []
    for k in feats[0]:
        c = collections.Counter(str(f[k]) for f in feats)
        if len(c) > 1:
            rows.append({"choice": k, "how the runs split": counts(c)})
    same = [k for k in feats[0] if len({str(f[k]) for f in feats}) == 1]
    per_run = [{"run": r["id"], **f} for r, f in zip(runs, feats)]
    return ("## 0. Choices that split the runs\n\n" + table(rows)
            + f"\nSame in every run: {', '.join(f'{k} ({feats[0][k]})' for k in same) or '(nothing)'}.\n\n"
            + "<details><summary>Per run</summary>\n\n" + table(per_run) + "\n</details>\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--clean-open", action="store_true")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("MATCH_EVAL_LOG_ROOT",
                                                                     Path.home() / "hbench_raw" / "claude_vm")))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    idx = load_index(a.root)
    sids = clean_open_runs(idx) if a.clean_open else []
    for p in a.ids:
        hit = [s for s in idx if s.startswith(p)]
        if len(hit) != 1:
            ap.error(f"{p!r} matches {len(hit)} sessions")
        sids.append(hit[0])
    if len(sids) < 2:
        ap.error("need at least two runs")
    runs = [load_run(a.root, s, idx[s]) for s in sids]
    report = "\n".join([f"# Tool-call variation across {len(runs)} runs\n",
                        choices_section(runs), runs_section(runs), determinism_section(runs), lookups_section(runs),
                        gold_seen_section(runs), order_section(runs), bash_section(runs), submissions_section(runs),
                        divergence_section(runs), answers_section(runs), deviations_section(runs)])
    if a.out:
        a.out.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
