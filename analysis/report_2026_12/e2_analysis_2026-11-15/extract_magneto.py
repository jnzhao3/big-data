"""Extract the Magneto layer from the E4 agent runs. Read-only on the raw logs; no Ollama, no model.

    ~/venvs/harmonize/bin/python -I -B extract_magneto.py [--e4 ~/hbench_raw/e4_analysis_s1s2] [--out out]

Inputs:
    <e4>/runs.csv        the run table written by E4's collect.py (run dir, arm, seeds, settings, validity)
    <run dir>/events.mcp.jsonl and ~/hbench_raw/_blobs   the MCP server's tool calls and the tool-internal LLM calls

Outputs (under --out):
    tool_calls.csv       one row per server-side Magneto tool call (match_schema, rank_schema_matches): args,
                         result hash, rows, cache hits, number of reranker LLM calls
    tool_rows.csv        every row of every Magneto tool result as the agent received it, with its rank within
                         the source column
    rerank_calls.csv     one row per reranker LLM call (one per source column per tool call): the parsed prompt
                         (source column, candidates in prompt order), the parsed scores (output order), the
                         reranker's top-1 under BDI-Kit's tie rule, the top-2 gap, ties, logprob margins of the
                         top candidate's score, thinking length
Nothing outside --out is written.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path

import json_repair
import pandas as pd

RAW = Path.home() / "hbench_raw"
# BDI-Kit 0.11.0's GDC standard (bdikit/resource/gdc_schema.json): MagnetoBase.rank_schema_matches drops any
# reranker name that is not one of these attributes
GDC_SCHEMA = Path.home() / "venvs/harmonize/lib/python3.12/site-packages/bdikit/resource/gdc_schema.json"
GDC_ATTRS = set(json.loads(GDC_SCHEMA.read_text()))
MAGNETO_TOOLS = ("match_schema", "rank_schema_matches")
DEFAULT_ARGS = {"target_dataset_path": "gdc", "method": "magneto_ft_llm", "method_args": {}}


def blob(ref):
    h = (ref["blob"] if isinstance(ref, dict) else ref).split(":", 1)[-1]
    with gzip.open(RAW / "_blobs" / "sha256" / h[:2] / f"{h}.json.gz", "rb") as f:
        return json.loads(f.read())


def read_jsonl(p: Path) -> list[dict]:
    out = []
    lines = p.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines) - 1:
                    raise
    return out


def tool_result(e: dict):
    res = e.get("result")
    if isinstance(res, dict) and "blob" in res:
        return blob(res)
    if isinstance(res, str):
        try:
            return json.loads(res)
        except json.JSONDecodeError:
            import ast
            try:
                return ast.literal_eval(res)
            except (ValueError, SyntaxError):
                return None
    return res


def strip_defaults(args: dict) -> dict:
    return {k: v for k, v in (args or {}).items() if not (k in DEFAULT_ARGS and v == DEFAULT_ARGS[k])}


def parse_prompt(text: str):
    """(source column, source sample string, [(target, target sample string), ...]) from Magneto's reranker
    prompt (magneto/llm_reranker.py _get_prompt). The example block ("EmployeeID") comes first; the real
    candidate block starts at the last "Candidate Column: Column: "."""
    i = text.rfind("Candidate Column: Column: ")
    if i < 0:
        return None, None, []
    j = text.find(", Sample values: [", i)
    k = text.find("]\n\nTarget Schemas:\n", j)
    if j < 0 or k < 0:
        return None, None, []
    src = text[i + len("Candidate Column: Column: "):j]
    src_samples = text[j + len(", Sample values: ["):k]
    block = text[k + len("]\n\nTarget Schemas:\n"):]
    end = block.rfind("\n\nResponse: ")
    block = block[:end] if end >= 0 else block
    cands = []
    for line in re.split(r"\n(?=Column: )", block):
        mm = re.match(r"Column: (.*?), Sample values: \[(.*)\]\s*$", line, re.S)
        if mm:
            cands.append((mm.group(1), mm.group(2)))
    return src, src_samples, cands


def parse_scores(text: str | None):
    """Magneto's own parser (LLMReranker._parse_matches): json_repair, then (column, float(score)) per entry.
    None where Magneto would count a parse failure and retry."""
    if text is None:
        return None
    try:
        js = json_repair.loads(text)
        out = []
        for entry in js:
            out.append((entry.get("column"), float(entry.get("score", 0))))
        return out
    except Exception:
        return None


def bdikit_top(scores: list[tuple]):
    """The reranker's ranking as BDI-Kit returns it: MatcherResults sorts the (source, target) -> score dict with
    a stable sort (ties keep the LLM's output order; a target named twice keeps its last score and its first
    position), then MagnetoBase.rank_schema_matches drops targets that are not GDC attributes (e.g. a misspelled
    name), and match_schema keeps the first maximum (strict >)."""
    d = {}
    for col, sc in scores:
        d[col] = sc          # dict insertion: first position, last value
    items = [x for x in d.items() if x[0] in GDC_ATTRS]
    ranked = sorted(items, key=lambda x: x[1], reverse=True)
    return ranked


def answer_digit_tokens(lp: list, n_scores: int):
    """Digit positions of the '"score": 0.xx' values of the answer.
    lp: [[token, logprob, [[alt, logprob], ...]], ...] for the whole output, thinking included. The thinking can
    draft scores too, so only the last n_scores occurrences are the answer's (the answer ends the stream).
    Returns one list per score in output order, each a list of (chosen digit, its logprob, best other digit,
    its logprob) for the digits after the decimal point: chosen minus best other is a digit-level margin."""
    toks = [t[0] for t in lp]
    text_so_far = ""
    starts = []
    for i, t in enumerate(toks):
        text_so_far += t
        if text_so_far.endswith("score\":") or text_so_far.endswith("score\": "):
            starts.append(i)
    out = []
    for s in starts:
        digits, seen_point = [], False
        j = s + 1
        while j < len(toks) and len(digits) < 4:
            tok = toks[j]
            stripped = tok.strip()
            if stripped == "":
                j += 1
                continue
            if stripped == "." or stripped.endswith("."):
                seen_point = True
                j += 1
                continue
            if stripped.isdigit():
                if seen_point:
                    alts = [(a, l) for a, l in lp[j][2] if a.strip().isdigit() and a.strip() != stripped]
                    best = max(alts, key=lambda x: x[1]) if alts else (None, None)
                    digits.append((stripped, lp[j][1], best[0], best[1]))
                j += 1
                continue
            break
        out.append(digits)
    return out[-n_scores:] if n_scores and len(out) >= n_scores else []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e4", type=Path, default=RAW / "e4_analysis_s1s2")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(a.e4 / "runs.csv")
    tool_rows, row_rows, rr_rows = [], [], []
    for r in runs.itertuples(index=False):
        rd = Path(r.run_dir)
        ev = read_jsonl(rd / "events.mcp.jsonl")
        base = {"run_id": r.run_id, "step": r.step, "study": r.study, "arm": r.arm, "task": r.task,
                "a": r.a, "t": r.t, "k": r.k, "valid": r.valid,
                "tool_temperature": r.tool_temperature, "tool_top_p": r.tool_top_p, "tool_seed_base": r.tool_seed,
                "row_order": r.row_order, "prompt_variant": r.prompt_variant, "pythonhashseed": r.pythonhashseed,
                "bdikit_cache": r.bdikit_cache, "input_sha256": r.input_sha256}
        servers = sorted((e for e in ev if e["type"] == "tool_call" and e.get("side") == "server"),
                         key=lambda e: e.get("server_seq") or 0)
        llm = [e for e in ev if e["type"] == "llm_call"]
        by_parent = {}
        for e in llm:
            by_parent.setdefault(e.get("parent_id"), []).append(e)
        nth = {}
        for e in servers:
            tool = e.get("tool")
            if tool not in MAGNETO_TOOLS:
                continue
            nth[tool] = nth.get(tool, 0) + 1
            args = e.get("args") or {}
            sargs = strip_defaults(args)
            res = tool_result(e) if not e.get("error_type") else None
            kids = sorted(by_parent.get(e.get("start_span"), []), key=lambda x: (x["ts_ns"], x["seq"]))
            cache = e.get("bdikit_cache") or {}
            tool_rows.append({**base, "tool": tool, "server_seq": e.get("server_seq"), "nth_of_tool": nth[tool],
                              "args": json.dumps(sargs, sort_keys=True),
                              "method": args.get("method"), "top_k": args.get("top_k"),
                              "attributes": json.dumps(args.get("attributes")) if "attributes" in args else None,
                              "n_attributes": len(args.get("attributes") or []) if "attributes" in args else None,
                              "args_sha256": e.get("args_sha256"), "result_sha256": e.get("result_sha256"),
                              "result_set_sha256": e.get("result_set_sha256"), "result_rows": e.get("result_rows"),
                              "error_type": e.get("error_type"), "duration_s": e.get("duration_s"),
                              "llm_calls": e.get("llm_calls"), "n_llm_children": len(kids),
                              "cache_hits": cache.get("hits"), "cache_misses": cache.get("misses"),
                              "cache_saves": cache.get("saves")})
            if isinstance(res, list):
                pos = {}
                for i, row in enumerate(res):
                    if not isinstance(row, dict):
                        continue
                    sa = row.get("source_attribute")
                    pos[sa] = pos.get(sa, 0) + 1
                    sim = row.get("similarity")
                    row_rows.append({"run_id": r.run_id, "step": r.step, "study": r.study, "arm": r.arm,
                                     "tool": tool, "server_seq": e.get("server_seq"), "nth_of_tool": nth[tool],
                                     "top_k": args.get("top_k"), "row": i, "source_column": sa,
                                     "rank_in_source": pos[sa], "target": row.get("target_attribute"),
                                     "similarity": None if sim is None or (isinstance(sim, float) and math.isnan(sim)) else sim})
            # reranker LLM calls of this tool call
            seen_src = {}
            for j, c in enumerate(kids):
                msgs = [blob(m) for m in c.get("messages") or []]
                prompt = msgs[-1].get("content") if msgs else ""
                src, src_samples, cands = parse_prompt(prompt or "")
                out = c.get("output")
                if isinstance(out, str):
                    try:
                        out = json.loads(out)
                    except json.JSONDecodeError:
                        out = {"text": out}
                out = out or {}
                text = out.get("text")
                scores = parse_scores(text) if not c.get("error") else None
                cand_names = [x[0] for x in cands]
                seen_src[src] = seen_src.get(src, 0) + 1
                rec = {**base, "tool": tool, "server_seq": e.get("server_seq"), "nth_of_tool": nth[tool],
                       "top_k": args.get("top_k"), "llm_span": c.get("span_id"), "llm_index_in_tool": j,
                       "attempt": seen_src[src], "source_column": src, "source_samples": src_samples,
                       "n_candidates": len(cands), "candidates": json.dumps(cand_names),
                       "candidate_samples_empty": sum(1 for x in cands if x[1].strip() == ""),
                       "temperature": (c.get("decoding") or {}).get("temperature"),
                       "top_p": (c.get("decoding") or {}).get("top_p"),
                       "seed": (c.get("decoding") or {}).get("seed"),
                       "prompt_sha256": c.get("prompt_sha256"), "request_sha256": c.get("request_sha256"),
                       "output_sha256": c.get("output_sha256"), "logprobs_sha256": c.get("logprobs_sha256"),
                       "error": c.get("error"), "latency_s": c.get("latency_s"),
                       "thinking_chars": len(out.get("thinking") or ""), "answer_chars": len(text or ""),
                       "parse_ok": scores is not None}
                if scores is not None:
                    ranked = bdikit_top(scores)
                    in_list = [s for s in ranked if s[0] in cand_names]
                    vals = [s[1] for s in ranked]
                    out_order = [s[0] for s in scores]
                    rec.update({
                        "scores": json.dumps(scores), "n_scored": len(scores),
                        "n_scored_unique_cols": len(set(out_order)),
                        "n_out_of_list": sum(1 for s in scores if s[0] not in cand_names),
                        "n_not_gdc": sum(1 for s in scores if s[0] not in GDC_ATTRS),
                        "missing_candidates": sum(1 for x in cand_names if x not in set(out_order)),
                        "n_distinct_scores": len(set(vals)),
                        "output_in_prompt_order": [x for x in out_order if x in cand_names] == [x for x in cand_names if x in set(out_order)],
                        "output_sorted_desc": all(scores[i][1] >= scores[i + 1][1] for i in range(len(scores) - 1)),
                        "top1": ranked[0][0] if ranked else None, "top1_score": ranked[0][1] if ranked else None,
                        "top2": ranked[1][0] if len(ranked) > 1 else None,
                        "top2_score": ranked[1][1] if len(ranked) > 1 else None,
                        "gap12": (ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else None,
                        "n_tied_top": sum(1 for v in vals if ranked and v == ranked[0][1]),
                        "tied_top": json.dumps([s[0] for s in ranked if s[1] == ranked[0][1]]) if ranked else None,
                        "top1_prompt_pos": cand_names.index(ranked[0][0]) + 1 if ranked and ranked[0][0] in cand_names else None,
                        "top1_in_list": ranked[0][0] in cand_names if ranked else None,
                        "top1_in_list_name": in_list[0][0] if in_list else None,
                    })
                    # logprob margin of the top candidate's score digits (answer tokens only)
                    if c.get("token_logprobs"):
                        try:
                            lp = blob(c["token_logprobs"])
                            dig = answer_digit_tokens(lp, len(scores))
                            if dig and len(dig) == len(scores):
                                # position of the top candidate in output order (first occurrence)
                                pos_top = out_order.index(ranked[0][0])
                                dd = dig[pos_top]
                                margins = [d[1] - d[3] for d in dd if d[3] is not None]
                                rec["top1_digit_min_margin"] = min(margins) if margins else None
                                allm = [d[1] - d[3] for ds in dig for d in ds if d[3] is not None]
                                rec["any_digit_min_margin"] = min(allm) if allm else None
                                rec["n_answer_tokens_matched"] = len(dig)
                            else:
                                rec["n_answer_tokens_matched"] = len(dig)
                        except Exception as ex:  # noqa: BLE001
                            rec["logprob_note"] = f"{type(ex).__name__}"
                rr_rows.append(rec)
    pd.DataFrame(tool_rows).to_csv(a.out / "tool_calls.csv", index=False)
    pd.DataFrame(row_rows).to_csv(a.out / "tool_rows.csv", index=False)
    pd.DataFrame(rr_rows).to_csv(a.out / "rerank_calls.csv", index=False)
    print(f"{len(runs)} runs; {len(tool_rows)} Magneto tool calls; {len(row_rows)} result rows; "
          f"{len(rr_rows)} reranker LLM calls -> {a.out}")


if __name__ == "__main__":
    main()
