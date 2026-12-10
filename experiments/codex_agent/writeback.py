"""Persist proposed mappings through BDI-Kit and render only its recorded state."""
from __future__ import annotations

import html
import math
from collections import Counter

from hbench.data import Data
from hbench.normalize import canon_value
from hbench.runlog.writer import read_events, is_blob_ref

FIELDS = {
    "schema": ("source_attribute",),
    "value": ("source_attribute", "target_attribute", "source_value"),
}
TARGET = {"schema": "target_attribute", "value": "target_value"}
TOOL = {"schema": "update_schema_matching", "value": "update_value_matching"}


def _payload(log, value):
    return log.blobs.get(value) if is_blob_ref(value) else value


def snapshot(log):
    latest = next((e for e in reversed(read_events(log.run_dir)) if e["type"] == "state_snapshot"), None)
    return {"span_id": latest["span_id"] if latest else None,
            **{kind: _payload(log, latest.get(f"{kind}_matching_results")) if latest else None
               for kind in FIELDS}}


def _score(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def _scalar(value):
    return isinstance(value, str) or (isinstance(value, (int, float)) and not isinstance(value, bool)
                                     and math.isfinite(value))


def _key(kind, row):
    return tuple(row[k] for k in FIELDS[kind])


def _proposal(kind, op, state, allowed, data):
    if not isinstance(op, dict):
        raise ValueError("Expected an update object")
    needed = {*FIELDS[kind], TARGET[kind]}
    if not needed.issubset(op) or (set(op) - needed - {"similarity"}):
        raise ValueError(f"Expected {sorted(needed)} and optional similarity")
    if not isinstance(op["source_attribute"], str) or not op["source_attribute"]:
        raise ValueError("Invalid source attribute")
    if "similarity" in op and not _score(op["similarity"]):
        raise ValueError("Similarity must be a finite number in [0, 1]")
    key = _key(kind, op)
    if kind == "value":
        if not isinstance(key[1], str) or not _scalar(key[2]):
            raise ValueError("Invalid value-matching source key")
        if allowed is not None and key[:2] not in allowed:
            raise ValueError("Attribute pair is outside the task's authorized value matches")
    rows = state[kind] or []
    matches = [row for row in rows if _key(kind, row) == key]
    if not matches and kind == "value":
        # A model can represent a numeric source key as a string. Only an
        # unambiguous match may be translated to the type held by BDI-Kit.
        matches = [r for r in rows if _key(kind, r)[:2] == key[:2] and _scalar(r["source_value"])
                   and canon_value(r["source_value"]) == canon_value(key[2])]
        if len({_key(kind, r) for r in matches}) > 1:
            raise ValueError("Ambiguous source value")
    if not matches:
        raise ValueError("Source key does not exist in the saved state")
    target = op[TARGET[kind]]
    if target is not None:
        if kind == "schema":
            if not isinstance(target, str) or target.casefold() not in data["targets"]:
                raise ValueError("Unknown GDC target attribute")
            target = data["targets"][target.casefold()]
        else:
            if not _scalar(target) or (isinstance(target, str) and not target.strip()):
                raise ValueError("Invalid target value")
            vocab = data["permissible"].get(key[1])
            if vocab is None:
                raise ValueError("Unknown GDC target attribute")
            if vocab:
                if target not in vocab:
                    canonical = [v for v in vocab if str(v).casefold() == str(target).casefold()]
                    if len(canonical) != 1:
                        raise ValueError("Target value is outside the GDC attribute's permissible domain")
                    target = canonical[0]
    return _key(kind, matches[0]), target


def _evidence(log):
    scores = {}
    for e in read_events(log.run_dir):
        if e["type"] != "tool_call" or e.get("side") != "server" or e.get("error"):
            continue
        tool = e.get("tool")
        if tool not in ("match_schema", "rank_schema_matches", "match_values", "rank_value_matches"):
            continue
        kind = "schema" if "schema" in tool else "value"
        for r in _payload(log, e.get("result")) or []:
            if isinstance(r, dict) and _score(r.get("similarity")):
                scores[(kind, _key(kind, r), r[TARGET[kind]])] = (r["similarity"], e["span_id"])
    return scores


async def persist(session, log, task, proposed):
    """Apply explicit changes once per key. Return per-intent statuses and verified state spans."""
    before = snapshot(log)
    report = {"before_span": before["span_id"], "operations": [], "errors": []}
    start = log.emit("note", kind="writeback_intent", proposed=proposed, snapshot_span=before["span_id"])
    names = {f"{kind}_updates" for kind in FIELDS}
    if not isinstance(proposed, dict) or set(proposed) != names or not all(isinstance(proposed[k], list) for k in names):
        report["errors"].append("Expected schema_updates and value_updates arrays")
        proposed = {k: [] for k in names}
    if task not in ("sm", "sm_vm", "vm_pairs"):
        report["errors"].append("Unsupported matching task")
        proposed = {k: [] for k in names}
    required = {"sm": ["schema"], "sm_vm": ["schema", "value"], "vm_pairs": ["value"]}.get(task, [])
    for kind in required:
        if before[kind] is None:
            report["errors"].append(f"BDI-Kit has no saved {kind} mapping")
    data = Data()
    domain = {"targets": {a.casefold(): a for a in data.target_columns}, "permissible": data.permissible}
    oracle = None
    if task == "vm_pairs":
        from experiments.e3_agent.tasks import VM_PAIRS
        study = (getattr(log, "condition", {}) or {}).get("data", {}).get("study")
        oracle = set(VM_PAIRS.get(study, ()))
    evidence = _evidence(log)
    state = before
    uncertain = False
    for kind in FIELDS:  # validate VM pairs against the actual post-SM state
        groups = {}
        rejected_keys = set()
        allowed = oracle
        if task == "sm_vm" and kind == "value":
            allowed = {(r["source_attribute"], r["target_attribute"]) for r in state["schema"] or []}
        for op in proposed[f"{kind}_updates"]:
            result = {"kind": kind, "intent": op}
            report["operations"].append(result)
            try:
                if (task == "sm" and kind == "value") or (task == "vm_pairs" and kind == "schema"):
                    raise ValueError("Update outside the task")
                key, target = _proposal(kind, op, state, allowed, domain)
                result.update(key=list(key), target=target)
                groups.setdefault(key, []).append(result)
            except (ValueError, KeyError, TypeError) as exc:
                result.update(status="rejected", reason=str(exc))
                if isinstance(op, dict) and all(isinstance(op.get(k), (str, int, float)) for k in FIELDS[kind]):
                    rejected_keys.add(_key(kind, op))
        for key, group in groups.items():
            first = group[0]
            if key in rejected_keys or len({r["target"] for r in group}) > 1 or len({r["intent"]["similarity"] for r in group
                                                            if "similarity" in r["intent"]}) > 1:
                for r in group:
                    r.update(status="rejected", reason="Conflicting proposals for the same source key")
                continue
            for other in group[1:]:
                other.update(status="duplicate", reason="Identical mapping proposal")
            if uncertain:
                first.update(status="skipped", reason="A previous write could not be verified")
                continue
            target = first["target"]
            selected = [r for r in state[kind] or [] if _key(kind, r) == key]
            if selected and all(r[TARGET[kind]] == target for r in selected):
                first.update(status="noop", snapshot_span=state["span_id"])
                continue
            if target is None:
                first.update(status="rejected", reason="BDI-Kit 0.11 has no native operation to clear this mapping")
                continue
            supplied = next((r["intent"]["similarity"] for r in group if "similarity" in r["intent"]), None)
            score, basis = (supplied, "agent") if supplied is not None else evidence.get((kind, key, target), (None, None))
            if score is None:
                first.update(status="rejected", reason="Native update requires a similarity; none was supplied or observed")
                continue
            args = {**dict(zip(FIELDS[kind], key)), f"new_{TARGET[kind]}": target, "new_similarity": float(score)}
            first.update(native_args=args, similarity_source=basis)
            previous = state
            try:
                reply = await session.call_tool(TOOL[kind], args)
                state = snapshot(log)
                if reply.isError:
                    raise ValueError("Native tool rejected the update: " + " ".join(
                        c.text for c in reply.content if getattr(c, "type", None) == "text")[:500])
                expected = [{**r, TARGET[kind]: target, "similarity": score} if _key(kind, r) == key else r
                            for r in previous[kind]]
                other = "schema" if kind == "value" else "value"
                if not selected or state["span_id"] == previous["span_id"] or state[kind] != expected or state[other] != previous[other]:
                    raise ValueError("Saved state differs from the requested update or no new snapshot exists")
                first.update(status="saved", snapshot_span=state["span_id"])
            except Exception as exc:
                state = snapshot(log)
                uncertain = (state["span_id"] == previous["span_id"] or state["schema"] != previous["schema"]
                             or state["value"] != previous["value"])
                first.update(status="unverified" if uncertain else "failed", reason=str(exc), snapshot_span=state["span_id"])
    pairs = {(r["source_attribute"], r["target_attribute"]) for r in state["value"] or []}
    if task == "sm_vm":
        schema_pairs = {(r["source_attribute"], r["target_attribute"]) for r in state["schema"] or []}
        stale = pairs - schema_pairs
        if stale:
            report["errors"].append({"value_pairs_outside_saved_schema": sorted(stale, key=repr)})
    if task == "vm_pairs" and pairs - oracle:
        report["errors"].append({"value_pairs_outside_oracle": sorted(pairs - oracle, key=repr)})
    report["after_span"] = state["span_id"]
    report["counts"] = dict(Counter(r["status"] for r in report["operations"]))
    report["ok"] = not report["errors"] and all(r["status"] in {"saved", "noop", "duplicate"} for r in report["operations"])
    log.emit("note", kind="writeback_result", parent_id=start, report=report)
    return report


def saved_rows(log, task):
    """The minimal state-only input to the renderer, with the scorer's last-row convention."""
    state = snapshot(log)
    payload = {}
    for kind in FIELDS:
        if (kind == "schema" and task == "vm_pairs") or (kind == "value" and task == "sm"):
            continue
        final = {_key(kind, r): r for r in state[kind] or []}
        payload[kind] = [{k: r[k] for k in (*FIELDS[kind], TARGET[kind])} for r in final.values()]
    return payload


def render_rows(payload):
    parts = []
    for kind, rows in payload.items():
        title = "Schema matches" if kind == "schema" else "Value matches"
        parts.append(f"### {title}")
        if not rows:
            parts.append("No saved matches.")
            continue
        keys = [*FIELDS[kind], TARGET[kind]]
        columns = [x.replace("_", " ").title() for x in keys]
        table = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in keys) + " |"]
        for r in rows:
            table.append("| " + " | ".join(cell(r[k]) for k in keys) + " |")
        parts.append("\n".join(table))
    return "\n\n".join(parts) + "\n"


def cell(x):
    if x is None:
        return "—"
    text = (html.escape(str(x), quote=False).replace("—", "&#8212;").replace("\\", "&#92;").replace("|", "&#124;")
            .replace("\r", "&#13;").replace("\n", "<br>").replace("\t", "&#9;"))
    left = len(text) - len(text.lstrip(" "))
    remainder = text[left:]
    right = len(remainder) - len(remainder.rstrip(" "))
    return "&#32;" * left + remainder.rstrip(" ") + "&#32;" * right


def render(log, task):
    """Produce Markdown tables from the latest snapshot, including unmapped rows."""
    return render_rows(saved_rows(log, task))
