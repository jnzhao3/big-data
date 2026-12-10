"""Inventory the completed Qwen reference runs for a cross-agent comparison.

Coordinator use only. The referenced raw logs contain prior answers. Pass a fresh
agent only its task, input and tools. This command reads historical records and
prints JSON to stdout; it does not launch or score a model.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


EXPERIMENTS = Path(__file__).resolve().parents[1]
# Published cohorts. item1b was superseded by item1b_v2 after the pre-screen
# correction; e7_w_failed_2225 was superseded by the completed e7_w queue.
PLANS = {
    "E2": ("item0", "item1b_v2", "items234_v2"),
    "E4": ("n1", "stage1_rest", "wang_fill", "stage2"),
    "E6": ("e6_m1", "e6_m1_dou", "e6_m6", "e6_m7"),
    "E7": ("e7_g3", "e7_v", "e7_w"),
}
# The four original E4 baselines and the six additional E6 M1 studies.
# Each entry identifies the run actually pooled for the 165-column result.
TEN_STUDY = {
    "clark": ("E4", "clark:Z1", 14),
    "mcdermott": ("E4", "mcdermott:Z", 14),
    "wang": ("E4", "wang:Z", 20),
    "huang": ("E4", "huang:Z", 21),
    "cao": ("E6", "cao:Z", 29),
    "vasaikar": ("E6", "vasaikar:Z", 15),
    "krug": ("E6", "krug:Z", 5),
    "gillette": ("E6", "gillette:Z", 15),
    "satpathy": ("E6", "satpathy:Z", 12),
    "dou": ("E6", "dou:Z", 20),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_case(raw, run_id, experiment, cohort, label, cell):
    with (raw / run_id / "events.driver.jsonl").open(encoding="utf-8") as log:
        header = json.loads(log.readline())
    if header["type"] != "run_header" or header["run_id"] != run_id:
        raise ValueError(f"Inconsistent run header in {run_id}")
    condition = header["condition"]
    method = condition["method"]
    if method["name"] == "e2_magneto":
        counterpart = "standalone_codex_tool_baseline"
    elif cohort in ("e7_g3", "e7_w"):
        counterpart = "requires_new_agent_history"
    else:
        counterpart = "independent_agent_episode"
    return {
        "case_id": f"{experiment}/{cohort}/{label}",
        "historical_run_id": run_id,
        "experiment": experiment,
        "cohort": cohort,
        "label": label,
        "study": condition["data"]["study"],
        "task": method.get("task") or method.get("tool") or method["name"],
        "counterpart": counterpart,
        "plan_cell": cell,
        "historical_condition": condition,
    }


def executed_cases(raw, experiment, cohort):
    folder = raw / f"{experiment.lower()}_plans" / cohort
    plan = read_json(folder / "plan.json")["plan"]
    steps = {s["name"]: s for s in plan["steps"] if s.get("cell")}
    completed = {}
    with (folder / "execution.jsonl").open(encoding="utf-8") as ledger:
        for line in ledger:
            event = json.loads(line)
            if event["name"] in steps and event["status"] == "ok":
                # run_plan's cmd records the child run directory on stdout.
                # The ledger's "runs" field is empty for this kind of step.
                ids = [Path(s).name for s in event["out"].splitlines()
                       if s.startswith(plan["raw_dir"] + "/")
                       and (raw / Path(s).name / "events.driver.jsonl").is_file()]
                if len(ids) != 1:
                    raise ValueError(f"Expected one raw run for {cohort}/{event['name']}, found {ids}")
                if event["name"] in completed and completed[event["name"]] != ids[0]:
                    raise ValueError(f"Multiple successful runs for {cohort}/{event['name']}")
                completed[event["name"]] = ids[0]
    missing = steps.keys() - completed.keys()
    if missing:
        raise ValueError(f"Incomplete archived cohort {cohort}, missing {sorted(missing)}")
    for label, run_id in completed.items():
        step = steps[label]
        ref = reference_case(raw, run_id, experiment, cohort, label, step["cell"])
        argv = step["argv"]
        if "--columns-json" in argv:
            columns = json.loads(argv[argv.index("--columns-json") + 1])
            expected = ref["historical_condition"]["data"]["columns_sha256"]
            actual = hashlib.sha256(json.dumps(columns, ensure_ascii=False).encode()).hexdigest()
            if actual != expected:
                raise ValueError(f"Historical column list mismatch for {cohort}/{label}")
            ref["columns"] = columns
        yield ref


def ten_study_cases(cases):
    selected = []
    for study, (experiment, label, annotated) in TEN_STUDY.items():
        matches = [c for c in cases if c["experiment"] == experiment and c["label"] == label]
        if len(matches) != 1 or matches[0]["study"] != study or matches[0]["task"] != "sm":
            raise ValueError(f"Missing or ambiguous reference episode for {study} ({experiment}/{label})")
        selected.append({**matches[0], "annotated_source_columns": annotated})
    return selected


def build(raw, scope):
    selected_plans = PLANS if scope == "inventory" else {
        "E4": PLANS["E4"], "E6": ("e6_m1", "e6_m1_dou"),
    }
    cases = [case for exp, cohorts in selected_plans.items() for cohort in cohorts
             for case in executed_cases(raw, exp, cohort)]
    if scope == "inventory":
        published = read_json(EXPERIMENTS / "e3_agent/results/runs.json")
        for label, record in published.items():
            cases.append(reference_case(raw, record["run_id"], "E3", "published", label, {}))
    baseline = ten_study_cases(cases)
    if scope == "ten-study":
        cases = baseline
    if len({c["historical_run_id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate raw run across selected cohorts")
    return {
        "scope": scope,
        "role": "coordinator_inventory",
        "counts": dict(sorted(Counter(c["experiment"] for c in cases).items())),
        "ten_study_reference_cases": [c["case_id"] for c in baseline],
        "hosted_conditions": {
            "controller": "Fresh Codex session for each independent episode, with the same task and inputs.",
            "tools": "Use Codex for every tool-internal language-model request, including the "
                     "Magneto reranker. Preserve the BDI-Kit tools and deterministic retrieval.",
            "sampling": "The Qwen agent seed, temperature, top_p and cold-start fields are historical. "
                        "Record unavailable hosted controls as null. Use independent repeat IDs. "
                        "The Qwen agent-seed effect and bitwise engine repeatability do not transfer.",
            "E2_and_M6": "Rerun Magneto with Codex as the standalone reranker for the Codex "
                         "tool baseline. Keep the Qwen runs as historical comparison points.",
            "E7": "Audit claims against saved tool state for all new episodes. Select G3 and W cases "
                  "from the new agent's own trajectories using the original selection criteria.",
        },
        "other_reference_work": {
            "feasibility": "The early Clark 2-model x 2-mode x 2-repeat direct matcher, Magneto "
                           "pilots and tool-calling checks are in experiments/qwen_local/results/. "
                           "They use different methods from the BDI-Kit controller.",
            "E1": "Synthetic engine-only experiments are in experiments/e1_noise_floor/results/. "
                  "Hosted endpoints do not expose the pinned local-engine checks.",
            "E3_pilots": "E3 includes the six episodes in e3_agent/results/runs.json; earlier "
                         "smoke/debug runs are outside that published cohort.",
            "E5": "First-divergence analysis uses E4 trajectories. Separate replay runs require "
                  "an equivalent checkpoint/resume mechanism.",
            "E6_offline": "Voting, subgroup and stability statistics reuse independent episodes. "
                          "The ten-study reference cases are projections of E4 and E6 runs.",
            "E7_offline": "The E4 117-run claims audit uses those same E4 episodes.",
        },
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path.home() / "hbench_raw")
    parser.add_argument("--scope", choices=("ten-study", "inventory"), default="ten-study")
    args = parser.parse_args()
    try:
        result = build(args.raw_dir.expanduser(), args.scope)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not read historical experiment evidence: {error}\n")
    print(json.dumps(result, indent=2))
