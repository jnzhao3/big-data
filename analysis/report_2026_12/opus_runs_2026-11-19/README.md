# Opus runs of the Codex/Qwen experiments (claude-opus-5-5, effort low)

Snapshot (New York) 2026-11-19T23:02:00-05:00. Same harness, prompts, tools, scorer and inputs as codex_runs_2026-11-19; only the model transport and labels differ ([settings](opus_vs_codex_settings.md)). Every number below is recomputed from run folders.

## Headline numbers (annotated GDC-SM columns, top-1)

| Model | Condition | Studies | Annotated | Correct |
|---|---|---:|---:|---:|
| qwen | first_pass_k2 | 10 | 165 | 125/165 (75.8%) |
| qwen | m6_k10 | 10 | 165 | 137/165 (83.0%) |
| qwen | agent_saved_writeback | 1 | 14 | 12/14 (85.7%) |
| qwen | agent_saved_historical | 10 | 165 | 136/165 (82.4%) (partial: dou) |
| qwen | agent_claimed_historical | 10 | 165 | 124/165 (75.2%) (partial: dou) |
| codex | first_pass_k2 | 10 | 165 | 125/165 (75.8%) |
| codex | m6_k10 | 10 | 165 | 148/165 (89.7%) |
| codex | agent_saved_writeback | 10 | 165 | 155/165 (93.9%) |
| codex | agent_saved_historical | 9 | 145 | 115/145 (79.3%) |
| codex | agent_claimed_historical | 9 | 145 | 133/145 (91.7%) |
| opus | first_pass_k2 | 10 | 165 | 126/165 (76.4%) |
| opus | m6_k10 | 10 | 165 | 148/165 (89.7%) |
| opus | agent_saved_writeback | 10 | 165 | 150/165 (90.9%) |
| opus | agent_saved_historical | 9 | 145 | 123/145 (84.8%) |
| opus | agent_claimed_historical | 9 | 145 | 132/145 (91.0%) |

| Model | From → to | Paired columns | Before | After | wrong→right | right→wrong |
|---|---|---:|---:|---:|---:|---:|
| qwen | k=2 → agent_saved_writeback | 14 | 10 | 12 | 2 | 0 |
| qwen | k=2 → agent_saved_historical | 165 | 125 | 136 | 11 | 0 |
| qwen | k=2 → m6_k10 | 165 | 125 | 137 | 14 | 2 |
| codex | k=2 → agent_saved_writeback | 165 | 125 | 155 | 32 | 2 |
| codex | k=2 → agent_saved_historical | 145 | 113 | 115 | 2 | 0 |
| codex | k=2 → m6_k10 | 165 | 125 | 148 | 24 | 1 |
| opus | k=2 → agent_saved_writeback | 165 | 126 | 150 | 27 | 3 |
| opus | k=2 → agent_saved_historical | 145 | 114 | 123 | 10 | 1 |
| opus | k=2 → m6_k10 | 165 | 126 | 148 | 23 | 1 |

Recomputed from run folders via three_model_per_column.csv, not from report.py output. Qwen's write-back agent exists only for Clark; hosted historical-flow runs cover 9 studies (no dou).

## Prompt identity at the tool layer

- First-pass reranker prompts (569 source columns): Opus = Codex on 569, Opus = Qwen on 569, Codex = Qwen on 569.
- M6 reranker prompts (165 annotated columns): Opus = Codex on 165, Opus = Qwen on 165, Codex = Qwen on 165.
- Columns: prompt_identity_first_pass.csv, prompt_identity_m6.csv; Qwen reference checks in prompt_identity.json.

## Verification

verify_all: 90 accepted runs, all valid = True; 5 superseded failed attempts, 0 in progress; rejected calls over all attempts = 5, prose-preamble repairs = 2; models = claude-opus-5-5. [verification/verify_all.csv](verification/verify_all.csv)

## Status and exceptions

- Partial (writeback_v1): e3-published-27b-dropline-1h, outcome `writeback_incomplete`, attempt 2; writer errors: {'value_pairs_outside_saved_schema': [['Histologic_Type', 'pediatric_kidney_staging']]}; {'value_pairs_outside_saved_schema': [['Histologic_Type', 'pediatric_kidney_staging']]}. Scores: sm 13/14, vm None/None
- Superseded failed attempt (writeback_v1 e3-published-27b-dropline-1h): opus-bdikit_agent_claude_opus_5_5_r1-clark-20261120T032601Z-1853; rejected call: ClaudeCallError: Claude call rejected: Reply is not one JSON object: Expecting value: line 1 column 1 (char 0)
- Superseded failed attempt (writeback_v1 e6-e6-m1-krug-z): opus-bdikit_agent_claude_opus_5_5_r1-krug-20261120T032104Z-5f68; rejected call: ClaudeCallError: Claude call rejected: Invalid Codex tool request for 'update_schema_matching'
- Superseded failed attempt (historical e6-e6-m1-vasaikar-z): opus-bdikit_agent_claude_opus_5_5_r1-vasaikar-20261120T033549Z-ca8c; rejected call: ClaudeCallError: Claude call rejected: Reply does not conform to CHOICE: expected exactly the keys content and tool_calls
- Superseded failed attempt (e1 e1_tool_loop_claude_opus_5_5_r1): opus_e1-e1_tool_loop_claude_opus_5_5_r1-clark-20261120T032430Z-0456; rejected call: ClaudeCallError: Claude call rejected: Reply is not one JSON object: Expecting value: line 1 column 1 (char 0)
- Superseded failed attempt (e1 e1_tool_loop_claude_opus_5_5_r1): opus_e1-e1_tool_loop_claude_opus_5_5_r1-krug-20261120T032648Z-e0d3; rejected call: ClaudeCallError: Claude call rejected: Reply is not one JSON object: Expecting value: line 1 column 1 (char 0)
- E1 for wang, vasaikar and satpathy is not run (Codex has no E1 result for them); it needs Freya's go.

## Calls, tokens and API-equivalent cost

| Source | Calls | Input | Cache reads | Output | USD |
|---|---:|---:|---:|---:|---:|
| historical flow agent and standalone runs | 618 | 1,672,022 | 723,762 | 76,914 | 9.26 |
| E7 follow-ups | 43 | 1,765,406 | 0 | 13,915 | 14.40 |
| E1 all runs | 883 | 3,843,823 | 41,684 | 62,097 | 31.66 |
| write-back flow runs | 1,928 | 3,984,301 | 811,583 | 169,929 | 28.93 |
| total | 3,472 | 11,265,552 | 1,577,029 | 322,855 | 84.25 |

Costs are Claude Code's `total_cost_usd` at list prices; the runs used the claude.ai Max subscription (the same quota as Freya's own Claude use). Probe and equivalence-test calls outside the run folders are listed in probes/ and are not in these totals.

## Comparability notes

- The Claude CLI adds about 534 tokens per call (billing line, Agent SDK identity line, an account-email reminder, an environment block with model identity and the date); Codex added its own ~6.3k.
- Calls with tools carry the CHOICE schema in the system prompt (Claude Code's --json-schema uses a tool and two turns); replies are checked strictly. A non-conforming reply fails the call (no retry), the run fails, and the batch's resume re-runs that condition from scratch; rejected calls are counted in verification/ and status.
- Adaptive thinking cannot be disabled; effort low. No temperature or seed (as for Codex).
- Two out-of-scope E2 repeat conditions were started by a wrong batch scope and moved to _out_of_scope/ (not used anywhere).

## Layout

| Path | Content |
|---|---|
| writeback_v1/ | write-back flow: batch/cases/*/runs, one_pass_results.csv, primary_comparison.csv, paired_column_attribution.csv, e2_k2_agent_initial*.csv, paired_direct.csv, token_usage.csv, writeback_audit/, pilot_clark/, README.md |
| batch/ | historical flow (agent calls update_schema_matching itself): 9 studies + E2 clark match-t0 (imported from writeback_v1/batch); one_pass_results.csv and primary_comparison.csv at this root |
| e7/ | E7 audit of the historical runs and G3 / "why?" follow-ups (interventions/) |
| e1/ | E1 direct matching (full, shortlist; 7 studies) and 20 synthetic tool loops (raw/, plan.json, execution.jsonl, stage1_summary.csv, stage2_episodes.csv) |
| probes/ | isolation, wire and overhead probes |
| manifests/ | protected-folder and harness sha256 |
| verification/ | verify_all.csv / .json |
| opus_driver/ | transport, harness adapter, CLI, analysis |
| three_model_*, prompt_identity_*, runs_inventory.json, headlines.json | comparison-ready outputs |

## Data dictionary

**three_model_per_column.csv**

| Field | Meaning |
|---|---|
| study, source_column, gold | GDC-SM v1.0 annotated column and its accepted targets ('|'-joined) |
| model | qwen | codex | opus |
| condition | first_pass_k2 (first successful match_schema, Magneto k=2) | m6_k10 (standalone Magneto k=10 top-1) | agent_saved_writeback (write-back flow saved state; Qwen only Clark) | agent_saved_historical (historical flow saved state; Qwen = archived E4/E6 runs) | agent_claimed_historical (historical flow final table, E7 parser) |
| prediction | canonical GDC target; NONE = no match; empty when the condition did not run |
| correct | True/False against any gold target; empty when not run |
| gold_rank_in_10 | m6_k10 only: 1-based rank of the first gold target among the 10 reranker candidates (0 = gold not among the candidates, as in e6 m6_columns.csv; empty = no M6 prompt) |
| status | ok / final_table / tool_result, or agent_error etc. for partial runs, not_run, no_final_table |
| run_folder | run directory relative to docs/ (or ~/hbench_raw/...) |
| reranker_prompt_sha256 | sha256 of the Magneto reranker messages for this column (first_pass_k2, m6_k10) |

**three_model_per_column_wide.csv**

| Field | Meaning |
|---|---|
| q_* / c_* / o_* | Qwen / Codex / Opus, names as in paired_column_attribution.csv: *_initial (k=2), *_k10, *_saved (Qwen: historical agent; Codex/Opus: write-back), old_c_* / old_o_* (hosted historical flow saved state and claims), q_claim, *_ok / *_score correctness, *_gold_rank_in_10, *_k2_prompt_sha256, *_k10_prompt_sha256, *_run, *_k10_run, q_saved_writeback (Clark only), q_outcome |

**prompt_identity_first_pass.csv / prompt_identity_m6.csv**

| Field | Meaning |
|---|---|
| <model>_sha256 | last reranker request for the column in the first match_schema / the M6 call |
| opus_eq_codex, opus_eq_qwen, codex_eq_qwen | the sets of request hashes are identical |
| <model>_retries_consistent | every parse retry repeated the same messages |

**runs_inventory.json**

| Field | Meaning |
|---|---|
| entries[] | one per condition: flow (writeback_v1 | historical | e1 | e7), case, and per model the run, status/outcome, wall seconds, SM correct, calls, tokens and (Opus) API-equivalent cost |

**headlines.json**

| Field | Meaning |
|---|---|
| table | correct/annotated per model and condition, recomputed from run folders |
| fixes_and_breaks | wrong->right and right->wrong from the k=2 first pass |

**writeback_v1/, batch/, e1/, e7/**

| Field | Meaning |
|---|---|
| all CSV/JSON | same files and columns as codex_runs_2026-11-19; every codex_ column is named opus_, paired_column_attribution.csv uses o_ / old_o_ instead of c_ / old_c_ |

## Commands

Run from `opus_driver/` with `PY=~/venvs/harmonize/bin/python`. Every `run` resumes: completed, verified conditions are skipped, failed or interrupted ones start again from scratch.

```bash
PY=~/venvs/harmonize/bin/python
cd "$HOME/Desktop/Big Data/final project/docs/opus_runs_2026-11-19/opus_driver"
"$PY" -Bs opus.py status
"$PY" -Bs opus.py batch run --scope one-pass --jobs 3
"$PY" -Bs opus.py batch run --historical --scope one-pass --jobs 2
"$PY" -Bs opus.py e7 audit --raw ../batch --out ../e7
"$PY" -Bs opus.py e7 followup --raw ../batch --out ../e7
"$PY" -Bs opus.py e1 --mode batch --jobs 2 --output ../e1
"$PY" -Bs opus.py verify-all
"$PY" -Bs opus.py initial-magneto
"$PY" -Bs opus.py audit-writeback
"$PY" -Bs opus.py attribution
"$PY" -Bs opus.py report
"$PY" -Bs opus.py report --historical
"$PY" -Bs opus.py compare
"$PY" -Bs opus.py readme
```

Single run check: `"$PY" -Bs ../../../big-data/experiments/codex_agent/verify.py <run_dir>` (also verify_writeback.py, verify_saved_table.py). E1 for wang, vasaikar or satpathy only with Freya's go: `opus.py e1 --mode batch --extra-study wang ...`.
