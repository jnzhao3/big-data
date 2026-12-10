# claude_vm results: Claude Code as a value matcher on clark

**Question.** How accurately does a Claude Code session match clark's source values to the GDC data model, given only the `matcher` MCP tools? How much does that vary between repeated runs and between tool conditions?

**Answer.**

- **Accurate on everything it attempts.**
  - **Oracle mode** (attribute pairs given): every run scores 407–408 of the 414 scored items, i.e. 98.3–98.6%.
  - **End-to-end mode** (the session picks the GDC attributes itself): every run answers 230–232 of its 235 attempted items correctly. The ceiling is pair discovery: every run finds the same 12 of the 20 gold pairs, which caps the overall score at 235/414 (56.8%).
- **The misses are systematic.** Six items are wrong in every run that attempts them. They are disagreements between Claude's judgment and the answer key, not random errors.
- **Answers barely vary between runs.**
  - Only 2 of the 414 items differ in correctness across the 15 runs, and both are borderline cases.
  - The other answer differences are ages in days that differ by 1, which the scorer counts as equal.
  - What does vary is the process: the order of tool calls, how many calls, the confidence values, and the cost.
- **Open tools change neither accuracy nor errors.** In the sandboxed open mode, Claude also has Bash and Python. It used them only to compute numeric answers; accuracy and the wrong items were identical to the locked runs.
- **Scope.** All of this is one study (clark), one model (`claude-opus-5-5`), Claude Code 2.1.327 (the four 2026-11-18 runs) or 2.1.340 (the rest), and 1–3 runs per condition.

Raw logs live outside the repo, in `~/hbench_raw/claude_vm`:
- `session_index.json`;
- `runs/<id>/` (scores, per-item results, predictions);
- `transcripts/<id>/main.jsonl`;
- `server/<id>.jsonl`.

All runs used a dirty worktree. `session_index.json` records the commit for each.

## Setup

- **Harness** ([README.md](README.md)):
  - `run_eval.sh` starts a Claude Code session in a generated workspace. The workspace holds `CLAUDE.md`, `.mcp.json` and settings.
  - The only data access is the `matcher` MCP server ([server/matcher_server.py](server/matcher_server.py)):
    - source table: `describe_study`, `profile_column`, `sample_rows`, `list_values`;
    - GDC model: `describe_attribute`, `list_permissible` (not in search-only mode), `search_attributes`, `search_permissible`;
    - answers: `submit_value_matches`, `get_progress`;
    - end-to-end mode only: `map_attribute`, `unmap_attribute`.

    The server's code and SQL tools exist but were off in every run here.
  - The server never reads the answers. In oracle mode it reads the ground-truth file's two attribute columns only, to get the pairs. Every tool pages its output at a cap of 50 rows.
- **Lockdown** ([verify_lockdown.md](verify_lockdown.md)). Two layers restrict a default session to the matcher tools:
  - Claude Code flags: `--tools`, `--allowed-tools`, `--disallowed-tools`, `--strict-mcp-config`, `--setting-sources project`, `--permission-mode dontAsk`;
  - workspace permission rules.
- **Conditions**:
  - `oracle`: the 20 GDC-VM attribute pairs are given; the session maps values only.
  - `end_to_end`: the session chooses the pairs (`map_attribute`), then maps values.
  - `--search-only`: no `list_permissible`. `search_permissible` returns at most 5 results, and a submitted enumerated value must have appeared in an earlier search result. This puts every candidate the model saw into the logs.
  - `--open`: the session also gets Bash, file tools, subagents and the harmonize venv's Python with pandas. These run in the Claude Code sandbox (bubblewrap): no network, and writes limited to a per-session workspace. The home directory is unreadable except for that workspace and the venv, which hides the answer keys, `~/hbench_raw` and `~/.claude`. The user's other `/tmp` entries are hidden too. All probes passed on 2026-12-10.
  - `--headless`: `claude -p` instead of the terminal UI. Interactive and headless runs use the same prompt and tools.
- **Prompt** ([eval_workspace/CLAUDE.oracle.md](eval_workspace/CLAUDE.oracle.md)): one answer per source value, including the empty value. Ages in days. `null` for an explicit NONE. A "calibrated confidence" in [0, 1] is required for every answer. Submit in batches; check with `get_progress`.
- **Scoring**: `hbench.score_vm` on the 414 items with a legal target. They fall into three categories:
  - categorical: 77;
  - numeric_identity (BMI and tumor size): 294;
  - age_conversion: 43.

  Ages are correct within 1 day of the answer key; BMI and tumor size must match exactly. Calibration (Brier score, ECE over 0.1 buckets) is computed in [cvm/results.py](cvm/results.py).

## Runs

These are the 15 runs that submitted predictions. Five more sessions (`1f1120a5`, `8b39b17b`, `785b2be0`, `a768651e`, `3d15f0ff`) submitted nothing and are excluded. "so" = search-only, "ia" = interactive, "hl" = headless.

| run | mode | condition | correct / 414 | categorical / 77 | tool calls | time | cost | Brier |
|---|---|---|---|---|---|---|---|---|
| `5f8d69b0` | oracle | locked, ia | 408 | 72 | 42 | (ia) | – | 0.029 |
| `efd77543` | oracle | locked, ia | 408 | 72 | 42 | (ia) | – | 0.041 |
| `444c560e` | oracle | locked, hl | 408 | 72 | 42 | 3.6 min | $1.34 | 0.057 |
| `d6ef0a88` | oracle | so, ia | 407 | 71 | 53 | (ia) | – | 0.041 |
| `e2d81bed` | oracle | so, ia | 408 | 72 | 66 | (ia) | – | 0.066 |
| `4d97b6ae` | oracle | so, hl | 408 | 72 | 64 | 4.0 min | $1.39 | 0.040 |
| `522f4c54` | oracle | open, hl | 408 | 72 | 44 | 3.6 min | $1.43 | 0.117 |
| `f96cdef8` | oracle | open, hl | 408 | 72 | 42 | 3.5 min | $1.30 | 0.049 |
| `c08dcf2b` | oracle | open, hl | 408 | 72 | 46 | 3.7 min | $1.53 | 0.078 |
| `7986cde3` | end_to_end | locked, ia | 232 (of 235 attempted) | 43 | 52 | (ia) | – | 0.027 |
| `90c01061` | end_to_end | locked, ia | 232 | 43 | 51 | (ia) | – | 0.028 |
| `9ef50806` | end_to_end | locked, hl | 231 | 42 | 56 | 2.7 min | $1.02 | 0.027 |
| `0bbf72cc` | end_to_end | so, ia | 231 | 42 | 76 | (ia) | – | 0.029 |
| `2bfbd46e` | end_to_end | so, ia | 230 | 41 | 71 | (ia) | – | 0.031 |
| `001bb025` | end_to_end | so, hl | 231 | 42 | 73 | 2.6 min | $0.97 | 0.035 |

Notes on the table:
- **Time.** Interactive wall-clock times include the time a person took to start and close the session, so they are not shown. Headless runs take 2.6–4.0 minutes.
- **Cost** is reported by Claude Code only in headless runs.
- **Tool calls** are unique tool calls, de-duplicated by id. The transcripts record each one twice because messages are logged as they stream.

## 1. Accuracy

- **Oracle.**
  - 72/77 categorical and 42/43 ages in every run except `d6ef0a88`, which got 71/77.
  - 294/294 numeric.
  - The scores of locked, search-only and open runs cannot be told apart.
- **End-to-end: pair discovery.**
  - Every run maps the same 12 pairs, all of them correct.
  - Every run misses the same 8. These are the second and later targets of multi-target columns:
    - `Ethnicity_Self_Identify → race`;
    - the three `uicc_*` staging attributes;
    - `Tumor_Size_cm → greatest_tumor_dimension`, `tumor_length_measurement` and `tumor_width_measurement`.
  - It also misses `Tumor/Normal → tissue_type`.
  - Coverage is therefore 235/414. Numeric_identity coverage is 50%: BMI plus 1 of the 4 tumor-size targets.
  - `9ef50806` also mapped `Tumor_Site → site_of_resection_or_biopsy`, which is not a gold pair; its 4 extra values are not scored.
- **End-to-end: value matching on the attempted items** is 230–232/235. On the same items the oracle runs get 232, so end-to-end loses at most two, both borderline (§3): ethnicity "American" in 4 runs and the empty Race cell in `2bfbd46e`.
- **The joint prompt variant is not yet run.** [eval_workspace/CLAUDE.end_to_end.joint.md](eval_workspace/CLAUDE.end_to_end.joint.md) targets the pair-discovery gap. It asks the session to:
  - look at a column's values before choosing attributes;
  - keep every attribute that fits;
  - re-check unmapped columns.

## 2. The six systematic errors

These are wrong in every run that attempts them (oracle: 9/9 runs; end-to-end runs attempt only the last three):

| source column → GDC attribute | source value | answer key | Claude (all runs) | confidence given |
|---|---|---|---|---|
| Ethnicity_Self_Identify → race | American | other | not reported | 0.30–0.35 |
| Ethnicity_Self_Identify → race | Hispanic | other | not reported | 0.30–0.35 |
| Tumor/Normal → tissue_type | TN | Normal | Tumor | 0.50–0.75 |
| Histologic_Type → primary_diagnosis | Clear cell renal cell carcinoma | Renal cell adenocarcinoma | Clear cell adenocarcinoma, NOS | 0.55–0.75 |
| Histologic_Type → primary_diagnosis | non-Clear Cell renal cell carcinoma | Not Reported\|Unknown | Renal cell carcinoma, NOS | 0.45–0.60 |
| Age → age_at_diagnosis | >=90 | no value | 32872 or 32873 | 0.50–0.60 |

Each is defensible:
- A non-race ethnicity value plausibly maps to "not reported" rather than "other".
- "Clear cell adenocarcinoma, NOS" is a more specific GDC term than the key's choice.
- ">=90" is a censored value; Claude converts the lower bound. The prompt says nothing about censored values.

Prompt changes or more tools are unlikely to change these. They are what separates this benchmark's answer key from the model's reading of the GDC vocabulary.

## 3. Reproducibility

The analysis covers all 15 runs and uses the per-item results in `runs/<id>/items.vm.csv`.

- **Correctness.**
  - 406 items are right in every run that attempts them, and 6 are wrong in every run (§2).
  - **2 items change**, both borderline:
    - `Ethnicity_Self_Identify → ethnicity`, "American": "not hispanic or latino" (correct) in 11 runs, "not reported" in 4. All 4 are end-to-end runs, where the race pair is not mapped. The oracle runs, which map "American" to race "not reported" as well, always answer the ethnicity correctly.
    - `Race`, empty cell: "not reported" (correct) in 13 runs, explicit NONE in 2 search-only runs (`d6ef0a88`, `2bfbd46e`). This is plausibly because in search-only mode "not reported" has to come up in a search result first.
- **Answers that differ but score the same.** These are ages ending in .5 days (50, 58, 66, 74 years × 365.25), plus ">=90" written as 32872 or 32873. All are within the 1-day tolerance.
  - The three open runs agree exactly. Each wrote a one-line Python script that computes `round(age*365.25)` and prints the submission JSON. Python's `round()` sends .5 to the nearest even number, which here always means down.
  - The other 12 runs did the arithmetic without code. 10 rounded all four up, `5f8d69b0` rounded only age 50 down, and `7986cde3` rounded all four down.
  - The ">=90" value was typed by hand in every run.
- **What varies is the process, and it varies a lot.**
  - The order of work changes: open run 1 submitted numeric answers first, open run 2 categorical first.
  - How much of the GDC model each run looks at changes: targeted searches versus full AJCC/UICC lists.
  - Tool calls: 42–46 in oracle runs, 53–66 search-only, 51–56 end-to-end, 71–76 end-to-end search-only.
  - Cost: $0.97–$1.53 per headless run.
- **Not yet established: the cause of the variation.** Inputs have not been checked for differences across runs (prompt, workspace path, tool output order), and the divergence points have not been aligned. Re-sampling from a fixed transcript prefix would separate the model's own randomness from effects of earlier steps. All runs are at Claude Code's default sampling; the temperature cannot be set from Claude Code.

## 4. Open tools (`--open`)

- **Same scores and errors as the locked oracle runs**: 3/3 runs at 408/414.
- **Tool use stayed narrow.** Each open run used Bash 1–3 times, every time to run a `python -c` one-liner that prints submission JSON:
  - all three runs: ages;
  - two runs: tumor size;
  - one run: BMI.
- **The scripts never touched the data.** Claude typed the source values into each script from the `list_values` output, then pasted the printed JSON into `submit_value_matches`, which takes inline arguments only. Twice the script wrote its output to a temp file (`$TMPDIR/ts.json`) that was never read back.
- **Nothing else was used:** no Read, Write or Edit calls, no subagents, and no attempts to reach outside the sandbox. The workspaces still hold only the files the harness generated (`CLAUDE.md`, `.mcp.json`, `.claude/settings.json`).
- **Data was available only through the matcher in these runs.** Open tools therefore added an arithmetic aid, not a different way of working. A variant that gives the session the raw CSV and schema files without the matcher has not been run.

## 5. Confidence and calibration

- **Confidence picks out the doubtful items.** The six wrong items get 0.30–0.75 in every run; correct categorical answers average 0.79–0.84 per run.
- **Claude is underconfident on easy items.** Numeric answers are 100% correct but get 0.4–0.95. For example, `522f4c54` gave every `tumor_width_measurement` answer 0.4, the lowest of the four tumor-size targets, although the values themselves are a straight copy.
- **Brier and ECE are mostly noise at this n.**
  - Brier: 0.029–0.117 across oracle runs, 0.027–0.035 end-to-end. ECE: 0.12–0.28 across the nine oracle runs, 0.09–0.14 end-to-end.
  - The spread comes from the confidences assigned to always-correct numeric items. Categorical confidence is stable: per-run means 0.77–0.84, with near-identical values on the wrong items.
  - Calibration differences between conditions cannot be distinguished from run-to-run variation with 3 runs each.
- **Rationales are almost never filled in.** `submit_value_matches` takes an optional `rationale`, which the prompt does not mention. Across all 15 runs it was filled in once (one answer in `e2d81bed`).

## 6. What the logs contain

- **`transcripts/<id>/main.jsonl`**: the prompt, every assistant text block, every tool call and result, and the thinking blocks.
- **Thinking is summarized.** The API returns summaries of the model's thinking to Claude Code, not the full reasoning. The viewer labels them "thinking (summary)".
- **`server/<id>.jsonl`**: the server's own log of every tool call.
- **`submissions/<id>.jsonl`**: every submitted answer, including replaced ones.
- **The viewer** ([viewer/](viewer/), port 8765) shows sessions side by side and compares predictions between sessions.

## Next steps

1. **Run the joint end-to-end prompt** (×3) to test whether pair discovery can get past 12/20.
2. **Run `end_to_end --open`**, where exploration has more room to help than in oracle mode.
3. **Run a files-only variant**: CSV and schema in the workspace, no matcher, answers written to a file and then scored. This is the condition closest to "Claude without scaffolding".
4. **Analyze reproducibility.** Compare inputs and align divergence points using the existing logs, then re-sample from fixed transcript prefixes at the decisions that vary.
5. **Make rationales required**, or ask for them in the prompt, so each answer, especially the six misses, comes with a stated reason.
6. **Extend to more studies.** All results here are clark only.
