# Qwen write-back flow on the nine remaining studies: results

Judged 2026-11-20 at 10:45 New York time.

Revised at 10:55: the run session reported that the plan-repair call changed some targets, not only the format. Section 6 of `posthoc_qwen_wb.py` confirms this from the run files. "Why P5 and P6 failed" and "Failures" now include it. No verdict changes.

Revised at 12:30: Freya chose rule A as the scoring rule for Qwen write-back. Under rule A, when the first plan reply holds exactly one fenced JSON block that passes the unchanged plan validation, that block is the plan. The run session rescored the runs offline (`../qwen_writeback9_runs_2026-11-20/rescore_rule_a.py`). Section 7 of `posthoc_qwen_wb.py` checks rule A's conditions and recomputes the column-level numbers. Scores stay the same and no verdict changes; "Under rule A" below lists the numbers that move. The satpathy failure is corrected: the agent's draft already named `histologic_type`, and the repair changed no target.

- **Runs.** The Agent write-back flow session ran Qwen3.8 27B with the write-back flow on 2026-11-20, from 00:11 to 10:36 EST, on Freya's go. Tag qwen3.8-27b-bdikit-nb1024, T=0, seed 1, cold start, Ollama 0.40.0.
- **Completion.** Seven of nine studies completed: mcdermott, wang, huang, cao, vasaikar, krug and gillette. dou and satpathy failed, so by the rules P1–P6 are judged on the seven.
- **Pre-registration.** PREDICTIONS.md (sha256 c2f708c5…3b0f) was written at 00:07 EST, before these runs. The analysis script checks its hash.

## Checks before judging

- **Decoding and model.** Every call used the right tag and model digest (01cec5fa5d4d…), with T=0, top_p 1 and seed 1. This is from the run session's checks; the run headers agree.
- **Runner.** n_batch and n_ubatch were 1024 and n_ctx 32768, with one model load per run (cold start).
- **First pass.** The first-pass reranker prompts and parsed scores equal the archived old-flow run's on every source column of all nine studies: 553 of 553, including the two failed studies.
- **Protocol difference.** The per-call client timeout was 1800 s; Clark had 600 s. Freya chose this before the start. PREDICTIONS.md assumed Clark's settings. It does not change any definition, but it decides which studies complete:
  - krug's plan call took 782 s and satpathy's 877 s;
  - under 600 s, krug's plan call would have been cut as well.
- **Analysis-script change (data layout only).**
  - The nine runs keep their write-back verification in the run session's `checks.json`, not in a `table_verification.json` inside the run folder as Clark does. The script now reads it from there.
  - "Complete" now means: predictions and the write-back record exist, and the run ended with a final table.
  - The script's own check, which compares the rendered table with the saved state, is unchanged.
- **Irregularity.** The run session's queue stopped once, at 03:02. Its process check matched the command text of my background waiter, which contains "run_qwen.py". The queue resumed at 03:03; no run was affected or re-run.

## Verdicts: 4 of 6 hold

| | Prediction | Bound | Observed (seven studies) | Verdict |
|---|---|---|---|---|
| P1 | The mechanism stays exact | 0 table-vs-state rows in every completed run | 0 in 7 of 7 (Clark also 0) | holds |
| P2 | Local T=0 repeats across days at the tool level | ≥ 98.5% identical scores; top-1 identical | 292 of 292 identical; 0 top-1 differences | holds |
| P3 | The flow changes accuracy little | 96–108 of 119 (archived 102 ± 6) | 106 | holds |
| P4 | Qwen stays bound to the candidate lists | ≤ 1 of 10 beyond-top-10 columns right | 0 of 10 | holds |
| P5 | Abstention stays rare | NONE on ≤ 30% of unannotated columns | 129 of 173 (74.6%) | **fails** |
| P6 | Edits stay on rechecked columns | ≤ 2 never-rechecked columns changed | 110 | **fails** |

Under rule A, chosen after these verdicts, the statistics are P3 106, P4 0 of 10, P5 125 of 173 (72.3%) and P6 107. P1 and P2 concern the written state and the first pass, which rule A does not touch. All six verdicts stay the same.

## Why P5 and P6 failed

This section is post-hoc (`posthoc_qwen_wb.py`, written after the verdicts).

Both failures come from one mechanism: the flow sets what an edit costs.

- **Old flow.** A column changed only through an update call, so untouched columns kept their first-pass match. Qwen answered NONE on 0 unannotated columns and edited only columns it had reranked.
- **Write-back flow.** The plan must list every source column with a target or null, so null costs nothing extra.
  - Qwen wrote null on 129 of 175 unannotated columns (eight studies with Clark).
  - 105 of those 129 columns were never rechecked.
  - Of the 110 never-rechecked changes behind P6, 107 go to NONE and 3 to another target. Only 2 are annotated, and both are wrong before and after.
  - The changes cluster in krug (45; krug made no recheck at all) and gillette (43).
  - The agent's own draft already holds most of this. Comparing the draft with the plan after the repair call:
    - the draft has NONE on 125 of the 175 unannotated columns, against 129 in the written plan;
    - the draft has 107 never-rechecked changes, against 110.
  - Rule A makes the draft the plan, so these draft numbers are the ones scored under rule A. Both predictions still fail.
- **Weak basis.** The prediction rested on Clark, which has only 2 unannotated columns.

So the contrast drawn earlier, where Qwen always names a target and the hosted agents abstain, came from the flow, not from the model. This revises the "Compared with Qwen" note in `opus_r2_repeat_2026-11-19/RESULTS.md`.

## What the runs show (exploratory, no verdicts)

### Flow effect: Qwen old flow vs write-back

Eight studies with Clark: 308 source columns, 133 of them annotated.

| | Same target | Target → NONE | Target → other target |
|---|---|---|---|
| Annotated (133) | 116 | 7 | 10 |
| Unannotated (175) | 40 | 129 | 6 |

- Accuracy moves from 114 to 118 of 133, with 4 fixes and 0 breaks.
- The flow changes 152 of 308 saved targets (49%), 77% of the unannotated columns.

### Model effect under the same flow

Eight studies, 133 annotated columns. 12 of them have their gold beyond the first 10 retrieval candidates.

| Run | Gold in top 10 (121) | Beyond top 10 (12) | Total (133) | NONE, annotated | NONE, unannotated (175) |
|---|---|---|---|---|---|
| Qwen old flow | 114 | 0 | 114 | 0 | 0 (0%) |
| Qwen write-back | 118 | 0 | 118 | 7 | 129 (74%) |
| Codex write-back | 118 | 5 | 123 | 7 | 122 (70%) |
| Opus write-back r1 | 116 | 4 | 120 | 8 | 100 (57%) |
| Opus write-back r2 | 118 | 7 | 125 | 4 | 102 (58%) |

- **Inside the top 10.** When the gold is among the first 10 candidates, the local 27B model under the write-back flow matches Codex and Opus: 118 of 121.
- **Beyond the top 10.** The whole accuracy gap sits in the 12 columns whose gold lies beyond the candidates. Qwen never saves them (P4); the hosted agents save 4 to 7.
- **Abstention.** Under the same flow, every agent abstains on most unannotated columns. Where Qwen answers NONE (129 columns), Codex also answers NONE on 97 and Opus r1 on 79.

Share of the 308 source columns with a different saved target:

| Pair | Kind | All | Annotated | Unannotated |
|---|---|---|---|---|
| Opus r1 vs r2 | re-run | 6.5% | 9.8% | 4.0% |
| Codex vs Opus r1 | model swap, hosted | 27.3% | 9.8% | 40.6% |
| Qwen vs Codex | model swap | 30.2% | 20.3% | 37.7% |
| Qwen vs Opus r1 | model swap | 33.4% | 20.3% | 43.4% |
| Qwen old flow vs write-back | flow swap | 49.4% | 12.8% | 77.1% |

- **All columns.** The flow swap changes more columns than any model swap, mostly on unannotated columns.
- **Annotated columns.** The local–hosted model swap (20%) changes more than the flow swap (13%) or a hosted model swap (10%).
- **Qwen write-back vs the hosted runs, annotated columns.**
  - Against Opus r1: 6 fixes, 4 breaks, 14 columns where both are right with another target.
  - Against Codex: 8 fixes, 3 breaks.
- **Shared misses.** Five columns are wrong in all four write-back runs (Qwen, Codex, Opus r1, Opus r2):
  - the retrieval misses mcdermott and krug ischemia time and vasaikar `Tumor.Status`;
  - huang `smoke_age_start` and `smoke_age_stop`.
- **Coverage.** 128 of 133 annotated columns are right in at least one write-back run.

### Under rule A

Rule A makes the agent's fenced draft the plan in all eight saved runs (section 7 of `posthoc_qwen_wb.py`). It changes 8 of the 308 saved targets. The annotated columns Qwen gets right stay the same, column by column. So accuracy, fixes and breaks against the hosted runs, shared misses and coverage do not change. These numbers move:

| Number (eight studies unless noted) | Written plan | Rule A |
|---|---|---|
| P5: NONE on unannotated columns, seven studies | 129/173 (74.6%) | 125/173 (72.3%) |
| P6: never-rechecked columns changed, seven studies | 110 | 107 (105 to NONE, 2 to another target) |
| NONE on unannotated columns | 129/175 (73.7%) | 125/175 (71.4%) |
| NONE on annotated columns | 7 | 6 |
| Codex also NONE where Qwen answers NONE | 97 of 129 | 93 of 125 |
| Opus r1 also NONE where Qwen answers NONE | 79 of 129 | 74 of 125 |
| Flow swap (Qwen old flow vs write-back), all columns | 49.4% | 48.1% |
| Qwen vs Codex: all / annotated / unannotated | 30.2% / 20.3% / 37.7% | 31.2% / 19.5% / 40.0% |
| Qwen vs Opus r1: all / annotated / unannotated | 33.4% / 20.3% / 43.4% | 35.1% / 19.5% / 46.9% |

- **Flow-effect table under rule A.** Annotated: 117 same, 6 to NONE, 10 to another target. Unannotated: 43 same, 125 to NONE, 7 to another target.
- **Model swaps look slightly larger.** The repair call's changes had brought Qwen's plan closer to the hosted agents on unannotated columns. Under rule A, Qwen differs from them on 31–35% of all columns instead of 30–33%.
- **Scored plan vs written table.** Under rule A, the scored plan differs from the written table in those 8 columns (huang, vasaikar, krug). Table checks such as P1 still refer to the written state.

### Rechecks

- Qwen write-back rechecked 72 of 308 source columns (23%), mostly at top_k 8. The archived runs mostly used top_k 5.
- Per study, the overlap of rechecked sets ranges from Jaccard 0 to 1.0. krug rechecked nothing in the write-back flow, against 10 columns in the archived run; clark and cao match exactly.

### Failures

- **dou.**
  - match_schema finished: 179 reranker calls in about 2 h, identical to the archived run.
  - The next agent call had a prompt of about 10k tokens, so no context overflow. It ran into the 1800 s limit twice, after generating 13,146 and 14,051 tokens. No plan was written.
  - In the old flow, dou overflowed the 32k context after three updates. Here it fails earlier, on reply length and time.
  - The pT/pM question in PREDICTIONS.md cannot be answered.
- **satpathy.**
  - The plan call took 877 s. Its reply was not bare JSON but held one fenced JSON plan.
  - That draft already mapped `Pathology.based.histology.assessment` to `histologic_type`, which is not a GDC attribute.
  - The one allowed repair returned bare JSON with the same name and no target changed, so the driver rejected the plan. This is the flow's designed hard failure.
  - So the failure comes from the agent's draft, not from the repair, and rule A does not rescue it. (Corrected at 12:30; the first version blamed the repair.)
- **Plan repairs.** Every completed run needed exactly one plan repair (8 of 8 with Clark).
  - In each case the first plan reply was a prose paragraph followed by a fenced JSON plan, so it failed at character 0.
  - In three runs the repair call also changed targets, 8 columns in all:
    - huang: 2 columns, both to NONE;
    - vasaikar: 5 columns, 4 to NONE and `mRNA-seq` from `test_analyte_type` to `gene_expressions`;
    - krug: 1 column, `ESTIMATE.Stromal.Score` from NONE to `percent_stromal_cells`.
  - Only huang `smoke_age_start` is annotated, and it is wrong before and after, so no score changes.
  - So the saved mapping is partly the repair call's judgment. An audit of this flow should compare the agent's draft with the written plan. Rule A removes the repair from scoring, not from the written table.
- **Format compliance.** Report it as a separate metric, since rule A no longer penalizes the format. The first plan reply was accepted without repair in:
  - 0 of 9 Qwen runs (dou produced no plan reply);
  - 10 of 10 Codex runs. The run session counts 9 of 9; the Clark Codex run, kept in another folder, also needed no repair;
  - 20 of 20 Opus runs.
- **Retries under the same settings.** First passes repeat bitwise and T=0 outputs repeat, so we expect a re-run of either study to fail the same way. A retry is informative only with a protocol change: a longer limit for dou, or a second repair or a name check for satpathy.
- **Machine time:** 10.4 h for the nine runs, of which dou took 2.9 h and satpathy 1.4 h.

## What changes in the project-level picture

1. **Abstention belongs to the flow and the prompt, not to the model.** Comparisons that set Qwen's old-flow runs against hosted write-back runs confounded flow with model. Under the same flow, the models answer NONE on 57–74% of unannotated columns (Qwen 71% under rule A).
2. **On scored columns, the model matters only where retrieval fails.** Inside the top 10, Qwen, Codex and Opus r2 all get 118 of 121. The hosted advantage is knowledge of the GDC vocabulary beyond the candidates.
3. **The variation ladder gets a new top rung.**
   - Changing the flow changes 49% of Qwen's saved targets (48% under rule A). Opus's method swap changed 35% on seven studies (opus_ab_2026-11-20).
   - Model swaps under one flow change 27–33% (27–35% under rule A).
   - A hosted re-run changes 6.5%. A local T=0 re-run repeats the tool layer exactly.
4. **The write-back flow keeps tables exact but adds hard failures for a local model:**
   - plan length and time (dou);
   - plan validity (satpathy);
   - a repair in every run (format compliance 0 of 9, against 10 of 10 for Codex and 20 of 20 for Opus).
   Completion also depends on an engineering setting, the client timeout.
5. **For the Opus group B runs.** B1 adds an explicit NONE policy on top of a flow that already acts as a strong implicit policy.

## Limits

- **One run per study.** Qwen has one write-back run per study. The tool layer repeats exactly, but agent-level repeats in this flow are untested; E6/M7 verified them for the old flow on three studies.
- **Coverage.** dou and satpathy have no result. Model comparisons cover eight studies, 133 annotated columns.
- **Post-hoc parts.** The explanations of P5 and P6, and the split by retrieval rank, were written after the verdicts.
- **Unannotated columns have no gold.** NONE rates describe behavior, not correctness. B2 in `opus_ab_2026-11-20` will label a sample.

## Files

- `analyze_qwen_wb.py`: the pre-registered analysis, with the data-layout change described above.
  - Rebuild: `~/venvs/harmonize/bin/python -I -B analyze_qwen_wb.py > stdout_analyze_qwen_wb.txt`.
  - The output quotes matching lines from the run session's hand-over note, so it changes when that note changes. Run choice, numbers and verdicts do not; the last change (12:30) added two quoted rule A lines.
  - It also writes `qwen_wb_columns.csv`, one row per source column of the ten studies: saved targets and first passes for Qwen old flow and write-back, rechecks, Codex and Opus write-back saved targets, the review flag, retrieval rank and correctness.
- `posthoc_qwen_wb.py`: written after the verdicts; section 6 (draft vs written plan) was added at 10:55, and section 7 (rule A, format compliance, satpathy's draft) at about 12:30. Rebuild: `~/venvs/harmonize/bin/python -I -B posthoc_qwen_wb.py > stdout_posthoc_qwen_wb.txt`.
- `PREDICTIONS.md`: the pre-registration.
- Run session files: `../qwen_writeback9_runs_2026-11-20/` (queue, `checks.json`, code snapshot, and the rule A rescoring: `rescore_rule_a.py`, `rule_a_rescore.csv` / `.json`, `format_compliance.json`).
