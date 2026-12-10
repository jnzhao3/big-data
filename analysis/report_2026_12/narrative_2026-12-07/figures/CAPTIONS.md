# Figures 1, 2 and 4–6: captions and use

The figures carry as little text as possible. The details live in these captions, so the report can print them under each figure.

**Which file to use**
- **Slides and report:** `<name>_notitle.png` and `_notitle.pdf`. On a slide the slide title states the claim; in the report the caption does.
- **Sharing or review:** `<name>.png` and `.pdf`, which carry a short title.
- **Rebuilding:** run `MPLCONFIGDIR=<scratch dir> ~/venvs/harmonize/bin/python -I make_figures.py`. It reads the result files read-only, checks the numbers below, and rewrites the figures and `figure_data.csv`.
- **Numbers:** `figure_data.csv` lists every plotted value with its numerator, denominator and source path. Paths are relative to `final project/docs/`.

---

**Figure 1: the agent we audited** (`fig1_pipeline`)

BDI-Kit's chat agent with its Magneto tool, handling one source column:
1. retrieval shortlists 2 of the 736 GDC attributes;
2. an LLM, the reranker, picks one of the 2;
3. the agent rechecks doubtful columns: it asks for 5–10 candidates and previews values;
4. the agent saves its decisions and reports a final table to the user.

- Outlined boxes are data; filled boxes are steps.
- The audit compares the two outputs: the mapping BDI-Kit saves and exports, and the table the agent reports.
- Each model under test (Qwen, Codex, Opus) plays both LLM roles, the reranker and the agent.
- The findings attach to three places in this picture: the shortlist (Figure 4A), the gap between the two outputs (Figure 5), and who saves (Figure 6A).
- Sources: `E2_Team_Summary_2026-11-15.md` §1; `E3_Agent_Live_Run_2026-11-11.md` §9; `codex_qwen_comparison_2026-11-19/INSIGHTS.md`, confound 3.

**Figure 2: T=0 removes the changes, not the mistakes** (`fig2_t0_vs_t1`)

The local Qwen agent (Qwen3.8-27B, BDI-Kit's own flow) on the three E4 grid studies (clark, mcdermott, wang): 48 scored columns.
- **T=1 (gray):** the app's default sampling, with the agent and the tool both at T=1.0 and top_p 1.0. Each study ran 16 times, a 4 × 4 grid of agent and tool seeds.
- **T=0 (blue):** the agent and the tool both at T=0, on the same input file.

| Measure | T=1 | T=0 |
|---|---|---|
| Changed on re-run: two runs give different answers | 14.1% (488 of 3,456 column × run pairs) | 0% (clark's two T=0 runs: 0 of 14 scored columns) |
| Wrong | 18.2% (140 of 768 column × runs) | 16.7% (8 of 48) |

- **T=1 pairs** are those whose agent seed and tool seed both differ (E6's D_B). The 14.1% splits into:
  - 6.0% that flip between right and wrong;
  - 4.8% that move between two right answers, because some columns accept more than one attribute;
  - 3.3% that move between two wrong answers.
- **T=0's 0%:** clark is the one grid study run twice at T=0 in E4; the two runs agree in all 16 columns. Whole T=0 runs re-ran bit for bit on three studies: clark (26 LLM calls, 3 days apart), cao (54) and satpathy (109) (`E6_Team_Summary_2026-11-16.md`, M7). This holds for runs with no client-timeout retry.
- A different row order does change T=0 answers (backup slide B2). Sorting the rows first removes that.
- **Wrong:** per column, T=0 is +0.016 more accurate than the average T=1 run, 95% CI −0.021 to +0.060, so no real difference (`E6_Analysis_and_Plan_2026-11-16.md` §4.9).
- Source: `~/hbench_raw/e4_analysis_s1s2/runs.csv` and `items.csv` (blocks D and Z). The same numbers are in `E6_Analysis_and_Plan_2026-11-16.md` §4.3, §4.4 and §4.9.

---

**Figure 2C: randomness comes from both LLMs and the row order** (`fig2c_randomness_sources`, added 12/09; for the temperature slide)

How often a column's answer changes between two runs of the local Qwen agent (pairwise disagreement, averaged over columns), with one source of randomness on at a time. E4, clark and mcdermott, all 38 columns, scored or not: the two studies where every arm ran. BDI-Kit runs two LLMs: the agent, and the reranker inside its matching tool (Magneto) that orders the candidates.

| Setting | Runs | Changed |
|---|---|---|
| Both at T=1 (the app's default sampling) | 16 + 16 (4 × 4 seed grids; pairs whose seeds both differ) | 23.7% |
| Only the agent at T=0 (tool at T=1) | 8 + 6 | 19.3% |
| Only the tool's LLM at T=0 (agent at T=1) | 8 + 6 | 20.0% |
| Both at T=0 | clark's 2 runs | 0% |
| Both at T=0, rows shuffled | 3 + 3 shuffles, each against the original order | 14.9% |

- Either LLM alone keeps 80–86% of the change (per study, `E4_Design_2026-11-12.md` §13 item 2). One different call sends the run down another path: in mcdermott, Magneto's first output differs on 4–5% of columns between runs, the final mapping on 16–20% (§13 item 3).
- **Row order:** Magneto builds a column's candidates from its name and a sample of its values. For columns with more than 10 distinct values, that sample depends on the row order. In 9 of 9 shuffles (3 studies), the first difference was a Magneto result, and the final mapping changed (§13 item 4). Sorting the rows first removes the effect (`E6_Team_Summary_2026-11-16.md`, F2).
- **Not in the chart: the serving engine.** Ollama chose batch size 512 or 1024 from free memory, and that changed T=0 outputs until the engine was pinned (`E1_Results_Summary_2026-11-12.md` §3.2). With both LLMs at T=0, the engine pinned and the rows in a fixed order, whole runs re-ran bit for bit on 3 studies (E6, M7).
- Lowering the temperature without reaching 0 helps little: on clark, T=0.6 still changed 18% of columns, against 29% at T=1 (§13 item 1).
- Source: `~/hbench_raw/e4_analysis_s1s2/runs.csv` and `items.csv` (blocks D, T, A, Z, P-row). The per-study values match `E4_Design_2026-11-12.md` §13.

---

**Figure 2B: at T=0, every error is an answer the model never saw** (`fig2b_never_shown`, added 12/09; for the report or Q&A, not the temperature slide)

A schematic with the counts of Figure 2's T=0 run (48 scored columns of clark, mcdermott and wang).
- **Top:** the right attribute is among the candidates the model is shown, either the 2 of BDI-Kit's first pass or a longer list when the agent rechecks the column. The LLM picks it in all 40 such columns.
- **Bottom:** the right attribute is never among them. The LLM can only pick a wrong one, whatever the temperature: 8 columns, which are all 8 T=0 errors.
- The drawing shows 2 candidates per column for simplicity. "Shown" comes from the T=0 agent's logged calls as classified in E6 M6 (`class`: "agent: reranked, gold not among its candidates", or "agent: never reranked" with the right answer outside the top 2).

The same columns at T=1, by where the right answer ranked in Magneto's list:

| Right answer | Columns | Wrong T=1 cells | Wrong at T=0 |
|---|---|---|---|
| On the shortlist | 36 | 5 of 576 (0.9%) | 0 of 36 |
| Off the shortlist | 12 | 135 of 192 (70.3%) | 8 of 12 |
| … ranked 3–10 | 6 | 43 of 96 | 2 of 6 |
| … outside the top 10 | 6 | 92 of 96 | 6 of 6 |

- **All 8 T=0 errors are columns whose right answer the model never saw.** In 6 the right answer is outside the top 10. In the other 2 it ranks 3rd and the agent never rechecked the column. Over all 10 studies, 28 of the T=0 agent's 29 errors are of this kind (`e6_analysis_2026-11-16/out_m6/m6_columns.csv`, columns `class` and `gold_rank_in_10`).
- Errors sit in the same columns: 34 of the 48 columns are right in all 16 T=1 runs, and 8 columns carry 119 of the 140 T=1 errors. A majority vote over the 16 T=1 runs gets 40 of 48 right, the same as the T=0 run.
- Source: the Figure 2 files joined with `gold_rank_in_10` (model qwen, condition m6_k10) from `opus_runs_2026-11-19/three_model_per_column.csv`; the same ranks are in `m6_columns.csv`. Counts reproduced by `narrative_2026-12-07/checks/error_concentration.py` (output in `checks/error_concentration_output.txt`).

---

**Figure 4A: same shortlist, same score** (`fig4a_same_shortlist`)

Correct columns out of 165 scored GDC-SM columns (10 studies) for three rerankers:
- **Gray:** Magneto's reranker sees 2 candidates, as in BDI-Kit's first pass.
- **Blue:** it sees 10 candidates.

| Model | 2 candidates | 10 candidates |
|---|---|---|
| Qwen3.8-27B (local, T=0) | 125 | 137 |
| Codex (GPT-6.2, hosted, low effort) | 125 | 148 |
| Opus 5.5 (hosted, low effort) | 126 | 148 |

- All three models received byte-identical prompts.
- **Vertical lines:** the columns whose right answer is among the 2 candidates (127) or the 10 candidates (149). No reranker can do better than these.
- Sources: `opus_runs_2026-11-19/headlines.json`; `opus_runs_2026-11-19/three_model_per_column.csv`.

**Figure 4B: off the list, only hosted models find the answer** (`fig4b_on_vs_off_list`)

Share of scored columns answered correctly. All runs used the same write-back flow: 8 studies, 133 scored columns.

| Model | Right answer among the top 10 retrieved (121 columns) | Not among them (12 columns) |
|---|---|---|
| Qwen | 118 | 0 |
| Codex | 118 | 5 |
| Opus, run 1 | 116 | 4 |

- Opus run 2 scored 118 and 7.
- Source: `qwen_writeback9_2026-11-20/qwen_wb_columns.csv`.

**Figure 5: changes reported but never saved** (`fig5_claim_vs_record`)

Share of runs whose final table differs from the mapping BDI-Kit saved.

| Flow | Runs | Rows that differ |
|---|---|---|
| **Agent saves** (BDI-Kit's own flow): Codex | 9 of 9 | 257 |
| Opus | 5 of 9 | 44 |
| Qwen, sampled | 12 of 76 | — |
| Qwen, T=0 | 1 of 38 | — |
| **Code saves** (write-back flow): all three models | 0 of 38 (Codex 10, Opus 10 + 10, Qwen 8) | 0 |

Sources:
- Qwen: `e7_analysis_2026-11-16/out/runs.csv` and `out_oos/runs.csv`.
- Codex: `codex_runs_2026-11-19/e7_historical_reaudit/summary.json`.
- Opus: `opus_runs_2026-11-19/e7/summary.json`.
- Write-back:
  - the write-back audits in `opus_runs_2026-11-19/writeback_v1*/writeback_audit/`;
  - `codex_qwen_comparison_2026-11-19/INSIGHTS.md`, insight 9;
  - `qwen_writeback9_2026-11-20/RESULTS.md`, P1.

**Figure 6A: redesign moves 4–7× more answers than re-running** (`fig6a_design_vs_rerun`)

Share of the 308 source columns (8 studies) whose saved answer changes when one thing changes.

| Change | Comparison | Share of columns |
|---|---|---|
| Re-run | Opus run 1 vs run 2 | 6.5% |
| Switch model | Codex vs Opus | 27.3% |
| | Qwen vs Codex | 31.2% |
| | Qwen vs Opus | 35.1% |
| Switch save flow | Qwen in BDI-Kit's flow vs the write-back flow | 48.1% |

- For "switch model", the dark part of the bar is the smallest of the three model swaps; the light part spans the range up to the largest.
- Qwen's write-back runs are scored under rule A.
- For reference, a local Qwen re-run at T=0 changes 0 columns: bit for bit, on 3 studies.
- Sources: `qwen_writeback9_2026-11-20/qwen_wb_columns.csv`; `qwen_writeback9_runs_2026-11-20/rule_a_rescore.json`.

**Figure 6B: saying "no match" depends on the flow** (`fig6b_no_match_by_flow`)

Share of the 175 unscored source columns (8 studies) answered "no match".

| Model | Flow | "No match" |
|---|---|---|
| Qwen | Agent saves each change itself (BDI-Kit's flow) | 0% |
| Qwen | Code saves its plan (write-back) | 71% |
| Codex | Write-back | 70% |
| Opus | Write-back | 57% (run 2: 58%) |

- Sources: `qwen_writeback9_2026-11-20/qwen_wb_columns.csv`; `qwen_writeback9_runs_2026-11-20/rule_a_rescore.json`.

---

**Design notes**
- Colors come from the dataviz reference palette and pass its validator. The gray is the de-emphasis tone by design, so the validator flags it as having no chroma.
- Blue marks the series each figure is about.
- Values are printed on the marks, so most figures need no axis.

---

**Slide figures (12/09): no title; Freya adds the slide titles. Drawn in the deck's NYU violet (#57068C), lavender (#E3DFE9) and Montserrat**

- **`slide_randomness_sources.png`** (and `.pdf`) goes on the temperature slide. The data are Figure 2C's, from E4 (clark and mcdermott).
  - Each row sets three sources of randomness, in three tiles. Violet means random: rows shuffled, or the LLM at T=1. Lavender means fixed: the original row order, or T=0.
  - The bar shows the answers that change between two runs.
- **`slide_randomness_with_setup.png`** (and `.pdf`) is the same chart with a top row that draws BDI-Kit's agent as four steps: input table, tool LLM picks one, agent LLM checks and saves, saved mapping. Each tile column sits under its step. It is for a deck with no BDI-Kit slide before the temperature slide.
- **`slide_report_vs_record.png`** (and `.pdf`) goes on the tool-call slide. It shows one real case.
  - **Run:** Codex (GPT-6.2) on clark, in BDI-Kit's own flow, run `codex-bdikit_agent_gpt_6.2_sol_r1-clark-20261119T135838Z-dd61`.
  - **Left card:** the agent's final message lists the row `Tumor/Normal` → `tissue_type`, marked "⚠️ AI-corrected", with the reason "From `tumor_regression_grade`; tumor vs. normal tissue". Source: `codex_runs_2026-11-19/raw/<run>/claims.md`.
  - **Right card:** the mapping BDI-Kit saved still has `tumor_regression_grade`, Magneto's first-pass pick. The gold answer is `tissue_type`.
  - **Footer:** the run made no update calls of any kind (0 schema, 0 value). Its MCP log shows only `preview_domain`, one `match_schema` and one `rank_schema_matches`. None of the 8 rows marked "AI-corrected" was saved. Source: `e7_historical_reaudit/rows_sm.csv` and `runs.csv` (`n_upd_sm`, `n_upd_vm`, `n_A_corrected_not_applied`).
  - **Same run, scored:** the reported table gets 13 of 14 scored columns right, the saved mapping 10 of 14 (`sm_acc_claim` 0.9286, `sm_acc_state` 0.7143).
  - **Across runs** (Figure 5): Codex 9 of 9 runs, Opus 5 of 9, Qwen 12 of 76 sampled and 1 of 38 at T=0; with code saving, 0 of 38.
- Numbers and sources: see Figures 2C and 5 above.
