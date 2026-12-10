# Code and data behind the final report: the BDI-Kit audit

This folder holds the derived tables and analysis scripts behind the audit results of the final report
("From Reproducibility to Reliability", Sections 4.1 and 5.1, Tables 1 and 2, Figures 2 and 3). The drivers that
produced the runs are under `experiments/`. Subfolder names keep the dates of the original analysis folders, so
file references in the scripts still resolve.

## Where each result comes from

| Report item | Code | Derived data here |
|---|---|---|
| 5.1.1: change rates by temperature and row order (24%, 19–20%, 0%, 15%); Figure 2 | `experiments/e4_agent_repeats/` (run plans; `collect.py`, `analyze.py`, `decompose.py`); `narrative_2026-12-07/figures/make_figures.py` | `e4_analysis_s1s2/` |
| 5.1.1: the inference engine as a source | `experiments/e1_noise_floor/` (see its `RESULTS.md`) | — |
| 5.1.1: an Opus re-run changes 4.6% of saved answers | `experiments/opus_agent/`; `opus_r2_repeat_2026-11-19/analyze_r2.py` | `opus_r2_repeat_2026-11-19/` |
| 5.1.2: wrong answers at T=1 and T=0, and their concentration on a few columns | `narrative_2026-12-07/checks/error_concentration.py` | its output file; `e4_analysis_s1s2/`; `e6_analysis_2026-11-16/out_m6/` |
| 5.1.2: majority voting | `e6_analysis_2026-11-16/e6_offline.py` | `e6_analysis_2026-11-16/out/o1_agent_vote_*.csv` |
| 5.1.2: errors where the right attribute never reached the model | `e6_analysis_2026-11-16/e6_m1_*.py`, `e6_m6_*.py` | `e6_analysis_2026-11-16/out_m1/`, `out_m6/` |
| 5.1.2 and Table 2: shortlists of two and ten candidates, and Qwen's time per column | `experiments/e2_magneto/` (Qwen), `experiments/codex_agent/` (Codex), `experiments/opus_agent/` (Opus); `e6_m6_*.py` | `e6_analysis_2026-11-16/out_m6/`; `opus_runs_2026-11-19/headlines.json`, `three_model_per_column.csv` |
| 5.1.3 and Figure 3: the Codex example on clark | `experiments/codex_agent/`; `make_figures.py` | `codex_runs_2026-11-19/e7_historical_reaudit/`, `codex_runs_2026-11-19/raw/` |
| 5.1.3: runs whose final table differs from the saved mapping (Codex, Opus, Qwen) | `experiments/e7_claims/`, `experiments/codex_agent/`, `experiments/opus_agent/`; `e7_analysis_2026-11-16/*.py` | `codex_runs_2026-11-19/e7_historical_reaudit/summary.json`, `opus_runs_2026-11-19/e7/summary.json`, `e7_analysis_2026-11-16/out/`, `out_oos/` |
| 5.1.3: the bit-for-bit re-run that repeats the same false claims | `e6_analysis_2026-11-16/e6_m7_judge.py` | `e6_analysis_2026-11-16/out_m7/` |
| 5.1.3: the "why?" probe | `experiments/e7_claims/`, `experiments/e3_agent/run_agent.py`; `e7_analysis_2026-11-16/e7_machine.py` | `e7_analysis_2026-11-16/out_machine/` |
| 5.1.3: the write-back flow (38 runs) | `experiments/codex_agent/` (`writeback.py`, `audit_writeback.py`), `experiments/opus_agent/`, `experiments/qwen_writeback/`; `qwen_writeback9_2026-11-20/*.py` | `codex_runs_2026-11-19/writeback_v1/`, `opus_runs_2026-11-19/writeback_v1*/`, `qwen_writeback9_2026-11-20/`, `qwen_writeback9_runs_2026-11-20/` |

## Rebuilding the figures

```bash
cd analysis/report_2026_12/narrative_2026-12-07/figures
python -I make_figures.py
```

The script reads only the tables in this folder. It writes the figure files and `figure_data.csv`, which lists
every number drawn. A rebuild from this folder gave a `figure_data.csv` identical to the original run (12/10).
The report uses `slide_randomness_with_setup` (Figure 2) and `slide_report_vs_record` (Figure 3).

## What is not here

- **Raw run logs** (every LLM call and tool call, kept as `~/hbench_raw/...` in the tables). They are large, Qwen's
  outputs contain Chinese tokens, and the Claude CLI adds account text to every request. They are available on
  request.
- Pre-registration notes and internal reports that the report does not use.

## Changes made when copying

- Absolute home paths in the derived tables are shortened to `~`.
- `make_figures.py` reads `e4_analysis_s1s2/` from this folder first.
- The E6 scripts find `datasets/` relative to the repo.
- `experiments/codex_agent/initial_magneto.py` defines three small file helpers itself instead of importing them
  from a report builder that writes Chinese-language reports, and it finds `e2_analysis_2026-11-15/` here.
- The hosted drivers (`experiments/opus_agent/`, `experiments/qwen_writeback/`) are as they ran. Set the path
  constants at their top (`REPO`, `RAW`, `DOCS`) before running them again. `experiments/opus_agent/legacy/` is
  the first driver revision, kept unchanged with its `SHA256SUMS`.

## Tests

`tests/test_e2_magneto.py`, `test_e4_analysis.py`, `test_e3_agent.py`, `test_e7_why_probe.py` and
`test_codex_saved_result.py` cover the added code. They need the benchmark files under `datasets/` (see
`datasets/README.md`) or `HBENCH_DATA` pointing at them.
