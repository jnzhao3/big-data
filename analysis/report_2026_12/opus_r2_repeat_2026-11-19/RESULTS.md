# Opus write-back r1 vs r2: results

Judged 2026-11-19 at 23:58 New York time.

- **r1:** the ten primary runs in `opus_runs_2026-11-19/writeback_v1`.
- **r2:** the ten runs in `opus_runs_2026-11-19/writeback_v1_r2`. The Opus experiments session ran them on 2026-11-19 from 23:33 to 23:52 EST, on Freya's go.
- **Predictions:** PREDICTIONS.md plus two addenda, all written before the first r2 call. The script checks their sha256 before judging.

## Checks before judging

- In every study, r2 sent the same first agent request as r1: identical message hashes and wire-request sha256 (10/10).
- The first-pass reranker prompts are identical in all 569 source columns.
- No repaired call in either pass, and no rejected call in r2.
- Every call in both passes is dated 2026-11-19 in New York time. The run session reports Claude Code CLI 2.1.322 for both.
- So the sensitivity check from the addenda is not needed.

## Verdicts: 7 of 7 hold

| | Prediction | Bound | Observed | Verdict |
|---|---|---|---|---|
| P1 | Some answers change, fewer than under Qwen's sampling | 0 < D_all < 0.195 | 26/569 = 0.046 | holds |
| P2 | A re-run changes less than a model swap | at most 14 annotated | 14/165 = 0.085 | holds, at the bound |
| P3 | Changes stay inside the review flag | at most 1 of 78 unflagged annotated, at most 2 of 83 unflagged source | 1 and 1 | holds; the annotated count is at the bound |
| P4 | Accuracy holds | 145–155 right, at most 8 flips | 155 (r1 150); 7 flips: 6 wrong→right, 1 right→wrong | holds; accuracy at the upper bound |
| P5 | The displayed table equals the saved state | 0 rows in all 10 runs | 0 in all 10 | holds |
| P6 | The first pass repeats at the tool level | at most 28 changed, at most 1 unflagged, 123–129 right | 13 changed, 0 unflagged, 126 right | holds |
| P7 | Knowledge-driven fixes recur | at least 5 of 6 | 6 of 6 | holds |

Three predictions hold at or next to their bounds (P2, P3 for annotated columns, P4 for accuracy). They therefore carry less weight than a wide margin would.

## What the pair shows (exploratory, no verdicts)

### How much changes

- The hosted agent does not repeat its mapping exactly. Between the passes, 26 of 569 source columns (4.6%) and 14 of 165 annotated columns (8.5%) change their saved target.
- Of the 14 annotated changes, 6 switch between two accepted targets, 1 switches between two wrong answers, and 7 flip.

### Compared with Qwen

Qwen was run at the app's default sampling (E4, pairwise means over 16 runs on three studies).

| Measure | Opus r1 vs r2 | Qwen (E4) |
|---|---|---|
| Disagreement on annotated columns | 0.085 | 0.141 |
| Flips | 0.042 | 0.060 |
| Disagreement on all columns of the three E4 studies | 0.061 | 0.195 |

The all-column gap is partly abstention: Opus answers `NONE` on most unannotated columns, where Qwen always names a target.

Note added 2026-11-20: Qwen's always-a-target behavior belongs to the old flow. Under the write-back flow, Qwen answers `NONE` on 74% of unannotated columns, or 71% under rule A, the scoring rule Freya chose later that day (`qwen_writeback9_2026-11-20/RESULTS.md`). So this part of the gap is a flow effect, not a model effect.

### Where the changes come from

The variation comes from the agent's judgment more than from noise in the tool:

- Only 3 of the 26 changed columns also changed their first-pass top-1.
- 21 of the 26 were rechecked in at least one pass.
- 15 of the 26 switch between `NONE` and a target: 9 from `NONE` to a target, 6 the other way.
- The rechecked sets overlap with Jaccard 0.78 (r1 118 columns, r2 127, 107 in both).

The one unflagged change is gillette `Type` (Qwen T=0 score 0.92). Both passes' first pass returned `type`. r1 rechecked the column and saved `tissue_type` (right). r2 skipped the recheck and kept `type` (wrong), the same near-name error Qwen makes.

### What it means for the earlier comparison

- **Accuracy gap.** Accuracy moved by 5 columns (150 to 155). That equals the Codex–Opus gap in the single-run comparison (155 vs 150), so one run per model cannot separate these two models by accuracy.
- **Mapping gap.** Their mappings differ far more than a re-run does: Codex and Opus differ on 118 source columns with r1 and 117 with r2, against 26 between the two Opus passes.
- **Shared errors.** Two of the nine columns that both strong agents got wrong in the single-run comparison are right in r2: clark `Tumor_Site` and cao `tumor_site` (from `NONE` to a gold target). Seven stay wrong in all three hosted runs:
  - three retrieval misses where every run answers `NONE`: mcdermott `Ischemia Time for Tumor Tissue`, vasaikar `Tumor.Status`, krug `Ischemia.Time.in.Minutes`;
  - the two smoking-age columns in huang;
  - two disputed gold labels: wang `ethnicity_self_identify` and vasaikar `Subsite`.
- **Coverage across the three hosted runs.** Right in at least one run: 158/165. Right in all three: 148/165.

### Other observations

- Inside the agent runs, the first-pass reranker scores changed on 273 of 569 identical prompts. Top-1 changed on 13 of them (1 annotated), all inside the flag.
- Opus made no `preview_domain` call in either pass, and all six knowledge-driven fixes recurred.

## Limits

- This is two runs of one hosted model on one day, so the run-to-run rate is a single pairwise estimate without an interval.
- r1 and r2 used different driver revisions for six studies. The requests were identical (checked above), so a driver effect on what the model saw is unlikely. The driver itself is not otherwise isolated.
- The Qwen numbers are E4's pairwise means over 16 sampled runs on three studies. Opus has one pair over ten studies.

## Files

- `analyze_r2.py`: read-only. Rebuild with `~/venvs/harmonize/bin/python -I -B analyze_r2.py > stdout_analyze_r2.txt`.
- `stdout_analyze_r2.txt`: checks, verdicts and exploratory numbers.
- `r2_columns.csv`: one row per source column. It holds the r1 and r2 saved targets and first passes, whether each pass rechecked the column, the Codex saved target, the review flag and correctness.
- `PREDICTIONS.md`, `PREDICTIONS_ADDENDUM.md`, `PREDICTIONS_ADDENDUM_2.md`: the pre-registration.
