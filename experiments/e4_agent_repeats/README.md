# E4: repeated runs of the BDI-Kit agent

This directory holds the tooling for E4's nights. Each run is one `experiments/e3_agent/run_agent.py --task sm` run of the E3 driver on `qwen3.8-27b-bdikit-nb1024`. E1's `run_plan.py` executes the plans, so a night can resume after a stop.

## A night

From the pinned checkout `~/bigdata-wt/run-e4-<commit>`, in `~/venvs/harmonize`. The machine must be plugged in, with the lid open and the app's keep-awake on. Quit i4Tools.

```bash
python -s experiments/e4_agent_repeats/make_plan.py night N1 --out ~/hbench_raw/e4_plans/n1.json
experiments/e4_agent_repeats/night.sh ~/hbench_raw/e4_plans/n1.json ~/hbench_raw/e4_plans/n1
```

`night.sh` does the following:
1. Runs under `caffeinate -i -s`.
2. Checks that Ollama answers, and warns if i4Tools is running.
3. Creates the shared T=0 tool cache if the plan uses one.
4. Runs `run_plan.py run --resume`.
5. Writes `summary.md` and `summary.json` under the root. They give each step's status and, for each run, its outcome, wall time, SM score, engine audit and `hbench log validate` result.

To resume after a stop, rerun the same command. Steps that finished ok are skipped.

## Plans

- `make_plan.py night N1..N5 [--studies s1,s2,s3]` writes doc appendix A, with the studies filled in by role.
- `make_plan.py cells clark:D:1:2 ... --out x.json` writes any list of cells.
- `--sample-t` and `--sample-top-p` set the sampled side, by default T=1.0 and top_p 1.0.

| cell | agent | tools | flags |
|---|---|---|---|
| `s:Z1` | T=0 | T=0 | seed 1; fills the shared T=0 tool cache (`--bdikit-cache shared`) |
| `s:Z2`, `s:Z` | T=0 | T=0 | seed 1, own cache |
| `s:D:a:t` | sampled | sampled | `--seed a`; `--tool-seed t` only when t differs from a |
| `s:T:k` | T=0 | sampled | `--seed k` |
| `s:A:k` | sampled | T=0 | `--seed k`, shared T=0 tool cache |
| `s:P-hash:h` / `s:P-prompt` / `s:P-row:r` | as Z | as Z | `--hashseed random` / `--prompt-variant no_json_format` / `--row-order r` |

Every run also gets:
- `--model qwen3.8-27b-bdikit-nb1024 --task sm --turn-timeout 10800 --engine-protocol cold_start`;
- `--block` and `--replicate` labels;
- the same absolute `--raw-dir` (`~/hbench_raw`).

The raw dir must never change between E4 runs. The staged input path `<raw-dir>/_inputs/e3/<study>.csv` is in the task prompt, so another raw dir changes the prompt, every per-call seed and the tokens. The run_plan root, where `plan.json` and `execution.jsonl` live, is separate and is not in any prompt.

## The Z1 = Z2 check

When a plan holds a study's Z1 and Z2, a check step follows Z2 (`make_plan.py compare`). It compares the two runs' per-call request, seed, output and logprobs hashes, and their predictions. If anything differs, it fails, and `stop_on_fail` stops the plan.

Z1 must start from an empty cache `runs/` directory. Otherwise its tool calls would come from the cache, and the check would fail on the call counts. `prepare` warns when the cache is not empty.

The cache directory, `~/hbench_raw/e4_t0cache` by default, links `models/` and `embeddings/` to `~/.cache/bdikit`. Its path must not contain mpnet, roberta, e5, arctic or minilm, because Magneto picks its base model by a substring of the path.

## Driver flags added for E4 (`run_agent.py`)

- **`--tool-seed t`.** The base seed of the tool LLM's per-call seeds (`HBENCH_TOOL_LLM_SEED`). It is recorded as `decoding.tool_llm_seed` and in the header's `llm.tool_llm.seed`.
  - When omitted, it is `--seed`, so every request is the same as before the flag.
- **`--row-order r|none`.** Stages the source CSV with its records permuted by a seeded RNG, at the same path, so the prompt does not change.
  - The header and each record keep their original bytes. A file with multi-line fields is refused.
  - The file is staged again on every run, atomically, and checked against the expected sha256. `none` restores the original.
  - The order and the staged sha256 are recorded in `condition.data` and in the header's `task.input`.

## Analysis

The analysis reads the run logs and never calls Ollama, so it can run while a queue is still going. Run it from any checkout with this code, in `~/venvs/harmonize`, with `HBENCH_DATA` pointing at the benchmark data:

```bash
python -s experiments/e4_agent_repeats/collect.py ~/hbench_raw/e4_plans/n1 ~/hbench_raw/e4_plans/stage1_rest \
    ~/hbench_raw/e4_plans/wang_fill ~/hbench_raw/e4_plans/stage2 --out ~/hbench_raw/e4_analysis_s1s2
python -s experiments/e4_agent_repeats/analyze.py --in ~/hbench_raw/e4_analysis_s1s2
```

Leave out the `stage2` root for the stage-1 analysis alone (kept in `~/hbench_raw/e4_analysis`). Adding units to the bootstrap changes its random draws, so the stage-1 intervals move in the third decimal; point estimates do not change.

**`collect.py`** takes run_plan roots and reads every run step that finished ok. Steps still running are skipped, and a cell found in several roots is taken from the last one.
- It classifies each run by the design doc's §11.2. An engine fault (an audit mismatch, a foreign request, a failed `hbench log validate`) leaves the run out of the analysis; it should be rerun with the same seed. Agent outcomes, including timeouts, stay in as data. Timeouts and agent errors are flagged for a look at the logs.
- One exception to the foreign-request rule: when an LLM call is cut by the client after 10 minutes and retried once (BDI-Kit's own `ChatLiteLLM(max_retries=1)`), the audit sees the retry as another client's request. The collector recognizes the pattern and keeps the run, flagged `client retry after timeout`. The retry has the same prompt length and starts within 5 s of the cut.
- It writes `runs.csv` (one row per run, with its task and the tool calls that raised), `items.csv` (one row per schema-matching run and source column: the final top-1, its score, Magneto's initial top-1 and what the agent changed), `trajectories.jsonl` (each agent step's LLM call hashes and tool calls, the tool results, every LLM call's hashes) and `rank_candidates.csv`.
- Value-matching runs (stage 2's V block, `--task vm_pairs`) have no schema-matching items. Their predictions are scored with hbench's `score_vm` in oracle mode into `vm_items.csv`. `in_task` marks the items of the five attribute pairs the vm_pairs prompt names (`experiments/e3_agent/tasks.py`, `VM_PAIRS`). hbench's study-wide headline (`vm_micro` in `runs.csv`) also counts GDC-VM pairs the prompt never asks for, so the analysis uses the task items (`vm_task_*`).
- `hbench log validate` runs on each new run (about 0.5 s) and is cached in `validate.json`.

**`analyze.py`** writes CSV tables, `analysis.json` and `report.md`. The grid studies (`--studies`, by default clark, mcdermott and wang) feed C2, C3 and the stage-2 rules; other studies, such as night 1's three huang runs, appear in C1, C4 and the checks only.

Stage 2 (design doc §9.5) adds these to the tables:
- the sampling arms `Qp` (T=1.0, top_p 0.95) and `Q` (T=0.6, top_p 0.95). They appear in C1 and as `D_Qp` and `D_Q` in C2. Their runs sit on the grid's diagonal, so every pair differs in both seeds, and each arm is compared with `D_B` (`D_Qp_over_DB`, `D_Q_over_DB`);
- mcdermott's T and A arms, in C1 and C2 like clark's;
- `D_initial` in C1: the disagreement of Magneto's first output within an arm, next to `D_all` for the final mapping;
- the value-matching tables `vm_arms.csv` and `vm_items_by_arm.csv`;
- the §9.5 predictions (`S2.1`-`S2.4`), P6 and P7 applied to mcdermott and wang, and rule 9.5.

`--drop-flagged TEXT` also leaves out runs whose flags contain TEXT, for a sensitivity version. For example, `--drop-flagged 'client retry' --out ~/hbench_raw/e4_analysis/without_client_retry` gives the results without retried runs.

**`figures.py`** draws figures 1-4 from those outputs as PNG and PDF, by default in `<in>/figures`:

```bash
python -s experiments/e4_agent_repeats/figures.py --in ~/hbench_raw/e4_analysis
```

- Figure 1, one per grid study, is a stability strip. Rows are source columns, ordered most unstable first. Cells are runs, grouped by arm, including the stage-2 sampling arms. A cell's color is the rank of its answer within the row, and a dot marks an answer that equals the gold label.
- Figure 2 shows the pair-type disagreement rates with 95% seed-bootstrap intervals, together with the greedy arms and fixed seeds.
- Figure 3 shows where two grid runs first part: either Magneto's first output differs, or the agent's next call differs while the tool results so far are identical. It also shows how many final answers differ, per pair type. The design called for a histogram of the first divergence step, but every grid pair first differs at agent step 2, so that histogram would be a single bar.
- Figure 4, drawn once the Qp or Q arm is in, shows clark's disagreement by sampling setting, from T=0 to the app's default (T=1.0, top_p 1.0), next to each run's top-1 accuracy in the same settings.

| Output | What it holds |
|---|---|
| Checks | clark Z1 = Z2; common random numbers: runs with the same tool seed got the same Magneto output, runs with the same agent seed made the same first agent call, `T:k` matches grid column `t=k`, and the A arm got the T=0 reference's Magneto output |
| C1 `c1_stability.csv`, `c1_columns.csv` | per study and arm: top-1 mean, sd and range; pairwise disagreement over all pairs (`D_all`) and over pairs with both seeds different (`D_B`); Fleiss' kappa; changed columns; pass@k and pass^k. On the grid, pass@k averages over every set of k runs with distinct agent and tool seeds |
| C2 `c2_decomposition.csv`, `c2_catanova.csv` | `D_B`, `D_A` (same tool seed), `D_T` (same agent seed), their moment components and ratios, and the greedy arms, with two 95% bootstrap intervals: over agent and tool seeds, and over seeds and columns. CATANOVA on complete grids |
| C3 `c3_strata.csv`, `c3_e1.csv`, `c3_pairs.csv`, `c3_divergence.csv`, `c3_corrections.csv` | change rates by candidate status, with permutation tests; E1 stage 3 against E4 on clark; first divergence of every grid pair and its type; the agent's corrections of Magneto's output |
| C4 `c4_perturbations.csv` | each T=0 perturbation against the study's T=0 reference, with the first tool result that differs (1: Magneto's first output) |
| Value matching `vm_arms.csv`, `vm_items_by_arm.csv` | per arm (VZ: T=0, V: sampled): accuracy on the task items per run, pairwise disagreement of the predicted values, identical-prediction and bitwise-equal pairs, runs with tool errors; per item: the answers |
| Rules and predictions | the stage-2 rules (design doc §9.4, §9.5) and the pre-registered predictions (§12, §9.5): held, not held, or pending until the runs they need are in |

Two definitions matter when reading the tables:
- **Pair types.** A pair of grid runs is B (both seeds differ), A (same tool seed) or T (same agent seed). Per-call seeds depend on the prompt, so a frozen seed freezes a component only for identical requests: once the trajectories differ, it draws fresh numbers. The moment components `s_agent = D_B - D_T`, `s_tool = D_B - D_A` and `s_inter = D_A + D_T - D_B` equal CATANOVA's variance components on a complete grid, and can be negative on a finite grid.
- **Calls.** Two tool calls are the same when they differ only in arguments equal to BDI-Kit's defaults (`analyze.DEFAULT_ARGS`). The agent step's own input hash covers per-run message ids, so trajectories compare the steps' LLM prompt hashes instead.
