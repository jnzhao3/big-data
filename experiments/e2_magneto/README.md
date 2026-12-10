# E2: Magneto as the agent runs it, without the agent

E2 asks how much run-to-run variation BDI-Kit's Magneto tool injects into the agent, through which mechanisms, and whether this holds across the ten studies and another reranker model. Plain repeats at T=0 tell us nothing: E1 and E4 showed that a T=0 output is fixed by its prompt.

**E2 needs the agent's own tool path.** `experiments/qwen_local/magneto_ollama.py` runs a different Magneto setup: zero-shot mpnet retrieval, the bipartite reranker, and 20 candidates per column. BDI-Kit's `magneto_ft_llm`, the default for the agent's `match_schema` and `rank_schema_matches`, differs:
- it uses the fine-tuned `magneto-gdc-v0.1` retriever and no bipartite step;
- `match_schema` shows the LLM only the top 2 candidates per column;
- `rank_schema_matches` shows the LLM the requested top_k.

So E2 runs Magneto through the same MCP server the agent runs used.

## run_magneto.py

One run is one hbench run. It starts a fresh `hbench.runlog.mcp_logged` server (BDI-Kit's MCP server, wrapped for logging) and makes exactly one tool call, with the matcher left to its default.

```bash
python -s experiments/e2_magneto/run_magneto.py --study clark --tool match_schema \
    --tool-temperature 0 --tool-top-p 1 --tool-seed 1
python -s experiments/e2_magneto/run_magneto.py --study clark --tool rank_schema_matches \
    --columns-json '["Tumor/Normal", "Tumor_Site"]' --top-k 10 --tool-temperature 1 --tool-top-p 1 --tool-seed 3
```

- **Seeds match E4.** The server injects `--tool-temperature`, `--tool-top-p`, `--tool-top-logprobs` and the base seed into every reranker call. Each sampled call's seed is derived from the process `mcp`, the caller `tool:<tool>/magneto_ft_llm`, the prompt and its occurrence (`hbench.seeds`), as in E4. The same prompt and base seed therefore get E4's output, and E4's analysis tables read these runs unchanged.
- **Input staging.** The whole input file is staged under `<raw dir>/_inputs/e2/`, never `_inputs/e3/`, which the agent runs use. `--row-order <seed>` permutes the rows with the E3 driver's `permute_rows`.
- **Column subsets go through `rank_schema_matches` only.** `--columns-json` is its `attributes` argument; with `--top-k 2` the reranker prompts are `match_schema`'s.
  - BDI-Kit hands Magneto a table built from the whole file: `BaseStandard._get_dataframe_rep`, with each column's distinct values in order of first appearance, padded with NaN to the longest column. The rank tool takes its attributes only after building that table.
  - Magneto calls a column a key when its distinct values divided by the column length exceed 0.8. A file with fewer columns changes the padding, and with it the column types: on its own, almost every categorical column becomes a key. So `match_schema` refuses `--columns-json`.
- **Cache off by default.** `--bdikit-cache off` is the default: BDI-Kit's result cache key ignores model and temperature.
- **Outputs.** The run writes `events.driver.jsonl`, `events.mcp.jsonl`, `mcp_server.stderr.log`, `result.json` (the rows the tool returned) and `engine_audit.json`, and prints the run directory last.

## prescreen.py

Magneto's retrieval step alone, without the LLM: CPU only, no Ollama.
- **Output.** For each study, row order (0 for the original, or a `permute_rows` seed) and k, it writes the candidate list each column would hand the reranker, in prompt order. It computes them on BDI-Kit's table of the file, as the tool does; raw rows give different candidates.
- **No-LLM baseline.** `--baseline` also writes `magneto_ft_bp`, BDI-Kit's no-LLM baseline.
- **Row-order rule.** Only columns with more than 10 distinct values can change with row order. Magneto's column encoder samples values in order of first appearance (its default "mixed" mode), while the reranker prompt's own sample values use order-free priority sampling.

## Running a queue

The E2 run plans use E1's `run_plan.py` format: cmd steps, resumable with `--resume`. Run each plan under its own root outside the repo:

```bash
export HBENCH_DATA=<main checkout>/datasets
python -s experiments/e1_noise_floor/run_plan.py run <plan.json> --root ~/hbench_raw/e2_plans/<name> --resume &
caffeinate -i -s -w $!
```

- **Keep `caffeinate` off the plan's command line.** The driver refuses to start while another Ollama client may be running. A `caffeinate` whose own arguments name `run_plan.py` looks like one, so the snippet above starts the plan first and then has `caffeinate` wait on its pid.
- **Unload between models.** A plan that switches reranker models needs an `unload` step between them. Otherwise the next `engine_check` sees the previous model still loaded (Ollama's keep_alive) and stops the plan. If that happens, confirm that no other client is running, run `ollama stop <previous model>`, and resume with the same command.

## Tests

`tests/test_e2_magneto.py` needs no Ollama. It covers:
- staging, arguments and the server environment;
- why `match_schema` refuses column subsets: a column's type changes in a single-column table;
- the pre-screen reproducing two of E4's logged candidate pairs;
- the driver end to end on BDI-Kit's real MCP server and Magneto retrieval, with a mock reranker;
- per-call seeds that reproduce across runs;
- the pre-screen agreeing with the tool's candidate lists.

The end-to-end tests are skipped when Magneto's embedding models are not in the local caches.
