"""E2 item 1a: Magneto's retrieval step alone, the way BDI-Kit's magneto_ft_llm runs it, without the LLM reranker.

For each study, row order (0 = the original file, else the E3 driver's permute_rows seed) and k, the candidate list
every source column would hand the reranker, in the order the reranker prompt lists it. As in the tool: the file is
read with pd.read_csv and handed to Magneto as BDI-Kit's table of it (bdikit.api._load_dataset(df)
._get_dataframe_rep(): each column's distinct values in order of first appearance, padded with NaN to the longest
column), with the fine-tuned model magneto-gdc-v0.1, encoding header_values_verbose, topk=k (match_schema asks for
k=2) and both rerankers off; get_matches() returns a stably sorted MatcherResults, which Magneto's
call_llm_reranker groups by source column in that order. Only CPU and the cached embedding models; no Ollama. Optionally also the no-LLM
baseline, BDI-Kit's magneto_ft_bp (retrieval + bipartite reranker), scored against GDC-SM.

Usage (repo root, the harmonize env):
  python -s experiments/e2_magneto/prescreen.py --out <dir> [--studies clark,wang] [--row-orders 0,1,2,3]
      [--ks 2,10] [--baseline]
Writes <out>/prescreen.csv (study, source_column, row_order, k, candidates, scores as JSON lists) and, with
--baseline, <out>/baseline_ft_bp.csv. Nothing goes under the repo.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "e3_agent"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from hbench.data import Data  # noqa: E402
from hbench.studies import STUDIES  # noqa: E402
from run_agent import permute_rows  # noqa: E402

DEFAULT_MAGNETO_MODEL = "magneto-gdc-v0.1"


def candidate_lists(source_df, target_df, k: int, embedding_model: str) -> dict[str, list[tuple[str, float]]]:
    """source column -> [(target, embedding score), ...] as the reranker would receive them for top-k k."""
    from magneto import Magneto
    m = Magneto(encoding_mode="header_values_verbose", embedding_model=embedding_model,
                use_bp_reranker=False, use_gpt_reranker=False, topk=k)
    matches = m.get_matches(source_df, target_df)
    target_cols = set(target_df.columns)
    out: dict[str, list[tuple[str, float]]] = {}
    for ((_, src), (_, tgt)), score in matches.items():
        if tgt in target_cols:
            out.setdefault(src, []).append((tgt, float(score)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--studies", default=",".join(STUDIES))  # canonical ids: cao, clark, ..., wang
    ap.add_argument("--row-orders", default="0,1,2,3")
    ap.add_argument("--ks", default="2,10")
    ap.add_argument("--baseline", action="store_true", help="also the no-LLM baseline magneto_ft_bp (original order)")
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args(argv)
    if a.out.resolve() == REPO or REPO in a.out.resolve().parents:
        sys.exit("--out must be outside the repo")
    import pandas as pd
    from bdikit.api import _load_dataset
    from bdikit.schema_matching.magneto import check_magneto_model
    from bdikit.standards.standard_factory import Standards
    data = Data(a.data_root) if a.data_root else Data()
    model_path = check_magneto_model(DEFAULT_MAGNETO_MODEL, None)
    target = Standards.get_standard("gdc")._get_dataframe_rep()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, base_rows = [], []
    for study in a.studies.split(","):
        raw = data.source_path(study).read_bytes()
        for ro in (int(x) for x in a.row_orders.split(",")):
            content = raw if ro == 0 else permute_rows(raw, ro)
            df = pd.read_csv(io.BytesIO(content))           # as the MCP tool reads its file
            src = _load_dataset(df)._get_dataframe_rep()     # the table BDI-Kit hands Magneto
            for k in (int(x) for x in a.ks.split(",")):
                t0 = time.time()
                lists = candidate_lists(src, target, k, model_path)
                for col in src.columns:
                    cl = lists.get(col, [])
                    rows.append({"study": study, "source_column": col, "row_order": ro, "k": k,
                                 "candidates": json.dumps([t for t, _ in cl], ensure_ascii=False),
                                 "scores": json.dumps([s for _, s in cl])})
                print(f"{study} rows={ro} k={k}: {len(lists)} columns, {time.time() - t0:.1f}s", flush=True)
        if a.baseline:
            import bdikit as bdi
            src = pd.read_csv(io.BytesIO(raw))
            res = bdi.match_schema(src, target="gdc", method="magneto_ft_bp", use_cache=False)
            for r in res.itertuples(index=False):
                base_rows.append({"study": study, "source_column": r.source_attribute,
                                  "target": r.target_attribute if isinstance(r.target_attribute, str) else "",
                                  "similarity": r.similarity})
    with (a.out / "prescreen.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if base_rows:
        with (a.out / "baseline_ft_bp.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(base_rows[0]))
            w.writeheader()
            w.writerows(base_rows)
    print(f"{a.out / 'prescreen.csv'}: {len(rows)} rows" + (f"; baseline {len(base_rows)} rows" if base_rows else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
