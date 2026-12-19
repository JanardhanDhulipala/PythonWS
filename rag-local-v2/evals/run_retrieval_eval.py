"""Writes a run file for retrieval_metrics.py / compare_runs.py.

python -m evals.run_retrieval_eval --mode hybrid --out evals/runs/hybrid.jsonl
python evals/retrieval_metrics.py evals/runs/hybrid.jsonl --k 1 3 5 10
"""

import argparse
import json
from pathlib import Path

from evals._common import build_retriever, load_golden
from rag.query_parser import parse_query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    retriever = build_retriever()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for case in load_golden():
            if not case["relevant_ids"]:
                continue
            plan = parse_query(case["query"])
            hits = retriever.search(case["query"], k=args.k, filters=plan.filters, mode=args.mode)
            row = {
                "query_id": case["query_id"],
                "query": case["query"],
                "category": case["category"],
                "relevant_ids": case["relevant_ids"],
                "retrieved_ids": [h.chunk.id for h in hits],
            }
            fh.write(json.dumps(row) + "\n")
            written += 1
    print(f"{written} queries, mode={args.mode} -> {args.out}")


if __name__ == "__main__":
    main()
