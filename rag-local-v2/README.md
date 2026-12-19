# rag-local v2

Local RAG (Ollama) with hybrid retrieval, enforced citations, guardrails, request tracing and an eval harness.

## Run
```bash
pip install -r requirements.txt
ollama pull nomic-embed-text && ollama pull qwen2.5:3b
python ingest.py                 # incremental: only new/changed files are re-embedded (--rebuild to force)
python ask.py                    # interactive;  python ask.py -q "..." --json
```

## Pipeline
```
question → input guard → query parser ─┬─ count / list  → deterministic answer from metadata (no LLM)
                                       └─ search → metadata filter → dense + BM25 → RRF fusion
                                            → context guard (injection scan) → evidence threshold
                                            → LLM (JSON: answerable/answer/citations)
                                            → output guard (citations, numeric grounding, prompt leak)
                                            → answer + verified citations  ── every request → storage/traces.jsonl
```

| Concern | Where | Behaviour |
|---|---|---|
| Citations | `rag/citations.py` | `[S#]` tags validated against retrieved chunks, renumbered, each with source, row/page and a verbatim quote |
| Abstention | `rag/pipeline.py` | no evidence, malformed JSON, no valid citation, or ungrounded numbers → "couldn't find that" |
| Prompt injection | `rag/guardrails.py` | blocks hostile questions; quarantines retrieved chunks that contain instructions |
| PII | `rag/guardrails.py` | redacted in traces (answers optional via `config.REDACT_PII_IN_ANSWERS`) |
| Observability | `storage/traces.jsonl` | plan, retrieved ids + scores, timings per stage, flags, models |

## Evals
```bash
python -m evals.build_golden                                   # regenerates golden_v1.jsonl from the CSV
python -m evals.run_e2e_eval --no-llm                          # deterministic routes + guardrails, no Ollama
python -m evals.run_retrieval_eval --mode bm25   --out evals/runs/bm25.jsonl
python -m evals.run_retrieval_eval --mode dense  --out evals/runs/dense.jsonl
python -m evals.run_retrieval_eval --mode hybrid --out evals/runs/hybrid.jsonl
python evals/retrieval_metrics.py evals/runs/hybrid.jsonl --k 1 3 5 10
python evals/compare_runs.py evals/runs/dense.jsonl evals/runs/hybrid.jsonl --k 5   # paired bootstrap
python -m evals.calibrate_threshold                            # choose RAG_MIN_DENSE_SCORE
python -m evals.run_e2e_eval --judge <other-model>             # full answers + faithfulness judge
pytest -q                                                      # unit tests, fully offline (hash embedder)
```
Workflow: change ONE thing → re-run the same golden set → compare with `compare_runs.py`. Freeze `golden_v1`; add real user questions to a `golden_v2`.

## Development
```bash
pip install ruff                 # dev tool only; settings live in pyproject.toml
ruff check . && ruff format --check . && pytest -q
```

## Known limits
- Golden semantic labels are single-reviewer; 17 retrieval queries gives wide confidence intervals.
- `RAG_EMBEDDER=hash` is for tests only; it is not semantic. Never quote its dense scores.
- Numeric grounding catches invented numbers, not every paraphrase-level hallucination; use the judge for that.
- Brute-force cosine is fine to ~50k chunks; beyond that move to a vector DB (pgvector, Qdrant).
