"""Usage: python ask.py            (interactive)
python ask.py -q "..." [--json]"""

import argparse
import json

from rag.embedder import get_embedder
from rag.generate import OllamaLLM
from rag.pipeline import RAGPipeline
from rag.retriever import HybridRetriever
from rag.store import VectorStore


def build_pipeline() -> RAGPipeline:
    return RAGPipeline(HybridRetriever(VectorStore.load(), get_embedder()), OllamaLLM())


def read_questions():
    while question := input("\nQuestion (blank to quit): ").strip():
        yield question


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--question")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    pipeline = build_pipeline()
    questions = [args.question] if args.question else read_questions()
    for question in questions:
        response = pipeline.answer(question)
        if args.json:
            payload = {
                "answer": response.answer,
                "citations": response.citations,
                "flags": response.flags,
                "trace": response.trace,
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(response.render())
            elapsed = response.trace["timings_ms"]["total"]
            print(f"\n[route={response.route} flags={response.flags} {elapsed}ms]")
