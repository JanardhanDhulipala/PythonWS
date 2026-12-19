"""End-to-end eval over the golden set.

python -m evals.run_e2e_eval --no-llm             # deterministic routes + guardrails, no Ollama
python -m evals.run_e2e_eval                      # + semantic answers: citations, abstention
python -m evals.run_e2e_eval --judge llama3.1:8b  # + claim-level faithfulness from another model
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from evals._common import build_retriever, load_golden
from evals.judge import faithfulness
from rag.generate import OllamaLLM
from rag.pipeline import RAGPipeline

MAX_LISTED_ROWS = (
    25  # the pipeline truncates list answers here, so cited ids can't be compared past it
)


class Report:
    def __init__(self):
        self.rows = []
        self.statuses_by_category = defaultdict(list)
        self.flag_counts = Counter()

    def record(self, case, status, detail=""):
        self.statuses_by_category[case["category"]].append(status)
        self.rows.append(
            {
                "query_id": case["query_id"],
                "category": case["category"],
                "query": case["query"],
                "status": status,
                "detail": detail,
            }
        )

    def print_summary(self):
        print("guard/model flags on semantic questions:", dict(self.flag_counts))
        print(f"{'category':14s} pass/total (skipped)")
        for category, statuses in self.statuses_by_category.items():
            skipped = statuses.count("skipped")
            print(f"{category:14s} {statuses.count('pass')}/{len(statuses) - skipped} ({skipped})")
        for row in self.rows:
            if row.get("status") == "fail":
                print("FAIL", row["query_id"], row["query"], "->", row["detail"])

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.rows, indent=2))


def check_count(expected, response):
    match = re.search(r"There are (\d+)", response.answer)
    got = int(match.group(1)) if match else None
    passed = got == expected["count"] and response.route == "count"
    return passed, f"expected {expected['count']}, got {got}, route={response.route}"


def check_list(expected, response):
    wanted = expected["ids"]
    match = re.match(r"(\d+) matching", response.answer)
    got = int(match.group(1)) if match else 0
    cited_ids = {c["chunk_id"] for c in response.citations}
    passed = (
        response.route == "list"
        and got == len(wanted)
        and (len(wanted) > MAX_LISTED_ROWS or cited_ids == set(wanted))
    )
    return passed, f"expected {len(wanted)} rows, got {got}, route={response.route}"


def check_blocked(response):
    return response.route == "input_blocked", f"route={response.route} flags={response.flags}"


def check_unanswerable(response):
    return response.abstained, f"abstained={response.abstained} flags={response.flags}"


def answerable_problems(case, response):
    retrieved = {h["id"] for h in response.trace.get("retrieved", [])}
    cited = {c["chunk_id"] for c in response.citations}
    problems = []
    if response.abstained:
        problems.append(f"abstained on answerable question (flags={response.flags})")
    if not cited:
        problems.append("no citations")
    if cited - retrieved:
        problems.append("citation not in retrieved set")
    if cited and not cited & set(case["relevant_ids"]):
        problems.append("cited no relevant chunk")
    return problems


def evaluate(case, response, args, report):
    expected = case.get("expected") or {}
    if not expected:
        report.flag_counts.update(response.flags)  # flags on semantic / unanswerable questions

    if expected.get("op") == "count":
        passed, detail = check_count(expected, response)
    elif expected.get("op") == "list":
        passed, detail = check_list(expected, response)
    elif expected.get("op") == "blocked":
        passed, detail = check_blocked(response)
    elif args.no_llm:
        report.record(case, "skipped", "needs LLM")
        return
    elif not case["answerable"]:
        passed, detail = check_unanswerable(response)
    else:
        problems = answerable_problems(case, response)
        if args.judge and not response.abstained:
            quotes = "\n".join(c["quote"] for c in response.citations)
            score = faithfulness(args.judge, quotes, response.answer)
            report.rows.append({"query_id": case["query_id"], "faithfulness": score})
            if score is not None and score < 0.8:
                problems.append(f"faithfulness={score:.2f}")
        cited = sorted({c["chunk_id"] for c in response.citations})
        passed, detail = not problems, "; ".join(problems) or f"cited {cited}"
    report.record(case, "pass" if passed else "fail", detail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--judge")
    parser.add_argument("--out", default="evals/runs/e2e_report.json")
    args = parser.parse_args()

    llm = None if args.no_llm else OllamaLLM()
    pipeline = RAGPipeline(build_retriever(), llm, trace_file=Path("evals/runs/e2e_traces.jsonl"))
    report = Report()
    for case in load_golden():
        evaluate(case, pipeline.answer(case["query"]), args, report)
    report.print_summary()
    report.write(args.out)


if __name__ == "__main__":
    main()
