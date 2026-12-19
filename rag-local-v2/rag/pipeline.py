"""Question in, cited answer out: guarded retrieval, generation, output checks, JSONL trace."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field

import config
from rag.chunking import Chunk
from rag.citations import (
    CITE,
    build_citations,
    citation_record,
    format_source,
    source_text,
    validate,
)
from rag.generate import SYSTEM_PROMPT, build_messages, parse_output
from rag.guardrails import (
    check_input,
    leaks_prompt,
    looks_like_injection,
    redact_pii,
    ungrounded_identifiers,
)
from rag.lexical import tokenize
from rag.query_parser import QueryPlan, parse_query
from rag.retriever import Hit, HybridRetriever

ABSTAIN = "I couldn't find that in the indexed documents."


@dataclass
class Response:
    answer: str
    route: str  # input_blocked | count | list | search
    abstained: bool = False
    citations: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)

    def render(self) -> str:
        if not self.citations:
            return self.answer
        return self.answer + "\n\nSources:\n" + "\n".join(format_source(c) for c in self.citations)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _trace_entry(hit: Hit) -> dict:
    return {
        "id": hit.chunk.id,
        "rrf": round(hit.score, 5),
        "dense": round(hit.dense, 4),
        "bm25": round(hit.bm25, 3),
    }


def _abstain(flags: list[str], reason: str) -> Response:
    return Response(ABSTAIN, "search", abstained=True, flags=flags + [reason])


def _drop_injected(hits: list[Hit]) -> tuple[list[Hit], list[str]]:
    """Set aside retrieved chunks that look like prompt injection. Returns (safe hits, flags)."""
    safe, flags = [], []
    for hit in hits:
        if looks_like_injection(hit.chunk.text):
            flags.append(f"quarantined:{hit.chunk.id}")
        else:
            safe.append(hit)
    return safe, flags


def _sources_overlapping_answer(answer: str, listed: list[int], hits: list[Hit]) -> list[int]:
    """Of the sources the model listed, keep those whose text overlaps the answer (relative to
    the best one), so chunks it merely named are not shown as citations."""
    if len(listed) <= 1:
        return listed
    answer_words = set(tokenize(answer))
    overlap = {
        i: len(answer_words & set(tokenize(hits[i - 1].chunk.text))) / max(1, len(answer_words))
        for i in listed
    }
    best = max(overlap.values())
    keep = [i for i in listed if overlap[i] >= max(0.5 * best, 0.05)]
    return keep or [max(overlap, key=overlap.get)]


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm=None,
        trace_file=config.TRACE_FILE,
        min_dense: float = config.MIN_DENSE_SCORE,
    ):
        """`llm` needs a `name` and `generate(messages) -> str`; None means retrieval only."""
        self.retriever = retriever
        self.llm = llm
        self.trace_file = trace_file
        self.min_dense = min_dense

    def answer(self, question: str) -> Response:
        start = time.perf_counter()
        trace = {
            "trace_id": uuid.uuid4().hex[:12],
            "ts": time.time(),
            "timings_ms": {},
            "models": {
                "embedder": self.retriever.embedder.fingerprint,
                "llm": self.llm.name if self.llm else None,
            },
        }
        response = self._run(question, trace)
        trace["timings_ms"]["total"] = _elapsed_ms(start)
        trace.update(
            route=response.route,
            abstained=response.abstained,
            flags=response.flags,
            question=redact_pii(question) if config.REDACT_PII_IN_TRACES else question,
            citations=[c["chunk_id"] for c in response.citations],
        )
        response.trace = trace
        self._write_trace(trace)
        return response

    def _run(self, question: str, trace: dict) -> Response:
        decision = check_input(question)
        if not decision.ok:
            return Response(decision.message, "input_blocked", abstained=True, flags=decision.flags)
        plan = parse_query(decision.text)
        trace["plan"] = {"op": plan.op, "filters": plan.description, "terms": plan.terms}
        if plan.op == "count":
            return self._count(plan)
        if plan.op == "list":
            return self._list(plan)
        return self._search(plan, trace)

    @staticmethod
    def _quoted(chunks: list[Chunk]) -> list[dict]:
        return [citation_record(c, n, c.text[:160]) for n, c in enumerate(chunks, start=1)]

    def _count(self, plan: QueryPlan) -> Response:
        chunks = self.retriever.store.chunks
        rows = self.retriever.filter_chunks(plan.filters)
        if plan.terms:
            rows = [i for i in rows if all(t in chunks[i].text.lower() for t in plan.terms)]
        qualifiers = [plan.description]
        if plan.terms:
            qualifiers.append(f"containing '{' '.join(plan.terms)}'")
        qualifier = " ".join(q for q in qualifiers if q)
        text = (
            f"There are {len(rows)} matching reviews"
            + (f" ({qualifier})" if qualifier else "")
            + "."
        )
        return Response(
            text,
            "count",
            citations=self._quoted([chunks[i] for i in rows[:10]]),
            flags=[] if rows else ["no_match"],
        )

    def _list(self, plan: QueryPlan) -> Response:
        chunks = self.retriever.store.chunks
        rows = self.retriever.filter_chunks(plan.filters)
        if not rows:
            return Response(f"No reviews match ({plan.description}).", "list", flags=["no_match"])
        cap = config.LIST_RESULT_CAP
        shown = [chunks[i] for i in rows[:cap]]
        lines = [
            f"{len(rows)} matching reviews ({plan.description})"
            + (f"; showing first {cap}:" if len(rows) > cap else ":")
        ]
        for n, c in enumerate(shown, start=1):
            title = c.meta.get("title") or c.text[:60]
            lines.append(
                f"[{n}] {title} — {c.meta.get('date', '')}, rating {c.meta.get('rating', '')}"
            )
        return Response("\n".join(lines), "list", citations=self._quoted(shown))

    def _search(self, plan: QueryPlan, trace: dict) -> Response:
        start = time.perf_counter()
        retrieved = self.retriever.search(plan.question, filters=plan.filters)
        trace["timings_ms"]["retrieve"] = _elapsed_ms(start)
        trace["retrieved"] = [_trace_entry(hit) for hit in retrieved]

        hits, flags = _drop_injected(retrieved)
        if not hits or max(h.dense for h in hits) < self.min_dense:
            return _abstain(flags, "no_evidence")
        if self.llm is None:
            return Response(
                "(retrieval only — no LLM configured)",
                "search",
                flags=flags,
                citations=self._quoted([h.chunk for h in hits]),
            )

        start = time.perf_counter()
        raw = self.llm.generate(build_messages(plan.question, hits))
        trace["timings_ms"]["generate"] = _elapsed_ms(start)
        trace["model_output"] = redact_pii(raw)[:1500]  # kept so blocked answers can be diagnosed
        reply = parse_output(raw)
        if reply is None:
            return _abstain(flags, "format_error")
        return self._check_reply(reply, hits, flags)

    def _check_reply(self, reply: dict, hits: list[Hit], flags: list[str]) -> Response:
        answer = reply["answer"]
        if leaks_prompt(answer, SYSTEM_PROMPT):
            return _abstain(flags, "prompt_leak")
        # never relay the model's own text on abstain: it can contain invented details
        if not reply["answerable"]:
            return _abstain(flags, "model_abstained")
        if ungrounded_identifiers(answer, [source_text(h) for h in hits]):
            return _abstain(flags, "blocked_ungrounded_identifier")

        # small models often fill the citations list but skip inline tags
        if not CITE.search(answer):
            listed = [i for i in dict.fromkeys(reply["citations"]) if 1 <= i <= len(hits)]
            listed = _sources_overlapping_answer(answer, listed, hits)
            if listed:
                answer = answer.rstrip() + " " + "".join(f"[S{i}]" for i in listed)
                flags = flags + ["citations_from_list"]

        report = validate(answer, hits)
        flags = flags + report.flags
        if not report.valid:
            return _abstain(flags, "no_valid_citation")
        if config.STRICT_GROUNDING and report.ungrounded_numbers:
            return _abstain(flags, "blocked_ungrounded")

        text, citations = build_citations(answer, hits, report.valid)
        if config.REDACT_PII_IN_ANSWERS:
            text = redact_pii(text)
        return Response(text, "search", citations=citations, flags=flags)

    def _write_trace(self, trace: dict) -> None:
        try:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
        except OSError:
            pass  # a full disk must not stop answers
