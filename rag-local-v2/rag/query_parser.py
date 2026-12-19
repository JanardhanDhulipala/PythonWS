"""Rule-based query understanding: pulls rating/date/scope filters out of the question and picks
count, list or search. Filters combine with semantic search, so "which 5-star reviews mention
delivery?" is filter(rating=5) + search("delivery")."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag.retriever import Filters

MONTH_NAMES = [
    "january jan",
    "february feb",
    "march mar",
    "april apr",
    "may",
    "june jun",
    "july jul",
    "august aug",
    "september sep sept",
    "october oct",
    "november nov",
    "december dec",
]
MONTHS = {
    name: number for number, names in enumerate(MONTH_NAMES, start=1) for name in names.split()
}
NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))

RATING_PATTERNS = [
    re.compile(r"\b([1-5]|one|two|three|four|five)\s*-?\s*stars?\b"),
    re.compile(r"\b(?:rating|rated|score)\s*(?:of\s*|is\s*|:\s*)?([1-5])\b"),
]
ISO_DATE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
MONTH_DAY_YEAR = re.compile(rf"\b({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b")
DAY_MONTH_YEAR = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\b(?:,?\s+(\d{{4}}))?"
)
MONTH_YEAR = re.compile(rf"\b({_MON})\.?,?\s+(\d{{4}})\b")
MONTH_ONLY = re.compile(rf"\b(?:in|during|from|for|of)\s+({_MON})\b")
COUNT_RE = re.compile(r"\b(how many|number of|count of|total (?:number of )?)\b")
FILLER = set(
    """how many number count total are there is the reviews review mention mentions mentioning
mentioned about contain contains containing with have has that of in for on from dated date
rating rated star stars show me list all which give display find what do does a an and or to by
were was written posted any customers customer people say said reviewers did resume cv""".split()
)


@dataclass
class QueryPlan:
    op: str  # "count" | "list" | "search"
    filters: Filters = field(default_factory=Filters)
    question: str = ""
    terms: list[str] = field(default_factory=list)  # residual content words
    description: str = ""  # human-readable filter summary


def _extract_filters(text: str) -> tuple[Filters, str]:
    """Pull rating and date filters out of lowercased question text; returns (filters, the rest)."""
    filters = Filters()
    for pattern in RATING_PATTERNS:
        for match in pattern.finditer(text):
            filters.ratings.add(NUM_WORDS.get(match.group(1), match.group(1)))
            text = text.replace(match.group(0), " ")
    if match := ISO_DATE.search(text):
        filters.year, filters.month, filters.day = int(match[1]), int(match[2]), int(match[3])
    elif match := MONTH_DAY_YEAR.search(text):
        filters.month, filters.day = MONTHS[match[1]], int(match[2])
        filters.year = int(match[3]) if match[3] else None
    elif match := DAY_MONTH_YEAR.search(text):
        filters.day, filters.month = int(match[1]), MONTHS[match[2]]
        filters.year = int(match[3]) if match[3] else None
    elif match := MONTH_YEAR.search(text):
        filters.month, filters.year = MONTHS[match[1]], int(match[2])
    elif match := MONTH_ONLY.search(text):
        filters.month = MONTHS[match[1]]
    if match:
        text = text.replace(match.group(0), " ")
    return filters, text


def describe(filters: Filters) -> str:
    parts = []
    if filters.ratings:
        parts.append("rating " + "/".join(sorted(filters.ratings)))
    if filters.year or filters.month or filters.day:
        date = (filters.year, filters.month, filters.day)
        parts.append("date " + "-".join(str(x) if x else "*" for x in date))
    return ", ".join(parts)


def parse_query(question: str) -> QueryPlan:
    text = question.lower().strip()
    filters, rest = _extract_filters(text)
    if re.search(r"\b(resume|cv|curriculum vitae)\b", text):
        filters.source_contains = "resume"  # "from the resume" -> only resume chunks
    elif re.search(r"\breviews?\b", text):
        filters.reviews_only = True  # "reviews" -> only review rows, never resume chunks
    terms = [t for t in re.findall(r"[a-z][a-z\-']+", rest) if t not in FILLER]
    if COUNT_RE.search(text):
        op = "count"
    elif filters.has_selectors() and not terms:
        op = "list"  # pure filter query, e.g. "reviews from March 1"
    else:
        op = "search"
    return QueryPlan(
        op=op, filters=filters, question=question, terms=terms, description=describe(filters)
    )
