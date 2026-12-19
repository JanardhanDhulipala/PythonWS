import re

import pytest

from rag import citations


def test_metadata_numbers_count_as_grounded(retriever):
    hit = retriever.search("delivery", filters=None)[0]
    rating = hit.chunk.meta["rating"]
    assert not citations.validate(f"It was rated {rating} [S1].", [hit]).ungrounded_numbers


def test_count_of_cited_sources_is_allowed(retriever):
    hits = retriever.search("delivery", k=3)
    answer = "Three reviews complain about delivery: 3 reviews [S1][S2][S3]."
    assert not citations.validate(answer, hits).ungrounded_numbers


def test_number_in_context_but_not_cited_chunk_is_soft(retriever):
    hits = retriever.search("delivery", k=5)
    cited_text = citations.source_text(hits[0])
    for other in hits[1:]:
        new_numbers = [n for n in re.findall(r"\d+", other.chunk.text) if n not in cited_text]
        if new_numbers:
            report = citations.validate(f"It took {new_numbers[0]} units [S1].", hits)
            assert not report.ungrounded_numbers and "number_outside_cited" in report.flags
            return
    pytest.skip("no suitable number in this corpus slice")


def test_number_in_no_source_still_blocked(retriever):
    hits = retriever.search("delivery", k=3)
    assert citations.validate("It took 9871 minutes [S1].", hits).ungrounded_numbers
