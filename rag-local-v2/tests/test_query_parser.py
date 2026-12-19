import pytest

from rag.query_parser import parse_query


@pytest.mark.parametrize(
    "question,op,ratings",
    [
        ("How many 5-star reviews are there?", "count", {"5"}),
        ("how many 5 stars reviews", "count", {"5"}),  # plural: the original regex missed this
        ("Show me all 1 star reviews", "list", {"1"}),
        ("Which 5-star reviews mention delivery?", "search", {"5"}),
        ("How many reviews mention pizza?", "count", set()),  # original returned total reviews
        ("may I see the menu", "search", set()),  # "may" is not the month
    ],
)
def test_parser(question, op, ratings):
    plan = parse_query(question)
    assert plan.op == op and plan.filters.ratings == ratings


def test_parser_dates():
    filters = parse_query("reviews from March 4th").filters
    assert (filters.month, filters.day) == (3, 4)
    filters = parse_query("reviews dated 2024-02-14").filters
    assert (filters.year, filters.month, filters.day) == (2024, 2, 14)


def test_scope_alone_does_not_trigger_list():
    assert parse_query("what do the reviews say").op == "search"
