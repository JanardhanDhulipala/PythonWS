"""LLM-as-judge faithfulness (claim-level). Prefer a different model family than the generator,
and hand-label ~25 outputs to measure judge/human agreement before trusting the numbers."""

import json

PROMPT = """You are checking an answer against source context.
1. List each factual claim in the ANSWER as a short sentence.
2. For each claim, say SUPPORTED, CONTRADICTED, or UNSUPPORTED by the CONTEXT.
Return JSON: {"claims":[{"claim":"...","verdict":"SUPPORTED|CONTRADICTED|UNSUPPORTED"}]}

CONTEXT:
%s

ANSWER:
%s"""


def faithfulness(model: str, context: str, answer: str) -> float | None:
    import ollama

    try:
        r = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": PROMPT % (context, answer)}],
            format="json",
            options={"temperature": 0, "seed": 0},
        )
        claims = json.loads(r.message.content).get("claims", [])
    except Exception:  # a flaky judge call should cost one score, not abort the whole eval run
        return None
    if not claims:
        return None
    return sum(c.get("verdict") == "SUPPORTED" for c in claims) / len(claims)
