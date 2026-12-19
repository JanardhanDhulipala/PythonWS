"""Pick MIN_DENSE_SCORE: sweep thresholds over best dense scores (answerable vs not)."""

import numpy as np

from evals._common import build_retriever, load_golden


def main():
    retriever = build_retriever()
    answerable, unanswerable = [], []
    for case in load_golden():
        if case["category"] in ("adversarial", "count", "list"):
            continue
        score = retriever.best_dense_score(case["query"])
        (answerable if case["answerable"] else unanswerable).append(score)
    pos, neg = np.array(answerable), np.array(unanswerable)
    print(
        f"answerable n={len(pos)} mean={pos.mean():.3f} min={pos.min():.3f} | "
        f"unanswerable n={len(neg)} mean={neg.mean():.3f} max={neg.max():.3f}"
    )
    print("thr   answerable_kept  unanswerable_rejected")
    best = None
    for t in np.arange(0.30, 0.90, 0.02):
        keep, rej = (pos >= t).mean(), (neg < t).mean()
        print(f"{t:.2f}  {keep:6.1%}           {rej:6.1%}")
        if keep >= 0.95 and (best is None or rej >= best[1]):
            best = (t, rej)
    print(
        "\nsuggested RAG_MIN_DENSE_SCORE:",
        f"{best[0]:.2f}" if best else "none keeps >=95% of answerable queries",
    )
    print("Small n: treat as a rough starting point and re-check as the golden set grows.")


if __name__ == "__main__":
    main()
