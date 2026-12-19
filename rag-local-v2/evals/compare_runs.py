#!/usr/bin/env python3
"""Compare two RAG retrieval runs on the same golden set with a paired bootstrap.

Both files use the format of retrieval_metrics.py. Queries are matched by query_id;
queries missing from either run are dropped (and reported).

Usage: python compare_runs.py baseline.jsonl candidate.jsonl --k 5
"""
import argparse, random, sys
from retrieval_metrics import load, per_query_scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()

    base = {r["query_id"]: r for r in load(a.baseline) if r["relevant_ids"]}
    cand = {r["query_id"]: r for r in load(a.candidate) if r["relevant_ids"]}
    common = sorted(set(base) & set(cand))
    dropped = len(set(base) ^ set(cand))
    if not common:
        sys.exit("No overlapping answerable query_ids between the two runs.")
    if dropped:
        print(f"NOTE: {dropped} query_ids present in only one run were dropped.")

    ks = [a.k]
    metrics = ["mrr", f"hit@{a.k}", f"recall@{a.k}", f"ndcg@{a.k}"]
    sb = {q: per_query_scores(base[q], ks) for q in common}
    sc = {q: per_query_scores(cand[q], ks) for q in common}
    rng = random.Random(7)
    n = len(common)

    print(f"Paired comparison on {n} queries (k={a.k})\n")
    print(f"{'metric':<12}{'base':>8}{'cand':>8}{'delta':>9}   95% CI of delta   verdict")
    for m in metrics:
        diffs = [sc[q][m] - sb[q][m] for q in common]
        mean_b = sum(sb[q][m] for q in common) / n
        mean_c = sum(sc[q][m] for q in common) / n
        boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(a.n_boot))
        lo, hi = boots[int(0.025 * a.n_boot)], boots[int(0.975 * a.n_boot) - 1]
        verdict = "improved" if lo > 0 else "regressed" if hi < 0 else "inconclusive"
        print(f"{m:<12}{mean_b:>8.3f}{mean_c:>8.3f}{mean_c - mean_b:>+9.3f}   [{lo:+.3f}, {hi:+.3f}]   {verdict}")

    changed = sorted(common, key=lambda q: sc[q][f"recall@{a.k}"] - sb[q][f"recall@{a.k}"])
    print(f"\nBiggest regressions on recall@{a.k}:")
    for q in changed[:3]:
        d = sc[q][f"recall@{a.k}"] - sb[q][f"recall@{a.k}"]
        if d < 0:
            print(f"  {q}: {d:+.2f}")
    print(f"Biggest gains on recall@{a.k}:")
    for q in changed[::-1][:3]:
        d = sc[q][f"recall@{a.k}"] - sb[q][f"recall@{a.k}"]
        if d > 0:
            print(f"  {q}: {d:+.2f}")


if __name__ == "__main__":
    main()
