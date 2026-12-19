#!/usr/bin/env python3
"""Compute retrieval metrics (Hit@k, Recall@k, Precision@k, MRR, nDCG@k) with bootstrap CIs.

Input: JSONL, one object per line:
  {"query_id": "q1", "query": "...", "relevant_ids": ["d1", "d7"], "retrieved_ids": ["d3", "d1", ...]}
Rows with empty relevant_ids are treated as unanswerable and excluded from retrieval metrics
(they are counted and reported separately).

Stdlib only. Usage:
  python retrieval_metrics.py run.jsonl --k 1 3 5 10 [--json out.json] [--worst 5]
"""
import argparse, json, math, random, sys


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                sys.exit(f"{path}:{n}: invalid JSON ({e})")
            for key in ("query_id", "relevant_ids", "retrieved_ids"):
                if key not in r:
                    sys.exit(f"{path}:{n}: missing field '{key}'")
            rows.append(r)
    return rows


def per_query_scores(row, ks):
    rel = set(row["relevant_ids"])
    ret = row["retrieved_ids"]
    out = {}
    # Reciprocal rank of first relevant hit
    rr = 0.0
    for i, d in enumerate(ret, 1):
        if d in rel:
            rr = 1.0 / i
            break
    out["mrr"] = rr
    for k in ks:
        top = ret[:k]
        hits = [1 if d in rel else 0 for d in top]
        out[f"hit@{k}"] = 1.0 if any(hits) else 0.0
        out[f"recall@{k}"] = len(rel & set(top)) / len(rel)
        out[f"precision@{k}"] = sum(hits) / k
        dcg = sum(h / math.log2(i + 1) for i, h in enumerate(hits, 1))
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
        out[f"ndcg@{k}"] = dcg / ideal if ideal else 0.0
    return out


def bootstrap_ci(values, n_boot=2000, seed=13):
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def evaluate(rows, ks):
    answerable = [r for r in rows if r["relevant_ids"]]
    scored = {r["query_id"]: per_query_scores(r, ks) for r in answerable}
    metrics = {}
    names = ["mrr"] + [f"{m}@{k}" for k in ks for m in ("hit", "recall", "precision", "ndcg")]
    for name in names:
        vals = [s[name] for s in scored.values()]
        lo, hi = bootstrap_ci(vals)
        metrics[name] = {"mean": sum(vals) / len(vals) if vals else float("nan"), "ci95": [lo, hi]}
    return {
        "n_total": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(rows) - len(answerable),
        "metrics": metrics,
        "per_query": scored,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--json", help="write full results (incl. per-query scores) to this file")
    ap.add_argument("--worst", type=int, default=5, help="how many worst queries to list")
    a = ap.parse_args()

    rows = load(a.path)
    res = evaluate(rows, a.k)
    if res["n_answerable"] == 0:
        sys.exit("No answerable rows (all relevant_ids empty); nothing to score.")

    print(f"Queries: {res['n_total']} ({res['n_answerable']} answerable, {res['n_unanswerable']} unanswerable)")
    if res["n_answerable"] < 100:
        print("WARNING: <100 answerable queries; intervals are wide, treat small differences as noise.")
    print(f"\n{'metric':<14}{'mean':>8}   95% CI")
    for name, m in res["metrics"].items():
        print(f"{name:<14}{m['mean']:>8.3f}   [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]")

    key = f"recall@{max(a.k)}"
    worst = sorted(res["per_query"].items(), key=lambda kv: (kv[1][key], kv[1]["mrr"]))[: a.worst]
    text = {r["query_id"]: r.get("query", "") for r in rows}
    print(f"\nWorst {len(worst)} queries by {key}:")
    for qid, s in worst:
        print(f"  {qid}: {key}={s[key]:.2f} mrr={s['mrr']:.2f}  {text.get(qid, '')[:80]}")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"\nFull results written to {a.json}")


if __name__ == "__main__":
    main()
