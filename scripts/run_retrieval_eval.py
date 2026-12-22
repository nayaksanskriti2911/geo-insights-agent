"""Evaluate retrieval: BM25 vs dense vs hybrid (RRF) vs hybrid + rerank, plus abstention.

Questions are split by id: odd ids = dev (used to tune rerank weights and the abstain threshold),
even ids = test (reported). Unanswerable questions (gold = null) test the grounding guardrail.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo_insights.config import RESULTS, ROOT  # noqa: E402
from geo_insights.retrieval import HybridRetriever, RerankWeights  # noqa: E402


def metrics(r, qs, mode):
    r1 = r3 = mrr = 0.0
    for q in qs:
        cites = [h.chunk.citation for h in r.search(q["q"], k=5, mode=mode)]
        if cites[0] == q["gold"]:
            r1 += 1
        if q["gold"] in cites[:3]:
            r3 += 1
        if q["gold"] in cites:
            mrr += 1 / (cites.index(q["gold"]) + 1)
    n = len(qs)
    return {"recall@1": round(r1 / n, 3), "recall@3": round(r3 / n, 3), "mrr@5": round(mrr / n, 3)}


def abstain_accuracy(r, qs, thr):
    ok = sum((r.grounding_score(q["q"]) < thr) == (q["gold"] is None) for q in qs)
    return ok / len(qs)


def main():
    qs = json.loads((ROOT / "eval" / "retrieval_questions.json").read_text())
    dev = [q for q in qs if q["id"] % 2 == 1]
    test = [q for q in qs if q["id"] % 2 == 0]
    dev_a, test_a = [q for q in dev if q["gold"]], [q for q in test if q["gold"]]

    r = HybridRetriever()
    # tune rerank weights on dev only
    best, best_w = -1, None
    for h, c, p in itertools.product([0.0, 0.3, 0.6, 1.0], [0.0, 0.4, 0.8, 1.2], [0.0, 0.2, 0.4]):
        r.weights = RerankWeights(1.0, h, c, p)
        m = metrics(r, dev_a, "hybrid_rerank")
        score = m["recall@1"] + m["mrr@5"]
        if score > best:
            best, best_w = score, r.weights
    r.weights = best_w
    # tune abstain threshold on dev only
    thr = max([0.2, 0.3, 0.4, 0.5, 0.6, 0.7], key=lambda t: abstain_accuracy(r, dev, t))

    report = {"n_dev_answerable": len(dev_a), "n_test_answerable": len(test_a),
              "n_test_unanswerable": len(test) - len(test_a),
              "rerank_weights": best_w.__dict__, "abstain_threshold": thr,
              "test": {m: metrics(r, test_a, m) for m in HybridRetriever.MODES},
              "test_abstain_accuracy": round(abstain_accuracy(r, test, thr), 3)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval_eval.json").write_text(json.dumps(report, indent=2))
    lines = ["| Retriever | Recall@1 | Recall@3 | MRR@5 |", "|---|---|---|---|"]
    for m, v in report["test"].items():
        lines.append(f"| {m} | {v['recall@1']:.2f} | {v['recall@3']:.2f} | {v['mrr@5']:.2f} |")
    (RESULTS / "retrieval_eval.md").write_text(
        f"# Retrieval evaluation (test split, {len(test_a)} answerable questions)\n\n" + "\n".join(lines) +
        f"\n\nAbstention accuracy on test (answerable + {report['n_test_unanswerable']} unanswerable): "
        f"{report['test_abstain_accuracy']:.0%} (threshold {thr} tuned on dev)\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
