# Retrieval evaluation (test split, 20 answerable questions)

| Retriever | Recall@1 | Recall@3 | MRR@5 |
|---|---|---|---|
| bm25 | 0.70 | 0.95 | 0.82 |
| dense | 0.80 | 0.95 | 0.86 |
| hybrid | 0.80 | 0.95 | 0.86 |
| hybrid_rerank | 0.80 | 0.95 | 0.87 |

Abstention accuracy on test (answerable + 3 unanswerable): 91% (threshold 0.2 tuned on dev)
