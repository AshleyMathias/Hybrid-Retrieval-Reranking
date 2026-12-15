# Candidate depth experiment

Run:

```bash
python -m examples.compare_candidate_depths
```

The script uses the same loaded indexes and query while varying the number of candidates requested from **each** retriever. RRF merges duplicate document IDs, so the fused pool is at most twice the candidate depth and can be smaller when the retrievers overlap.

## What to observe

- Does a deeper candidate pool introduce new useful documents?
- Does reranking move a document from lower in the fused list into the final Top-K?
- Does the result stabilize after a certain candidate depth?
- How much extra time does reranking add?

The included sample collection is intentionally small, so candidate depths larger than the corpus size are capped by the retrievers. To study realistic scaling, add hundreds or thousands of representative passages.

## Important evaluation note

A result moving upward is not automatically proof of better relevance. Create a query set and label relevant documents. Then calculate Recall@K for candidate generation, and MRR or nDCG@K for ranking quality. The helper functions are in `src/hybrid_rag/evaluation.py`.
