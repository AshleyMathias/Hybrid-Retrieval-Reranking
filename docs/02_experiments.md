# 2. Three experiments

Run the included demo:

```bash
python -m examples.run_pipeline
```

It prints three views of the same query.

## Experiment A — Vector-only retrieval

This is the semantic baseline. It retrieves the final Top-K directly from the dense index.

Questions to ask:
- Are the returned passages conceptually related?
- Does the query use a different phrase from the relevant document?
- Are exact technical terms or identifiers missed?

## Experiment B — Hybrid retrieval without reranking

Dense and BM25 each retrieve candidates. RRF combines their ranked lists, and the first Top-K fused results are returned.

Questions to ask:
- Did BM25 contribute documents absent from the vector results?
- Did the vector retriever contribute semantic matches that BM25 missed?
- How much overlap was there between the candidate lists?

## Experiment C — Hybrid retrieval with reranking

The same fused candidate pool is scored by a cross-encoder. The final Top-K is selected from the reranked list.

Questions to ask:
- Did a more relevant passage move higher?
- Did the reranker change the ordering substantially?
- Did any useful result disappear because the candidate pool was too small?

## Make the experiment fair

Keep the query and document collection fixed when comparing approaches. Change one parameter at a time. For robust conclusions, use a set of queries with known relevant documents; one query is only a demonstration.
