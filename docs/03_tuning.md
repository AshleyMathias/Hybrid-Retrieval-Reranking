# 3. Tuning and evaluation

## Parameters to try

| Parameter | What it controls | Suggested experiment |
|---|---|---|
| `dense_top_n` | Number of vector candidates | Try 10, 50, 100 |
| `bm25_top_n` | Number of BM25 candidates | Try 10, 50, 100 |
| `final_top_k` | Final result count | Try 3, 5, 10 |
| `rrf_k` | RRF smoothing constant | Try 20, 60, 100 |
| Embedding model | Dense candidate quality | Compare models on the same query set |
| Reranker model | Final ordering | Compare relevance and latency |

The candidate pool after fusion can be smaller than the sum of dense and BM25 results because the same document may appear in both lists.

## Useful ranking metrics

- **Recall@K:** of all known relevant documents, what fraction appears in the top K? Useful for candidate generation.
- **MRR:** how early does the first relevant result appear? Useful when finding one good answer quickly matters.
- **nDCG@K:** how well does the ranking place highly relevant documents near the top, including graded relevance labels?

Create a small table of representative queries and judge each document's relevance, for example 0 = irrelevant, 1 = partially relevant, 2 = relevant. Use the same judgments to evaluate each approach.

## Latency and cost

Measure separately:
1. Query embedding and dense search time.
2. BM25 search time.
3. Fusion time.
4. Cross-encoder inference time.
5. Total pipeline time.

Reranking more candidates may improve the chance of finding a better result, but it usually increases inference time. Find a useful trade-off for your data and hardware.

## Suggested next steps

- Replace the sample passages with your own documents.
- Add chunking and metadata.
- Add a labelled query set and metric calculations.
- Try a persistent vector database when the corpus no longer fits comfortably in memory.
- Add a RAG generation stage only after retrieval quality is understood.
