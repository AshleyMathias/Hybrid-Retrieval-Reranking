# 1. Core concepts

## The retrieval problem

Imagine a knowledge base containing thousands of documents. A user asks a question. Passing every document to an LLM is expensive and noisy, so a retrieval system first selects a smaller set of passages.

A useful architecture separates two jobs:

- **Candidate generation:** find a broad set that is likely to contain relevant evidence.
- **Reranking:** examine that shortlist more carefully and order it by query relevance.

## Dense vector search

An embedding model maps text into numeric vectors. The query is embedded using the same model, and documents are ranked by vector similarity.

Strength: semantic matching. A query such as "making search results more useful" may retrieve a passage about "reranking relevance" even without exact word overlap.

Limitation: exact identifiers and rare terms can be difficult, depending on the embedding model and corpus.

## Sparse keyword search (BM25)

BM25 ranks documents using lexical matches and term statistics. It is often useful for exact phrases, product names, error codes, and identifiers.

Strength: exact vocabulary matching.

Limitation: it may miss a relevant passage expressed with different wording.

## Hybrid retrieval

Run dense and sparse retrieval for the same query. Combine their rankings. This project uses Reciprocal Rank Fusion (RRF):

```text
RRF_score(document) = sum over lists of 1 / (k + rank)
```

Rank is 1-based. The smoothing constant `k` prevents the top few positions from dominating too aggressively. RRF combines positions rather than adding raw BM25 and cosine scores, which are on different scales.

## Cross-encoder reranking

A bi-encoder embeds the query and documents separately, making large-scale search efficient. A cross-encoder jointly reads the query and one candidate document, allowing it to model their interaction more directly.

That deeper comparison is more expensive, so use it after retrieval on a candidate pool rather than against every item in a very large corpus.

## What reranking cannot do

A reranker cannot retrieve a document that the first-stage retrievers did not include. If the relevant passage is missing from the candidate pool, improve candidate recall by tuning retrieval depth, chunking, embeddings, BM25 tokenization, or filters.

## Keep the score types separate

Cosine similarity, BM25 scores, RRF scores, and cross-encoder scores are different signals. Do not compare their numeric values directly. Use each score for ranking within its own stage.
