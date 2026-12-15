# Hybrid Retrieval & Reranking for RAG

A hands-on, beginner-friendly project showing how to combine **dense vector retrieval**, **sparse keyword retrieval (BM25)**, and **reranking** to find better evidence for Retrieval-Augmented Generation (RAG).

> Core idea: retrieve a broad candidate set quickly, then spend more compute evaluating a much smaller set carefully.

## What you will build

Given a query and a collection of documents, the pipeline:

1. Retrieves candidates with vector similarity.
2. Retrieves candidates with BM25 keyword matching.
3. Combines and deduplicates both ranked lists using Reciprocal Rank Fusion (RRF).
4. Reranks the merged candidates with a cross-encoder.
5. Returns the final Top-K documents for downstream use (for example, as RAG context).

```text
                         USER QUERY
                              |
                  +-----------+-----------+
                  |                       |
             VECTOR SEARCH             BM25 SEARCH
             (semantic)                (keyword)
                  |                       |
             Top-N dense              Top-N sparse
                  +-----------+-----------+
                              |
                    MERGE + DEDUPLICATE
                              |
                    RECIPROCAL RANK FUSION
                              |
                      CANDIDATE POOL
                              |
                   CROSS-ENCODER RERANKER
                              |
                     FINAL TOP-K RESULTS
                              |
                       RAG / LLM CONTEXT
```

## Main architecture

This is the architecture behind the project. The scale figures in the diagram describe an illustrative larger deployment, not the bundled demo corpus.

<p align="center">
  <img src="docs/images/main-architecture.svg" alt="Hybrid retrieval and reranking architecture: a 10,000+ document corpus feeds parallel vector and BM25 search, candidate fusion and deduplication, cross-encoder reranking, and a final Top 5–10 context set for the LLM." width="100%">
</p>

The flow is:

1. **Document corpus:** policies, reports, guides and knowledge articles are indexed for retrieval.
2. **Parallel retrieval:** vector search finds semantic matches while BM25 finds exact terms, names and identifiers.
3. **Merge and deduplicate:** combine both candidate lists. This repository uses **Reciprocal Rank Fusion (RRF)** as its rank-fusion method; it does not add raw vector and BM25 scores together.
4. **Candidate pool:** an illustrative larger setup may produce roughly 200–500 unique candidates, depending on the retrieval depth and overlap between retrievers.
5. **Reranking:** a cross-encoder scores each query–document pair and reorders the candidate pool.
6. **Final context:** pass the strongest 5–10 passages to the RAG/LLM stage.

The diagram's 10,000+ documents, 200–500 candidates and Top 5–10 output are architectural examples. The included learning dataset has 20 documents; change the candidate-depth settings and corpus to experiment at a larger scale.

## Why use this approach?

- **Vector search** can retrieve conceptually related passages even when they do not share exact words with the query.
- **BM25** can be strong for exact names, identifiers, product codes, and domain-specific terms.
- **Fusion** combines complementary candidate lists without assuming their raw scores are directly comparable.
- **Reranking** evaluates each query-document pair more deeply and reorders the shortlist.

Retrieval and reranking solve different problems: retrieval aims for good **candidate recall**; reranking aims to improve **ordering and precision near the top**.

## Important: numbers are configurable examples

The bundled sample corpus contains a small set of teaching documents so that the mechanics are easy to inspect. The values below describe a larger-scale configuration you can try after adding your own data; they are not the sizes used by the default demo.

| Stage | Example size | Meaning |
|---|---:|---|
| Corpus | 10,000+ | Documents available to search |
| Vector retrieval | 100–250 | Dense candidates |
| BM25 retrieval | 100–250 | Sparse candidates |
| Fused pool | Approximately 200–500 | Unique candidates after merging (may be fewer due to overlap) |
| Reranked output | 5–10 | Final context documents |

These are illustrative settings, not a promise that reranking always improves every metric. Measure the results on your own dataset.

## Quick start

### 1. Requirements

- Python 3.10 or newer
- Internet access for the first model download
- CPU is supported; a GPU is optional

### 2. Create an environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the demo

```bash
python -m examples.run_pipeline
```

The first run downloads the sentence-transformer and cross-encoder models from Hugging Face. Subsequent runs reuse the local cache.

## Interactive playground (Streamlit)

Launch a browser-based interface to compare the three retrieval strategies and tune candidate depth and final Top-K:

```bash
streamlit run app.py
```

The first launch downloads the embedding and reranker models. In the sidebar, change the number of candidates retrieved by each retriever and the final Top-K. Enter a query, then compare the result lists in separate tabs. The Candidate Pool tab shows the fused documents before reranking.

The interface uses the bundled 20-document sample corpus. It is intended for learning and experimentation, not production deployment.

### Streamlit playground screenshot

The screenshot below is captured by the repository's UI smoke-test workflow after it launches the app and runs a real sample query. It is not a hand-drawn mock-up.

![Running Streamlit playground showing vector-only, hybrid, hybrid-plus-reranking, and candidate-pool results](docs/images/streamlit-playground.png)

## Project structure

```text
.
├── app.py
├── scripts/
│   └── capture_streamlit.py
├── data/
│   ├── evaluation_queries.json
│   └── sample_documents.json
├── docs/
│   ├── images/
│   │   ├── main-architecture.svg
│   │   └── streamlit-playground.png
│   ├── 01_concepts.md
│   ├── 02_experiments.md
│   ├── 03_tuning.md
│   └── 04_candidate_depth_experiment.md
├── examples/
│   ├── __init__.py
│   ├── run_pipeline.py
│   ├── compare_candidate_depths.py
│   └── evaluate_pipeline.py
├── src/
│   └── hybrid_rag/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── evaluation.py
│       ├── retrieval.py
│       ├── fusion.py
│       ├── reranking.py
│       └── pipeline.py
├── tests/
│   ├── test_data.py
│   ├── test_evaluation.py
│   ├── test_evaluation_dataset.py
│   ├── test_fusion.py
│   ├── test_pipeline.py
│   ├── test_reranking.py
│   └── test_retrieval.py
├── .github/workflows/ci.yml
├── .env.example
├── .gitignore
└── requirements.txt
```

## Change the settings

Open `src/hybrid_rag/config.py` and try changing:

- `dense_top_n`: number of vector candidates.
- `bm25_top_n`: number of BM25 candidates.
- `final_top_k`: number of documents returned after reranking.
- `rrf_k`: RRF smoothing parameter.
- Model names: embedding and cross-encoder models.

For example, compare a final Top-K of 3, 5, and 10. Keep the corpus and query fixed so the comparison is meaningful.

## Learn by experimenting

Follow the guides in [docs/](docs/):

1. [Core concepts](docs/01_concepts.md)
2. [Three retrieval experiments](docs/02_experiments.md)
3. [Tuning and evaluation](docs/03_tuning.md)
4. [Candidate-depth experiment](docs/04_candidate_depth_experiment.md)

Try these comparisons:

| Experiment | Candidate generation | Reranking |
|---|---|---|
| A | Vector only | No |
| B | Hybrid (vector + BM25 + RRF) | No |
| C | Hybrid (vector + BM25 + RRF) | Yes |

Observe both the selected documents and their ordering. Run `python -m examples.compare_candidate_depths` to observe how candidate depth changes the fused pool. Run `python -m examples.evaluate_pipeline` to compare BM25, vector, hybrid, and reranked results against the bundled hand-labelled query set using Recall@K, MRR, and nDCG@K. The labels are a teaching example; replace or expand them for your own corpus.

## Use your own documents

Start with the JSON format used in `data/sample_documents.json`:

```json
{
  "id": "doc-001",
  "title": "Example title",
  "text": "The full text of your document goes here."
}
```

Add more objects to the JSON array. Keep each item focused on one passage for this introductory demo. For large files, split documents into chunks before indexing; chunking strategy is an important experiment of its own.

## Run the tests

```bash
python -m pytest
```

The unit tests cover document loading, dense and BM25 retrieval behavior, RRF fusion, reranking, pipeline validation, and ranking metrics. CI runs the suite on Python 3.10, 3.11, and 3.12 without downloading neural model weights; model-backed integration checks are a separate step.

## Limitations

- This is a learning implementation, not a production vector database or complete RAG service.
- The demo keeps the corpus in memory and builds the indexes at runtime.
- Cross-encoder inference is more expensive per candidate than embedding lookup, which is why it is applied after candidate retrieval.
- Similarity and reranker scores are model-specific and should not be compared as though they share one scale.
- The example corpus is small and synthetic. Meaningful evaluation requires representative documents and query relevance labels.

## Contributing

Suggestions, experiments, bug reports, and improvements are welcome. Please open an issue or pull request with a clear description of the change.

## License

See [LICENSE](LICENSE).
