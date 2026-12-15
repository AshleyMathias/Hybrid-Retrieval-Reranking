"""Interactive Streamlit playground for hybrid retrieval and reranking."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag import HybridRetrievalPipeline, RetrievalConfig, load_documents  # noqa: E402


st.set_page_config(page_title="Hybrid Retrieval Playground", page_icon="🔎", layout="wide")
st.title("Hybrid Retrieval & Reranking Playground")
st.write(
    "Run the same query through vector search, hybrid retrieval (vector + BM25), "
    "and hybrid retrieval with a cross-encoder reranker. Change the settings and "
    "observe how the candidate pool and final ranking change."
)


@st.cache_resource(show_spinner="Loading documents and downloading models if needed...")
def build_pipeline():
    documents = load_documents(ROOT / "data" / "sample_documents.json")
    config = RetrievalConfig(dense_top_n=20, bm25_top_n=20, final_top_k=10)
    return HybridRetrievalPipeline(documents, config), len(documents)


with st.sidebar:
    st.header("Experiment settings")
    candidate_depth = st.slider("Candidates per retriever", 1, 20, 8)
    final_top_k = st.slider("Final results (Top-K)", 1, 10, 5)
    st.caption(
        "The sample corpus has 20 documents. Each retriever returns up to the "
        "selected candidate depth before RRF merges the results."
    )
    st.divider()
    st.markdown("**What changes?**")
    st.markdown(
        "- Candidate depth controls how many documents dense search and BM25 retrieve.\n"
        "- RRF combines the ranked lists.\n"
        "- The cross-encoder reranks the merged candidates for your query."
    )

query = st.text_input(
    "Your search query",
    value="How can reranking improve the relevance of RAG search results?",
    placeholder="Try: Why is BM25 useful for exact keyword matching?",
)
run = st.button("Run comparison", type="primary", disabled=not query.strip())

if run:
    try:
        pipeline, document_count = build_pipeline()
        with st.spinner("Searching and reranking candidates..."):
            vector_hits = pipeline.dense.search(query.strip(), final_top_k)
            comparison = pipeline.search_with_depth(
                query.strip(), candidate_depth, final_top_k
            )

        st.success(
            f"Searched {document_count} documents · "
            f"{len(comparison['candidate_pool'])} unique hybrid candidates · "
            f"showing up to {final_top_k} results per method"
        )

        def show_results(title: str, hits, score_label: str):
            st.subheader(title)
            if not hits:
                st.info("No results returned.")
                return
            for rank, (doc, score) in enumerate(hits, start=1):
                with st.expander(
                    f"{rank}. {doc.title}  ·  {score_label}: {score:.4f}",
                    expanded=(rank == 1),
                ):
                    st.caption(f"Document ID: {doc.id}")
                    st.write(doc.text)

        vector_tab, hybrid_tab, rerank_tab, pool_tab = st.tabs(
            ["Vector only", "Hybrid (RRF)", "Hybrid + reranking", "Candidate pool"]
        )
        with vector_tab:
            show_results("Dense vector search", vector_hits, "cosine similarity")
        with hybrid_tab:
            show_results(
                "Vector + BM25 + Reciprocal Rank Fusion",
                comparison["hybrid"],
                "RRF score",
            )
        with rerank_tab:
            show_results(
                "Hybrid retrieval + cross-encoder",
                comparison["hybrid_reranked"],
                "reranker score",
            )
        with pool_tab:
            st.subheader("Merged candidates before reranking")
            st.write(
                "This is the unique candidate list produced by RRF. The cross-encoder "
                "scores query-document pairs and changes the ordering."
            )
            show_results("RRF candidate pool", comparison["candidate_pool"], "RRF score")
    except Exception as exc:
        st.error(f"Something went wrong: {exc}")
        st.exception(exc)
else:
    st.info("Enter a query (or keep the example) and click **Run comparison**.")
    st.markdown(
        "**Suggested queries to try**\n"
        "- Why is BM25 useful for exact keyword matching?\n"
        "- What does Reciprocal Rank Fusion do?\n"
        "- How does a cross-encoder differ from a bi-encoder?"
    )

st.divider()
st.caption(
    "Learning demo: the bundled corpus is small and synthetic. Scores from "
    "vector search, RRF, and the cross-encoder use different scales and should "
    "not be compared numerically across methods."
)
