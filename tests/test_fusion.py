import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag.data import Document
from hybrid_rag.fusion import reciprocal_rank_fusion


def test_rrf_rewards_documents_present_in_multiple_lists():
    a = Document("a", "A", "alpha")
    b = Document("b", "B", "beta")
    c = Document("c", "C", "gamma")

    fused = reciprocal_rank_fusion(
        [
            [(a, 0.9), (b, 0.8)],
            [(b, 10.0), (c, 2.0)],
        ],
        rrf_k=60,
    )

    assert fused[0][0].id == "b"
    assert {document.id for document, _ in fused} == {"a", "b", "c"}
