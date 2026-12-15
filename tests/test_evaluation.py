import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_rag.evaluation import ndcg_at_k, reciprocal_rank, recall_at_k


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"b", "c", "d"}, 2) == 1 / 3


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "b", "a"], {"a", "b"}) == 0.5


def test_ndcg_at_k_perfect_ordering():
    assert ndcg_at_k(["a", "b", "c"], {"a": 3, "b": 2, "c": 1}, 3) == 1.0
