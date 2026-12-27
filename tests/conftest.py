import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.retrieval.embedder import HashingEmbedder, OverlapReranker  # noqa: E402
from app.retrieval.index import DocumentIndex  # noqa: E402

DOCS = {
    "refunds.txt": "Refund policy. Customers can return any item within 30 days of delivery for a full refund. "
                   "Refunds are paid to the original payment method within 5 business days.",
    "shipping.txt": "Shipping. Standard shipping in Poland takes 2 to 4 working days and costs 15 PLN. "
                    "Orders above 200 PLN ship for free. Express delivery is available in Warsaw.",
    "warranty.txt": "Warranty. Devices have a 2 year warranty that covers manufacturing defects but not water damage.",
}


@pytest.fixture
def index():
    idx = DocumentIndex(HashingEmbedder(), OverlapReranker(), chunk_size=200, chunk_overlap=40)
    for k, v in DOCS.items():
        idx.add_document(k, v)
    return idx


@pytest.fixture
def settings(tmp_path):
    return Settings(embedding_backend="hashing", index_dir=str(tmp_path / "index"), chunk_size=200, chunk_overlap=40,
                    rate_limit_per_minute=1000, min_rerank_score=-3.0)
