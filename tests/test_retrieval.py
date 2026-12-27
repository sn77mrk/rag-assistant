import numpy as np
import pytest

from app.ingest.chunker import chunk_text
from app.ingest.loaders import UnsupportedFileType, clean_text, load_bytes
from app.retrieval.bm25 import BM25
from app.retrieval.embedder import HashingEmbedder, OverlapReranker
from app.retrieval.index import DocumentIndex


def test_chunk_offsets_sizes_and_overlap():
    text = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(80))
    chunks = chunk_text("d", text, size=200, overlap=50)
    assert len(chunks) > 5
    for c in chunks:
        assert text[c.start:c.end] == c.text and len(c.text) <= 200
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # consecutive chunks overlap
    assert chunks[0].start == 0 and chunks[-1].end == len(text.rstrip())


def test_chunker_rejects_bad_config():
    with pytest.raises(ValueError):
        chunk_text("d", "abc", size=100, overlap=100)


def test_loaders_clean_and_reject():
    assert load_bytes("a.txt", b"Hello\x00   world\n\n\n\nbye") == "Hello world\n\nbye"
    with pytest.raises(UnsupportedFileType):
        load_bytes("a.exe", b"x")
    assert clean_text("ﬁle") == "file"  # NFKC removes ligatures


def test_bm25_prefers_rare_matching_term_and_supports_removal():
    bm = BM25()
    bm.add(["the cat sat on the mat", "dogs and cats", "quantum chromodynamics lecture notes"])
    s = bm.scores("quantum lecture")
    assert int(np.argmax(s)) == 2 and s[0] == 0
    bm.remove_docs(np.array([True, False, True]))
    assert len(bm.doc_len) == 2 and int(np.argmax(bm.scores("quantum"))) == 1


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder()
    a, b = e.encode(["refund within 30 days", "refund within 30 days"])
    assert abs(np.linalg.norm(a) - 1) < 1e-5 and np.allclose(a, b)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_modes_find_the_right_document(index, mode):
    hits = index.search("how many days do I have to return an item for a refund", k=3, mode=mode)
    assert hits and hits[0].chunk.doc_id == "refunds.txt"


def test_rerank_and_filter_and_delete(index):
    hits = index.search("free shipping above 200 PLN", k=2, rerank=True)
    assert hits[0].chunk.doc_id == "shipping.txt" and hits[0].rerank_score is not None
    only = index.search("refund", k=5, doc_ids=["warranty.txt"])
    assert {h.chunk.doc_id for h in only} <= {"warranty.txt"}
    assert index.delete_document("shipping.txt") and not index.delete_document("shipping.txt")
    assert all(h.chunk.doc_id != "shipping.txt" for h in index.search("shipping PLN", k=5))
    assert len(index.vectors) == index.size == len(index.bm25.doc_len)


def test_readding_a_document_replaces_it(index):
    n_before = index.size
    index.add_document("warranty.txt", "Warranty. Now 3 years.")
    assert index.size == n_before and "3 years" in index.search("warranty years", k=1)[0].chunk.text


def test_save_and_load_roundtrip(index, tmp_path):
    index.save(tmp_path)
    other = DocumentIndex(HashingEmbedder(), OverlapReranker(), chunk_size=200, chunk_overlap=40)
    assert other.load(tmp_path) and other.size == index.size
    q = "express delivery Warsaw"
    assert [h.chunk.chunk_id for h in other.search(q)] == [h.chunk.chunk_id for h in index.search(q)]
    assert not DocumentIndex(HashingEmbedder()).load(tmp_path / "missing")


def test_bulk_add_matches_single_add():
    docs = [("a", "alpha beta gamma " * 30, {}), ("b", "delta epsilon " * 40, {})]
    one = DocumentIndex(HashingEmbedder(), chunk_size=120, chunk_overlap=20)
    for d, t, m in docs:
        one.add_document(d, t, m)
    bulk = DocumentIndex(HashingEmbedder(), chunk_size=120, chunk_overlap=20)
    bulk.add_documents(docs)
    assert bulk.size == one.size and np.allclose(bulk.vectors, one.vectors)
    assert bulk.docs["a"]["n_chunks"] == one.docs["a"]["n_chunks"]


def test_concurrent_searches_during_uploads(index):
    """Copy-on-write index: readers never see a half-written state while documents are added and deleted."""
    import threading
    errors, stop = [], threading.Event()

    def reader():
        while not stop.is_set():
            try:
                for h in index.search("refund shipping warranty", k=5):
                    assert h.chunk.text
            except Exception as e:  # pragma: no cover - would be the bug
                errors.append(e)
                return

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for i in range(40):
        index.add_document(f"extra{i}.txt", f"Extra document {i} about refunds and shipping. " * 20)
        if i % 3 == 0:
            index.delete_document(f"extra{i}.txt")
    stop.set()
    for t in threads:
        t.join()
    assert not errors and len(index.vectors) == index.size == len(index.bm25.doc_len)
