import hashlib
import threading

import pytest

from app import service as service_module
from app.fakes import FakeEmbedder, MemoryStore
from app.service import RagService, ServiceError

PARAS = [
    "Retrieval augmented generation looks up passages before a model answers a question.",
    "Chunks overlap so a sentence on a border still appears whole in one of the pieces.",
    "Embeddings turn text into three hundred eighty four numbers that capture meaning.",
    "Postgres with pgvector stores every vector and finds the nearest ones by distance.",
    "A two dimensional map keeps only the two directions where the vectors spread most.",
]
TEXT = " ".join(PARAS)
PREFIX = "Represent this sentence for searching relevant passages: "


class Tick:
    """Clock that advances 2 ms per call."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.002
        return self.t


def make(ready=True, clock=None):
    emb, store = FakeEmbedder(ready), MemoryStore()
    return RagService(emb, store, clock=clock or Tick()), emb, store


def err(fn, *a, **k):
    with pytest.raises(ServiceError) as e:
        fn(*a, **k)
    return e.value


def test_12_service_reports_projection_unavailable_under_three_chunks():
    svc, _, _ = make()
    r = svc.process("short text here", 300, 50)  # one chunk
    assert r["projection"]["available"] is False
    assert r["projection"]["reason"].startswith("PCA needs at least 3 chunks")


def test_18_duplicate_skips_embedding_and_reuses_rows():
    svc, emb, _ = make()
    a = svc.process(TEXT, 100, 20)
    calls = emb.calls
    b = svc.process(TEXT, 100, 20)
    assert (a["duplicate"], b["duplicate"], b["replaced_rows"]) == (False, True, 0)
    assert emb.calls == calls
    assert b["chunks"] == a["chunks"] and b["timings_ms"]["chunking"] == b["timings_ms"]["embedding"] == 0


def test_19_hash_and_changed_settings_are_not_duplicates():
    svc, _, _ = make()
    a = svc.process(TEXT, 300, 50)
    assert a["document"]["hash"] == hashlib.sha256(f"BAAI/bge-small-en-v1.5|300|50|{TEXT}".encode()).hexdigest()
    n = len(a["chunks"])
    for text, size, ov in [(TEXT, 301, 50), (TEXT, 301, 51), (TEXT + " more", 301, 51)]:
        b = svc.process(text, size, ov)
        assert b["duplicate"] is False and b["replaced_rows"] == n
        n = len(b["chunks"])


def test_20_one_active_document():
    svc, _, store = make()
    svc.process(TEXT, 100, 20)
    b = svc.process("Completely different words about bananas and boats. " * 5, 100, 20)
    assert store.count_chunks() == len(b["chunks"])
    assert svc.document()["document"]["id"] == b["document"]["id"]


def test_21_limits():
    svc, emb, store = make()
    e = err(svc.process, "  \n ", 300, 50)
    assert (e.status, e.message) == (400, "Document is empty. Paste some text first.")
    e = err(svc.process, "a" * 60001, 300, 50)
    assert (e.status, e.message) == (400, "Document is too long: 60,001 characters. The limit is 60,000.")
    assert svc.process("a" * 60000, 300, 50)["duplicate"] is False
    before = svc.document()["document"]["id"]
    calls = emb.calls
    e = err(svc.process, "ab " * 19999 + "abc", 100, 0)  # exactly 60,000 characters
    assert emb.calls == calls  # limit is checked before embedding
    assert e.status == 400 and e.message.endswith("The limit is 400. Use a larger chunk size.")
    assert e.message.startswith("This document makes ") and svc.document()["document"]["id"] == before
    assert store.count_chunks() > 0


@pytest.mark.parametrize("size,ov,msg", [
    (49, 0, "Chunk size must be between 50 and 2000."),
    (2001, 0, "Chunk size must be between 50 and 2000."),
    (300, -1, "Chunk overlap must be between 0 and 1000."),
    (2000, 1001, "Chunk overlap must be between 0 and 1000."),
    (100, 100, "Chunk overlap must be smaller than chunk size."),
])
def test_21_setting_ranges(size, ov, msg):
    e = err(make()[0].process, TEXT, size, ov)
    assert (e.status, e.message) == (400, msg)


def test_22_search_ranks_copied_chunk_first():
    svc, emb, _ = make()
    p = svc.process(TEXT, 100, 20)
    target = p["chunks"][1]
    r = svc.search(target["text"], 4)
    assert r["results"][0]["chunk_id"] == target["chunk_id"] == 2 and r["query"] == target["text"]
    assert [x["rank"] for x in r["results"]] == [1, 2, 3, 4]
    sims = [x["similarity"] for x in r["results"]]
    assert sims == sorted(sims, reverse=True) and all(round(s, 4) == s for s in sims)
    assert r["searched_rows"] == len(p["chunks"]) and len(r["query_embedding"]) == 384
    assert emb.texts[-1] == PREFIX + target["text"]


def test_22_embeddings_rounded_to_six_decimals():
    svc, _, _ = make()
    for v in svc.process(TEXT, 100, 20)["chunks"][0]["embedding"]:
        assert round(v, 6) == v


@pytest.mark.parametrize("q,k,status,msg", [
    ("  ", 3, 400, "Question is empty. Type a question first."),
    ("q" * 1001, 3, 400, "Question is too long: 1,001 characters. The limit is 1,000."),
    ("ok", 0, 400, "Top K must be between 1 and 10."),
    ("ok", 11, 400, "Top K must be between 1 and 10."),
])
def test_23_search_validation(q, k, status, msg):
    svc, _, _ = make()
    svc.process(TEXT, 100, 20)
    e = err(svc.search, q, k)
    assert (e.status, e.message) == (status, msg)


def test_23_search_on_empty_store():
    e = err(make()[0].search, "anything", 3)
    assert (e.status, e.message) == (409, "The vector database is empty. Process a document first.")


def test_24_sql_has_real_limit():
    svc, _, _ = make()
    svc.process(TEXT, 100, 20)
    assert svc.search("vectors", 5)["sql"] == (
        "SELECT id, chunk_id, content, 1 - (embedding <=> $1) AS similarity "
        "FROM chunks ORDER BY embedding <=> $1 LIMIT 5;")


def test_25_projection_cache(monkeypatch):
    fits = []
    real = service_module.fit
    monkeypatch.setattr(service_module, "fit", lambda v: fits.append(1) or real(v))
    svc, _, _ = make()
    p = svc.process(TEXT, 100, 20)
    assert p["projection"]["available"] and len(p["projection"]["points"]) == len(p["chunks"])
    s = svc.search("vectors", 3)
    svc.search("map", 3)
    assert len(fits) == 1 and set(s["projection"]["query_point"]) == {"x", "y"}
    svc.process(TEXT + " extra words appended here", 100, 20)
    assert len(fits) == 2


def test_25_two_chunk_document_unavailable_in_process_and_search():
    svc, _, _ = make()
    p = svc.process("x" * 150, 100, 20)
    assert len(p["chunks"]) == 2 and p["projection"]["available"] is False
    s = svc.search("x", 3)
    assert s["projection"]["available"] is False and "query_point" not in s["projection"]


def test_26_embedder_not_ready():
    svc, emb, store = make(ready=False)
    e = err(svc.process, TEXT, 100, 20)
    assert (e.status, e.message) == (503, "The embedding model is still loading. Try again in a few seconds.")
    ready = FakeEmbedder()
    svc2 = RagService(ready, store)
    svc2.process(TEXT, 100, 20)
    svc3 = RagService(emb, store)
    assert svc3.process(TEXT, 100, 20)["duplicate"] is True
    e = err(svc3.search, "vectors", 3)
    assert (e.status, e.message) == (503, "The embedding model is still loading. Try again in a few seconds.")
    assert svc3.health()["model_loaded"] is False


def test_27_reset():
    svc, _, _ = make()
    n = len(svc.process(TEXT, 100, 20)["chunks"])
    assert svc.reset() == {"deleted_rows": n}
    assert svc.document() is None
    assert svc.stats()["total_chunks"] == 0
    assert svc._cache is None  # the old map must not outlive the document


def test_28_timings_from_injected_clock():
    svc, _, _ = make()
    assert svc.process(TEXT, 100, 20)["timings_ms"] == {"chunking": 2.0, "embedding": 2.0, "storage": 2.0}
    assert svc.search("vectors", 3)["timings_ms"] == {"query_embedding": 2.0, "vector_search": 2.0}


def test_health_stats_document_shapes():
    svc, _, _ = make()
    assert svc.health() == {"model_loaded": True, "model": {"name": "BAAI/bge-small-en-v1.5", "dimensions": 384},
                            "database": True, "answer": {"enabled": False, "model": None}}
    assert svc.document() is None
    p = svc.process(TEXT, 100, 20)
    assert svc.stats()["dimensions"] == 384 and svc.stats()["total_chunks"] == len(p["chunks"])
    d = svc.document()
    assert d["chunks"] == p["chunks"] and d["projection"] == p["projection"]
    assert set(d["document"]) == {"id", "hash", "text", "chunk_size", "chunk_overlap", "created_at"}
    c = p["chunks"][0]
    assert set(c) == {"id", "chunk_id", "text", "start", "end", "char_count", "embedding"}
    assert p["document"]["text"][c["start"]:c["end"]] == c["text"]


def test_22_document_chunks_embedded_without_query_prefix():
    svc, emb, _ = make()
    p = svc.process(TEXT, 100, 20)
    assert emb.texts == [c["text"] for c in p["chunks"]]


def test_search_after_reset_during_embedding_is_empty_error():
    svc, emb, _ = make()
    svc.process(TEXT, 100, 20)
    real = emb.embed
    emb.embed = lambda texts: (svc.reset(), real(texts))[1]  # reset lands while the question is embedded
    e = err(svc.search, "vectors", 3)
    assert (e.status, e.message) == (409, "The vector database is empty. Process a document first.")


def test_document_read_does_not_cache_a_stale_map_over_a_newer_document():
    svc, _, store = make()
    svc.process(TEXT, 100, 20)
    other = "Bananas and boats drift along quiet rivers while herons watch. " * 12
    real, threads = store.current_document, []

    def hook():
        doc = real()
        if not threads:  # a new document is processed right after this read
            threads.append(threading.Thread(target=svc.process, args=(other, 100, 20)))
            threads[0].start()
            threads[0].join(0.3)
        return doc

    store.current_document = hook
    svc._cache = None
    svc.document()
    threads[0].join()
    store.current_document = real
    n = len(store.current_document().chunks)
    assert len(svc.search("vectors", 3)["projection"]["points"]) == n
