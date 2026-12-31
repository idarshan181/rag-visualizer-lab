from fastapi.testclient import TestClient

from app.api import create_app
from app.chunker import chunk_text
from app.fakes import FakeEmbedder, MemoryStore
from app.ports import StoreStats, StoreUnavailable
from app.service import RagService

TEXT = " ".join([
    "Retrieval augmented generation looks up passages before a model answers a question.",
    "Chunks overlap so a sentence on a border still appears whole in one of the pieces.",
    "Embeddings turn text into three hundred eighty four numbers that capture meaning.",
    "Postgres with pgvector stores every vector and finds the nearest ones by distance.",
])
LOADING = "The embedding model is still loading. Try again in a few seconds."


def client(tmp_path, ready=True, service=None, **kw):
    (tmp_path / "index.html").write_text("<h1>viz</h1>")
    (tmp_path / "style.css").write_text("body{}")
    svc = service or RagService(FakeEmbedder(ready), MemoryStore())
    return TestClient(create_app(svc, tmp_path), **kw)


def process(c, **body):
    return c.post("/api/process", json={"text": TEXT, "chunk_size": 100, "chunk_overlap": 20, **body})


def test_34_health(tmp_path):
    r = client(tmp_path).get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"model_loaded": True, "model": {"name": "BAAI/bge-small-en-v1.5", "dimensions": 384},
                        "database": True, "answer": {"enabled": False, "model": None}}


def test_34_process_defaults_and_shape(tmp_path):
    r = client(tmp_path).post("/api/process", json={"text": TEXT * 3})
    b = r.json()
    assert r.status_code == 200 and b["duplicate"] is False
    assert (b["document"]["chunk_size"], b["document"]["chunk_overlap"]) == (300, 50)
    assert set(b) == {"duplicate", "replaced_rows", "document", "chunks", "timings_ms", "projection"}
    assert set(b["chunks"][0]) == {"id", "chunk_id", "text", "start", "end", "char_count", "embedding"}
    assert set(b["document"]) == {"id", "hash", "text", "chunk_size", "chunk_overlap", "created_at"}
    assert set(b["timings_ms"]) == {"chunking", "embedding", "storage"}
    assert set(b["projection"]) == {"available", "points", "explained_variance"}
    assert set(b["projection"]["points"][0]) == {"chunk_id", "x", "y"}
    assert len(b["chunks"][0]["embedding"]) == 384


def test_34_search_document_stats_reset(tmp_path):
    c = client(tmp_path)
    assert c.get("/api/document").status_code == 204 and c.get("/api/document").content == b""
    assert c.get("/api/stats").json()["total_chunks"] == 0
    p = process(c).json()
    s = c.post("/api/search", json={"query": "vectors", "top_k": 2})
    assert s.status_code == 200 and len(s.json()["results"]) == 2 and "LIMIT 2;" in s.json()["sql"]
    sb = s.json()
    assert set(sb) == {"query", "query_embedding", "results", "searched_rows", "sql", "timings_ms", "projection"}
    assert set(sb["results"][0]) == {"rank", "chunk_id", "text", "similarity"}
    assert set(sb["timings_ms"]) == {"query_embedding", "vector_search"}
    assert set(sb["projection"]) == {"available", "points", "explained_variance", "query_point"}
    assert set(sb["projection"]["query_point"]) == {"x", "y"}
    assert len(c.post("/api/search", json={"query": "vectors"}).json()["results"]) == 3  # top_k defaults to 3
    d = c.get("/api/document")
    assert d.status_code == 200 and set(d.json()) == {"document", "chunks", "projection"}
    assert d.json()["chunks"] == p["chunks"]
    st = c.get("/api/stats").json()
    assert set(st) == {"connected", "total_chunks", "dimensions", "pgvector_version", "table_size"}
    assert st["connected"] is True and st["dimensions"] == 384 and st["total_chunks"] == len(p["chunks"])
    r = c.delete("/api/reset")
    assert (r.status_code, r.json()) == (200, {"deleted_rows": len(p["chunks"])})
    assert c.get("/api/document").status_code == 204


def test_34_error_rows(tmp_path):
    c = client(tmp_path)
    big = c.post("/api/process", json={"text": "ab " * 20000, "chunk_size": 100, "chunk_overlap": 0})
    n = len(chunk_text(("ab " * 20000).strip(), 100, 0))
    cases = [
        (c.post("/api/process", json={"text": "  "}), 400, "Document is empty. Paste some text first."),
        (c.post("/api/process", json={"text": "a" * 60001}), 400,
         "Document is too long: 60,001 characters. The limit is 60,000."),
        (c.post("/api/process", json={"text": TEXT, "chunk_size": 10}), 400, "Chunk size must be between 50 and 2000."),
        (c.post("/api/process", json={"text": TEXT, "chunk_overlap": 1001}), 400,
         "Chunk overlap must be between 0 and 1000."),
        (c.post("/api/process", json={"text": TEXT, "chunk_size": 100, "chunk_overlap": 100}), 400,
         "Chunk overlap must be smaller than chunk size."),
        (big, 400, f"This document makes {n} chunks. The limit is 400. Use a larger chunk size."),
        (c.post("/api/search", json={"query": "x"}), 409, "The vector database is empty. Process a document first."),
    ]
    process(c)
    cases += [
        (c.post("/api/search", json={"query": " "}), 400, "Question is empty. Type a question first."),
        (c.post("/api/search", json={"query": "q" * 1001}), 400,
         "Question is too long: 1,001 characters. The limit is 1,000."),
        (c.post("/api/search", json={"query": "x", "top_k": 11}), 400, "Top K must be between 1 and 10."),
    ]
    for r, status, msg in cases:
        assert r.status_code == status and list(r.json()) == ["error"]
        assert r.json()["error"] == msg


def test_34_model_loading_is_503(tmp_path):
    c = client(tmp_path, ready=False)
    r = process(c)
    assert (r.status_code, r.json()) == (503, {"error": LOADING})
    # Search checks the empty store first, so seed a document through a ready service sharing the store.
    store = MemoryStore()
    RagService(FakeEmbedder(), store).process(TEXT, 100, 20)
    c2 = client(tmp_path, service=RagService(FakeEmbedder(ready=False), store))
    r = c2.post("/api/search", json={"query": "x"})
    assert (r.status_code, r.json()) == (503, {"error": LOADING})


def test_35_invalid_body_is_400(tmp_path):
    c = client(tmp_path)
    for r in (c.post("/api/process", json={}), c.post("/api/process", json={"text": 5}),
              c.post("/api/process", json={"text": "x", "chunk_size": "big"}),
              c.post("/api/search", json={"query": "x", "top_k": "many"}),
              c.post("/api/process", content="{not json", headers={"content-type": "application/json"})):
        assert r.status_code == 400 and r.json()["error"].startswith("Request body is not valid: ")
    assert c.post("/api/process", json={}).json()["error"] == "Request body is not valid: text: Field required"
    bad = c.post("/api/process", content="{not json", headers={"content-type": "application/json"})
    assert bad.json() == {"error": "Request body is not valid: body: not valid JSON"}


def test_35_framework_errors_use_error_key(tmp_path):
    c = client(tmp_path)
    r = c.get("/api/nope")
    assert (r.status_code, r.json()) == (404, {"error": "No such route: GET /api/nope."})
    r = c.post("/api/health")
    assert r.status_code == 405 and list(r.json()) == ["error"]
    r = c.post("/api/process", content=b"\xff\xfe", headers={"content-type": "application/json"})
    assert r.status_code == 400 and list(r.json()) == ["error"]
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_35_unexpected_exception_is_generic_500(tmp_path):
    class Boom:
        def health(self):
            raise RuntimeError("secret detail")

    r = client(tmp_path, service=Boom(), raise_server_exceptions=False).get("/api/health")
    assert r.status_code == 500
    assert r.json() == {"error": "Something went wrong on the server. Check the app logs."}


def test_36_serves_index_and_api_wins(tmp_path):
    c = client(tmp_path)
    assert c.get("/").text == "<h1>viz</h1>"
    css = c.get("/style.css")
    assert css.status_code == 200 and css.headers["content-type"].startswith("text/css")
    assert c.get("/api/health").status_code == 200


class DownStore:
    """A store whose database is unreachable: data calls raise, ping and stats degrade."""

    def __getattr__(self, name):
        def fail(*a, **k):
            raise StoreUnavailable()
        return fail

    def ping(self):
        return False

    def stats(self):
        return StoreStats(False, 0, None, None)


def test_34_database_down_is_503_on_data_routes_and_200_on_health_and_stats(tmp_path):
    c = client(tmp_path, service=RagService(FakeEmbedder(), DownStore()))
    msg = {"error": "The database is not reachable. Start Postgres and try again."}
    for r in (c.post("/api/process", json={"text": TEXT}), c.post("/api/search", json={"query": "x"}),
              c.get("/api/document"), c.delete("/api/reset")):
        assert (r.status_code, r.json()) == (503, msg)
    h = c.get("/api/health")
    assert h.status_code == 200 and h.json()["database"] is False
    s = c.get("/api/stats")
    assert s.status_code == 200 and s.json() == {"connected": False, "total_chunks": 0, "dimensions": 384,
                                                 "pgvector_version": None, "table_size": None}


def test_34_answer_route_and_health(tmp_path):
    from app.fakes import FakeAnswerer

    c = client(tmp_path, service=RagService(FakeEmbedder(), MemoryStore(), answerer=FakeAnswerer(), max_calls=1))
    assert c.get("/api/health").json()["answer"] == {"enabled": True, "model": "fake"}
    process(c)
    r = c.post("/api/answer", json={"query": "What?", "chunk_ids": [2, 1]})
    assert r.status_code == 200 and set(r.json()) == {"answer", "cited"} and r.json()["cited"] == [2, 1]
    r = c.post("/api/answer", json={"query": "What?", "chunk_ids": [1]})
    assert (r.status_code, r.json()) == (429, {"error": "Answer limit reached for this run (MAX_CALLS=1). "
                                                         "Restart the app to reset it."})
    assert c.post("/api/answer", json={"query": "What?", "chunk_ids": [99]}).json() == {
        "error": "Chunk 99 is not in the stored document."}
    assert c.post("/api/answer", json={"query": "x"}).json()["error"].startswith("Request body is not valid: chunk_ids")


def test_34_answer_off_is_404(tmp_path):
    c = client(tmp_path)
    r = c.post("/api/answer", json={"query": "x", "chunk_ids": [1]})
    assert (r.status_code, r.json()) == (404, {"error": "Answer generation is off. Set ANTHROPIC_API_KEY in .env and restart."})


def test_34_answer_remaining_error_rows(tmp_path):
    class Boom:
        model = "boom"

        def answer(self, query, chunks):
            raise RuntimeError("down")

    c = client(tmp_path, service=RagService(FakeEmbedder(), MemoryStore(), answerer=Boom()))
    process(c)
    for body, status, msg in [
        ({"query": " ", "chunk_ids": [1]}, 400, "Question is empty. Type a question first."),
        ({"query": "x", "chunk_ids": []}, 400, "Pick at least one chunk to answer from."),
        ({"query": "x", "chunk_ids": [1]}, 502, "The answer model did not respond. Try again."),
    ]:
        r = c.post("/api/answer", json=body)
        assert (r.status_code, r.json()) == (status, {"error": msg})
