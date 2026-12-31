import hashlib
import logging
import re
import threading
import time
from dataclasses import asdict

from app.chunker import chunk_text
from app.ports import Answerer, Embedder, NewChunk, NewDocument, Store, StoredDocument
from app.projection import fit, project

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# The brief's caps: they bound embedding cost and the size of the page's response.
MAX_TEXT, MAX_CHUNKS, MAX_QUERY = 60_000, 400, 1_000
EMPTY = "The vector database is empty. Process a document first."
LOADING = "The embedding model is still loading. Try again in a few seconds."


class ServiceError(Exception):
    """A user-facing failure: the API sends `message` as {"error": ...} with HTTP `status`."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _r6(values) -> list[float]:
    return [round(float(v), 6) for v in values]


class RagService:
    def __init__(self, embedder: Embedder, store: Store, clock=time.perf_counter,
                 answerer: Answerer | None = None, max_calls: int = 20):
        self.embedder, self.store, self.clock = embedder, store, clock
        self.answerer, self.max_calls, self._calls = answerer, max_calls, 0
        self._calls_lock = threading.Lock()
        self._lock = threading.Lock()  # process and reset must not interleave
        self._cache: tuple[int, object, list[dict]] | None = None  # (document id, basis, points)

    def _ms(self, start: float) -> float:
        return round((self.clock() - start) * 1000, 1)

    def _projection(self, doc: StoredDocument, query_vec=None) -> dict:
        # Caller holds the lock. One fit per document: refit whenever the stored id differs from the cached one.
        if self._cache is None or self._cache[0] != doc.id:
            vecs = [c.embedding for c in doc.chunks]
            basis = fit(vecs)
            pts = [{"chunk_id": c.chunk_id, "x": round(x, 6), "y": round(y, 6)}
                   for c, (x, y) in zip(doc.chunks, project(basis, vecs))] if basis else []
            self._cache = (doc.id, basis, pts)
        _, basis, pts = self._cache
        if basis is None:
            return {"available": False, "reason": "PCA needs at least 3 chunks to draw a 2D map."}
        out = {"available": True, "points": pts, "explained_variance": [round(e, 6) for e in basis.explained_variance]}
        if query_vec is not None:  # same basis as the chunks, so the question lands on the same map
            (x, y), = project(basis, [query_vec])
            out["query_point"] = {"x": round(x, 6), "y": round(y, 6)}
        return out

    @staticmethod
    def _document(doc: StoredDocument) -> dict:
        return {"id": doc.id, "hash": doc.hash, "text": doc.text, "chunk_size": doc.chunk_size,
                "chunk_overlap": doc.chunk_overlap, "created_at": doc.created_at.isoformat()}

    @staticmethod
    def _chunks(doc: StoredDocument) -> list[dict]:
        return [{"id": c.id, "chunk_id": c.chunk_id, "text": c.content, "start": c.start, "end": c.end,
                 "char_count": len(c.content), "embedding": _r6(c.embedding)} for c in doc.chunks]

    def process(self, text: str, size: int, overlap: int) -> dict:
        if not 50 <= size <= 2000:
            raise ServiceError(400, "Chunk size must be between 50 and 2000.")
        if not 0 <= overlap <= 1000:
            raise ServiceError(400, "Chunk overlap must be between 0 and 1000.")
        if overlap >= size:
            raise ServiceError(400, "Chunk overlap must be smaller than chunk size.")
        text = text.strip()  # offsets index this stripped text, which is what gets stored
        if not text:
            raise ServiceError(400, "Document is empty. Paste some text first.")
        if len(text) > MAX_TEXT:
            raise ServiceError(400, f"Document is too long: {len(text):,} characters. The limit is {MAX_TEXT:,}.")
        # The model name is in the hash: another model makes other vectors for the same text.
        doc_hash = hashlib.sha256(f"{self.embedder.name}|{size}|{overlap}|{text}".encode()).hexdigest()
        with self._lock:
            t = self.clock()
            found = self.store.find_document(doc_hash)
            if found:
                return {"duplicate": True, "replaced_rows": 0, "document": self._document(found),
                        "chunks": self._chunks(found),
                        "timings_ms": {"chunking": 0, "embedding": 0, "storage": self._ms(t)},
                        "projection": self._projection(found)}
            if not self.embedder.ready():
                raise ServiceError(503, LOADING)
            t = self.clock()
            pieces = chunk_text(text, size, overlap)
            chunking = self._ms(t)
            if len(pieces) > MAX_CHUNKS:  # checked before embedding so nothing stored changes
                raise ServiceError(400, f"This document makes {len(pieces)} chunks. The limit is {MAX_CHUNKS}. "
                                        "Use a larger chunk size.")
            t = self.clock()
            vectors = self.embedder.embed([p.text for p in pieces])
            embedding = self._ms(t)
            t = self.clock()
            stored, replaced = self.store.replace_document(
                NewDocument(doc_hash, text, size, overlap),
                [NewChunk(p.chunk_id, p.text, p.start, p.end, v) for p, v in zip(pieces, vectors)])
            storage = self._ms(t)
            return {"duplicate": False, "replaced_rows": replaced, "document": self._document(stored),
                    "chunks": self._chunks(stored),
                    "timings_ms": {"chunking": chunking, "embedding": embedding, "storage": storage},
                    "projection": self._projection(stored)}

    def search(self, query: str, top_k: int) -> dict:
        query = query.strip()
        if not query:
            raise ServiceError(400, "Question is empty. Type a question first.")
        if len(query) > MAX_QUERY:
            raise ServiceError(400, f"Question is too long: {len(query):,} characters. The limit is {MAX_QUERY:,}.")
        if not 1 <= top_k <= 10:
            raise ServiceError(400, "Top K must be between 1 and 10.")
        rows = self.store.count_chunks()
        if rows == 0:
            raise ServiceError(409, EMPTY)
        if not self.embedder.ready():
            raise ServiceError(503, LOADING)
        t = self.clock()
        # Prefix is added here, not in the embedder: the model expects it on questions only.
        (vec,) = self.embedder.embed([QUERY_PREFIX + query])
        embedding = self._ms(t)
        # Search, read and map run under the lock so a concurrent process or reset cannot mix two documents.
        with self._lock:
            t = self.clock()
            hits = self.store.search(vec, top_k)
            search = self._ms(t)
            doc = self.store.current_document()
            if doc is None:  # reset landed while the question was being embedded
                raise ServiceError(409, EMPTY)
            projection = self._projection(doc, vec)
        return {
            "query": query, "query_embedding": _r6(vec),
            "results": [{"rank": i, "chunk_id": h.chunk_id, "text": h.content, "similarity": round(h.similarity, 4)}
                        for i, h in enumerate(hits, 1)],
            "searched_rows": len(doc.chunks),
            "sql": ("SELECT id, chunk_id, content, 1 - (embedding <=> $1) AS similarity "
                    f"FROM chunks ORDER BY embedding <=> $1 LIMIT {top_k};"),
            "timings_ms": {"query_embedding": embedding, "vector_search": search},
            "projection": projection,
        }

    def document(self) -> dict | None:
        with self._lock:
            doc = self.store.current_document()
            if doc is None:
                return None
            return {"document": self._document(doc), "chunks": self._chunks(doc), "projection": self._projection(doc)}

    def answer(self, query: str, chunk_ids: list[int]) -> dict:
        if self.answerer is None:
            raise ServiceError(404, "Answer generation is off. Set ANTHROPIC_API_KEY in .env and restart.")
        query = query.strip()
        if not query:
            raise ServiceError(400, "Question is empty. Type a question first.")
        if len(query) > MAX_QUERY:  # the question is sent to a paid model
            raise ServiceError(400, f"Question is too long: {len(query):,} characters. The limit is {MAX_QUERY:,}.")
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            raise ServiceError(400, "Pick at least one chunk to answer from.")
        if len(ids) > 10:
            raise ServiceError(400, "Pick at most 10 chunks to answer from.")
        doc = self.store.current_document()
        if doc is None:
            raise ServiceError(409, EMPTY)
        by_id = {c.chunk_id: c.content for c in doc.chunks}
        for i in ids:
            if i not in by_id:
                raise ServiceError(400, f"Chunk {i} is not in the stored document.")
        with self._calls_lock:  # counted before the call: a failed call still costs money
            if self._calls >= self.max_calls:
                raise ServiceError(429, f"Answer limit reached for this run (MAX_CALLS={self.max_calls}). "
                                        "Restart the app to reset it.")
            self._calls += 1
        try:
            text = self.answerer.answer(query, [(i, by_id[i]) for i in ids])
        except Exception as e:
            logging.getLogger(__name__).exception("Answer model call failed")
            raise ServiceError(502, "The answer model did not respond. Try again.") from e
        cited = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", text) if int(n) in ids))
        return {"answer": text, "cited": cited}

    def stats(self) -> dict:
        return {**asdict(self.store.stats()), "dimensions": self.embedder.dimensions}

    def reset(self) -> dict:
        with self._lock:
            self._cache = None
            return {"deleted_rows": self.store.reset()}

    def health(self) -> dict:
        return {"model_loaded": self.embedder.ready(),
                "model": {"name": self.embedder.name, "dimensions": self.embedder.dimensions},
                "database": self.store.ping(),
                "answer": {"enabled": self.answerer is not None, "model": self.answerer.model if self.answerer else None}}
