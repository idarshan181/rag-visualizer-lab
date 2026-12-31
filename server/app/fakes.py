import hashlib
import re
from datetime import datetime, timezone

import numpy as np

from app.ports import NewChunk, NewDocument, SearchHit, StoredChunk, StoredDocument, StoreStats


class FakeEmbedder:
    name = "BAAI/bge-small-en-v1.5"
    dimensions = 384

    def __init__(self, ready: bool = True):
        self._ready = ready
        self.calls = 0  # lets tests prove a duplicate made no embedding call
        self.texts: list[str] = []  # lets tests see the exact strings (query prefix)

    def ready(self) -> bool:
        return self._ready

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.texts.extend(texts)
        out = []
        for t in texts:
            v = np.zeros(self.dimensions)
            for w in re.findall(r"\w+", t.lower()):
                # md5, not hash(): Python's str hash changes between runs.
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dimensions] += 1
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())  # unit length, like the real model
        return out


class MemoryStore:
    def __init__(self):
        self._doc: StoredDocument | None = None
        self._next_doc = 1
        self._next_row = 1

    def ping(self) -> bool:
        return True

    def find_document(self, doc_hash: str) -> StoredDocument | None:
        return self._doc if self._doc and self._doc.hash == doc_hash else None

    def current_document(self) -> StoredDocument | None:
        return self._doc

    def replace_document(self, doc: NewDocument, chunks: list[NewChunk]) -> tuple[StoredDocument, int]:
        replaced = self.count_chunks()
        rows = []
        for c in chunks:
            rows.append(StoredChunk(self._next_row, c.chunk_id, c.content, c.start, c.end, c.embedding))
            self._next_row += 1
        self._doc = StoredDocument(self._next_doc, doc.hash, doc.text, doc.chunk_size, doc.chunk_overlap,
                                   datetime.now(timezone.utc), rows)
        self._next_doc += 1
        return self._doc, replaced

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        if not self._doc:
            return []
        q = np.asarray(query_embedding)
        m = np.asarray([c.embedding for c in self._doc.chunks])
        norms = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
        sims = np.divide(m @ q, norms, out=np.zeros(len(m)), where=norms > 0)  # cosine; 0 for a zero vector
        order = np.argsort(-sims, kind="stable")[:top_k]  # stable: ties keep chunk order
        return [SearchHit(self._doc.chunks[i].chunk_id, self._doc.chunks[i].content, float(sims[i])) for i in order]

    def count_chunks(self) -> int:
        return len(self._doc.chunks) if self._doc else 0

    def stats(self) -> StoreStats:
        return StoreStats(True, self.count_chunks(), None, None)

    def reset(self) -> int:
        n = self.count_chunks()
        self._doc = None
        return n


class FakeAnswerer:
    model = "fake"

    def answer(self, query: str, chunks: list[tuple[int, str]]) -> str:
        # Offline stand-in: quote the first sentence of each chunk, tagged with its [n].
        first = lambda t: re.split(r"(?<=[.!?])\s", t.strip())[0]
        return " ".join(f"{first(text)} [{cid}]" for cid, text in chunks)
