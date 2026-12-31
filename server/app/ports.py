from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


class StoreUnavailable(Exception):
    """The database cannot be reached; the API answers 503."""


@dataclass(frozen=True)
class NewDocument:
    hash: str
    text: str
    chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class NewChunk:
    chunk_id: int
    content: str
    start: int
    end: int
    embedding: list[float]


@dataclass(frozen=True)
class StoredChunk:
    id: int  # row id; chunk_id is the 1-based position in the document
    chunk_id: int
    content: str
    start: int
    end: int
    embedding: list[float]


@dataclass(frozen=True)
class StoredDocument:
    id: int
    hash: str
    text: str
    chunk_size: int
    chunk_overlap: int
    created_at: datetime
    chunks: list[StoredChunk]


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    content: str
    similarity: float  # 1 - cosine distance, unrounded


@dataclass(frozen=True)
class StoreStats:
    connected: bool
    total_chunks: int
    pgvector_version: str | None
    table_size: str | None


class Embedder(Protocol):
    name: str
    dimensions: int

    def ready(self) -> bool: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...  # unit-length vectors


class Store(Protocol):
    def ping(self) -> bool: ...
    def find_document(self, doc_hash: str) -> StoredDocument | None: ...
    def current_document(self) -> StoredDocument | None: ...
    def replace_document(self, doc: NewDocument, chunks: list[NewChunk]) -> tuple[StoredDocument, int]: ...  # (stored, rows replaced)
    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]: ...  # best first
    def count_chunks(self) -> int: ...
    def stats(self) -> StoreStats: ...
    def reset(self) -> int: ...  # chunk rows deleted


class Answerer(Protocol):
    model: str

    def answer(self, query: str, chunks: list[tuple[int, str]]) -> str: ...  # (chunk_id, text)
