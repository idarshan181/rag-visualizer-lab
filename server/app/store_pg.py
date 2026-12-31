import threading
from contextlib import contextmanager
from dataclasses import asdict

import numpy as np
from pgvector.psycopg import register_vector
from psycopg import OperationalError, connect
from psycopg_pool import ConnectionPool, PoolTimeout

from app.ports import NewChunk, NewDocument, SearchHit, StoredChunk, StoredDocument, StoreStats, StoreUnavailable

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
  id serial PRIMARY KEY, hash text UNIQUE NOT NULL, text text NOT NULL,
  chunk_size int NOT NULL, chunk_overlap int NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS chunks (
  id serial PRIMARY KEY, document_id int NOT NULL REFERENCES documents ON DELETE CASCADE,
  chunk_id int NOT NULL, content text NOT NULL, start_char int NOT NULL, end_char int NOT NULL,
  embedding vector(384) NOT NULL);
"""
DOC_COLUMNS = "id, hash, text, chunk_size, chunk_overlap, created_at"


class PgStore:
    def __init__(self, dsn: str):
        self._dsn = dsn
        self._pool: ConnectionPool | None = None
        self._lock = threading.Lock()

    def _db(self) -> ConnectionPool:
        # Lazy connect: the app may start before Postgres is ready, and it recovers once Postgres answers.
        # The extension must exist before register_vector runs, so the schema comes first and the pool second.
        with self._lock:
            if self._pool is None:
                with connect(self._dsn, autocommit=True, connect_timeout=1) as conn:
                    conn.execute(SCHEMA)
                pool = ConnectionPool(self._dsn, min_size=1, max_size=4, timeout=2, configure=register_vector,
                                      check=ConnectionPool.check_connection, open=False)
                pool.open()
                self._pool = pool
            return self._pool

    @contextmanager
    def _conn(self, timeout: float | None = None):
        # The one place where "database down" becomes StoreUnavailable (lazy connect, pool wait, dropped connection).
        try:
            with self._db().connection(timeout=timeout) as conn:
                yield conn
        except (OperationalError, PoolTimeout) as e:
            raise StoreUnavailable() from e

    def close(self) -> None:
        if self._pool:
            self._pool.close()

    @staticmethod
    def _with_chunks(cur, row) -> StoredDocument:
        cur.execute("SELECT id, chunk_id, content, start_char, end_char, embedding FROM chunks "
                    "WHERE document_id = %s ORDER BY chunk_id", (row[0],))
        chunks = [StoredChunk(i, cid, text, s, e, v.to_list()) for i, cid, text, s, e, v in cur.fetchall()]
        return StoredDocument(*row, chunks)

    def ping(self) -> bool:
        try:
            with self._conn(timeout=1) as conn:  # short wait: health checks must answer fast
                conn.execute("SELECT 1")
            return True
        except StoreUnavailable:
            return False

    def find_document(self, doc_hash: str) -> StoredDocument | None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT {DOC_COLUMNS} FROM documents WHERE hash = %s", (doc_hash,))
            row = cur.fetchone()
            return self._with_chunks(cur, row) if row else None

    def current_document(self) -> StoredDocument | None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT {DOC_COLUMNS} FROM documents ORDER BY id DESC LIMIT 1")
            row = cur.fetchone()
            return self._with_chunks(cur, row) if row else None

    def replace_document(self, doc: NewDocument, chunks: list[NewChunk]) -> tuple[StoredDocument, int]:
        # One transaction (the connection block commits at exit): a failure leaves the old document in place.
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM chunks")
            replaced = cur.fetchone()[0]
            cur.execute("DELETE FROM documents")  # chunks go with it (ON DELETE CASCADE)
            cur.execute("INSERT INTO documents (hash, text, chunk_size, chunk_overlap) "
                        "VALUES (%(hash)s, %(text)s, %(chunk_size)s, %(chunk_overlap)s) "
                        f"RETURNING {DOC_COLUMNS}", asdict(doc))
            row = cur.fetchone()
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_id, content, start_char, end_char, embedding) "
                "VALUES (%(document)s, %(chunk_id)s, %(content)s, %(start)s, %(end)s, %(vector)s)",
                [{**vars(c), "document": row[0], "vector": np.asarray(c.embedding, dtype=np.float32)} for c in chunks])
            return self._with_chunks(cur, row), replaced

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]:
        q = np.asarray(query_embedding, dtype=np.float32)
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, chunk_id, content, 1 - (embedding <=> %s) AS similarity "
                "FROM chunks ORDER BY embedding <=> %s LIMIT %s", (q, q, top_k)).fetchall()
        return [SearchHit(cid, text, float(sim)) for _, cid, text, sim in rows]

    def count_chunks(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def stats(self) -> StoreStats:
        try:
            with self._conn(timeout=1) as conn:
                row = conn.execute(
                    "SELECT (SELECT count(*) FROM chunks), "
                    "(SELECT extversion FROM pg_extension WHERE extname = 'vector'), "
                    "pg_size_pretty(pg_total_relation_size('chunks'))").fetchone()
        except StoreUnavailable:
            return StoreStats(False, 0, None, None)
        return StoreStats(True, *row)

    def reset(self) -> int:
        with self._conn() as conn:
            deleted = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
            conn.execute("DELETE FROM documents")
            return deleted
