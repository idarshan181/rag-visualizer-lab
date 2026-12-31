# Needs Docker and the real model: run with `make test-int`.
import time
from pathlib import Path

import numpy as np
import psycopg
import pytest
from testcontainers.community.postgres import PostgresContainer

from app.embedder_fastembed import FastembedEmbedder
from app.service import RagService
from app.store_pg import PgStore
from store_contract import StoreContract

pytestmark = pytest.mark.integration

PARAS = [
    "Retrieval augmented generation looks up relevant passages before a language model writes its answer, "
    "which keeps the answer tied to real documents instead of memory alone.",
    "Documents are cut into overlapping chunks so that a sentence sitting on a border still appears whole "
    "in at least one piece, and the overlap costs a little extra storage.",
    "An embedding model turns each chunk into three hundred eighty four numbers. Texts with similar "
    "meaning end up as vectors that point in nearly the same direction.",
    "Postgres with the pgvector extension stores every vector in a table and finds the nearest ones "
    "to a question vector by cosine distance, scanning all rows exactly.",
    "A two dimensional map keeps only the two directions in which the vectors spread the most, "
    "so distances on the map are a rough shadow of the real distances.",
]
TEXT = "\n\n".join(PARAS)
CACHE = Path(__file__).resolve().parents[1] / ".model-cache"


@pytest.fixture(scope="session")
def dsn():
    with PostgresContainer("pgvector/pgvector:pg18") as pg:
        yield f"postgresql://{pg.username}:{pg.password}@{pg.get_container_host_ip()}:{pg.get_exposed_port(5432)}/{pg.dbname}"


@pytest.fixture(scope="session")
def embedder():
    e = FastembedEmbedder(str(CACHE))
    deadline = time.time() + 300
    while not e.ready() and time.time() < deadline:
        time.sleep(0.5)
    assert e.ready(), "model did not load"
    return e


@pytest.fixture
def stores(dsn):
    made = []

    def make():
        s = PgStore(dsn)
        s.reset()
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


class TestPgStore(StoreContract):  # test 37
    @pytest.fixture(autouse=True)
    def _stores(self, stores):
        self._make = stores

    def make(self):
        return self._make()


@pytest.fixture
def service(stores, embedder):
    return RagService(embedder, stores())


def test_38_real_model_and_pgvector_rank_copied_chunk_first(service):
    p = service.process(TEXT, 200, 30)
    assert len(p["chunks"]) >= 3
    target = p["chunks"][1]
    s = service.search(target["text"], 3)
    assert s["results"][0]["chunk_id"] == target["chunk_id"] == 2
    assert len(s["query_embedding"]) == 384 and len(target["embedding"]) == 384
    assert all(abs(np.linalg.norm(c["embedding"]) - 1) < 0.001 for c in p["chunks"])
    assert abs(np.linalg.norm(s["query_embedding"]) - 1) < 0.001


def test_39_reload_on_new_store_and_service(service, dsn, embedder):
    p = service.process(TEXT, 200, 30)
    store2 = PgStore(dsn)
    try:
        d = RagService(embedder, store2).document()
    finally:
        store2.close()
    assert d["document"]["text"] == p["document"]["text"]
    assert [(c["chunk_id"], c["start"], c["end"], c["text"]) for c in d["chunks"]] == \
           [(c["chunk_id"], c["start"], c["end"], c["text"]) for c in p["chunks"]]
    assert d["projection"]["available"] is True and len(d["projection"]["points"]) == len(p["chunks"])


def test_40_replacing_leaves_no_old_rows(service, dsn):
    service.process(TEXT, 200, 30)
    b = service.process(TEXT + " One more sentence about vectors.", 100, 10)
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == len(b["chunks"])
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 1


def test_41_stats_have_version_and_size(service):
    service.process(TEXT, 200, 30)
    st = service.stats()
    assert st["connected"] is True and st["pgvector_version"] and st["table_size"]
    assert st["total_chunks"] > 0 and st["dimensions"] == 384
