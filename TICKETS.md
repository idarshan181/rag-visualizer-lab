# Tickets: RAG visualizer lab

Vertical slices from [PLAN.md](PLAN.md). A ticket starts only when every ticket in "Blocked by" is done.

How to work a ticket:
1. Set its status to `in progress`.
2. Write the failing tests first, then the code, until the ticket's tests and all earlier tests pass (`make test`).
3. Commit with the ticket id in the message, e.g. `T1: chunker`.
4. Set its status to `done`, fill in the commit hash, and add one line to "Notes" for anything the next ticket must know.

Run mode: two lanes. Lane A is the backend chain T0 to T6, in order. Lane B is T7, built in a worktree against the API contract in PLAN.md with a mock server. After each ticket: spec review and standards review on its diff, findings applied. Then merge Lane B, drive the click flow on the real stack, and push once at the end.

| # | Ticket | Blocked by | Lane | Status | Commit |
|---|---|---|---|---|---|
| T0 | Scaffold, `make up` healthy | none | A | done | e0ed494 |
| T1 | Chunker (pure) | T0 | A | done | 85e3ffc |
| T2 | PCA projection (pure) | T0 | A | done | 5c753e9 |
| T3 | RAG service on fakes | T1, T2 | A | done | d5b435c |
| T4 | HTTP API on fakes | T3 | A | done | d32d40b |
| T5 | pgvector store, fastembed embedder, wiring | T4 | A | done | 6ef0645 |
| T6 | Answer step | T5 | A | done | 57b73fe |
| T7 | Visualiser | none (contract only) | B | done | 13d0f42 |

## What each ticket delivers

**T0 Scaffold.** `bin/new-project.sh 05 rag-visualizer-lab python "RAG visualizer lab"` has been run (it keeps PLAN.md and TICKETS.md and creates the private GitHub repo). Then:
- `server/pyproject.toml` (Python 3.12; deps `fastapi`, `uvicorn`, `numpy`, `psycopg[binary,pool]`, `pgvector`, `fastembed`, `anthropic`; extra `test`: `pytest`, `httpx`, `testcontainers[postgres]`), `uv.lock`, pytest config with an `integration` marker that is deselected by default.
- `server/app/__main__.py` + a stub `api.py`: `GET /api/health` in the contract's shape with fixed values, static files from `VIZ_DIR`.
- `server/Dockerfile` (`python:3.12-slim` + `uv`, `uv sync --frozen --no-dev`), `.dockerignore`.
- `compose.yaml`: `postgres` (`pgvector/pgvector:pg18`, `127.0.0.1:5505:5432`, volume at `/var/lib/postgresql`) and `app` (`127.0.0.1:8005:8000`, `./viz:/viz:ro`, `models:/models`, health check on `/api/health`, depends on postgres healthy).
- Makefile: `up` adds `--build`; `test-int` (`cd server && uv run --extra test pytest -m integration`); `mock` (`node tools/mock-server.mjs`); `logs`.
- `.env.example` with PLAN.md's config; CLAUDE.md ports line (API and page 8005, Postgres 5505, mock 5105, no Redis); `.gitignore` gains `.model-cache/` and `.claude/`; `viz/index.html` placeholder.

Done when `make up` reports both services healthy, `curl localhost:8005/api/health` is 200, `make test` passes, and `make down` removes everything.

**T1 Chunker (pure).** `app/chunker.py`. Tests 1 to 11.

**T2 PCA projection (pure).** `app/projection.py`. Tests 12 to 17 (the service half of test 12 lands in T3).

**T3 RAG service on fakes.** `app/ports.py`, `app/fakes.py` (`FakeEmbedder`, `MemoryStore`), `app/service.py` without the answer step, `tests/store_contract.py` run on `MemoryStore`. Tests 18 to 28 and the fast half of 37.

**T4 HTTP API on fakes.** `app/api.py`: every route except `/api/answer`, the error mapping, static files; `__main__` serves the service on fakes when `DATABASE_URL` is unset. Tests 34 to 36 (answer rows land in T6).

**T5 pgvector store, fastembed embedder, wiring.** `app/store_pg.py`, `app/embedder_fastembed.py` (background load), `__main__` picks the real adapters, compose health check requires `model_loaded` and `database`. Tests 37 to 41 behind the `integration` marker. Done when `make test-int` passes, `make test` still needs no Docker, and on `make up` a `curl` process + search against `localhost:8005` returns real vectors.

**T6 Answer step.** `Answerer` in `ports.py`, `FakeAnswerer`, `app/answerer_anthropic.py`, `service.answer`, `POST /api/answer`, `health.answer`, `MAX_CALLS`, `ANSWER_FAKE`. Tests 29 to 33 and the answer rows of 34. Load the `claude-api` skill before writing the Anthropic adapter.

**T7 Visualiser.** `viz/index.html`, `style.css`, `app.js`, `sample.js`; `tools/mock-server.mjs`; `tests/clickflow.mjs`. The brief's seven screen sections, the pipeline rail, select-everywhere, the Activity log. Done when `node tests/clickflow.mjs http://127.0.0.1:5105` passes at 1280 and 390 px with no console errors and no external requests.

## After the tickets

Merge Lane B, `make up`, `node tests/clickflow.mjs http://127.0.0.1:8005` (once with `ANSWER_FAKE=1` for step 6), `make test && make test-int && make scan`, push, write HANDOFF.md.

## Notes

(One line per ticket: what the next ticket must know.)

- T0: pytest runs from `server/` with `pythonpath = ["."]`; stub `api.create_app(viz_dir)` and `__main__` (reads `VIZ_DIR`, `PORT`) are replaced in T4/T5; app health check only needs HTTP 200 until T5 tightens it.
- T1: chunk start/end are Python code-point offsets; in JS use Array.from(text) before slicing or emoji shift the highlight. Windows skip leading whitespace so chunk start == window start and starts strictly increase for any overlap < size.
- T2: `fit(vectors)` returns None under 3 vectors, else a `Basis(mean, components, explained_variance)` (identity equality, not cached by value); `project(basis, vectors)` returns a list of (x, y) tuples, so T3 builds `available:false` itself when `fit` is None.
- T3: `RagService(embedder, store, clock=perf_counter)` methods return API-ready dicts (`process`, `search`, `document` or None for 204, `stats`, `reset`, `health`); failures raise `ServiceError(status, message)` (`.status`, `.message`). `health.answer` is a fixed off value until T6. `Store` dataclasses live in `ports.py`; `StoreStats(connected, total_chunks, pgvector_version, table_size)`; `Store.search` returns unrounded `SearchHit(chunk_id, content, similarity)`. `tests/store_contract.py` is a mixin: subclass it and define `make()` (T5: PgStore). Projection cache is one entry keyed by document id, dropped on reset; search and document read the stored document, check the cache id and refit under the service lock (embedding stays outside it).
- T4: `create_app(service: RagService, viz_dir)`; every error body is `{"error": msg}` (ServiceError, bad body, Starlette HTTP errors, generic 500; no /docs or /openapi.json). Request defaults 300/50/3 live only in the API models; `RagService.process/search` take them as required args. T6 adds `/api/answer` and `health.answer`; T5 makes `__main__.main()` pick real adapters when `DATABASE_URL` is set.
- T5: `PgStore` connects lazily and turns connection failures into `ports.StoreUnavailable`, which the API maps to 503 "The database is not reachable. Start Postgres and try again." (about 2 s; health/stats stay 200 in about 1 s with database/connected false); a restart of Postgres needs no app restart. `make up` on a cold models volume took about 13 s. `store_contract.py` vectors are padded to 384 for the Postgres column; `make test-int` needs Docker and caches the model in `server/.model-cache`. A failed model load is not retried (container restart is the recovery).
- T6: `RagService(..., answerer=None, max_calls=20)`; `answer(query, chunk_ids)` raises ServiceError 404/400/409/429/502 (a refusal, an empty reply or any client error is a 502; every model call counts toward MAX_CALLS). Startup with ANTHROPIC_API_KEY set calls `models.retrieve(model)` and exits with a key-free message on failure; ANSWER_FAKE=1 uses FakeAnswerer; the real Anthropic path was never called live (no key here).
- T7: Process, Search and Reset share one busy lock (one release each); clickflow records Search's disabled timeline and holds DELETE /api/reset open to prove it. Click flow passes on the real stack (answer off prints skip; `ANSWER_FAKE=1 make up` runs step 6) with no mock-only numbers; Postgres stopped mid-session gives the 503 text inline, retrieval Failed, and Search works after `docker compose start postgres`.

## Review findings rejected

(Each with its reason.)

- T1 optional drop of pure-suffix chunks: not in PLAN step 3; harmless overlap, left out.
- T7: "Mock cannot return 503/429/502, model_loaded false, database false": not added; the Python API tests cover these paths.
- T7: "Shorten fixed reveal pauses near the limits": only the Search re-enable part applied; shorter stagger is animation polish and the 300–600 ms rule stays.
- T7: "Source spans keyboard-reachable": chunk cards give the same action.
- T7: "Screenshot block in clickflow is unrequested": kept for the visual check at both widths.
