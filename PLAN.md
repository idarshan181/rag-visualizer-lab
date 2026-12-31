# Plan: RAG visualizer lab

Brief: [docs/BRIEF.md](docs/BRIEF.md) (brief 05). A pasted document is split into chunks, each chunk becomes a 384-number vector, the vectors go into a Postgres table, and a question finds its nearest chunks.

Language: **Python 3.12**, FastAPI, `uv`, as the brief says. Built in auto mode: Claude writes all code; Darshan learns from the walkthrough.

Reference repo: `github.com/DarshanGupta17/rag-visualizer` (Python + vanilla JS, no licence). The page in `viz/` was rewritten from scratch in December 2026 and was inspired by that repo. See decision 3.

## Core rule in my own words

(Darshan writes this after the walkthrough: why a document is cut into overlapping chunks, what the 384 numbers are, why "nearest vector" finds the right passage, and what the 2D map throws away.)

## Environment (overrides the brief)

| Brief says | This repo does | Why |
|---|---|---|
| PowerShell, `uv run uvicorn` on the host | WSL, `make up` runs app + Postgres in Docker | SETUP.md |
| `pgvector/pgvector:pg16`, host port 5433 | `pgvector/pgvector:pg18`, host port `127.0.0.1:5505` | SETUP.md: Postgres 18, port block 05, 5432 stays free |
| Page on port 8000 | Page and API on `http://localhost:8005` | SETUP.md port scheme |
| `sentence-transformers` | `fastembed` (ONNX runtime), same model `BAAI/bge-small-en-v1.5` | decision 4 |

Ports: API and page 8005, Postgres 5505, Lane B mock server 5105. No Redis.

## Design

### Processes (`compose.yaml`)

- `postgres`: `pgvector/pgvector:pg18`, volume `pgdata:/var/lib/postgresql`, `127.0.0.1:5505:5432`, `pg_isready` health check.
- `app`: built from `server/Dockerfile` (`python:3.12-slim` + `uv`), `127.0.0.1:8005:8000`, mounts `./viz:/viz:ro` and the volume `models:/models` (the model is downloaded once, about 65 MB). Health check passes only when `/api/health` says `model_loaded` and `database` are both true, so `make up` returns when the page is usable.

### Modules (`server/app/`)

| File | What it holds | Depends on |
|---|---|---|
| `chunker.py` | `chunk_text(text, size=300, overlap=50) -> list[Chunk]`. Pure. **The core to learn.** | nothing |
| `projection.py` | `fit(vectors) -> Basis or None`, `project(basis, vectors)`. Pure numpy PCA. | numpy |
| `ports.py` | The seams: `Embedder`, `Store`, `Answerer` protocols and the dataclasses they pass. | nothing |
| `service.py` | `RagService`: `process`, `search`, `answer`, `document`, `stats`, `reset`, `health`. Owns the dedupe hash, the limits, the query prefix, the projection cache. | ports, chunker, projection |
| `fakes.py` | `FakeEmbedder`, `MemoryStore`, `FakeAnswerer`. | ports, numpy |
| `embedder_fastembed.py` | Real `Embedder`: loads the model in a background thread. | fastembed |
| `store_pg.py` | Real `Store`: psycopg 3 pool + pgvector adapter, creates the schema at start. | psycopg, pgvector |
| `answerer_anthropic.py` | Real `Answerer`: one Claude Haiku call. | anthropic |
| `api.py` | `create_app(service, viz_dir)`: routes, error mapping, static files. | fastapi, service |
| `__main__.py` | Reads env, picks adapters, runs uvicorn on `0.0.0.0:$PORT` (default 8005 on the host, 8000 in Docker). | all |

### Seams

| Seam | Real adapter | Fake | Used for |
|---|---|---|---|
| `Embedder` | `FastembedEmbedder` | `FakeEmbedder`: hashed bag of words into 384 dims, normalized, counts calls | dedupe test ("no embedding call"), fast tests |
| `Store` | `PgStore` | `MemoryStore`: lists + numpy dot product | fast tests; one shared contract test file runs on both |
| `Answerer` | `AnthropicAnswerer` | `FakeAnswerer`: quotes the first sentence of the top chunks with `[n]` | tests, and `ANSWER_FAKE=1` on the real stack |
| Clock | `time.perf_counter` | a counter passed to `RagService(clock=...)` | deterministic `timings_ms` |

```python
class Embedder(Protocol):
    name: str          # "BAAI/bge-small-en-v1.5"
    dimensions: int    # 384
    def ready(self) -> bool: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...   # unit-length vectors

class Store(Protocol):
    def ping(self) -> bool: ...
    def find_document(self, doc_hash: str) -> StoredDocument | None: ...   # with its chunks
    def current_document(self) -> StoredDocument | None: ...               # with its chunks
    def replace_document(self, doc: NewDocument, chunks: list[NewChunk]) -> tuple[StoredDocument, int]: ...  # (stored, rows replaced)
    def search(self, query_embedding: list[float], top_k: int) -> list[SearchHit]: ...  # best first
    def count_chunks(self) -> int: ...
    def stats(self) -> StoreStats: ...
    def reset(self) -> int: ...                                            # chunk rows deleted

class Answerer(Protocol):
    model: str
    def answer(self, query: str, chunks: list[tuple[int, str]]) -> str: ...   # (chunk_id, text)
```

The query prefix is added in `service.py`, not inside the embedder, so the rule is visible in the core and the fake can record what it was asked to embed.

### Schema (created by `PgStore` at start)

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
  id serial PRIMARY KEY, hash text UNIQUE NOT NULL, text text NOT NULL,
  chunk_size int NOT NULL, chunk_overlap int NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS chunks (
  id serial PRIMARY KEY, document_id int NOT NULL REFERENCES documents ON DELETE CASCADE,
  chunk_id int NOT NULL, content text NOT NULL, start_char int NOT NULL, end_char int NOT NULL,
  embedding vector(384) NOT NULL);
```

No vector index: at most 400 rows, so the search is an exact scan (decision 17). `replace_document` runs in one transaction: count chunks, `DELETE FROM documents`, insert the document, insert the chunks.

### Chunker `chunk_text(text, size=300, overlap=50)`

The brief's four steps, with the open points pinned:

1. `overlap >= size` raises `ValueError("Chunk overlap must be smaller than chunk size.")`. Leading and trailing whitespace is skipped, but **offsets index the text that was passed in**, so `text[c.start:c.end] == c.text` for any input.
2. Window is `[start, min(start + size, n))` where `n` is the end of the stripped text. When the window ends before `n`:
   - `best` = the largest start index, relative to the window, of `". "`, `"\n"`, `"? "`, `"! "`. If `best > size // 2`, the cut is `start + best + 1` (keeps the punctuation, drops the space).
   - else `sp` = last `" "` in the window. If `sp > size // 2`, the cut is `start + sp`.
   - else the cut is the window end.
3. The piece is stripped. An empty piece is dropped. A kept piece becomes `Chunk(chunk_id, text, start, end)`; `start` and `end` are moved inward by the whitespace that was stripped. `chunk_id` counts from **1**.
4. Next start = `max(cut - overlap, start + 1)`. While that position is inside a word (the character before it and the character at it are both non-whitespace) and it is below `cut`, move forward by one. The cap at `cut` means a text with no spaces loses nothing; it can only start mid-word when there is no word boundary to use.

### Service rules

- `process(text, size, overlap)`: check ranges (size 50 to 2000, overlap 0 to 1000, overlap < size); `text = text.strip()`; empty and over 60,000 characters are errors. `hash = sha256(f"{model}|{size}|{overlap}|{text}")`. A stored document with that hash returns `duplicate: true` with the stored rows and no embedding call. Otherwise chunk (over 400 chunks is an error and nothing stored changes), embed, `replace_document`, refit the projection. A lock makes `process` and `reset` run one at a time.
- `search(query, top_k)`: query stripped, 1 to 1,000 characters; `top_k` 1 to 10. Empty store is an error. Embed `"Represent this sentence for searching relevant passages: " + query`. Similarity is `1 - cosine distance`, rounded to 4 decimals.
- Projection: `fit` needs 3 or more vectors; mean-centre, `numpy.linalg.svd`, top two rows of `Vt`; explained variance `s²[:2] / sum(s²)` (`[0, 0]` when the sum is 0). Each axis is flipped so its largest-magnitude weight is positive, which makes the map the same after a restart. The basis is cached under the document id and refitted only when that id changes.
- Model not loaded yet: `process` (when not a duplicate) and `search` answer 503.
- `answer(query, chunk_ids)`: off unless an answerer is configured. A counter stops at `MAX_CALLS` (default 20) per process run. `cited` = the `[n]` numbers in the answer, in order of first appearance, kept only when `n` was in `chunk_ids`.

### Config (`.env.example`)

`API_PORT=8005`, `PG_PORT=5505`, `VIZ_PORT=5105` (mock only), `POSTGRES_USER/PASSWORD/DB=app`, `DATABASE_URL=postgres://app:app@localhost:5505/app`, `MODEL_CACHE_DIR=.model-cache`, `ANTHROPIC_API_KEY=` (empty = answer step off), `ANSWER_MODEL=claude-haiku-5-5`, `ANSWER_FAKE=` (`1` = offline demo answerer, no key needed), `MAX_CALLS=20`.

## API contract (`http://localhost:8005`)

All bodies are JSON. Every error is `{"error": "<human message>"}`. A 500 logs the exception and returns `{"error": "Something went wrong on the server. Check the app logs."}`.

While Postgres is down, `process`, `search`, `document` and `reset` answer **503** `{"error": "The database is not reachable. Start Postgres and try again."}` within about 2 seconds; `health` and `stats` still answer 200 with `database: false` / `connected: false` within about 1 second.

### `GET /api/health` → 200

```json
{"model_loaded": true, "model": {"name": "BAAI/bge-small-en-v1.5", "dimensions": 384},
 "database": true, "answer": {"enabled": false, "model": null}}
```

`answer.model` is `"claude-haiku-5-5"`, `"fake"` or `null`. `database: false` still answers 200.

### `POST /api/process`

Request: `{"text": "…", "chunk_size": 300, "chunk_overlap": 50}` (`chunk_size` 50 to 2000, `chunk_overlap` 0 to 1000; both optional).

Response 200:

```json
{"duplicate": false, "replaced_rows": 0,
 "document": {"id": 1, "hash": "<64 hex>", "text": "…stripped text…", "chunk_size": 300, "chunk_overlap": 50, "created_at": "2026-12-07T10:00:00+00:00"},
 "chunks": [{"id": 1, "chunk_id": 1, "text": "…", "start": 0, "end": 287, "char_count": 287, "embedding": [0.012345, "…384 numbers, 6 decimals"]}],
 "timings_ms": {"chunking": 0.4, "embedding": 812.3, "storage": 35.1},
 "projection": {"available": true, "points": [{"chunk_id": 1, "x": 0.12, "y": -0.3}], "explained_variance": [0.21, 0.15]}}
```

- `start`/`end` index `document.text`. The page draws the source from `document.text`, never from the textarea.
- Duplicate: `duplicate: true`, `replaced_rows: 0`, `timings_ms.chunking` and `.embedding` are `0`.
- Under 3 chunks: `"projection": {"available": false, "reason": "PCA needs at least 3 chunks to draw a 2D map."}`.

| Status | `error` |
|---|---|
| 400 | `Document is empty. Paste some text first.` |
| 400 | `Document is too long: 60,001 characters. The limit is 60,000.` |
| 400 | `Chunk size must be between 50 and 2000.` / `Chunk overlap must be between 0 and 1000.` |
| 400 | `Chunk overlap must be smaller than chunk size.` |
| 400 | `This document makes 612 chunks. The limit is 400. Use a larger chunk size.` |
| 400 | `Request body is not valid: <field>: <reason>` (wrong type, missing `text`, bad JSON) |
| 503 | `The embedding model is still loading. Try again in a few seconds.` |

### `POST /api/search`

Request: `{"query": "…", "top_k": 3}` (`top_k` 1 to 10, optional).

Response 200:

```json
{"query": "…", "query_embedding": ["…384 numbers"],
 "results": [{"rank": 1, "chunk_id": 2, "text": "…", "similarity": 0.8312}],
 "searched_rows": 9,
 "sql": "SELECT id, chunk_id, content, 1 - (embedding <=> $1) AS similarity FROM chunks ORDER BY embedding <=> $1 LIMIT 3;",
 "timings_ms": {"query_embedding": 14.2, "vector_search": 2.1},
 "projection": {"available": true, "points": ["…as in process"], "explained_variance": [0.21, 0.15], "query_point": {"x": 0.05, "y": 0.4}}}
```

`sql` carries the real `top_k`; `$1` is the query vector. `PgStore` runs the same statement with `%s` placeholders.

| Status | `error` |
|---|---|
| 400 | `Question is empty. Type a question first.` |
| 400 | `Question is too long: 1,001 characters. The limit is 1,000.` |
| 400 | `Top K must be between 1 and 10.` |
| 409 | `The vector database is empty. Process a document first.` |
| 503 | `The embedding model is still loading. Try again in a few seconds.` |

### `POST /api/answer`

Request: `{"query": "…", "chunk_ids": [2, 5, 1]}` (1 to 10 ids). Response 200: `{"answer": "RAG looks up passages first [2]. …", "cited": [2, 5]}`.

| Status | `error` |
|---|---|
| 404 | `Answer generation is off. Set ANTHROPIC_API_KEY in .env and restart.` |
| 400 | `Question is empty. Type a question first.` / `Pick at least one chunk to answer from.` / `Chunk 9 is not in the stored document.` |
| 429 | `Answer limit reached for this run (MAX_CALLS=20). Restart the app to reset it.` |
| 502 | `The answer model did not respond. Try again.` |

### `GET /api/stats` → 200

`{"connected": true, "total_chunks": 9, "dimensions": 384, "pgvector_version": "0.8.1", "table_size": "168 kB"}`. Database down: `{"connected": false, "total_chunks": 0, "dimensions": 384, "pgvector_version": null, "table_size": null}`.

### `GET /api/document`

200 `{"document": {…}, "chunks": [… with embeddings …], "projection": {…}}` in the shapes above, or **204** with no body when nothing is stored.

### `DELETE /api/reset` → 200

`{"deleted_rows": 9}`.

### `GET /`

`viz/index.html`; the other files in `viz/` at their names.

## Visualiser (`viz/`, plain HTML/CSS/JS, no build step, no CDN)

Files: `index.html`, `style.css`, `app.js`, `sample.js` (the invented 8-paragraph sample). Sections and click flow exactly as the brief's "Screen" and "Click flow". Additions from the briefs README: an **Activity log** (one line per action with its numbers), minimum text 14 px, key numbers 28 px or larger, one column under 600 px, every state change animated 300 to 600 ms, `prefers-reduced-motion` respected.

- No live channel: every change follows a request the page made itself (decision 15).
- "Generate answer" is shown only when `health.answer.enabled`. The answer text is revealed word by word in the page; the HTTP response is plain JSON (decision 13).
- Every control and every number the click flow checks has a `data-testid`.
- `tools/mock-server.mjs` (Node, no dependencies, port 5105) serves `viz/` and this contract with canned data, for Lane B. `tests/clickflow.mjs` drives the brief's click flow 1 to 7 in headless Chromium at 1280 and 390 px wide against any base URL.

## Test cases (numbers from the brief)

Fast tests (`make test`, no Docker, fakes only). Python tests live in `server/tests/`; the root `tests/` folder holds `clickflow.mjs`.

Chunker (`tests/test_chunker.py`)
1. Overlap 50/size 50, 300/300 and 400/100 raise `ValueError("Chunk overlap must be smaller than chunk size.")`.
2. Text shorter than `size` gives one chunk: `chunk_id` 1, `start` 0, `end` `len(text)`.
3. Sentence cut: size 100, a 70-character sentence ending `". "` then an 80-character sentence. Chunk 1 is the first sentence with its full stop, `end == 70`.
4. Separator only before half the window: the cut falls on the last space past half; the chunk does not end mid-word.
5. One 400-character token, size 100, overlap 0: four chunks of exactly 100.
6. Offsets: `text[c.start:c.end] == c.text` for every chunk, also for input with leading blank lines, trailing spaces and blank lines between paragraphs.
7. No mid-word start on prose: `c.start == 0 or text[c.start - 1].isspace()`.
8. Overlap 50: every next chunk starts before the previous end and at most 50 characters before it. Overlap 0: it starts at or after the previous end.
9. Coverage: every non-whitespace character index is inside some chunk, on prose and on 1,000 × `"a"` (size 300, overlap 50).
10. `chunk_id` runs 1..n; starts strictly increase; every chunk is at most `size` long; defaults are 300 and 50.
11. Whitespace-only text gives `[]`.

Projection (`tests/test_projection.py`)
12. 0, 1 and 2 vectors: `fit` returns `None`; the service reports `available: false` and a reason that starts `PCA needs at least 3 chunks`.
13. 3 or more vectors: one point per vector, two variances in `[0, 1]`, PC1 ≥ PC2, sum ≤ 1.
14. Points on one line in 384 dimensions: explained variance ≈ `[1.0, 0.0]`.
15. Projecting vector `i` as a query returns point `i` (same mean and basis).
16. Fitting twice gives identical points (sign rule).
17. Identical vectors: variance `[0, 0]`, no NaN.

Service on fakes (`tests/test_service.py`)
18. Dedupe: the same text and settings twice → second call `duplicate: true`, `replaced_rows: 0`, **embedder call count unchanged**, same chunk rows.
19. The hash equals `sha256("BAAI/bge-small-en-v1.5|300|50|<text>")`. A different size, overlap or text is not a duplicate and `replaced_rows` equals the old chunk count.
20. One active document: after document B the store holds only B's chunks.
21. Limits: whitespace text → `Document is empty. Paste some text first.`; 60,001 characters → too long; 60,000 passes; 60,000 characters at size 100 and overlap 0 → over 400 chunks, error, and the previous document is still stored.
22. Search with a query copied from chunk 2 ranks chunk 2 first; ranks run 1..k; similarities have at most 4 decimals and do not increase; `searched_rows` is the chunk count; the embedder received the prefix + query.
23. Search validation: empty query, 1,001 characters, `top_k` 0 and 11, empty store (`The vector database is empty. Process a document first.`).
24. `sql` ends `LIMIT 5;` for `top_k = 5`.
25. Projection cache: one fit per document across process + two searches; a new document refits; a 2-chunk document reports `available: false` in process and in search.
26. Embedder not ready: `process` and `search` raise the 503 error; a duplicate `process` still answers.
27. `reset` returns the deleted chunk count; `document()` is then `None`.
28. `timings_ms` come from the injected clock.

Answer (`tests/test_answer.py`)
29. No answerer → 404 message.
30. Fake answerer: `cited` holds the `[n]` numbers in order of first appearance, only ids that were sent.
31. `MAX_CALLS=2`: the third call is 429 and the answerer was called twice.
32. Unknown chunk id, empty query, empty `chunk_ids` → 400.
33. `AnthropicAnswerer` with a stub client: model `claude-haiku-5-5`, chunks numbered in the prompt, a `max_tokens` cap; a client exception becomes 502.

API on fakes (`tests/test_api.py`, FastAPI `TestClient`)
34. Every route: status code and body shape from the contract, including 204 for no document and each error row.
35. A wrong type or missing `text` → 400 with `Request body is not valid`. An exception in the service → 500 with the generic message.
36. `GET /` serves `index.html` from the viz directory.

Integration (`make test-int`, testcontainers, `pgvector/pgvector:pg18`, real model)
37. The shared store contract tests (`tests/store_contract.py`) pass on `MemoryStore` (fast) and on `PgStore`.
38. Real model + real pgvector: process a 5-paragraph text; **a query copied from chunk 2 ranks chunk 2 first**; vectors have 384 numbers and length 1 ± 0.001.
39. Reload: a new `PgStore` and service on the same database return the document text, chunks, offsets and a projection (the page can redraw the highlighting).
40. Replacing the document leaves no old chunk rows (`SELECT count(*)`).
41. `stats` has a pgvector version and a table size.

Click flow (`tests/clickflow.mjs`, real stack, 1280 and 390 px): the brief's steps 1 to 7, plus the reload check from the acceptance list, a map check with over 300 chunks, and a check of the sticky bars, the long boxes and the log.

## Failure modes to inject

| Failure | My prediction | What actually happened |
|---|---|---|
| Chunk overlap 0, then ask about a sentence that sits on a chunk border | | |
| Chunk size 100 (tiny chunks), same question | | |
| Chunk size 1000 on the sample (under 3 chunks?) | | |
| Ask something the document does not cover ("What is the capital of France?") | | |
| Process the same text twice, then move the overlap slider by 5 and process again | | |
| Paste a question copied word for word from a chunk, then a paraphrase of it | | |
| `docker compose stop postgres`, then Search | | |

## Decisions made without asking

1. **Name `rag-visualizer-lab`, Python 3.12.** The brief's language; it runs fine locally.
2. **Claude writes all code**, the core included. Darshan learns from the walkthrough.
3. **viz/ was rewritten from scratch in December 2026** and was inspired by `DarshanGupta17/rag-visualizer`. It uses system fonts and makes no external requests.
4. **`fastembed` instead of `sentence-transformers`.** Same model, 384 dimensions, unit-length vectors, but ONNX runtime instead of PyTorch: this machine had about 1 GB of free memory at build time, and the image is roughly ten times smaller. The model file is the quantized ONNX export, so numbers differ slightly from a PyTorch run.
5. **Postgres 18 + pgvector on host port 5505** (SETUP.md), not pg16 on 5433.
6. **The app runs in Docker**; `make up` starts everything and waits until the model is loaded. Page and API share port 8005.
7. **`chunk_id` counts from 1**, and the page shows the stored value ("chunk 1" is the first chunk).
8. **The service strips the text once and stores the stripped text.** Offsets index the stored text; the page draws the source from the response.
9. **Chunker details the brief leaves open:** "past half" is `> size // 2`; a sentence cut keeps the punctuation; the forward move in step 4 stops at the previous cut so no text is skipped.
10. **Errors are `{"error": message}`**, with 400 for bad input, 409 for an empty database, 503 while the model loads, 404/429/502 for the answer step.
11. **`sql` shows `$1` for the query vector** and the real `LIMIT`.
12. **`/api/health` gains `answer: {enabled, model}`** so the page knows whether to show "Generate answer".
13. **`/api/answer` returns plain JSON** as the contract table says; "streams in" is a word-by-word reveal in the page.
14. **`ANSWER_FAKE=1` turns on an offline demo answerer** (the test fake). It lets click-flow step 6 run without a key. `MAX_CALLS` defaults to 20.
15. **No SSE or WebSocket.** Nothing changes on the server unless the page asks.
16. **The model loads in a background thread**; until then `model_loaded` is false and process/search answer 503.
17. **No vector index.** 400 rows at most; an exact scan is correct and instant. HNSW/IVFFlat belong in the learning doc.
18. **PCA axes get a fixed sign**, so the map does not flip between restarts.
19. **Embeddings are rounded to 6 decimals in JSON.**
20. **An Activity log panel** is added (briefs README: a log line for every action).
21. **Integration tests live behind `make test-int`**; `make test` needs no Docker and no model.
22. **Lane B's mock server is a Node script** on 5105, since the click-flow runner is Node as well.
23. **No non-root user in the image and no Redis.** Local lab only.
24. **Reset clears the text and the question too.** The brief's click flow step 7 says "all sections back to empty states", and the Document section is one of them. The confirm line says that the text goes. A failed reset clears nothing.
25. **Light theme only.** A library card catalogue: paper ground, dark ink, one red accent. Chunks are index cards, scores are stamps, and the map is a plotted chart. There is no dark palette.
26. **The map moves dots that would overlap**, and the note under it says so. Above 60 chunks only matched and selected dots show their id. The server's coordinates are unchanged.

## Who writes what this time

- Tests: Claude
- Core: Claude
- Visualiser: Claude
