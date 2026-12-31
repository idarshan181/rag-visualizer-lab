# 05 — RAG visualizer: chunk, embed, store, retrieve

Read [README.md](README.md) first; it sets the environment, layout, build steps and visualiser rules.

**Detail level: reference repo.** Behaviour below was read from a public demo. Build it from this brief; do not copy the reference code.

## What it shows

A pasted document is split into coloured chunks, each chunk becomes a 384-number vector drawn as a colour strip, the vectors land in a Postgres table, and a question finds its nearest chunks, shown as ranked scores and as a star on a 2D map with dashed lines to the matches.

## Stack

- Python 3.12, FastAPI, `uv`.
- Embeddings: `sentence-transformers`, model `BAAI/bge-small-en-v1.5` (384 dims, CPU, normalized). Cache the model in a Docker volume or `%LOCALAPPDATA%`.
- Store: Postgres 16 with pgvector (`pgvector/pgvector:pg16`), host port `127.0.0.1:5433`.
- `psycopg[binary]` 3 + `pgvector` adapter; `numpy` for PCA.
- Optional answer step: Claude Haiku (`claude-haiku-5-5`) writes a two-sentence answer citing chunk numbers. Off when `ANTHROPIC_API_KEY` is unset; the rest works without it.

## Data

Table `documents(id serial pk, hash text unique, text text, chunk_size int, chunk_overlap int, created_at timestamptz default now())` and `chunks(id serial pk, document_id int references documents on delete cascade, chunk_id int, content text, start_char int, end_char int, embedding vector(384))`. Keep the original text so a reload can redraw the source highlighting. One active document at a time; processing a new one deletes the old.

## Algorithm (unit-test these)

**Chunker** `chunk_text(text, size=300, overlap=50)`:
1. Strip the text. Overlap must be smaller than size, else raise "Chunk overlap must be smaller than chunk size."
2. Window `[start, min(start+size, len))`. When the window ends before the text does, cut at the last of `". "`, `"\n"`, `"? "`, `"! "` if it sits past half the window, else at the last space past half, else at the window end.
3. Strip each piece, drop empties, record `{chunk_id, text, start, end}` with offsets adjusted for stripped whitespace.
4. Next start = `max(end - overlap, start + 1)`, then move forward while inside a word.

**Dedupe**: `hash = sha256(f"{model}|{size}|{overlap}|{text}")`. A match skips embedding and reuses stored rows (`duplicate: true`).

**Query**: embed `"Represent this sentence for searching relevant passages: " + query`, normalized. SQL: `SELECT id, chunk_id, content, 1 - (embedding <=> %s) AS similarity FROM chunks ORDER BY embedding <=> %s LIMIT %s`. Similarity to 4 decimals. top_k 1–10, default 3.

**PCA map**: needs at least 3 chunks. Mean-centre, SVD, top two components; explained variance = `s²[:2] / sum(s²)`. Project the query with the same mean and basis. Under 3 chunks return `{available:false, reason:"PCA needs at least 3 chunks…"}`. Cache the basis per document; recompute only when the document changes.

Limits: document 60,000 chars, 400 chunks, query 1,000 chars.

## Backend contract

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/api/health` | — | `{model_loaded, model:{name, dimensions}, database}` |
| POST | `/api/process` | `{text, chunk_size 50–2000 = 300, chunk_overlap 0–1000 = 50}` | `{duplicate, replaced_rows, document, chunks:[{id, chunk_id, text, start, end, char_count, embedding}], timings_ms:{chunking, embedding, storage}, projection}` |
| POST | `/api/search` | `{query, top_k}` | `{query_embedding, results:[{rank, chunk_id, text, similarity}], searched_rows, sql (with the real top_k), timings_ms:{query_embedding, vector_search}, projection (with query_point)}` |
| POST | `/api/answer` | `{query, chunk_ids}` | `{answer, cited:[chunk_id]}`; 404 when the LLM is off |
| GET | `/api/stats` | — | `{connected, total_chunks, dimensions, pgvector_version, table_size}` |
| GET | `/api/document` | — | the stored document, chunks and projection, or 204 |
| DELETE | `/api/reset` | — | `{deleted_rows}` |

Errors are 4xx with a human message (`"Document is empty. Paste some text first."`, `"The vector database is empty. Process a document first."`); 500s log the exception and return a generic message.

## Screen

Light page. One colour per chunk from an 8-colour palette (`chunk_id % 8`). Top bar: "RAG Visualizer" with two pills, "Model: bge-small-en-v1.5 ready" and "PostgreSQL: connected, pgvector X". A pipeline rail (sticky on desktop, a horizontal strip on phone): Document, Chunking, Embeddings, Vector storage, Retrieval, Results — each Waiting / Processing (pulse) / Completed (green) / Failed (red).

1. **Document**: "Load sample document" (8 paragraphs about AI, LLMs and RAG), "Clear", "N characters" counter (red over 60,000), textarea. Sliders "Chunk size" 100–1000 step 10 = 300, "Chunk overlap" 0–min(200, size/2) step 5 = 50, clamped when size shrinks. Button "Process document". Note: "Processing replaces whatever is currently stored."
2. **Chunking**: metrics (Document length, Chunks created, Average chunk size, Size / overlap, Chunking time). Two columns: the original text with each chunk's span tinted in its colour and overlaps hatched, and the chunk cards ("chunk N", "N chars", badge chunked → embedding → embedded → stored, text).
3. **Embeddings**: metrics (Model, Dimensions, Embeddings generated, Embedding time or "reused from DB"). Flow: Text → BGE model → Vector (first 8 numbers + "376 more"), following the selected chunk. One row per chunk: first 6 numbers and a 384-cell colour strip (green positive, magenta negative, intensity `min(1, |v|/0.12)`), toggle "Show all 384".
4. **Vector storage**: metrics (Stored chunks, Dimensions, Connection, Table size), the caption `SELECT id, chunk_id, content, embedding FROM chunks;`, a table (id, chunk_id, content, first 3 numbers), "Reset database" with an inline confirm row ("Delete every stored chunk? Yes, delete / Cancel").
5. **Retrieval**: question input, "Top K" slider 1–10 = 3, "Search", four chips ("What is Retrieval Augmented Generation?", "Why do we split documents into chunks?", "How are similar texts found in a database?", "Why do language models make things up?"). A 4-step flow: Question → Query embedding → Vector search → Matched chunks, each line filling with its real numbers and timings. Collapsible "The SQL that runs", showing the actual statement.
6. **Results**: ranked cards with rank, "chunk N", score, animated similarity bar, text. Explainer card "How cosine similarity works" with cos(θ) = A·B / (‖A‖‖B‖). When the LLM is on: "Generate answer" button, answer with chunk citations that select the chunk on click.
7. **Vector space map**: SVG; one dot per chunk in its colour with its id; axes "PC1, X% of variance", "PC2, Y% of variance". After a search: the query as a blue star "your question" with dashed lines to the returned chunks. Hover tooltip: chunk N + first 160 chars. Note on how much variance the two axes keep.

Selecting anything (chunk card, source span, vector row, table row, result, map dot) selects that chunk everywhere and scrolls the other lists to it.

## Click flow

1. Load → health and stats fill the pills; a stored document restores every section, with stages Completed.
2. "Load sample document" → textarea fills, counter updates.
3. "Process document" → Document done, Chunking Processing → POST `/api/process` → cards rise in (stagger min(40, 900/n) ms) → badges animate to embedded, then stored → table rows flash → map draws → toast "N vectors are now searchable." Duplicate → toast "Already processed".
4. Empty text or over limit → inline error, no request.
5. Chip or "Search" → flow lines fill in order (250–300 ms apart) → result cards stagger in 90 ms → star and dashed lines draw → best chunk selected.
6. "Generate answer" → answer streams in with citations.
7. Reset confirm → all sections back to empty states.

## Walkthrough: check you understand it

Load sample → Process (stages turn green, strips appear) → click a chunk to show its overlap in the source → "Show all 384" → chip "What is Retrieval Augmented Generation?" → scores → map with the star → Generate answer.

## Run (PowerShell)

```powershell
Copy-Item .env.example .env
docker compose up -d postgres
uv sync
uv run uvicorn app.main:app --port 8000
Start-Process http://localhost:8000
```

First start downloads the model (about 130 MB).

## Acceptance checks

- Chunker tests: overlap ≥ size raises; sentence-boundary cut; no mid-word start; offsets map back to the source text exactly (`text[start:end] == chunk`).
- Search test against a real pgvector container: a query copied from chunk 2 ranks chunk 2 first.
- Dedupe test: the same text and settings twice → second call `duplicate: true`, no embedding call.
- PCA test: fewer than 3 chunks returns `available:false`.
- Reload after processing redraws the source highlighting.
