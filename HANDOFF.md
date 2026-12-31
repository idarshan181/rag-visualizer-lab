# Hand-off: RAG visualizer lab

Brief 05, built in auto mode. All tickets T0 to T7 are done and reviewed (spec, standards and bug hunt). `make test` gives 119 passed, `make test-int` gives 10 passed, and `make scan` finds no leaks. The click flow passes on the real stack at 1280 and 390 px.

## Run it

```bash
make up      # builds app + Postgres 18/pgvector, waits until the model is loaded (about 10 s; first run downloads 65 MB)
# open http://localhost:8005
make down    # stops everything and wipes the data and model volumes
```

Answer step: set `ANTHROPIC_API_KEY` in `.env` for Claude Haiku, or run `ANSWER_FAKE=1 make up` for the offline demo answerer. With neither, "Generate answer" is hidden.

Click flow: `node tests/clickflow.mjs http://127.0.0.1:8005`. Mock for front-end work: `make mock` on port 5105.

## What works (real stack, `localhost:8005`)

| Step | Result |
|---|---|
| 1 Load | Pills read "Model: bge-small-en-v1.5 ready" and "PostgreSQL: connected, pgvector 0.8.7". A stored document restores every section, with its stages Completed. |
| 2 Load sample document | The textarea fills, and the counter reads 3,125 characters. |
| 3 Process document | 15 chunks at 300/50. Cards rise in and badges go to stored. Strips show 384 cells. Table rows appear and the map draws. Toast: "15 vectors are now searchable." Processing again shows "Already processed" with no embedding call. |
| 4 Empty or too-long text | Inline error. No request is sent. |
| 5 Chip / Search | The four flow lines fill with real timings. Result cards come in with their scores. The map shows a star with dashed lines, and the best chunk is selected everywhere. The SQL shows the real `LIMIT`. |
| 6 Generate answer | With `ANSWER_FAKE=1`: an answer with clickable `[n]` citations that select the chunk. Answer off: the button is hidden. The real Claude call was never made, because this machine has no API key. |
| Reload | The document, chunks and source highlights come back. |
| 7 Reset | Inline confirm, then every section returns to its empty state, the text and the question are cleared, and stats show 0 chunks. |
| Database down | `docker compose stop postgres`, then Search: the inline 503 reads "The database is not reachable. Start Postgres and try again.", Retrieval shows Failed, and a log line is added. After `docker compose start postgres`, Search works again with no app restart. |

## Decisions made without asking

All are listed in [PLAN.md "Decisions made without asking"](PLAN.md#decisions-made-without-asking). The ones most worth knowing:

1. Name `rag-visualizer-lab`, Python 3.12, and Claude wrote all code ([decisions 1–2](PLAN.md#decisions-made-without-asking)).
2. **`viz/` was rewritten from scratch in December 2026** and was inspired by `DarshanGupta17/rag-visualizer` ([decision 3](PLAN.md#decisions-made-without-asking)). System fonts, no external requests.
3. **`fastembed` (ONNX) instead of `sentence-transformers`**: same model, 384 dimensions, unit length. It saves memory, and the image is about 10× smaller ([decision 4](PLAN.md#decisions-made-without-asking)).
4. `pgvector/pgvector:pg18` on host port 5505, not pg16 on 5433 ([decision 5](PLAN.md#decisions-made-without-asking)).
5. `chunk_id` counts from 1. Offsets index the stripped stored text, in code points ([decisions 7–9](PLAN.md#decisions-made-without-asking)).
6. Errors are `{"error": message}`. While Postgres is down, data routes answer 503 within about 2 s ([decision 10](PLAN.md#decisions-made-without-asking) and the API contract).
7. `/api/answer` returns plain JSON, and the page reveals it word by word. `ANSWER_FAKE=1` gives an offline demo answerer ([decisions 13–14](PLAN.md#decisions-made-without-asking)).
8. No SSE or WebSocket, and no vector index (exact scan over 400 rows or fewer) ([decisions 15, 17](PLAN.md#decisions-made-without-asking)).
9. PCA axes use a fixed sign, so the map stays the same across restarts ([decision 18](PLAN.md#decisions-made-without-asking)).
10. Added during review:
    - The answer step checks the key and the model id once at startup with `models.retrieve` and exits with a clear message if either is unusable.
    - A refusal or an empty reply returns 502.
    - The question is capped at 1,000 characters.
    - More than 10 chunk ids returns 400 "Pick at most 10 chunks to answer from."

## Review findings rejected

These are copied from [TICKETS.md](TICKETS.md#review-findings-rejected).

- T1, dropping chunks that are pure suffixes of the previous chunk: PLAN step 3 does not ask for it, and the extra overlap does no harm.
- T7, a mock switch for 503/429/502 and for model or database down: not added, because the Python API tests cover those paths.
- T7, shorter reveal pauses near the limits: only the Search re-enable was applied. A shorter stagger is polish, and the 300–600 ms rule stays.
- T7, making source spans reachable by keyboard: the chunk cards give the same action.
- T7, the screenshot block in the click flow: kept, because the visual check needs it at both widths.

## Frontend to-do (ranked)

Nothing open. The eight earlier items were closed on 2026-12-30. The click flow checks items 1 and 3 to 6 and item 8 at both widths.

1. Map (fixed): dots shrink as the count grows, and dots that would overlap move to the nearest free spot. The star has reserved space, so it hides no dot. Labels sit in their own layer, inside the plot, without touching. Above 60 chunks only matched and selected dots show their id; the tooltip names the others.
2. Page length at 390 px (fixed): the four long boxes are cut at 280 px on a phone, which keeps the page short.
3. Nested scroll boxes (fixed): at 560 px and narrower, the four long boxes no longer scroll by touch. They are cut at 280 px with a fade, and a "Show all" button opens each one. Removing the cap completely would add about 7,000 px to the page.
4. Reset (decided): it clears the text and the question, and the confirm line says so ([decision 24](PLAN.md#decisions-made-without-asking)).
5. Sticky bars (fixed): the page measures the bars, so rail links stop below them. `select()` also skips the part of a box that is behind them.
6. Toast on phone (fixed): it sits under the nav, and sticks to the top of the screen after scrolling.
7. Light theme only ([decision 25](PLAN.md#decisions-made-without-asking)).
8. Activity log (fixed): a Clear button, and the list keeps the newest 200 lines.

## Not done here

- Phase 3: answering WALKTHROUGH.md, the PLAN.md predictions column and "Core rule in my own words". [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) is written.
- The break-it rows in PLAN.md "Failure modes to inject" have not been run, except Postgres down.
- The real Claude Haiku call has not been made, because this machine has no API key.
