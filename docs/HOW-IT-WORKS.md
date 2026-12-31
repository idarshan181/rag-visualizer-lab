# RAG visualizer lab: how it works

**Start here:** run `make up`, open http://localhost:8005, and keep this doc beside the page.

Read one section at a time. Most end with a **Checkpoint**: one question to answer before you move on.

Words in *italics* are in the [Glossary](#glossary) at the bottom.

---

## 1. The whole thing in 30 seconds

A language model does not know your documents. *Retrieval Augmented Generation* (RAG) finds the relevant passages first and puts them in the prompt.

1. **Chunk:** cut the document into small overlapping pieces.
2. **Embed:** turn each piece into a list of 384 numbers that stands for its meaning.
3. **Store:** keep each piece and its numbers in Postgres.
4. **Retrieve:** turn the question into 384 numbers the same way, and take the stored pieces whose numbers point in the most similar direction.
5. **Answer** (optional): give those pieces to a language model and ask it to answer from them, citing them.

Steps 1 to 3 run once per document. Steps 4 and 5 run for every question.

The hard parts are:

- **Where to cut.** A search can only return whole chunks.
- **What "similar" means.** The score compares directions of vectors. It does not check whether a chunk answers the question.
- **Knowing when nothing fits.** The search has no such idea.

> **In one line:** cut, embed, store, then find the nearest pieces to the question.

---

## 2. What we built

### The pieces

| Piece | Where | Job |
|---|---|---|
| Visualiser | `viz/` | Shows every step with its real numbers |
| API | [api.py](../server/app/api.py#L30) | HTTP routes, error messages, static files |
| Service | [`RagService`](../server/app/service.py#L31) | The rules: limits, dedupe, query prefix, search, answer, map cache |
| Chunker | [`chunk_text`](../server/app/chunker.py#L12) | Where to cut. Pure Python, no I/O |
| Embedder | [`FastembedEmbedder`](../server/app/embedder_fastembed.py#L7) | Runs the model on the CPU |
| Store | [`PgStore`](../server/app/store_pg.py#L25) | Postgres with the pgvector extension |
| Projection | [`fit`](../server/app/projection.py#L13) | Squashes 384 numbers to 2 for the map |
| Answerer | [`AnthropicAnswerer`](../server/app/answerer_anthropic.py#L9) | One Claude call, optional |

The embedder, the store and the answerer sit behind [small interfaces](../server/app/ports.py#L63) with in-memory fakes ([`FakeEmbedder`](../server/app/fakes.py#L10), [`MemoryStore`](../server/app/fakes.py#L36), [`FakeAnswerer`](../server/app/fakes.py#L84)). Fast tests run on the fakes. The app uses the real embedder and store when `DATABASE_URL` is set, and the fakes when it is not ([__main__.py:35-43](../server/app/__main__.py#L35-L43)).

### The two paths

```mermaid
flowchart LR
  subgraph Index ["Index: once per document"]
    A[text] --> B[chunk] --> C[embed] --> D[(Postgres)]
  end
  subgraph Ask ["Ask: once per question"]
    Q[question] --> P[add prefix] --> E[embed] --> S[nearest k rows]
    S --> M[2-D map]
    S --> G[answer with citations]
  end
  D --> S
```

---

## 3. Chunking: where the cuts go

All of it is in [`chunk_text`](../server/app/chunker.py#L12-L47). Sizes are counted in **characters**, not words or tokens. The defaults are size 300 and overlap 50.

### The rule, step by step

1. Refuse an overlap that is not smaller than the size ([chunker.py:13-14](../server/app/chunker.py#L13-L14)).
2. Skip white space, then take a *window* of at most `size` characters ([chunker.py:21-24](../server/app/chunker.py#L21-L24)). `size` is a hard maximum.
3. If the text goes on past the window, look for a better cut:
   - the **latest** `". "`, `"? "`, `"! "` or line break in the window, if it starts past half the window ([chunker.py:29-31](../server/app/chunker.py#L29-L31));
   - else the last space, if it is past half ([chunker.py:33-35](../server/app/chunker.py#L33-L35));
   - else cut at the window end, even inside a word.
4. Strip the piece and record its text, start and end ([chunker.py:37-39](../server/app/chunker.py#L37-L39)). `chunk_id` counts from 1.
5. Stop if the window reached the end of the text ([chunker.py:40-41](../server/app/chunker.py#L40-L41)).
6. Otherwise step back `overlap` characters from the cut, always moving forward by at least one ([chunker.py:43](../server/app/chunker.py#L43)). If that lands inside a word, move forward to the word's end, but never past the previous cut ([chunker.py:45-46](../server/app/chunker.py#L45-L46)).

Why "past half"? Without it, a full stop near the start of a window would make a tiny chunk.

### One example

Size 50, overlap 15. The page's sliders do not go this low, but the function does:

```
text:    Cats purr when content. Dogs wag their tails. Parrots copy the words they hear often.

chunk 1  [0, 45)   "Cats purr when content. Dogs wag their tails."
chunk 2  [33, 78)  "their tails. Parrots copy the words they hear"
chunk 3  [63, 85)  "words they hear often."
```

Chunk 1 ends at a full stop. Chunk 2 has no sentence end past half its window, so it ends at a space. The overlap asked for was 15, and chunk 2 repeats 12 characters of chunk 1.

Try your own:

```bash
cd server && python3 -c "
from app.chunker import chunk_text
for c in chunk_text('Cats purr when content. Dogs wag their tails. Parrots copy the words they hear often.', 50, 15):
    print(c.chunk_id, c.start, c.end, repr(c.text))
"
```

**Overlap** repeats the end of one chunk at the start of the next. The aim is that a thought split by a cut is still whole somewhere. It is an aim, not a promise: the setting is an upper bound, and a sentence longer than the overlap can still be split.

### Limits on the way in

| Limit | Value | Where |
|---|---|---|
| chunk size (API) | 50 to 2000 | [service.py:71-72](../server/app/service.py#L71-L72) |
| overlap (API) | 0 to 1000, and smaller than size | [service.py:73-76](../server/app/service.py#L73-L76) |
| document length | 60,000 characters | [service.py:14](../server/app/service.py#L14) |
| chunks per document | 400, checked before embedding, so nothing stored changes | [service.py:97-99](../server/app/service.py#L97-L99) |
| sliders on the page | size 100 to 1000; overlap 0 to the smaller of 200 and half the size | [index.html:36-41](../viz/index.html#L36-L41), [app.js:109-114](../viz/app.js#L109-L114) |

The sample document is 3,125 characters and makes 15 chunks at 300/50.

> **In one line:** a fixed-size window that prefers to cut at a sentence, then at a word.

**Checkpoint:** why is it `> size // 2`, and what would happen to chunk sizes without that test?

---

## 4. Embeddings: meaning as 384 numbers

An *embedding* model reads a text and returns a list of numbers, a *vector*. Texts with similar meaning get vectors that point in similar directions. One number on its own means nothing you can read.

| Fact | Value | Source |
|---|---|---|
| Model | `BAAI/bge-small-en-v1.5` (English) | [embedder_fastembed.py:8](../server/app/embedder_fastembed.py#L8), [model card](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Dimensions | 384 | [embedder_fastembed.py:9](../server/app/embedder_fastembed.py#L9) |
| Runtime | fastembed (ONNX) on the CPU | [embedder_fastembed.py:25-27](../server/app/embedder_fastembed.py#L25-L27) |
| Longest input | 512 *tokens*; anything after that is cut off | [model card](https://huggingface.co/BAAI/bge-small-en-v1.5), [fastembed's model list](https://github.com/qdrant/fastembed/blob/main/fastembed/text/onnx_embedding.py) |
| Length of each vector | 1 (*normalised*) | [fastembed post-processing](https://github.com/qdrant/fastembed/blob/main/fastembed/text/onnx_embedding.py) |

**Tokens are not characters.** The app limits characters and never counts tokens. As a rule of thumb, an English token is a few characters, so 300-character chunks are far below 512 tokens. Very large chunks of dense text (code, long numbers) could go over, and the tail would then be stored but not embedded.

**Normalised** means every vector has length 1. Only its direction carries information. fastembed does this; the service does not normalise again.

**The query prefix.** A question is embedded with this text in front of it ([service.py:12](../server/app/service.py#L12), [service.py:128](../server/app/service.py#L128)):

```
Represent this sentence for searching relevant passages: <your question>
```

Chunks get no prefix. The [model card](https://huggingface.co/BAAI/bge-small-en-v1.5) suggests this for short queries searching longer passages, and says v1.5 loses only a little without it.

**Loading.** The model loads in a background thread ([embedder_fastembed.py:14](../server/app/embedder_fastembed.py#L14)). Until it is ready, search and new documents answer 503.

**The colour strips** on the page are the 384 numbers: blue is positive, red is negative, and the colour is full at 0.12 or more ([app.js:214-233](../viz/app.js#L214-L233)). The API rounds the numbers to 6 decimals for the page ([service.py:27-28](../server/app/service.py#L27-L28)).

> **In one line:** same model, same space; a chunk and a question can be compared because both became directions in it.

**Checkpoint:** why would vectors made by two different models not be comparable, even if both had 384 numbers?

---

## 5. Similarity: comparing directions

*Cosine similarity* is the cosine of the angle between two vectors:

```
cos(θ) = A · B / (‖A‖ ‖B‖)          1 same direction, 0 at right angles, −1 opposite
```

With vectors of length 1, the bottom is 1, so it is only the *dot product* `A · B`.

pgvector's operator `<=>` returns cosine **distance**, which is `1 − similarity` ([pgvector README](https://github.com/pgvector/pgvector#distances)). Small distance means close.

```
A = (1, 0)     B = (0.6, 0.8)
similarity = 1×0.6 + 0×0.8 = 0.6
distance   = 1 − 0.6      = 0.4
```

**The score on the card** is `1 − (embedding <=> query)`, computed in SQL ([store_pg.py:104](../server/app/store_pg.py#L104)) and rounded to 4 decimals ([service.py:141](../server/app/service.py#L141)). The bar under it is that number as a percentage, clamped to 0–100 ([app.js:556](../viz/app.js#L556)).

**A score is not a percentage of correctness.** The model card warns that a score above 0.5 does not mean two sentences are similar, and that the **order** of scores matters more than their value.

> **In one line:** sort by distance, show one minus distance.

**Checkpoint:** two results score 0.71 and 0.69. What can you say, and what can you not say?

---

## 6. Storage and search

### The tables

[store_pg.py:12-20](../server/app/store_pg.py#L12-L20):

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

The text is stored next to the vector. A vector cannot be turned back into text, and the text is what you want back.

`id` is the database row. `chunk_id` is the position in the document. pgvector stores a vector in `4 × dimensions + 8` bytes ([README](https://github.com/pgvector/pgvector#vector-type)), so 1,544 bytes here.

### The search

[store_pg.py:103-106](../server/app/store_pg.py#L103-L106). Each `%s` gets the query vector or the number k:

```sql
SELECT id, chunk_id, content, 1 - (embedding <=> %s) AS similarity
FROM chunks ORDER BY embedding <=> %s LIMIT %s
```

"The SQL that runs" on the page writes the vector as `$1` and fills in the real `LIMIT` ([service.py:144-145](../server/app/service.py#L144-L145)).

- **Top k** is 1 to 10, default 3 ([service.py:119-120](../server/app/service.py#L119-L120), [api.py:22](../server/app/api.py#L22)).
- There is no `WHERE` on the document. Only one document is ever stored.
- There is no tie-breaker after the distance, so SQL does not promise an order for equal distances.

### Exact scan, not an index

The schema creates **no vector index**. So Postgres compares the query with every row. This is *exact* search: the true nearest rows, every time. With 400 rows at most, that is cheap.

An *approximate* index (HNSW or IVFFlat) looks at only part of the table. It is faster on large tables and may miss some true neighbours ([pgvector README](https://github.com/pgvector/pgvector#indexing)). See section 11.

### No cut-off

The query has no `WHERE similarity > …`, and neither does the code around it. Search returns `k` rows (or all rows, if fewer than k exist), **even when nothing is relevant**. "Nearest" is relative: something is always nearest.

> **In one line:** compare with every row, sort, keep k; never "no match".

**Checkpoint:** where would you add a score threshold, and how would you choose the number?

---

## 7. Why the nearest chunk is not always the right one

The search finds the closest **direction**. These are different things from the answer:

| Reason | What happens |
|---|---|
| **Same topic is not an answer** | A chunk that talks about the subject, or repeats the question's words, can rank above the chunk that holds the fact. |
| **One vector per chunk** | A chunk with two ideas gets one direction, a blend of both. |
| **The cut** | The answer may be split, or a chunk may say "it" about a subject named in another chunk. |
| **The model's limits** | Negation, exact numbers, names and codes can be blurred. It was trained on English. |
| **Nothing relevant exists** | You still get k results (section 6). |

So check what was retrieved before you blame the answer. The model can only be as good as the passages it was given.

> **In one line:** "similar" is a guess at "useful", not a test of it.

**Checkpoint:** which of these could a larger overlap help with, and which can it not?

---

## 8. The answer step and citations

The page sends the question and the `chunk_id`s of the current results ([app.js:587](../viz/app.js#L587)). The server looks up their text in the stored document; it does not accept text from the browser ([service.py:170-176](../server/app/service.py#L170-L176)).

### The prompt

A fixed system prompt ([answerer_anthropic.py:1-5](../server/app/answerer_anthropic.py#L1-L5)):

```
Answer the question in two sentences, using only the numbered chunks you are given.
Cite the chunks you used as [n], where n is the chunk's number.
If the chunks do not contain the answer, say so.
```

Then one user message ([answerer_anthropic.py:14-20](../server/app/answerer_anthropic.py#L14-L20)):

```
Chunks:

[<chunk_id>] <chunk text>

[<chunk_id>] <chunk text>

Question: <your question>
```

The chunks are in rank order. The number in brackets is the `chunk_id`, not the rank.

**Citations** are only text the model wrote. The server pulls every `[n]` out with a pattern and keeps those that were in the request ([service.py:187](../server/app/service.py#L187)). That proves the cited chunk was **sent**, not that it supports the sentence.

### Guards

- At most 10 chunk ids ([service.py:168](../server/app/service.py#L168)) and a 1,000-character question.
- `max_tokens` 300 ([answerer_anthropic.py:6](../server/app/answerer_anthropic.py#L6)).
- `MAX_CALLS` (default 20) per app process, counted before the call ([service.py:177-181](../server/app/service.py#L177-L181)).
- A refusal, an empty reply or a failed call returns 502.

### Three modes

[`build_answerer`](../server/app/__main__.py#L11-L30) picks one at startup:

| Setting | Behaviour |
|---|---|
| `ANTHROPIC_API_KEY` set | real Claude call (`ANSWER_MODEL`, default `claude-haiku-5-5`). The key wins over `ANSWER_FAKE`. |
| no key, `ANSWER_FAKE=1` | [`FakeAnswerer`](../server/app/fakes.py#L84-L90): quotes the first sentence of each chunk with its `[n]`. It does **not** read the question. |
| neither | answer off: the button is hidden and `/api/answer` returns 404. |

The real Claude call has not been run in this lab, because the build machine had no API key.

> **In one line:** retrieval picks the evidence; the model only writes from what it is handed.

**Checkpoint:** what would you have to add to check that a citation really supports its sentence?

---

## 9. The 2-D map

Nobody can picture 384 dimensions. *PCA* (principal component analysis) picks the two directions in which the chunk vectors differ most, and draws each vector's position along them.

[`fit`](../server/app/projection.py#L13-L33):

1. Subtract the mean, so that spread is measured around the centre ([projection.py:17-20](../server/app/projection.py#L17-L20)).
2. Run a singular value decomposition and keep the top two axes ([projection.py:22](../server/app/projection.py#L22)).
3. Fix each axis's sign, so the map does not flip after a restart ([projection.py:25-28](../server/app/projection.py#L25-L28)).
4. *Explained variance* per axis is `s² / sum(s²)` ([projection.py:31-32](../server/app/projection.py#L31-L32)).

It needs at least 3 chunks. The axes are fitted on the **chunks only** and cached per document ([service.py:45-50](../server/app/service.py#L45-L50)). The question is then placed on those same axes ([`project`](../server/app/projection.py#L36-L39)).

### What is thrown away

- **Everything outside the two axes.** Read the percentages on the axes: their sum is what the picture keeps. Two dots can look close and be far apart in the other directions.
- **Search does not use the map.** It uses all 384 numbers. So the dashed lines need not go to the dots that look nearest.

### What the page changes when it draws

- It stretches each axis to fill the plot **separately** ([app.js:381-382](../viz/app.js#L381-L382)). A step along PC2 is not the same length as a step along PC1.
- It **moves dots** that would overlap to a free spot nearby ([`spreadDots`](../viz/app.js#L321-L335)), and the note under the map says so.

So read the map for rough grouping, never for distances.

> **In one line:** a shadow of the vectors, stretched and tidied to be readable.

**Checkpoint:** if two axes keep 30% of the variance, what is in the other 70%?

---

## 10. Changing the document: dedupe, replace, reset

### Process

The document gets a fingerprint ([service.py:83](../server/app/service.py#L83)):

```
sha256( model name | chunk size | overlap | stripped text )
```

- **The hash is already stored:** return the stored rows. No chunking and no embedding ([service.py:86-91](../server/app/service.py#L86-L91)).
- **It is not:** chunk, embed all chunks, then replace.

The model name is in the hash because another model makes other vectors from the same text.

**Replace** is one transaction: count the old chunks, delete all documents (chunks go with them through `ON DELETE CASCADE`), insert the new document and its chunks ([store_pg.py:84-98](../server/app/store_pg.py#L84-L98)). If it fails, the old document stays.

There is no partial update. One changed character means a new hash, and every chunk is embedded again.

### Reset

`DELETE /api/reset` drops the cached map and deletes every document and chunk ([service.py:193-196](../server/app/service.py#L193-L196), [store_pg.py:123-127](../server/app/store_pg.py#L123-L127)). The table and the loaded model stay. The page also clears the text and the question.

A lock stops process and reset from running at the same time, and keeps a search's rows and map on one document ([service.py:37](../server/app/service.py#L37), [service.py:131-138](../server/app/service.py#L131-L138)).

> **In one line:** one document at a time, replaced as a whole.

**Checkpoint:** why does the duplicate check happen before the "is the model loaded?" check?

---

## 11. The options, and what each one trades

### How to find passages

| Option | How it works | Good at | Costs |
|---|---|---|---|
| **Keyword search** (for example [Postgres full text search](https://www.postgresql.org/docs/current/textsearch-intro.html)) | match words | exact names, codes, rare terms | misses the same idea in other words |
| **Vector search** (this lab) | compare embeddings | paraphrases | can blur exact terms; needs a model |
| **Hybrid** | run both and merge the ranks, for example with Reciprocal Rank Fusion ([pgvector README](https://github.com/pgvector/pgvector#hybrid-search)) | covers both failures | two searches and a merge rule |
| **Re-ranking** | fetch many candidates, then a second model reads each question–chunk pair and reorders them ([model card](https://huggingface.co/BAAI/bge-small-en-v1.5)) | better order at the top | slower; cannot recover a chunk that was never fetched |

### Exact or approximate

| | Exact scan (this lab) | HNSW | IVFFlat |
|---|---|---|---|
| Finds the true nearest | always | usually | usually |
| Query speed | grows with the row count | fast; better speed–recall than IVFFlat | fast if tuned |
| Build and memory | nothing to build | slower build, more memory | faster build, less memory |
| Main knobs | none | `m`, `ef_construction`, `ef_search` | `lists`, `probes` |
| Note | | can be created on an empty table | create it after the table has data |

Source: [pgvector README](https://github.com/pgvector/pgvector#indexing). With an approximate index, filtering needs care: see its [Filtering](https://github.com/pgvector/pgvector#filtering) section.

### Chunk size

| | Small chunks | Large chunks |
|---|---|---|
| Each vector | one sharp idea | a blend of ideas |
| Context for the answer | may be missing | more of it |
| Rows and embedding work | more | fewer |
| Prompt size for the same k | smaller | larger |
| Risk | the answer is split | passes the model's token limit |

There is no right size. It is a rule of thumb to start at a few hundred tokens or less, then test with real questions.

**Other ways to cut:** by paragraph or heading (follows the author, uneven sizes), by tokens (matches the model's limit, needs the tokenizer), or retrieve small chunks and send the larger section around them.

### Long context instead of retrieval

You can skip retrieval and put the whole document in the prompt.

| | Long context | Retrieval |
|---|---|---|
| Can miss the passage | no, it is all there | yes |
| Cost and delay per question | grow with the document | stay about the same |
| Size limit | the model's context window | the database |
| Questions about the whole document ("summarise") | works | poor: only k pieces are seen |

A rule of thumb: if the material is small and fits, try long context first.

---

## 12. Where you would see this for real

- **Question answering over your own documents:** help centres, internal wikis, contracts.
- **Postgres with pgvector:** the same operators as here, plus HNSW or IVFFlat indexes and ordinary SQL filters.
- **Built-in citations:** some model APIs return the cited passage as structured data instead of a `[n]` typed by the model, for example [Claude's citations feature](https://platform.claude.com/docs/en/build-with-claude/citations). This lab does not use it.

In a system design answer, add what this lab leaves out: many documents, access control applied **in the search**, updating only what changed, a queue for embedding work, and a way to measure retrieval quality.

---

## 13. Limits of this lab (good talking points)

- **One document.** Processing replaces it.
- **No score threshold, no re-ranking, no keyword search.**
- **No vector index.** Right at 400 rows, not at millions.
- **Characters, not tokens.** Nothing checks the 512-token limit.
- **Every search also reads every chunk and vector** to build the map and the row count ([service.py:135](../server/app/service.py#L135)). The "vector search" time does not include this.
- **Embedding runs inside the request.** A large document makes the request wait.
- **Answer and search can drift.** The answer call sends only chunk numbers, and the server reads them from whatever document is stored **then**. If another tab replaced it, the numbers point at new text.

---

## 14. Cheat sheet

### API

| Method | Path | Does |
|---|---|---|
| GET | `/api/health` | model, database, answer mode |
| POST | `/api/process` | `{text, chunk_size, chunk_overlap}` |
| POST | `/api/search` | `{query, top_k}` |
| POST | `/api/answer` | `{query, chunk_ids}` |
| GET | `/api/stats` | row count, pgvector version, table size |
| GET | `/api/document` | the stored document, or 204 |
| DELETE | `/api/reset` | delete everything stored |

### Numbers

| | |
|---|---|
| chunk size / overlap | 300 / 50 by default, in characters |
| vector | 384 numbers, length 1 |
| token limit | 512 |
| score | `1 − cosine distance`, 4 decimals |
| top k | 3 by default, 1 to 10 |
| map | needs 3 chunks |
| limits | 60,000 characters, 400 chunks, 1,000-character question |

### In an interview

- Draw the two paths: **index** once, **query** every time.
- Same model for both sides. Changing the model means embedding everything again.
- Say **exact or approximate**, and what recall you accept.
- Say what happens when **nothing is relevant**.
- Measure **retrieval** separately from the **answer**.

---

## 15. What next

- Fill in [`WALKTHROUGH.md`](../WALKTHROUGH.md).
- Write your predictions in the [PLAN.md table](../PLAN.md#failure-modes-to-inject) **before** you run each one.
- Write the core rule in your own words in [PLAN.md](../PLAN.md#core-rule-in-my-own-words).

---

## Glossary

| Term | Meaning |
|---|---|
| **RAG** | retrieve passages first, then let a language model answer from them |
| **Chunk** | a piece of the document; the unit that is embedded and returned |
| **Window** | the at-most-`size` slice the chunker looks at to choose a cut |
| **Overlap** | text repeated between neighbouring chunks |
| **Token** | the unit a model reads; a word or part of a word |
| **Embedding / vector** | the list of numbers a model makes from a text |
| **Dimension** | one of those numbers; this model has 384 |
| **Normalised** | scaled to length 1 |
| **Dot product** | multiply matching numbers and add them up |
| **Cosine similarity / distance** | cosine of the angle / one minus that |
| **pgvector** | Postgres extension for a vector type and distance operators |
| **Top k** | how many nearest rows the search returns |
| **Exact / approximate search** | compare every row / compare only some, through an index |
| **HNSW / IVFFlat** | approximate indexes: a layered graph / lists of nearby vectors |
| **Recall** | the share of the true nearest rows that a search returns |
| **Re-ranking** | a second, slower model reorders the candidates |
| **PCA** | finds the directions of most spread, used to draw many dimensions in 2 |
| **Hallucination** | fluent text from a model that is not supported by fact |
