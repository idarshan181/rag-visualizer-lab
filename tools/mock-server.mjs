// Mock of PLAN.md's API contract for building viz/ without the Python backend.
// Zero dependencies. `PORT` (or `VIZ_PORT`) overrides 5105. `MOCK_ANSWER=off` turns the answer step off.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const PORT = Number(process.env.PORT || process.env.VIZ_PORT || 5105);
const ANSWER = process.env.MOCK_ANSWER !== 'off';
const MODEL = 'BAAI/bge-small-en-v1.5';
const VIZ = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../viz');
const TYPES = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8' };
const DELAY = 150;

let store = null; // { document, chunks }
let nextDocId = 1;
let nextChunkRow = 1;

class HttpError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const num = (n) => n.toLocaleString('en-US');
const ms = (x) => Math.round(x * 10) / 10;
const isWs = (c) => c === undefined || /\s/.test(c);

// Chunker as in PLAN.md "Chunker". Works on code points like Python's len(), so offsets match the real server.
// `text` is already stripped, so offsets index the stored text.
const lastOf = (w, pat) => {
  for (let i = w.length - pat.length; i >= 0; i--) if (pat.every((c, j) => w[i + j] === c)) return i;
  return -1;
};
function chunkText(text, size, overlap) {
  const t = Array.from(text), half = size >> 1, n = t.length;
  const out = [];
  let start = 0;
  while (start < n) {
    let cut = Math.min(start + size, n);
    if (cut < n) {
      const win = t.slice(start, cut);
      const best = Math.max(lastOf(win, ['.', ' ']), lastOf(win, ['\n']), lastOf(win, ['?', ' ']), lastOf(win, ['!', ' ']));
      const sp = lastOf(win, [' ']);
      if (best > half) cut = start + best + 1;
      else if (sp > half) cut = start + sp;
    }
    const piece = t.slice(start, cut).join('');
    const body = piece.trim();
    if (body) {
      const s = start + Array.from(piece.slice(0, piece.length - piece.trimStart().length)).length;
      out.push({ chunk_id: out.length + 1, text: body, start: s, end: s + Array.from(body).length });
    }
    if (cut >= n) break;
    start = Math.max(cut - overlap, start + 1);
    while (start < cut && !isWs(t[start - 1]) && !isWs(t[start])) start++;
  }
  return out;
}

// Deterministic fake embedding: seeded noise, unit length, 6 decimals.
function fakeVector(text) {
  let a = crypto.createHash('sha256').update(text).digest().readUInt32LE(0);
  const v = Array.from({ length: 384 }, () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (((t ^ (t >>> 14)) >>> 0) / 4294967296) - 0.5;
  });
  const norm = Math.hypot(...v);
  return v.map((x) => Number((x / norm).toFixed(6)));
}

// Fake 2D map: sums of the two halves of the vector, scaled to [-1, 1].
function projection(chunks) {
  if (chunks.length < 3) return { available: false, reason: 'PCA needs at least 3 chunks to draw a 2D map.' };
  const raw = chunks.map((c) => [c.embedding.slice(0, 192).reduce((s, x) => s + x, 0), c.embedding.slice(192).reduce((s, x) => s + x, 0)]);
  const k = Math.max(...raw.flat().map(Math.abs)) || 1;
  return {
    available: true,
    points: chunks.map((c, i) => ({ chunk_id: c.chunk_id, x: Number((raw[i][0] / k).toFixed(4)), y: Number((raw[i][1] / k).toFixed(4)) })),
    explained_variance: [0.21, 0.15],
  };
}

function docBody(extra = {}) {
  return { document: store.document, chunks: store.chunks, ...extra };
}

async function readBody(req) {
  let raw = '';
  for await (const part of req) raw += part;
  try {
    const body = JSON.parse(raw || '{}');
    if (body === null || typeof body !== 'object' || Array.isArray(body)) throw 0;
    return body;
  } catch {
    throw new HttpError(400, 'Request body is not valid: body: invalid JSON');
  }
}

const intField = (body, name, dflt) => {
  const v = body[name] ?? dflt;
  if (!Number.isInteger(v)) throw new HttpError(400, `Request body is not valid: ${name}: Input should be a valid integer`);
  return v;
};

async function process_(body) {
  if (typeof body.text !== 'string') throw new HttpError(400, 'Request body is not valid: text: Field required');
  const size = intField(body, 'chunk_size', 300);
  const overlap = intField(body, 'chunk_overlap', 50);
  if (size < 50 || size > 2000) throw new HttpError(400, 'Chunk size must be between 50 and 2000.');
  if (overlap < 0 || overlap > 1000) throw new HttpError(400, 'Chunk overlap must be between 0 and 1000.');
  if (overlap >= size) throw new HttpError(400, 'Chunk overlap must be smaller than chunk size.');
  const text = body.text.trim();
  if (!text) throw new HttpError(400, 'Document is empty. Paste some text first.');
  const len = Array.from(text).length;
  if (len > 60000) throw new HttpError(400, `Document is too long: ${num(len)} characters. The limit is 60,000.`);
  await sleep(DELAY);
  const hash = crypto.createHash('sha256').update(`${MODEL}|${size}|${overlap}|${text}`).digest('hex');
  if (store?.document.hash === hash) {
    return docBody({ duplicate: true, replaced_rows: 0, timings_ms: { chunking: 0, embedding: 0, storage: 0 }, projection: projection(store.chunks) });
  }
  const t0 = performance.now();
  const pieces = chunkText(text, size, overlap);
  const t1 = performance.now();
  if (pieces.length > 400) throw new HttpError(400, `This document makes ${pieces.length} chunks. The limit is 400. Use a larger chunk size.`);
  const chunks = pieces.map((p) => ({ id: nextChunkRow++, ...p, char_count: Array.from(p.text).length, embedding: fakeVector(p.text) }));
  const replaced = store?.chunks.length ?? 0;
  store = {
    document: { id: nextDocId++, hash, text, chunk_size: size, chunk_overlap: overlap, created_at: new Date().toISOString() },
    chunks,
  };
  return docBody({
    duplicate: false, replaced_rows: replaced,
    timings_ms: { chunking: ms(t1 - t0), embedding: ms(40 + chunks.length * 12), storage: ms(8 + chunks.length) },
    projection: projection(chunks),
  });
}

const words = (s) => new Set(s.toLowerCase().match(/[a-z0-9]+/g) ?? []);

async function search(body) {
  if (typeof body.query !== 'string') throw new HttpError(400, 'Request body is not valid: query: Field required');
  const topK = intField(body, 'top_k', 3);
  const query = body.query.trim();
  if (!query) throw new HttpError(400, 'Question is empty. Type a question first.');
  const qlen = Array.from(query).length;
  if (qlen > 1000) throw new HttpError(400, `Question is too long: ${num(qlen)} characters. The limit is 1,000.`);
  if (topK < 1 || topK > 10) throw new HttpError(400, 'Top K must be between 1 and 10.');
  await sleep(DELAY); // before the store check: a reset during the wait must give 409, not a crash
  if (!store) throw new HttpError(409, 'The vector database is empty. Process a document first.');
  const q = words(query);
  const ranked = store.chunks
    .map((c) => {
      const w = words(c.text);
      const hits = [...q].filter((x) => w.has(x)).length;
      return { c, sim: Number((0.2 + 0.7 * (hits / (q.size || 1)) * Math.min(1, 6 / (w.size || 1) + 0.5)).toFixed(4)) };
    })
    .sort((a, b) => b.sim - a.sim || a.c.chunk_id - b.c.chunk_id)
    .slice(0, topK);
  const proj = projection(store.chunks);
  if (proj.available) {
    const pts = ranked.map((r) => proj.points.find((p) => p.chunk_id === r.c.chunk_id));
    proj.query_point = {
      x: Number((pts.reduce((s, p) => s + p.x, 0) / pts.length + 0.05).toFixed(4)),
      y: Number((pts.reduce((s, p) => s + p.y, 0) / pts.length - 0.05).toFixed(4)),
    };
  }
  return {
    query, query_embedding: fakeVector(query),
    results: ranked.map((r, i) => ({ rank: i + 1, chunk_id: r.c.chunk_id, text: r.c.text, similarity: r.sim })),
    searched_rows: store.chunks.length,
    sql: `SELECT id, chunk_id, content, 1 - (embedding <=> $1) AS similarity FROM chunks ORDER BY embedding <=> $1 LIMIT ${topK};`,
    timings_ms: { query_embedding: 14.2, vector_search: 2.1 },
    projection: proj,
  };
}

function answer(body) {
  if (!ANSWER) throw new HttpError(404, 'Answer generation is off. Set ANTHROPIC_API_KEY in .env and restart.');
  if (typeof body.query !== 'string') throw new HttpError(400, 'Request body is not valid: query: Field required');
  if (!body.query.trim()) throw new HttpError(400, 'Question is empty. Type a question first.');
  const ids = body.chunk_ids;
  if (!Array.isArray(ids) || !ids.length || ids.length > 10 || !ids.every(Number.isInteger)) throw new HttpError(400, 'Pick at least one chunk to answer from.');
  for (const id of ids) {
    if (!store?.chunks.some((c) => c.chunk_id === id)) throw new HttpError(400, `Chunk ${id} is not in the stored document.`);
  }
  const first = store.chunks.find((c) => c.chunk_id === ids[0]).text.split(/(?<=[.!?])\s/)[0];
  const text = `The best matching passage says: ${first} [${ids[0]}]` + (ids[1] ? ` A second passage adds supporting detail [${ids[1]}].` : '');
  return { answer: text, cited: [...new Set([...text.matchAll(/\[(\d+)\]/g)].map((m) => Number(m[1])))] };
}

async function api(req, url) {
  const route = `${req.method} ${url.pathname}`;
  switch (route) {
    case 'GET /api/health':
      return [200, {
        model_loaded: true, model: { name: MODEL, dimensions: 384 }, database: true,
        answer: { enabled: ANSWER, model: ANSWER ? 'fake' : null },
      }];
    case 'POST /api/process': return [200, await process_(await readBody(req))];
    case 'POST /api/search': return [200, await search(await readBody(req))];
    case 'POST /api/answer': return [200, answer(await readBody(req))];
    case 'GET /api/stats': {
      const n = store?.chunks.length ?? 0;
      return [200, { connected: true, total_chunks: n, dimensions: 384, pgvector_version: '0.8.1', table_size: `${8 + n * 2} kB` }];
    }
    case 'GET /api/document':
      return store ? [200, docBody({ projection: projection(store.chunks) })] : [204, null];
    case 'DELETE /api/reset': {
      const n = store?.chunks.length ?? 0;
      store = null;
      return [200, { deleted_rows: n }];
    }
  }
  const known = ['/api/health', '/api/process', '/api/search', '/api/answer', '/api/stats', '/api/document', '/api/reset'];
  throw new HttpError(known.includes(url.pathname) ? 405 : 404, known.includes(url.pathname) ? 'Method not allowed.' : 'Not found.');
}

const send = (res, status, body, type = 'application/json') => {
  res.writeHead(status, { 'Content-Type': type, 'Cache-Control': 'no-store' });
  res.end(body);
};

http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://x');
    if (url.pathname.startsWith('/api/')) {
      const [status, body] = await api(req, url);
      return body === null ? send(res, status) : send(res, status, JSON.stringify(body));
    }
    const file = path.resolve(VIZ, '.' + (url.pathname === '/' ? '/index.html' : decodeURIComponent(url.pathname)));
    if (!file.startsWith(VIZ + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) throw new HttpError(404, 'Not found.');
    send(res, 200, fs.readFileSync(file), TYPES[path.extname(file)] ?? 'application/octet-stream');
  } catch (e) {
    if (e.code === 'ERR_INVALID_URL' || e instanceof URIError) return send(res, 400, JSON.stringify({ error: 'Bad request.' }));
    if (e instanceof HttpError) return send(res, e.status, JSON.stringify({ error: e.message }));
    console.error(e);
    send(res, 500, JSON.stringify({ error: 'Something went wrong on the server. Check the app logs.' }));
  }
}).listen(PORT, '127.0.0.1', () => console.log(`mock server on http://127.0.0.1:${PORT} (answer ${ANSWER ? 'on' : 'off'})`));
