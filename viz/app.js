'use strict';
const $ = (id) => document.querySelector(`[data-testid="${id}"]`);
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, reduced() ? 0 : ms));
const US = new Intl.NumberFormat('en-US');
const num = (n) => US.format(n);
const fms = (x) => `${Math.round(x * 10) / 10} ms`;
const tone = (id) => `--tone:var(--tone-${id % 8})`;

function h(tag, attrs = {}, ...kids) {
  const node = attrs.svg ? document.createElementNS('http://www.w3.org/2000/svg', tag) : document.createElement(tag);
  for (const name in attrs) if (name !== 'svg') node.setAttribute(name, attrs[name]);
  node.append(...kids);
  return node;
}
const svg = (tag, attrs, ...kids) => h(tag, { ...attrs, svg: 1 }, ...kids);

const S = { doc: null, chunks: [], proj: null, sel: null, health: null, stats: null, search: null, map: null, busy: false, runs: 0, allNums: false };
const cps = (s) => Array.from(s); // the server counts Unicode code points, not UTF-16 units
const clip = (s, n) => { const a = cps(s); return a.length > n ? `${a.slice(0, n).join('')}...` : s; };
const first = (v, n) => v.slice(0, n).map((x) => x.toFixed(3)).join(', ');
const modelName = () => (S.health?.model?.name || 'unknown').split('/').pop();

// ---- small UI helpers ----
// The drawer tabs: one per pipeline stage, each a link to its part of the page.
document.querySelector('.tabs ol').append(...[
  ['document', 'Document', 'paste'], ['chunking', 'Chunking', 'cards'], ['embeddings', 'Embeddings', 'vectors'],
  ['storage', 'Storage', 'shelf'], ['retrieval', 'Retrieval', 'ask'], ['results', 'Results', 'found'],
].map(([name, label, part]) => h('li', { 'data-testid': `stage-${name}`, 'data-state': 'waiting' },
  h('a', { href: `#${part}` }, h('b', {}, label), h('span', { class: 'tab-state' }, 'Waiting')))));
const STAGE_WORD = { waiting: 'Waiting', processing: 'Processing', completed: 'Completed', failed: 'Failed' };
function stage(name, state) {
  const li = $(`stage-${name}`);
  li.dataset.state = state;
  li.querySelector('.tab-state').textContent = STAGE_WORD[state];
}
// Process, Search and Reset share one lock, so disable every control that would be dropped or would race.
function setBusy(on) {
  S.busy = on;
  ['btn-process', 'btn-search', 'btn-reset', 'btn-reset-yes', 'chip-0', 'chip-1', 'chip-2', 'chip-3'].forEach((id) => { $(id).disabled = on; });
  $('btn-process').classList.toggle('busy', on); // on whichever lock is held
  $('btn-search').classList.toggle('busy', on);
}
function reject(id, who, msg) { set(id, msg); log(`error: ${who}: ${msg}`, true); }
function log(msg, bad) {
  const li = h('li', bad ? { class: 'bad' } : {}, h('time', {}, new Date().toTimeString().slice(0, 8)), msg);
  $('log-list').prepend(li);
  if ($('log-list').children.length > 200) $('log-list').lastChild.remove(); // keep the newest 200
}
$('btn-log-clear').addEventListener('click', () => $('log-list').replaceChildren());
let toastTimer;
function toast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.classList.remove('show'); t.textContent = ''; }, 5000);
}
function set(id, v = '') { $(id).textContent = v; }
// The sticky tab strip's height changes with the width, so CSS reads it from here (scroll padding).
const tabs = document.querySelector('.tabs');
const barsHeight = () => tabs.offsetHeight;
// On a phone the long boxes are cut short and do not scroll by touch. "Show all" opens them in full.
const CLIPS = { 'source-text': 'the full text', 'chunk-list': 'all chunks', 'vector-list': 'all vectors', 'table-wrap': 'all rows' };
function syncClips() {
  for (const [id, what] of Object.entries(CLIPS)) {
    const box = $(id), btn = $(`more-${id}`), open = box.classList.contains('unrolled-box');
    box.classList.remove('folded'); // its border would change the height measured
    const cut = getComputedStyle(box).overflowY === 'hidden' && box.scrollHeight > box.clientHeight + 1;
    box.classList.toggle('folded', cut);
    btn.hidden = !(cut || (open && box.clientHeight && matchMedia('(max-width: 560px)').matches));
    btn.setAttribute('aria-expanded', open);
    btn.textContent = open ? 'Show less' : `Show ${what}`;
  }
}
Object.keys(CLIPS).forEach((id) => $(`more-${id}`).addEventListener('click', (e) => {
  $(id).classList.toggle('unrolled-box');
  syncClips();
  if (!$(id).classList.contains('unrolled-box')) e.target.scrollIntoView({ block: 'center', behavior: 'instant' });
}));
new ResizeObserver(() => {
  document.documentElement.style.setProperty('--tabs-h', `${barsHeight()}px`);
  syncClips();
}).observe(tabs);
function flash(el) { el.classList.remove('stamped'); void el.offsetWidth; el.classList.add('stamped'); }

async function api(method, path, body) {
  let res;
  try {
    res = await fetch(path, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body && JSON.stringify(body) });
  } catch {
    throw new Error('Cannot reach the server. Is it running?');
  }
  if (res.status === 204) return null;
  let data = null;
  try { data = await res.json(); } catch { /* handled below */ }
  if (!res.ok) throw new Error(data?.error || `Request failed (HTTP ${res.status}).`);
  if (data === null) throw new Error('The server sent a reply the page cannot read.');
  return data;
}

// ---- document section ----
const text = $('text-input'), sizeEl = $('size-slider'), overEl = $('overlap-slider'), topkEl = $('topk-slider');
function updateCount() {
  const n = cps(text.value).length;
  set('char-count', `${num(n)} characters`);
  $('char-count').classList.toggle('over', n > 60000);
}
function syncSliders() {
  const max = Math.min(200, sizeEl.value >> 1);
  overEl.max = max;
  if (+overEl.value > max) overEl.value = max;
  set('size-value', `${sizeEl.value} chars`);
  set('overlap-value', `${overEl.value} chars`);
}
text.addEventListener('input', updateCount);
sizeEl.addEventListener('input', syncSliders);
overEl.addEventListener('input', syncSliders);
topkEl.addEventListener('input', () => set('topk-value', topkEl.value));
$('btn-sample').addEventListener('click', () => {
  text.value = window.SAMPLE_TEXT; updateCount(); set('process-error');
  log(`document: sample loaded, ${num(cps(text.value).length)} characters`);
});
$('btn-clear').addEventListener('click', () => { text.value = ''; updateCount(); set('process-error'); log('document: cleared'); });

// ---- selection: one chunk everywhere ----
function select(id, fromList) {
  S.sel = id;
  document.querySelectorAll('[data-chunk]').forEach((e) => {
    const ids = (e.dataset.chunks || e.dataset.chunk).split(' ');
    const on = ids.includes(String(id));
    e.classList.toggle('picked', on);
    e.setAttribute('aria-current', on);
  });
  renderNums();
  renderEmbedFlow();
  drawLabels();
  const targets = [
    ['source-text', `[data-testid="source-span"][data-chunks~="${id}"]`], ['chunk-list', `[data-testid="chunk-card"][data-chunk="${id}"]`],
    ['vector-list', `[data-testid="vector-row"][data-chunk="${id}"]`], ['table-wrap', `[data-testid="table-row"][data-chunk="${id}"]`],
  ];
  for (const [box, sel] of targets) {
    const c = $(box);
    if (c === fromList || c.closest('[hidden]')) continue;
    const el = c.querySelector(sel);
    const head = c.querySelector('thead')?.offsetHeight || 0; // the sticky table header covers the top rows
    if (!el) continue;
    const r = c.getBoundingClientRect(), under = barsHeight() - r.top; // the part of the box hidden behind the sticky bars
    const covered = under > 0 && under < r.height - el.offsetHeight ? under : 0;
    c.scrollTo({ top: c.scrollTop + el.getBoundingClientRect().top - r.top - 8 - Math.max(head, covered), behavior: reduced() ? 'auto' : 'smooth' });
  }
}
document.addEventListener('click', (e) => {
  const t = e.target.closest('[data-chunk]');
  if (t) pick(t);
});
document.addEventListener('keydown', (e) => {
  const t = e.target.closest?.('[data-chunk]');
  // SVG elements have no click(), so call pick directly.
  if (t && t.tabIndex === 0 && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); pick(t); }
});
function pick(t) {
  log(`select: chunk ${t.dataset.chunk}`);
  select(+t.dataset.chunk, t.closest('.box'));
}

// ---- chunking section ----
function renderChunking(res, badge, stagger) {
  const d = res.document, n = res.chunks.length;
  S.doc = d; S.chunks = res.chunks; S.proj = res.projection;
  const total = cps(d.text).length;
  set('metric-doc-length', num(total));
  set('metric-chunks', n);
  let chars = 0;
  for (const c of res.chunks) chars += c.char_count;
  set('metric-avg', num(Math.round(chars / n)));
  set('metric-size-overlap', `${d.chunk_size} / ${d.chunk_overlap}`);
  set('metric-chunking-time', res.timings_ms ? fms(res.timings_ms.chunking) : '-');
  $('empty-chunks').hidden = true;
  $('chunk-cols').hidden = false;
  renderSource();
  const list = $('chunk-list');
  list.replaceChildren(...res.chunks.map((c, i) => h('article', {
    class: 'card', 'data-testid': 'chunk-card', 'data-chunk': c.chunk_id, tabindex: 0, role: 'button',
    style: `${tone(c.chunk_id)};animation-delay:${i * stagger}ms`,
  }, h('header', {}, h('span', { class: 'number' }, `chunk ${c.chunk_id}`), h('span', {}, `${c.char_count} chars`),
    h('span', { class: 'status', 'data-testid': 'chunk-badge' }, badge)),
  h('p', {}, c.text))));
  syncClips();
}
function setBadges(b) {
  document.querySelectorAll('[data-testid="chunk-badge"]').forEach((e) => { e.textContent = b; });
}
function renderSource() {
  const chars = cps(S.doc.text);
  const owners = chars.map(() => []); // for every character, the chunks that hold it
  for (const c of S.chunks) for (let i = c.start; i < c.end; i++) owners[i]?.push(c.chunk_id);
  const out = [];
  // Consecutive characters with the same owners become one piece.
  for (let from = 0, to = 1; to <= chars.length; to++) {
    if (to < chars.length && String(owners[to]) === String(owners[from])) continue;
    const ids = owners[from], piece = chars.slice(from, to).join('');
    out.push(ids.length ? h('span', {
      class: ids.length > 1 ? 'mark shared' : 'mark', 'data-testid': 'source-span',
      'data-chunk': ids[0], 'data-chunks': ids.join(' '), style: tone(ids[0]),
    }, piece) : piece);
    from = to;
  }
  $('source-text').replaceChildren(...out);
}

// ---- embeddings section ----
// One canvas per row (a pixel per number) keeps 400 chunks at 400 nodes, not 153,600.
let ink = null; // CSS colours, read once, so the strips follow style.css
function strip(c) {
  const v = c.embedding, cv = h('canvas', {
    width: v.length, height: 1, 'data-testid': 'vector-strip', 'data-cells': v.length,
    role: 'img', 'aria-label': `Colour strip of ${v.length} values for chunk ${c.chunk_id}`,
  });
  if (!ink) {
    const css = getComputedStyle(document.documentElement);
    ink = Object.fromEntries(['card', 'pos', 'neg'].map((k) => [k, css.getPropertyValue(`--${k}`).trim()]));
  }
  const ctx = cv.getContext('2d');
  ctx.fillStyle = ink.card;
  ctx.fillRect(0, 0, v.length, 1);
  v.forEach((x, i) => {
    ctx.globalAlpha = Math.min(1, Math.abs(x) / 0.12); // full colour from 0.12 up
    ctx.fillStyle = x < 0 ? ink.neg : ink.pos;
    ctx.fillRect(i, 0, 1, 1);
  });
  return cv;
}
// "Show all 384" lists every number for the selected chunk's row (the first chunk until one is picked).
function renderNums() {
  document.querySelectorAll('[data-testid="vector-row"]').forEach((row) => {
    const c = S.chunks.find((x) => x.chunk_id === +row.dataset.chunk);
    const open = S.allNums && c.chunk_id === (S.sel ?? S.chunks[0].chunk_id);
    row.classList.toggle('unrolled', open);
    row.querySelector('.nums').textContent = first(c.embedding, open ? c.embedding.length : 6);
  });
  syncClips();
}
function renderEmbeddings(res) {
  set('metric-model', modelName());
  set('metric-dims', S.chunks[0].embedding.length);
  set('metric-embeddings', S.chunks.length);
  const reuse = res.duplicate || !res.timings_ms;
  set('metric-embed-time', reuse ? 'reused from DB' : fms(res.timings_ms.embedding));
  $('metric-embed-time').classList.toggle('words', reuse);
  $('empty-embeddings').hidden = true;
  $('emb-body').hidden = false;
  $('vector-list').replaceChildren(...S.chunks.map((c) => h('div', {
    class: 'stripe', 'data-testid': 'vector-row', 'data-chunk': c.chunk_id, tabindex: 0, role: 'button', style: tone(c.chunk_id),
  }, h('span', { class: 'number' }, `chunk ${c.chunk_id}`), h('span', { class: 'nums', 'data-testid': 'vector-nums' }), strip(c))));
  renderNums();
  renderEmbedFlow();
}
function renderEmbedFlow() {
  const c = S.chunks.find((x) => x.chunk_id === S.sel) || S.chunks[0];
  if (!c) return;
  set('flow-text', `chunk ${c.chunk_id}: ${clip(c.text, 70)}`);
  set('flow-vector', `[${first(c.embedding, 8)}] + ${c.embedding.length - 8} more`);
}
$('toggle-all384').addEventListener('click', (e) => {
  S.allNums = !S.allNums;
  e.target.textContent = S.allNums ? 'Show fewer' : 'Show all 384';
  renderNums();
  log(`embeddings: ${S.allNums ? 'showing all numbers of the selected chunk' : 'back to 6 numbers per chunk'}`);
});

// ---- storage section ----
async function refreshStats() {
  try {
    const s = await api('GET', '/api/stats');
    set('metric-stored', s.total_chunks);
    set('metric-store-dims', s.dimensions);
    set('metric-connection', s.connected ? 'connected' : 'not connected');
    set('metric-table-size', s.table_size ?? '-');
    S.stats = s;
    setPills();
    return s;
  } catch (e) { log(`error: stats: ${e.message}`, true); }
}
function renderStorage(flashRows) {
  $('empty-storage').hidden = true;
  $('table-wrap').hidden = false;
  $('table-body').replaceChildren(...S.chunks.map((c) => h('tr', {
    'data-testid': 'table-row', 'data-chunk': c.chunk_id, tabindex: 0, class: flashRows ? 'fresh' : '', style: tone(c.chunk_id),
  }, h('td', {}, c.id), h('td', {}, c.chunk_id),
  h('td', {}, clip(c.text, 90)), h('td', {}, first(c.embedding, 3)))));
  syncClips();
}
$('btn-reset').addEventListener('click', () => { $('reset-confirm').hidden = false; $('btn-reset').hidden = true; $('btn-reset-yes').focus(); });
$('btn-reset-cancel').addEventListener('click', () => { $('reset-confirm').hidden = true; $('btn-reset').hidden = false; $('btn-reset').focus(); log('reset: cancelled'); });
$('btn-reset-yes').addEventListener('click', async () => {
  set('reset-error');
  $('reset-confirm').hidden = true; $('btn-reset').hidden = false; $('btn-reset').focus();
  if (S.busy) return;
  setBusy(true);
  try {
    const r = await api('DELETE', '/api/reset');
    clearAll();
    text.value = ''; updateCount(); $('query-input').value = ''; // an empty page, as on a first visit
    set('process-error');
    await refreshStats();
    log(`reset: deleted ${r.deleted_rows} rows`);
    toast('Database reset.');
  } catch (e) {
    set('reset-error', e.message); stage('storage', 'failed'); log(`error: reset: ${e.message}`, true);
  } finally {
    setBusy(false);
  }
});

// ---- map ----
const STAR = 13; // the star's outer radius
const DENSE = 60; // above this many chunks only the matched and selected dots carry their id
// Move dots that would overlap: each one takes the free spot nearest its true position, searched along a spiral.
// `taken` starts with the star, so no dot can end up under it. Every dot keeps a clickable area of its own.
function spreadDots(dots, r, taken, W, H, pad) {
  const spots = new Map();
  for (const [id, x0, y0] of dots) {
    let x = x0, y = y0;
    const free = () => x >= pad && x <= W - pad && y >= pad && y <= H - pad && taken.every((t) => (x - t[0]) ** 2 + (y - t[1]) ** 2 >= (t[2] + r) ** 2);
    // shortcut: gives up after 20,000 tries and lets the dot overlap; raise it if the 400-chunk limit grows.
    for (let k = 1; !free() && k < 20000; k++) {
      x = x0 + r * 0.6 * Math.sqrt(k) * Math.cos(k * 2.4); // 2.4 rad is the golden angle: the spiral covers the area evenly
      y = y0 + r * 0.6 * Math.sqrt(k) * Math.sin(k * 2.4);
    }
    taken.push([x, y, r]);
    spots.set(id, [x, y]);
  }
  return spots;
}
// Labels sit in their own layer above the dots. Each takes the side of its dot with the least overlap,
// always inside the plot. In a crowd it moves further out (`far`) and a thin line ties it to its dot.
function drawLabels() {
  const m = S.map, layer = $('map-labels');
  if (!m || !layer) return;
  const { W, H, r, at, q, matches } = m;
  const ids = [...at.keys()], key = (id) => id === S.sel || matches.has(id);
  // Boxes as [left, top, right, bottom, weight]: the dots, the star and the PC1 label. Plain dots are the least bad to cover.
  const boxes = [...at].map(([id, [x, y]]) => [x - r - 2, y - r - 2, x + r + 2, y + r + 2, key(id) ? 20 : 1]);
  boxes.push([W / 2 - 90, H - 30, W / 2 + 90, H - 6, 20]);
  if (q) boxes.push([q[0] - STAR, q[1] - STAR, q[0] + STAR, q[1] + STAR, 20]);
  const dot = (id) => [id, ...at.get(id), r];
  // The question goes early: its label is the widest, so it is the hardest to place.
  const todo = [...(q ? [['your question', ...q, STAR]] : []), ...ids.filter(key).sort((a, b) => (b === S.sel) - (a === S.sel)).map(dot)];
  if (ids.length <= DENSE) todo.push(...ids.filter((id) => !key(id)).map(dot));
  layer.replaceChildren(...todo.flatMap(([label, x, y, rad]) => {
    const isQ = label === 'your question', w = isQ ? 110 : String(label).length * 8.5, h2 = 8, g = rad + 5;
    let best;
    for (const far of [0, 18, 36, 54]) for (const [dx, dy] of [[1, 0], [-1, 0], [0, -1], [0, 1], [1, -1], [-1, -1], [1, 1], [-1, 1]]) {
      const d = (g + far) * (dx && dy ? 0.7 : 1);
      const cx = Math.min(Math.max(x + dx * (d + w / 2), 32 + w / 2), W - 6 - w / 2);
      const cy = Math.min(Math.max(y + dy * (d + h2), 12), H - 36);
      const b = [cx - w / 2, cy - h2, cx + w / 2, cy + h2];
      const cost = far * 40 + boxes.reduce((n, [l, t, rr, bb, k]) => n + k * Math.max(0, Math.min(rr, b[2]) - Math.max(l, b[0])) * Math.max(0, Math.min(bb, b[3]) - Math.max(t, b[1])), 0);
      if (!best || cost < best.cost) best = { cost, cx, cy, b, far };
    }
    boxes.push([...best.b, 20]);
    const out = best.far ? [svg('line', { class: 'pointer', x1: x, y1: y, x2: best.cx, y2: best.cy })] : [];
    return [...out, svg('text', { class: `tagname${isQ ? ' mine' : ''}${key(label) ? ' strong' : ''}`, x: best.cx, y: best.cy, 'text-anchor': 'middle' }, label)];
  }));
}
function drawMap() {
  const box = $('map-wrap'), el = $('map-svg'), p = S.proj;
  S.map = null;
  if (!S.chunks.length) { el.replaceChildren(); box.hidden = true; $('empty-map').hidden = false; set('map-note', ''); return; }
  $('empty-map').hidden = true;
  if (!p?.available) { box.hidden = true; set('map-note', p?.reason || 'No map available.'); return; }
  box.hidden = false;
  const W = el.clientWidth || 600, H = 380, pad = 44;
  el.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const q = S.search?.projection?.query_point;
  const pts = p.points.slice();
  if (q) pts.push(q);
  const [x0, x1] = [Math.min(...pts.map((a) => a.x)), Math.max(...pts.map((a) => a.x))];
  const [y0, y1] = [Math.min(...pts.map((a) => a.y)), Math.max(...pts.map((a) => a.y))];
  const sx = (x) => (x1 === x0 ? W / 2 : pad + ((x - x0) / (x1 - x0)) * (W - 2 * pad));
  const sy = (y) => (y1 === y0 ? H / 2 : H - pad - ((y - y0) / (y1 - y0)) * (H - 2 * pad));
  const pct = (v) => Math.round(v * 100);
  const fresh = !el.querySelector('[data-testid="map-dot"]');
  const kids = [
    ...[1, 2, 3, 4, 5, 6, 7].map((i) => svg('line', { class: 'gridline', x1: (W * i) / 8, y1: 0, x2: (W * i) / 8, y2: H })),
    ...[1, 2, 3, 4].map((i) => svg('line', { class: 'gridline', x1: 0, y1: (H * i) / 5, x2: W, y2: (H * i) / 5 })),
    svg('line', { class: 'axis', x1: pad, y1: H - 8, x2: W - pad, y2: H - 8 }),
    svg('line', { class: 'axis', x1: 8, y1: pad, x2: 8, y2: H - pad }),
    svg('text', { x: W / 2, y: H - 14, 'text-anchor': 'middle', 'data-testid': 'axis-x' }, `PC1, ${pct(p.explained_variance[0])}% of variance`),
    svg('text', { x: 26, y: H / 2, 'text-anchor': 'middle', transform: `rotate(-90 26 ${H / 2})`, 'data-testid': 'axis-y' }, `PC2, ${pct(p.explained_variance[1])}% of variance`),
  ];
  const matches = new Set(Array.from(q ? S.search.results : [], (x) => x.chunk_id));
  const n = p.points.length, r = Math.max(4.5, Math.min(11, 0.3 * Math.sqrt(((W - 2 * pad) * (H - 2 * pad)) / n)));
  const star = q && [sx(q.x), sy(q.y)];
  // Matches choose first, so they stay closest to their true position.
  const order = p.points.map((a) => [a.chunk_id, sx(a.x), sy(a.y)]).sort((a, b) => matches.has(b[0]) - matches.has(a[0]));
  const at = spreadDots(order, r + 0.5, star ? [[...star, STAR + 2]] : [], W, H, pad);
  const moved = order.some(([id, x, y]) => at.get(id)[0] !== x || at.get(id)[1] !== y);
  S.map = { W, H, r, at, q: star, matches };
  el.classList.toggle('searched', matches.size > 0);
  if (star) {
    const [qx, qy] = star;
    S.search.results.forEach((x) => {
      const t = at.get(x.chunk_id);
      if (t) kids.push(svg('line', { class: 'tether', 'data-testid': 'map-line', x1: qx, y1: qy, x2: t[0], y2: t[1] }));
    });
    // A five-pointed star, STAR px to its tips, drawn around 0,0 and moved into place.
    kids.push(svg('path', {
      class: 'asked', 'data-testid': 'map-star', role: 'img', 'aria-label': 'your question',
      d: 'M0-13L3-4H12.5L5 2L8 11L0 5.5L-8 11L-5 2L-12.5-4H-3Z', transform: `translate(${qx} ${qy})`,
    }));
  }
  for (const c of S.chunks) {
    const t = at.get(c.chunk_id);
    if (!t) continue;
    kids.push(svg('g', {
      class: `point${fresh ? ' arrive' : ''}${matches.has(c.chunk_id) ? ' hitmark' : ''}`, 'data-testid': 'map-dot', 'data-chunk': c.chunk_id, style: tone(c.chunk_id),
      tabindex: 0, role: 'button', 'aria-label': `chunk ${c.chunk_id}`,
    }, svg('circle', { cx: t[0], cy: t[1], r, style: 'fill:var(--tone)' })));
  }
  // Ids sit beside the dots, in text colour: white on the palette fails 4.5:1 for most colours.
  kids.push(svg('g', { 'data-testid': 'map-labels', 'aria-hidden': 'true' }));
  el.replaceChildren(...kids);
  el.querySelectorAll('[data-testid="map-dot"]').forEach((g) => {
    const id = +g.dataset.chunk, tip = $('map-tip');
    const show = (x, y) => {
      const c = S.chunks.find((k) => k.chunk_id === id), r = box.getBoundingClientRect();
      tip.textContent = `chunk ${id}: ${clip(c.text, 160)}`;
      tip.hidden = false;
      tip.style.left = `${Math.max(0, Math.min(x - r.left + 12, r.width - 270))}px`;
      tip.style.top = `${y - r.top + 12}px`;
    };
    g.addEventListener('mousemove', (ev) => show(ev.clientX, ev.clientY));
    g.addEventListener('focus', () => { const b = g.getBoundingClientRect(); show(b.left, b.bottom); });
    g.addEventListener('mouseleave', () => { tip.hidden = true; });
    g.addEventListener('blur', () => { tip.hidden = true; });
  });
  if (S.sel) select(S.sel); else drawLabels();
  set('map-note', `These two axes keep ${pct(p.explained_variance[0] + p.explained_variance[1])}% of the variance of the ${S.chunks[0].embedding.length} numbers. The rest is thrown away, so distances on the map are only a rough guide.${moved ? ' Dots that would overlap are moved apart.' : ''}${n > DENSE ? ' With this many chunks, only matched and selected dots show their number. Point at any other dot to read it.' : ''}`);
}
let lastW = 0;
new ResizeObserver(() => {
  const w = $('map-svg').clientWidth;
  if (w && w !== lastW) { lastW = w; if (S.proj) drawMap(); }
}).observe($('map-svg'));

// ---- process ----
async function runProcess() {
  set('process-error');
  const raw = text.value, n = cps(raw.trim()).length; // the API strips before it checks the limit
  if (!n) return reject('process-error', 'process', 'Document is empty. Paste some text first.');
  if (n > 60000) return reject('process-error', 'process', `Document is too long: ${num(n)} characters. The limit is 60,000.`);
  if (S.busy) return;
  setBusy(true);
  const prev = ['embeddings', 'storage'].map((x) => $(`stage-${x}`).dataset.state);
  stage('document', 'completed'); stage('chunking', 'processing');
  try {
    let res;
    try {
      res = await api('POST', '/api/process', { text: raw, chunk_size: +sizeEl.value, chunk_overlap: +overEl.value });
    } catch (e) {
      // The old document is still stored and shown, so put its stages back.
      stage('chunking', 'failed'); stage('embeddings', prev[0]); stage('storage', prev[1]);
      set('process-error', e.message); log(`error: process: ${e.message}`, true);
      refreshStats();
      return;
    }
    clearSearch();
    stage('embeddings', 'waiting'); stage('storage', 'waiting');
    const dup = res.duplicate, k = res.chunks.length;
    const stagger = reduced() || dup ? 0 : Math.min(40, 900 / k);
    S.sel = null;
    renderChunking(res, 'chunked', stagger);
    const t = res.timings_ms;
    log(dup ? `process: duplicate, ${k} chunks reused, no embedding call`
      : `process: ${k} chunks from ${num(cps(res.document.text).length)} chars, chunking ${fms(t.chunking)}, embedding ${fms(t.embedding)}, storage ${fms(t.storage)}, replaced ${res.replaced_rows} rows`);
    const step = dup ? 0 : 400;
    await sleep(dup ? 0 : k * stagger + 300);
    stage('chunking', 'completed'); stage('embeddings', 'processing'); setBadges('embedding');
    await sleep(step);
    setBadges('embedded'); renderEmbeddings(res);
    stage('embeddings', 'completed'); stage('storage', 'processing');
    await sleep(step);
    setBadges('stored'); renderStorage(true); drawMap();
    stage('storage', 'completed');
    await refreshStats();
    flash($('metric-stored'));
    toast(dup ? 'Already processed' : `${k} vectors are now searchable.`);
  } finally {
    setBusy(false);
  }
}
$('btn-process').addEventListener('click', runProcess);

// ---- retrieval ----
const LINES = ['flow-line-1', 'flow-line-2', 'flow-line-3', 'flow-line-4'];
function fillLine(i, msg) {
  const li = $(LINES[i]);
  li.dataset.filled = 'true';
  li.querySelector('span').textContent = msg;
}
function resetLines() {
  const dflt = ['Waiting for a question.', 'Waiting.', 'Waiting.', 'Waiting.'];
  LINES.forEach((id, i) => { const li = $(id); li.dataset.filled = 'false'; li.querySelector('span').textContent = dflt[i]; });
}
function clearSearch() {
  S.search = null;
  resetLines();
  set('sql-text', 'Search to see the statement.');
  $('result-list').replaceChildren();
  $('empty-results').hidden = false;
  $('answer-box').hidden = true; set('answer-text', '');
  $('btn-answer').disabled = true;
  set('search-error'); set('answer-error');
  stage('retrieval', 'waiting'); stage('results', 'waiting');
  S.runs++;
}
async function runSearch(q) {
  set('search-error');
  q = q.trim();
  if (!q) return reject('search-error', 'search', 'Question is empty. Type a question first.');
  if (S.busy) return;
  setBusy(true);
  try {
    const my = ++S.runs;
    resetLines(); S.search = null; $('result-list').replaceChildren(); $('empty-results').hidden = false;
    $('answer-box').hidden = true; $('btn-answer').disabled = true;
    drawMap(); // drops the old star and lines
    stage('retrieval', 'processing'); stage('results', 'waiting');
    fillLine(0, `"${q}"`);
    let res;
    try {
      res = await api('POST', '/api/search', { query: q, top_k: +topkEl.value });
    } catch (e) {
      resetLines(); stage('retrieval', 'failed'); set('search-error', e.message); log(`error: search: ${e.message}`, true);
      refreshStats();
      return;
    }
    const best = res.results[0], t = res.timings_ms;
    log(`search: "${q}", top ${res.results.length}, best chunk ${best?.chunk_id} (${best?.similarity}), query embedding ${fms(t.query_embedding)}, vector search ${fms(t.vector_search)} over ${res.searched_rows} rows`);
    await sleep(275);
    fillLine(1, `${res.query_embedding.length} numbers in ${fms(t.query_embedding)}: [${first(res.query_embedding, 4)}, ...]`);
    await sleep(275);
    fillLine(2, `Compared with ${res.searched_rows} stored vectors in ${fms(t.vector_search)}`);
    set('sql-text', res.sql);
    await sleep(275);
    fillLine(3, res.results.map((r) => `chunk ${r.chunk_id} (${r.similarity})`).join(', '));
    stage('retrieval', 'completed');
    S.search = res;
    if (res.projection) S.proj = res.projection;
    $('empty-results').hidden = true;
    const list = $('result-list');
    for (const r of res.results) {
      const bar = h('div', { 'data-testid': 'result-bar' });
      bar.style.width = `${Math.max(0, Math.min(100, r.similarity * 100)).toFixed(2)}%`;
      list.append(h('article', { class: 'hit', 'data-testid': 'result-card', 'data-chunk': r.chunk_id, tabindex: 0, role: 'button', style: tone(r.chunk_id) },
        h('header', {}, h('b', {}, `#${r.rank}`), h('span', { class: 'number' }, `chunk ${r.chunk_id}`), h('span', {}, `${cps(r.text).length} chars`)),
        h('span', { class: 'score', 'data-testid': 'result-score' }, r.similarity.toFixed(4)),
        h('div', { class: 'gauge' }, bar), h('p', {}, r.text)));
      bar.animate([{ width: 0 }, { width: bar.style.width }], { duration: reduced() ? 0 : 450, easing: 'ease-out' });
      await sleep(90);
    }
    stage('results', 'completed');
    $('btn-answer').disabled = false;
    drawMap();
    await sleep(300);
    if (S.runs === my && best) select(best.chunk_id);
  } finally {
    setBusy(false);
  }
}
// A form: the button and Enter in the field both submit. A disabled submit button also blocks Enter, so the lock holds.
$('search-form').addEventListener('submit', (e) => { e.preventDefault(); runSearch($('query-input').value); });
[0, 1, 2, 3].forEach((i) => $(`chip-${i}`).addEventListener('click', (e) => {
  if (!S.busy) $('query-input').value = e.currentTarget.textContent;
  runSearch(e.currentTarget.textContent);
}));

// ---- answer ----
$('btn-answer').addEventListener('click', async () => {
  set('answer-error');
  if (!S.search) return set('answer-error', 'Search first, then generate an answer.');
  const btn = $('btn-answer'), my = S.runs;
  btn.disabled = true;
  try {
    const r = await api('POST', '/api/answer', { query: S.search.query, chunk_ids: S.search.results.map((x) => x.chunk_id) });
    if (S.runs !== my) return; // a newer search or a reset replaced these results
    const box = $('answer-text');
    stage('results', 'completed');
    $('answer-box').hidden = false;
    box.replaceChildren();
    const toks = r.answer.split(/(\[\d+\])|(\s+)/).filter(Boolean);
    log(`answer: ${toks.filter((x) => x.trim()).length} words, cited chunks ${r.cited.join(', ') || 'none'}`);
    for (const tk of toks) {
      const m = /^\[(\d+)\]$/.exec(tk);
      if (S.runs !== my) return;
      if (m && r.cited.includes(+m[1])) {
        box.append(h('button', { type: 'button', class: 'cite', 'data-testid': 'citation', 'data-chunk': m[1], style: tone(+m[1]) }, tk));
      } else box.append(tk);
      if (tk.trim() && !m) await sleep(40);
    }
  } catch (e) {
    if (S.runs !== my) return;
    stage('results', 'failed'); set('answer-error', e.message); log(`error: answer: ${e.message}`, true);
  }
  btn.disabled = false;
});

// ---- reset / restore ----
function clearAll() {
  S.doc = null; S.chunks = []; S.proj = null; S.sel = null;
  ['metric-doc-length', 'metric-chunks', 'metric-avg', 'metric-size-overlap', 'metric-chunking-time',
    'metric-model', 'metric-dims', 'metric-embeddings', 'metric-embed-time'].forEach((id) => set(id, '-'));
  $('empty-chunks').hidden = false; $('chunk-cols').hidden = true;
  $('empty-embeddings').hidden = false; $('emb-body').hidden = true;
  $('empty-storage').hidden = false; $('table-wrap').hidden = true;
  $('source-text').replaceChildren(); $('chunk-list').replaceChildren(); $('vector-list').replaceChildren(); $('table-body').replaceChildren();
  syncClips();
  clearSearch();
  drawMap();
  ['document', 'chunking', 'embeddings', 'storage'].forEach((s) => stage(s, 'waiting'));
}
function setPills() {
  const hl = S.health;
  const pill = (id, state, text) => { const p = $(id); p.dataset.state = state; p.querySelector('.label-value').textContent = text; };
  if (!hl) { pill('pill-model', 'error', 'unreachable'); pill('pill-db', 'error', 'unreachable'); return; }
  pill('pill-model', hl.model_loaded ? 'ok' : 'pending', `${modelName()} ${hl.model_loaded ? 'ready' : 'loading'}`);
  set('flow-model', modelName());
  // The newest stats answer beats the one health read made at load.
  const up = S.stats ? S.stats.connected : hl.database;
  pill('pill-db', up ? 'ok' : 'error', up ? `connected, pgvector ${S.stats?.pgvector_version || ''}`.trim() : 'not connected');
  $('btn-answer').hidden = !hl.answer?.enabled;
  $('answer-section').hidden = !hl.answer?.enabled;
}
async function loadHealth() {
  const waiting = S.health && !S.health.model_loaded; // keep polling through one failed poll while the model loads
  try { S.health = await api('GET', '/api/health'); } catch (e) { S.health = null; log(`error: health: ${e.message}`, true); }
  setPills();
  if (S.health ? !S.health.model_loaded : waiting) setTimeout(loadHealth, 2000);
}

async function init() {
  syncSliders(); updateCount();
  await loadHealth();
  await refreshStats();
  try {
    const res = await api('GET', '/api/document');
    if (!res) { log('load: no stored document'); return; }
    if (!text.value) { // a slow load must not overwrite text the user already pasted
      text.value = res.document.text; updateCount();
      sizeEl.value = res.document.chunk_size; syncSliders();
      overEl.value = res.document.chunk_overlap; syncSliders();
    }
    renderChunking(res, 'stored', 0);
    renderEmbeddings(res);
    renderStorage(false);
    ['document', 'chunking', 'embeddings', 'storage'].forEach((x) => stage(x, 'completed'));
    drawMap();
    log(`load: restored document with ${res.chunks.length} chunks`);
  } catch (e) {
    log(`error: load: ${e.message}`, true);
    set('process-error', e.message);
  }
}
init();
