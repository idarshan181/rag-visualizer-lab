// Click flow 1 to 7 plus reload, in headless Chromium. Asserts shapes and behaviour, not mock numbers.
// Usage: node tests/clickflow.mjs [baseUrl]
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';

const PW = process.env.PLAYWRIGHT_PATH || 'playwright';
let chromium;
try {
  ({ chromium } = await import(PW));
} catch (e) {
  console.error(`Cannot import Playwright from ${PW}: ${e.message}\nSet PLAYWRIGHT_PATH to its index.mjs.`);
  process.exit(2);
}

const base = new URL(process.argv[2] || 'http://127.0.0.1:5105').origin;
const shots = process.env.SHOTS_DIR || path.join(os.tmpdir(), 'rag-shots');
fs.mkdirSync(shots, { recursive: true });
let failed = false;

const health = await fetch(`${base}/api/health`).then((r) => r.json()).catch(() => {
  console.error(`Cannot reach ${base}. Start the server first.`);
  process.exit(2);
});

async function run(label, viewport) {
  await fetch(`${base}/api/reset`, { method: 'DELETE' });
  const ctx = await browser.newContext({ viewport });
  const page = await ctx.newPage();
  const problems = [];
  const processReqs = [];
  page.on('console', (m) => { if (m.type() === 'error') problems.push(`console error: ${m.text()}`); });
  page.on('pageerror', (e) => problems.push(`page error: ${e.message}`));
  page.on('request', (r) => {
    const u = r.url();
    if (u.startsWith('data:')) return;
    if (new URL(u).origin !== base) problems.push(`external request: ${u}`);
    if (u.endsWith('/api/process')) processReqs.push(u);
  });

  const T = (id) => page.locator(`[data-testid="${id}"]`);
  const num = async (id) => Number((await T(id).textContent()).replace(/[^\d.]/g, ''));
  const state = (name) => T(`stage-${name}`).getAttribute('data-state');
  const W = { timeout: 15000 };
  let k = 0;

  async function step(name, fn) {
    try {
      await fn();
      console.log(`ok   ${label} ${name}`);
    } catch (e) {
      failed = true;
      console.log(`FAIL ${label} ${name}: ${e.message.split('\n')[0]}`);
    }
  }
  const noOverflow = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'horizontal overflow');
  const lastLog = async () => (await T('log-list').locator('li').first().textContent());
  // Text under 14 px, and key numbers under 28 px, on whatever is on screen now.
  const fontScan = async () => {
    const r = await page.evaluate(() => ({
      small: [...document.querySelectorAll('body *')].filter((e) =>
        [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()) && e.getClientRects().length
        && getComputedStyle(e).visibility === 'visible' && !e.closest('script,style') && parseFloat(getComputedStyle(e).fontSize) < 14)
        .map((e) => `${e.tagName}.${e.className}:${getComputedStyle(e).fontSize}`),
      bigNums: [...document.querySelectorAll('.figures dd:not(.wordy, .words), [data-testid="result-score"]')]
        .filter((e) => parseFloat(getComputedStyle(e).fontSize) < 28).map((e) => e.dataset.testid),
    }));
    assert.deepEqual(r.small, [], `text under 14px: ${r.small.slice(0, 5)}`);
    assert.deepEqual(r.bigNums, [], 'key numbers under 28px');
  };

  // Every dot can be clicked at its centre, no two labels touch, nothing runs past the plot, and key chunks carry their id.
  const mapCheck = async (name) => {
    await T('map-svg').evaluate((e) => e.scrollIntoView({ block: 'center', behavior: 'instant' }));
    await page.waitForTimeout(500);
    const r = await page.evaluate(() => {
      const box = (e) => e.getBoundingClientRect(), plot = box(document.querySelector('[data-testid="map-svg"]'));
      const dots = [...document.querySelectorAll('[data-testid="map-dot"]')], labels = [...document.querySelectorAll('[data-testid="map-labels"] text')];
      const hidden = dots.filter((g) => {
        const c = box(g.querySelector('circle'));
        return document.elementFromPoint(c.left + c.width / 2, c.top + c.height / 2)?.closest('[data-testid="map-dot"]') !== g;
      });
      const outside = labels.filter((t) => { const b = box(t); return b.left < plot.left || b.right > plot.right || b.top < plot.top || b.bottom > plot.bottom; });
      const touch = labels.filter((t, i) => labels.slice(i + 1).some((u) => {
        const a = box(t), b = box(u);
        return a.left < b.right && b.left < a.right && a.top + 2 < b.bottom - 2 && b.top + 2 < a.bottom - 2;
      }));
      const names = labels.map((t) => t.textContent);
      return {
        hidden: hidden.map((g) => g.dataset.chunk), outside: outside.map((t) => t.textContent), touch: touch.map((t) => t.textContent), names, dots: dots.length,
        unnamed: dots.filter((g) => g.matches('.hitmark, .picked') && !names.includes(g.dataset.chunk)).map((g) => g.dataset.chunk),
      };
    });
    for (const key of ['hidden', 'outside', 'touch', 'unnamed']) assert.deepEqual(r[key], [], `${name}: ${key}`);
    return r;
  };

  await step('1 load: pills and empty states', async () => {
    await page.goto(base);
    await T('pill-model').filter({ hasText: /Model: .+ ready/ }).waitFor(W);
    await T('pill-db').filter({ hasText: /PostgreSQL: connected, pgvector \S+/ }).waitFor(W);
    for (const s of ['document', 'chunking', 'embeddings', 'storage', 'retrieval', 'results']) {
      assert.equal(await state(s), 'waiting', `stage ${s}`);
    }
    for (const id of ['empty-chunks', 'empty-embeddings', 'empty-storage', 'empty-results', 'empty-map']) await T(id).waitFor({ state: 'visible', ...W });
    await page.waitForFunction(() => document.querySelector('[data-testid="metric-stored"]').textContent.trim() === '0', null, W);
  });

  await step('2 load sample document', async () => {
    await T('btn-sample').click();
    const v = await T('text-input').inputValue();
    assert.ok(v.length > 1000, 'textarea filled');
    assert.equal((await T('char-count').textContent()).trim(), `${[...v].length.toLocaleString('en-US')} characters`);
  });

  await step('3 process document, then duplicate', async () => {
    await T('btn-process').click();
    await T('toast').filter({ hasText: /\d+ vectors are now searchable\./ }).waitFor(W);
    for (const s of ['document', 'chunking', 'embeddings', 'storage']) assert.equal(await state(s), 'completed', `stage ${s}`);
    k = await T('chunk-card').count();
    assert.equal(Number((await T('toast').textContent()).match(/(\d+) vectors/)[1]), k, 'toast count');
    assert.match(await lastLog(), /process:/);
    assert.ok(k >= 3, `at least 3 chunks, got ${k}`);
    assert.equal(await num('metric-chunks'), k);
    assert.equal(await T('vector-row').count(), k);
    assert.equal(await T('table-row').count(), k);
    assert.equal(await T('map-dot').count(), k);
    assert.equal(await T('chunk-badge').count(), k);
    assert.equal(await T('chunk-badge').evaluateAll((els) => els.every((e) => e.textContent === 'stored')), true, 'badges stored');
    assert.equal(await num('metric-stored'), k);
    assert.ok((await T('source-span').count()) > 0, 'source highlighted');
    await T('btn-process').click();
    await T('toast').filter({ hasText: 'Already processed' }).waitFor(W);
    assert.match(await lastLog(), /process:/);
    assert.equal(await T('chunk-card').count(), k);
    await noOverflow();
  });

  await step('4 empty and too-long text: inline error, no request', async () => {
    const before = processReqs.length;
    await T('btn-clear').click();
    await T('btn-process').click();
    await T('process-error').filter({ hasText: 'Document is empty. Paste some text first.' }).waitFor(W);
    assert.match(await lastLog(), /process:/);
    await T('text-input').fill('a'.repeat(60001));
    assert.ok(await T('char-count').evaluate((e) => e.classList.contains('over')), 'counter red');
    await T('btn-process').click();
    assert.match(await T('process-error').textContent(), /60,000/);
    await page.waitForTimeout(300);
    assert.equal(processReqs.length, before, 'no /api/process request');
    await T('btn-sample').click();
  });

  await step('5 search, select everywhere, show all 384', async () => {
    // Record when each flow line fills, to check the order.
    await page.evaluate(() => {
      window.__fills = [];
      [1, 2, 3, 4].forEach((i) => new MutationObserver(() => {
        if (!window.__fills.some((f) => f.i === i)) window.__fills.push({ i, t: performance.now() });
      }).observe(document.querySelector(`[data-testid="flow-line-${i}"]`), { attributeFilter: ['data-filled'] }));
    });
    // Busy timeline: every change of Search's disabled state, to prove one lock and one release per action.
    await page.evaluate(() => {
      window.__busy = [];
      const b = document.querySelector('[data-testid="btn-search"]');
      new MutationObserver(() => {
        const d = b.disabled;
        if (window.__busy.at(-1) !== d) window.__busy.push(d);
      }).observe(b, { attributeFilter: ['disabled'] });
    });
    await T('topk-slider').fill('5');
    await T('query-input').fill('What is Retrieval Augmented Generation?');
    await T('btn-search').click();
    await T('flow-line-4').and(page.locator('[data-filled="true"]')).waitFor(W);
    for (const i of [1, 2, 3, 4]) assert.equal(await T(`flow-line-${i}`).getAttribute('data-filled'), 'true');
    const order = await page.evaluate(() => window.__fills.map((f) => f.i));
    assert.deepEqual(order, [1, 2, 3, 4], 'flow lines fill in order');
    await T('result-card').first().waitFor(W);
    await T('stage-results').and(page.locator('[data-state="completed"]')).waitFor(W);
    // Results are visible, but the run still has a pause left: the lock must still hold, and release exactly once.
    assert.equal(await T('btn-search').isDisabled(), true, 'search still locked when results appear');
    await page.waitForFunction(() => !document.querySelector('[data-testid="btn-search"]').disabled, null, W);
    assert.deepEqual(await page.evaluate(() => window.__busy), [true, false], 'one lock, one release');
    await T('btn-search').click();
    assert.equal(await T('btn-search').isDisabled(), true, 'search locked during a second run');
    assert.equal(await T('stage-retrieval').getAttribute('data-state'), 'processing');
    await page.waitForFunction(() => !document.querySelector('[data-testid="btn-search"]').disabled, null, W);
    assert.deepEqual(await page.evaluate(() => window.__busy), [true, false, true, false], 'second run: one lock, one release');
    await page.waitForTimeout(1200);
    assert.equal(await T('result-card').count(), Math.min(5, k));
    assert.match(await T('sql-text').textContent(), /LIMIT 5;$/);
    assert.match(await T('axis-x').textContent(), /PC1, \d+% of variance/);
    assert.match(await T('axis-y').textContent(), /PC2, \d+% of variance/);
    assert.match(await T('result-score').first().textContent(), /^\d\.\d{4}$/);
    assert.match(await lastLog(), /search:/);
    const widths = await T('result-bar').evaluateAll((els) => els.map((e) => parseFloat(e.style.width)));
    assert.ok(widths.every((w, i) => w > 0 && (i === 0 || w <= widths[i - 1])), `bar widths in order: ${widths}`);
    assert.equal(await T('map-star').count(), 1);
    assert.ok((await T('map-line').count()) >= 1, 'dashed line');
    const best = await T('result-card').first().getAttribute('data-chunk');
    await page.waitForFunction((id) => ['chunk-card', 'table-row'].every((t) =>
      document.querySelector(`[data-testid="${t}"][data-chunk="${id}"]`)?.classList.contains('picked')), best, W);
    // select everywhere: click a different chunk card
    const other = await T('chunk-card').evaluateAll((els, b) => els.map((e) => e.dataset.chunk).find((c) => c !== b), best);
    await page.locator(`[data-testid="chunk-card"][data-chunk="${other}"]`).click();
    assert.match(await lastLog(), new RegExp(`select: chunk ${other}`));
    assert.equal((await mapCheck('sample map')).names.length, k + 1, 'every id plus the question');
    await page.waitForFunction((id) => ['source-span', 'vector-row', 'table-row', 'map-dot', 'chunk-card'].every((t) =>
      [...document.querySelectorAll(`[data-testid="${t}"]`)].some((e) => (e.dataset.chunks || e.dataset.chunk).split(' ').includes(id) && e.classList.contains('picked'))), other, W);
    // the selection is visible: the selected dot has a different stroke, the selected rows sit inside their scroll boxes
    const stroke = (sel) => page.locator(sel).locator('circle').first().evaluate((e) => getComputedStyle(e).stroke);
    assert.notEqual(await stroke(`[data-testid="map-dot"].picked`), await stroke(`[data-testid="map-dot"]:not(.picked)`), 'selected dot looks selected');
    await page.waitForTimeout(700); // smooth scroll
    for (const [box, row] of [['table-wrap', 'table-row'], ['vector-list', 'vector-row']]) {
      const inside = await page.evaluate(([b, r]) => {
        const c = document.querySelector(`[data-testid="${b}"]`).getBoundingClientRect();
        const e = document.querySelector(`[data-testid="${r}"].picked`).getBoundingClientRect();
        return e.top >= c.top - 1 && e.bottom <= c.bottom + 1;
      }, [box, row]);
      assert.ok(inside, `${row} scrolled into ${box}`);
    }
    // 384-cell strips: always all cells, never blank
    const strips = await T('vector-strip').evaluateAll((els) => els.map((c) => ({
      cells: c.dataset.cells, w: c.width, ink: c.getContext('2d').getImageData(0, 0, c.width, 1).data.some((v, i) => i % 4 === 3 && v > 0),
    })));
    assert.equal(strips.length, k);
    assert.ok(strips.every((x) => x.cells === '384' && x.w === 384 && x.ink), 'every strip has 384 painted cells');
    const nums = () => T('vector-row').and(page.locator('.picked')).locator('[data-testid="vector-nums"]').textContent();
    assert.equal((await nums()).split(', ').length, 6, '6 numbers before the toggle');
    await T('toggle-all384').click();
    assert.equal((await nums()).split(', ').length, 384, '384 numbers after the toggle');
    assert.match(await lastLog(), /embeddings:/);
    await fontScan();
    await noOverflow();
  });

  await step(health.answer?.enabled ? '6 generate answer' : '6 answer: skip (answer step off)', async () => {
    if (!health.answer?.enabled) {
      assert.equal(await T('btn-answer').isVisible(), false, 'answer button hidden');
      await fontScan();
      return;
    }
    await T('btn-answer').click();
    await T('citation').first().waitFor(W);
    await page.waitForFunction(() => !document.querySelector('[data-testid="btn-answer"]').disabled, null, W);
    assert.ok((await T('answer-text').textContent()).length > 10);
    const cite = await T('citation').first().getAttribute('data-chunk');
    const other = await T('chunk-card').evaluateAll((els, b) => els.map((e) => e.dataset.chunk).find((c) => c !== b), cite);
    assert.match(await lastLog(), /answer:/);
    await page.locator(`[data-testid="chunk-card"][data-chunk="${other}"]`).click();
    await T('citation').first().click();
    await page.waitForFunction((id) => document.querySelector(`[data-testid="chunk-card"][data-chunk="${id}"]`).classList.contains('picked'), cite, W);
    await fontScan();
  });

  await step('reload: document comes back', async () => {
    await page.reload();
    await page.waitForFunction((k) => document.querySelectorAll('[data-testid="chunk-card"]').length === k, k, W);
    assert.ok((await T('source-span').count()) > 0, 'highlights');
    assert.ok((await T('text-input').inputValue()).length > 0, 'textarea restored');
    for (const s of ['document', 'chunking', 'embeddings', 'storage']) assert.equal(await state(s), 'completed', `stage ${s}`);
    assert.equal(await T('table-row').count(), k);
    assert.equal(await T('map-dot').count(), k);
  });

  await step('7 reset database', async () => {
    await T('btn-reset').click();
    await T('reset-confirm').waitFor({ state: 'visible', ...W });
    await T('btn-reset-cancel').click();
    assert.equal(await T('table-row').count(), k, 'rows stay after Cancel');
    assert.match(await lastLog(), /reset:/);
    // Hold the DELETE open: Process and Search must be locked meanwhile, then free again.
    await page.route('**/api/reset', async (route) => { await new Promise((r) => setTimeout(r, 600)); await route.continue(); });
    await T('btn-reset').click();
    await T('btn-reset-yes').click();
    assert.equal(await T('btn-process').isDisabled(), true, 'process locked during reset');
    assert.equal(await T('btn-search').isDisabled(), true, 'search locked during reset');
    await page.waitForFunction(() => document.querySelector('[data-testid="metric-stored"]').textContent.trim() === '0', null, W);
    for (const id of ['chunk-card', 'vector-row', 'table-row', 'map-dot', 'result-card']) assert.equal(await T(id).count(), 0, id);
    for (const id of ['empty-chunks', 'empty-embeddings', 'empty-storage', 'empty-results', 'empty-map']) assert.equal(await T(id).isVisible(), true, id);
    for (const s of ['document', 'chunking', 'embeddings', 'storage', 'retrieval', 'results']) assert.equal(await state(s), 'waiting', `stage ${s}`);
    await page.unroute('**/api/reset');
    assert.equal(await T('btn-process').isDisabled(), false, 'process free after reset');
    assert.equal((await fetch(`${base}/api/document`)).status, 204);
    assert.match(await lastLog(), /reset:/);
    assert.equal(await T('text-input').inputValue(), '', 'text cleared');
    assert.equal(await T('query-input').inputValue(), '', 'question cleared');
    assert.equal(await T('char-count').textContent(), '0 characters');
  });

  await step('8 map with hundreds of chunks', async () => {
    const words = 'network river garden engine market signal teacher planet kitchen bridge doctor forest camera history music window ocean'.split(' ');
    let big = '';
    for (let i = 0; big.length < 54000; i++) big += `The ${Array.from({ length: 9 }, (_, j) => words[(i * (j + 3) + j * j) % 17]).join(' ')} ${i}. `;
    await T('text-input').fill(big);
    await T('size-slider').fill('200');
    await T('overlap-slider').fill('50');
    await T('btn-process').click();
    await T('toast').filter({ hasText: /\d+ vectors are now searchable\./ }).waitFor(W);
    // The toast must not sit on the status pills, at the top of the page.
    await page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' }));
    const overlap = await page.evaluate(() => {
      const t = document.querySelector('[data-testid="toast"]').getBoundingClientRect();
      return ['pill-model', 'pill-db'].some((id) => {
        const p = document.querySelector(`[data-testid="${id}"]`).getBoundingClientRect();
        return t.left < p.right && p.left < t.right && t.top < p.bottom && p.top < t.bottom;
      });
    });
    assert.equal(overlap, false, 'toast covers a pill');
    const plain = await mapCheck('big map');
    assert.ok(plain.dots > 300, `over 300 dots, got ${plain.dots}`);
    assert.equal(plain.names.length, 0, 'no id labels before a search or a selection');
    await T('topk-slider').fill('10');
    await T('query-input').fill('Which doctor plays music near the ocean?');
    await T('btn-search').click();
    await page.waitForFunction(() => document.querySelector('[data-testid="map-star"]') && !document.querySelector('[data-testid="btn-search"]').disabled, null, W);
    assert.equal((await mapCheck('big map, search')).names.length, 11, 'ten matches plus the question');
    await T('map-dot').nth(200).click();
    assert.match(await lastLog(), /select: chunk 201/);
    await mapCheck('big map, selection');
  });

  await step('9 sticky bars, long boxes, log', async () => {
    // A rail link brings the section to rest below the sticky bars.
    await page.locator('[data-testid="stage-storage"] a').click();
    await page.waitForTimeout(1200);
    const gap = await page.evaluate(() => document.querySelector('#shelf').getBoundingClientRect().top
      - Math.max(0, ...['.tabs'].map((s) => document.querySelector(s)).filter((e) => getComputedStyle(e).position === 'sticky').map((e) => e.getBoundingClientRect().bottom)));
    assert.ok(gap >= 0 && gap < 40, `section starts ${gap}px below the bars`);
    for (const id of ['source-text', 'chunk-list', 'vector-list', 'table-wrap']) {
      const box = T(id), more = T(`more-${id}`), phone = viewport.width <= 560;
      assert.equal(await more.isVisible(), phone, `${id}: "Show all" on a phone only`);
      if (!phone) continue;
      assert.equal(await box.evaluate((e) => getComputedStyle(e).overflowY), 'hidden', `${id} does not scroll on its own`);
      await more.click();
      assert.ok(await box.evaluate((e) => e.scrollHeight <= e.clientHeight + 1), `${id} opens in full`);
      await more.click();
      assert.ok((await box.boundingBox()).height <= 280, `${id} closes again`);
    }
    await page.evaluate(() => { for (let i = 0; i < 250; i++) log(`fill ${i}`); });
    assert.equal(await T('log-list').locator('li').count(), 200, 'log keeps 200 lines');
    await T('btn-log-clear').click();
    assert.equal(await T('log-list').locator('li').count(), 0, 'log cleared');
  });

  await step('checks: overflow, console, requests', async () => {
    await noOverflow();
    assert.deepEqual(problems, []);
  });

  // leave something to look at in the screenshot: reprocess and search
  try {
    await T('btn-sample').click();
    await T('btn-process').click();
    await T('toast').filter({ hasText: /\d+ vectors are now searchable\./ }).waitFor(W);
    await T('chip-0').click();
    await page.waitForTimeout(2500);
  } catch { /* screenshot only */ }
  const file = path.join(shots, `clickflow-${label}.png`);
  await page.screenshot({ path: file, fullPage: true });
  console.log(`shot ${file}`);
  await ctx.close();
  await fetch(`${base}/api/reset`, { method: 'DELETE' });
}

const browser = await chromium.launch({ headless: true });
try {
  await run('1280x800', { width: 1280, height: 800 });
  await run('390x844', { width: 390, height: 844 });
} finally {
  await browser.close();
}
process.exit(failed ? 1 : 0);
