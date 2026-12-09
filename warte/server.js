// Warte reference server. Zero dependencies: Node's http module, Server-Sent Events
// for live state, JSON POST for actions. Every screen (bus, tram, demo) gets the same stream.
//
//   node server.js            then open http://localhost:8080
//   PORT=9000 SPEED=2 node server.js

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Simulation } from './src/sim.js';

const ROOT = fileURLToPath(new URL('.', import.meta.url));
const PORT = Number(process.env.PORT) || 8080;
const sim = new Simulation({ speed: Number(process.env.SPEED) || 1 });
const clients = new Set();

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml' };
const STATIC = { '/': 'public/index.html', '/bus': 'public/bus.html', '/tram': 'public/tram.html' };

function broadcast() {
  const data = `data: ${JSON.stringify(sim.snapshot())}\n\n`;
  for (const res of clients) res.write(data);
}

// Push on every engine change plus a steady heartbeat so countdowns stay live.
let pending = false;
sim.onChange(() => {
  if (pending) return;
  pending = true;
  queueMicrotask(() => { pending = false; broadcast(); });
});
setInterval(() => sim.step(), 250);

async function readJson(req) {
  let body = '';
  for await (const chunk of req) {
    body += chunk;
    if (body.length > 10_000) throw new Error('body too large');
  }
  return body ? JSON.parse(body) : {};
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');

  if (url.pathname === '/api/events') {
    res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' });
    res.write(`data: ${JSON.stringify(sim.snapshot())}\n\n`);
    clients.add(res);
    req.on('close', () => clients.delete(res));
    return;
  }

  if (url.pathname === '/api/action' && req.method === 'POST') {
    try {
      const result = sim.act(await readJson(req));
      res.writeHead(result.ok ? 200 : 409, { 'content-type': 'application/json' });
      res.end(JSON.stringify(result));
    } catch (err) {
      res.writeHead(400, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: false, reason: err.message }));
    }
    return;
  }

  if (url.pathname === '/api/health') {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ ok: true, clients: clients.size }));
    return;
  }

  const clean = normalize(decodeURIComponent(url.pathname)).replace(/^[/\\]+/, '');
  const rel = STATIC[url.pathname] ?? (clean.startsWith('src/') ? clean : `public/${clean}`);
  if (rel.includes('..')) {
    res.writeHead(404).end('Not found');
    return;
  }
  try {
    const body = await readFile(join(ROOT, rel));
    res.writeHead(200, { 'content-type': TYPES[extname(rel)] ?? 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404).end('Not found');
  }
});

server.listen(PORT, () => {
  console.log(`Warte running on http://localhost:${PORT}`);
  console.log(`  demo         http://localhost:${PORT}/`);
  console.log(`  bus screen   http://localhost:${PORT}/bus?id=bus-42`);
  console.log(`  tram cab     http://localhost:${PORT}/tram?id=tram-4`);
});
