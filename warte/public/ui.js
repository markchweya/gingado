// Screens for Warte. Each render function turns a state snapshot into HTML; `patch`
// morphs it into the live DOM so buttons stay put while countdowns tick.

import { Simulation } from '../src/sim.js';

const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const secs = (ms) => Math.max(0, Math.ceil(ms / 1000));
const mmss = (ms) => { const s = secs(ms); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
const clock = (ms) => new Date(ms).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
const badge = (line) => `<span class="lb l${esc(line)}">${esc(line)}</span>`;

// ---------- DOM patching ----------
function morph(from, to) {
  for (const a of [...from.attributes]) if (!to.hasAttribute(a.name)) from.removeAttribute(a.name);
  for (const a of [...to.attributes]) if (from.getAttribute(a.name) !== a.value) from.setAttribute(a.name, a.value);
  const fc = [...from.childNodes];
  const tc = [...to.childNodes];
  tc.forEach((t, i) => {
    const f = fc[i];
    if (!f) from.appendChild(t);
    else if (f.nodeType !== t.nodeType || f.nodeName !== t.nodeName) from.replaceChild(t, f);
    else if (f.nodeType === 3) { if (f.nodeValue !== t.nodeValue) f.nodeValue = t.nodeValue; }
    else if (f.nodeType === 1) morph(f, t);
  });
  for (let i = tc.length; i < fc.length; i++) fc[i].remove();
}
export function patch(el, html) {
  const next = el.cloneNode(false);
  next.innerHTML = html;
  morph(el, next);
}

// ---------- Transports: the same screens run on one page or across devices ----------
export function localTransport({ speed = 1 } = {}) {
  const sim = new Simulation({ speed });
  setInterval(() => sim.step(), 250);
  return {
    mode: 'local',
    subscribe(fn) { fn(sim.snapshot()); return sim.onChange(fn); },
    act: async (a) => sim.act(a),
  };
}

export function remoteTransport(base = '') {
  return {
    mode: 'remote',
    subscribe(fn) {
      const es = new EventSource(`${base}/api/events`);
      es.onmessage = (e) => fn(JSON.parse(e.data));
      return () => es.close();
    },
    act: async (a) => (await fetch(`${base}/api/action`, {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(a),
    })).json(),
  };
}

// ---------- Bus passenger screen ----------
function connAction(c, now) {
  const r = c.request;
  if (r?.status === 'pending') return `<div class="state wait pulse">Asking the driver…<small>${r.riders} ${r.riders === 1 ? 'rider' : 'riders'} on this bus</small></div>`;
  if (r?.status === 'holding') return `<div class="state ok">Tram ${esc(c.tram.line)} waits for you<small>Platform ${esc(c.platform)} · until ${clock(r.holdUntil)}</small></div>`;
  if (r?.status === 'declined') return `<div class="state no">Driver can't wait<small>${esc(r.reason)}</small></div>`;
  switch (c.verdict) {
    case 'holdable':
      return `<button class="warte" data-act="press" data-tram="${esc(c.tram.id)}" aria-label="Ask tram ${esc(c.tram.line)} to wait"><span>WARTE</span><small>Ask to wait ${c.holdSec} s</small></button>`;
    case 'no-hold-needed':
      return `<div class="state soft">You'll make it<small>${secs(c.departAt - c.readyAt)} s to spare</small></div>`;
    case 'too-late':
      return `<div class="state off">Can't be held<small>Needs ${c.holdSec} s, limit ${c.budgetSec} s</small></div>`;
    case 'locked':
      return `<div class="state off">Button opens soon<small>in ${mmss(c.unlocksInSec * 1000)}</small></div>`;
    default:
      return `<div class="state off">Departing</div>`;
  }
}

export function renderBus(snap, busId) {
  const now = snap.now;
  const bus = snap.vehicles.find((v) => v.id === busId);
  if (!bus) {
    return `<div class="done"><b>Transfer stop passed</b>This bus has left Central Station.<br>Restart the scenario to ride again.</div>`;
  }
  const stop = snap.network.stops[bus.stopId]?.name ?? bus.stopId;
  const arriving = bus.arriveAt - now;
  const conns = (snap.connections[busId] ?? []).filter((c) => c.verdict !== 'departed');
  return `
    <div class="bhead"><div class="to">${badge(bus.line)} towards ${esc(bus.headsign)}</div><div class="clock">${clock(now)}</div></div>
    <div class="next"><div><small>${arriving > 0 ? 'Next stop' : 'Now at'}</small><b>${esc(stop)}</b></div>
      <div class="eta">${arriving > 0 ? mmss(arriving) : 'Doors open'}</div></div>
    <div class="conns"><h3>Change here for trams</h3>
      ${conns.map((c) => `
        <div class="conn">
          ${badge(c.tram.line)}
          <div class="dest"><b>${esc(c.tram.headsign)}</b><small>Platform ${esc(c.platform)} · ${c.walkSec} s walk</small></div>
          <div class="dep"><b class="${c.departAt > c.tram.scheduledDepartAt ? 'held' : ''}">${mmss(c.departAt - now)}</b><small>${clock(c.departAt)}</small></div>
          <div class="act">${connAction(c, now)}</div>
        </div>`).join('') || '<p class="note">No trams leave from here in the next few minutes.</p>'}
    </div>`;
}

// ---------- Tram cab display ----------
export function renderTram(snap, tramId) {
  const now = snap.now;
  const tram = snap.vehicles.find((v) => v.id === tramId);
  const reqs = snap.requests.filter((r) => r.tramId === tramId).sort((a, b) => b.createdAt - a.createdAt);
  if (!tram) {
    const o = snap.scene?.outcomes?.[tramId];
    return `<div class="done"><b>Departed</b>${o ? `Left ${o.heldSec ? `${o.heldSec} s late after holding` : 'on time'}.` : 'This tram has left the stop.'}</div>`;
  }
  const bus = snap.vehicles.find((v) => v.kind === 'bus');
  const extra = secs(tram.departAt - tram.scheduledDepartAt);
  const active = reqs.find((r) => r.status === 'pending' || r.status === 'holding');
  const last = reqs[0];

  let card;
  if (active?.status === 'pending') {
    const left = active.decideBy - now;
    const pct = Math.max(0, Math.min(100, (left / (snap.policy.driverDecisionSec * 1000)) * 100));
    card = `<div class="card ask" role="alert">
      <h3>Wait request · bus ${esc(active.busLine)}</h3>
      <div class="big">+${active.holdSec} s</div>
      <div class="facts"><div><span>Transferring</span>${active.riders} ${active.riders === 1 ? 'rider' : 'riders'}</div>
        <div><span>Bus arrives</span>${bus ? (bus.arriveAt > now ? `in ${mmss(bus.arriveAt - now)}` : 'at stop') : '—'}</div></div>
      <div class="bar" aria-hidden="true"><i style="width:${pct.toFixed(1)}%"></i></div>
      <div class="note">Holds automatically in ${secs(left)} s unless you decline.</div>
      <div class="acts"><button class="yes" data-act="accept" data-req="${esc(active.id)}">Hold</button>
        <button class="no" data-act="decline" data-req="${esc(active.id)}">Can't wait</button></div>
    </div>`;
  } else if (active?.status === 'holding') {
    card = `<div class="card hold">
      <h3>Holding for bus ${esc(active.busLine)}</h3>
      <div class="big">+${secs(active.holdUntil - tram.scheduledDepartAt)} s</div>
      <div class="facts"><div><span>Riders</span>${active.riders} coming</div>
        <div><span>Bus</span>${bus ? (bus.arriveAt > now ? `arrives in ${mmss(bus.arriveAt - now)}` : 'at stop, riders walking') : 'left'}</div></div>
      <div class="note">Doors close at ${clock(active.holdUntil)}. Hold never exceeds ${snap.policy.maxHoldSec} s.</div>
    </div>`;
  } else {
    const msg = last?.status === 'declined' ? 'You declined the last request.' : last?.status === 'released' ? 'Hold finished.' : 'Riders on approaching buses can ask you to wait.';
    card = `<div class="card idle"><b>No wait requests</b>${esc(msg)}</div>`;
  }

  return `
    <div class="thead">
      <div class="to">${badge(tram.line)}<div><b>${esc(tram.headsign)}</b><small>${esc(snap.network.stops[tram.stopId]?.name)} · platform ${esc(snap.network.transfers[tram.stopId]?.platform)}</small></div></div>
      <div class="tdep"><b>${mmss(tram.departAt - now)}</b><small>dep ${clock(tram.departAt)} ${extra ? `<span class="plus">+${extra} s</span>` : ''}</small></div>
    </div>
    ${card}`;
}

// ---------- Street scene ----------
const LINE_COLOURS = { 2: '#e0312b', 4: '#1f6fd1', 7: '#13a05a', 42: '#7a2ea0' };

export function renderStreet(svg, snap) {
  const W = svg.clientWidth || 800;
  const H = svg.clientHeight || 230;
  const s = snap.scene;
  if (!s) return;
  const now = snap.now;
  const ink = getComputedStyle(svg).color;
  const busW = Math.min(150, W * 0.2);
  const stopX = W * 0.34;
  const roadY = H - 62;
  const busX = -busW + (stopX - busW / 2 + busW) * s.bus.progress;
  const trackX = W * 0.5;
  const trackW = W - trackX - 16;
  const lanes = ['tram-2', 'tram-4', 'tram-7'];
  const laneY = (i) => 22 + i * 38;
  const trams = new Map(snap.vehicles.filter((v) => v.kind === 'tram').map((v) => [v.id, v]));
  const holding = new Set(snap.requests.filter((r) => r.status === 'holding').map((r) => r.tramId));
  const tramW = Math.min(trackW * 0.8, 260);

  let out = `<rect x="0" y="${roadY - 6}" width="${W}" height="56" fill="#2a3138"/>
    <line x1="0" x2="${W}" y1="${roadY + 22}" y2="${roadY + 22}" stroke="#fff" stroke-opacity=".5" stroke-dasharray="18 14" stroke-width="2"/>
    <rect x="0" y="${roadY - 14}" width="${W}" height="8" fill="${ink}" fill-opacity=".12"/>
    <g transform="translate(${stopX + busW / 2 + 10},${roadY - 64})"><rect x="-2" y="0" width="4" height="52" fill="${ink}" fill-opacity=".5"/>
      <circle cx="0" cy="0" r="13" fill="#00573f" stroke="#ffd21f" stroke-width="3"/><text x="0" y="5" text-anchor="middle" fill="#ffd21f" font-weight="700" font-size="15">H</text></g>`;

  lanes.forEach((id, i) => {
    const y = laneY(i);
    out += `<line x1="${trackX}" x2="${W}" y1="${y + 26}" y2="${y + 26}" stroke="${ink}" stroke-opacity=".35" stroke-width="2"/>`;
    let t = trams.get(id);
    let x = trackX + 8;
    const gone = s.outcomes[id];
    if (!t && gone) {
      const dx = (now - gone.departedAt) / 1000 * (W / 6);
      if (dx > W) return;
      x += dx;
      t = { line: gone.line };
    }
    if (!t) return;
    const c = LINE_COLOURS[t.line] ?? '#556';
    if (holding.has(id)) out += `<rect x="${x - 5}" y="${y - 5}" width="${tramW + 10}" height="34" rx="9" fill="none" stroke="#33d17a" stroke-width="3"/>`;
    out += `<rect x="${x}" y="${y}" width="${tramW}" height="24" rx="6" fill="${c}"/>`;
    for (let k = 0; k < Math.floor(tramW / 30); k++) out += `<rect x="${x + 30 + k * 28}" y="${y + 5}" width="18" height="9" rx="2" fill="#fff" fill-opacity=".75"/>`;
    out += `<rect x="${x + 4}" y="${y + 4}" width="20" height="16" rx="3" fill="#fff"/><text x="${x + 14}" y="${y + 17}" text-anchor="middle" font-weight="700" font-size="14" fill="${c}">${esc(t.line)}</text>`;
  });

  if (s.bus.present) {
    const y = roadY - 2;
    out += `<g transform="translate(${busX},${y})"><rect width="${busW}" height="40" rx="8" fill="#ffd21f"/>
      <rect x="${busW - 22}" y="6" width="16" height="16" rx="3" fill="#11161a" fill-opacity=".85"/>
      ${Array.from({ length: Math.floor((busW - 40) / 24) }, (_, k) => `<rect x="${8 + k * 24}" y="7" width="18" height="13" rx="2" fill="#11161a" fill-opacity=".7"/>`).join('')}
      <rect x="8" y="25" width="28" height="11" rx="2" fill="#7a2ea0"/><text x="22" y="34" text-anchor="middle" fill="#fff" font-weight="700" font-size="10">42</text>
      <circle cx="${busW * 0.2}" cy="40" r="7" fill="#11161a"/><circle cx="${busW * 0.8}" cy="40" r="7" fill="#11161a"/></g>`;
  }

  if (s.walk.active) {
    const x0 = stopX;
    const y0 = roadY - 14;
    const x1 = trackX - 4;
    const y1 = laneY(1) + 14;
    for (let k = 0; k < 4; k++) {
      const p = Math.max(0, s.walk.progress - k * 0.04);
      const cx = x0 + (x1 - x0) * p;
      const cy = y0 + (y1 - y0) * p;
      out += `<circle cx="${cx}" cy="${cy - 6}" r="4" fill="${ink}"/><rect x="${cx - 3}" y="${cy - 2}" width="6" height="10" rx="3" fill="${ink}"/>`;
    }
  }
  out += `<text x="${W - 12}" y="${roadY + 46}" text-anchor="end" fill="#fff" font-size="13" fill-opacity=".75">Central Station · t+${mmss(s.t * 1000)}</text>`;
  patch(svg, out);
}

export function renderOutcomes(snap) {
  const o = Object.values(snap.scene?.outcomes ?? {});
  if (!o.length) return '<span class="hint">Press WARTE on the bus screen for tram 4 before it leaves. Then watch who catches what.</span>';
  return o.map((x) => {
    const how = x.heldSec ? `held ${x.heldSec} s` : 'left on time';
    const res = x.caught ? 'transfer made' : 'transfer missed';
    return `<span class="chip ${x.caught ? 'good' : 'bad'}">${badge(x.line)} ${how} · ${res}</span>`;
  }).join('');
}

export function renderLog(snap) {
  const t0 = snap.now - (snap.scene?.t ?? 0) * 1000;
  return snap.log.map((l) => `<li><time>+${mmss(l.at - t0)}</time><span class="${esc(l.kind)}">${esc(l.text)}</span></li>`).join('');
}

// One delegated handler for every screen button.
export function bindActions(root, act, ctx) {
  root.addEventListener('click', (e) => {
    const b = e.target.closest('[data-act]');
    if (!b) return;
    const kind = b.dataset.act;
    if (kind === 'press') act({ type: 'press', busId: ctx.busId(), tramId: b.dataset.tram });
    if (kind === 'accept') act({ type: 'respond', requestId: b.dataset.req, decision: 'accept' });
    if (kind === 'decline') act({ type: 'respond', requestId: b.dataset.req, decision: 'decline', reason: 'Tram is running late' });
  });
}
