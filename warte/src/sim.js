// A scripted street scene that drives the engine: one bus approaching a transfer
// stop where three trams wait. Used by the demo page and by the server.

import { WarteEngine, STATUS } from './core.js';

export class SimClock {
  constructor(speed = 1) {
    this.speed = speed;
    this.paused = false;
    this.anchorReal = Date.now();
    this.anchorSim = Date.now();
  }
  now() {
    return this.paused ? this.anchorSim : this.anchorSim + (Date.now() - this.anchorReal) * this.speed;
  }
  rebase() { this.anchorSim = this.now(); this.anchorReal = Date.now(); }
  setSpeed(s) { this.rebase(); this.speed = s; }
  setPaused(p) { this.rebase(); this.paused = p; }
}

export const NETWORK = {
  stops: { central: { name: 'Central Station' } },
  transfers: { central: { walkSec: 50, platform: 'B' } },
};

const S = 1000;

// Timeline in seconds from scenario start.
const SCRIPT = {
  busEta: 70,
  busDelayAt: 20, busDelaySec: 10,   // Traffic makes the bus 10 s later mid-approach.
  busDwell: 15,
  trams: [
    { id: 'tram-2', line: '2', headsign: 'Airport',    departIn: 35 },
    { id: 'tram-4', line: '4', headsign: 'University', departIn: 95 },
    { id: 'tram-7', line: '7', headsign: 'Harbour',    departIn: 180 },
  ],
  extraRiders: [4, 9],               // Other passengers press too, this many seconds after the first.
};

export class Simulation {
  constructor({ speed = 1, policy } = {}) {
    this.clock = new SimClock(speed);
    this.policy = policy;
    this.listeners = new Set();
    this.reset();
  }

  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit() { const s = this.snapshot(); for (const fn of this.listeners) fn(s); }

  reset() {
    this.engine?.listeners.clear();
    this.engine = new WarteEngine({ network: NETWORK, policy: this.policy, clock: this.clock });
    this.engine.onChange(() => this.emit());
    const t0 = this.clock.now();
    this.t0 = t0;
    this.delayed = false;
    this.busGone = false;
    this.outcomes = {};
    this.extraDone = new Set();

    this.engine.upsertVehicle({
      id: 'bus-42', kind: 'bus', line: '42', headsign: 'Central Station',
      stopId: 'central', arriveAt: t0 + SCRIPT.busEta * S, etaAtStart: SCRIPT.busEta,
    });
    for (const t of SCRIPT.trams) {
      this.engine.upsertVehicle({
        id: t.id, kind: 'tram', line: t.line, headsign: t.headsign,
        stopId: 'central', scheduledDepartAt: t0 + t.departIn * S, delaySec: 0,
      });
    }
    this.engine.record('Scenario started: bus 42 approaching Central Station');
    this.emit();
  }

  step() {
    const now = this.clock.now();
    const e = this.engine;
    const bus = e.vehicles.get('bus-42');

    if (!this.delayed && now >= this.t0 + SCRIPT.busDelayAt * S && bus) {
      this.delayed = true;
      e.record(`Bus 42 delayed +${SCRIPT.busDelaySec}s by traffic`, 'warn');
      e.upsertVehicle({ id: 'bus-42', arriveAt: bus.arriveAt + SCRIPT.busDelaySec * S });
    }

    // Other passengers on the bus join an existing request.
    for (const r of e.requests.values()) {
      if (r.status !== STATUS.PENDING && r.status !== STATUS.HOLDING) continue;
      SCRIPT.extraRiders.forEach((after, i) => {
        const key = `${r.id}:${i}`;
        if (!this.extraDone.has(key) && now >= r.createdAt + after * S) {
          this.extraDone.add(key);
          e.press(r.busId, r.tramId);
        }
      });
    }

    e.tick();

    // Trams leave at their effective departure; record whether transferring riders made it.
    const walk = NETWORK.transfers.central.walkSec;
    for (const v of [...e.vehicles.values()]) {
      if (v.kind !== 'tram') continue;
      const departAt = e.effectiveDepartAt(v);
      if (now >= departAt) {
        const req = e.latestRequest('bus-42', v.id);
        const busArrival = bus?.arriveAt ?? this.busArrivedAt;
        const readyAt = busArrival + walk * S;
        const wanted = Boolean(req) && req.status !== STATUS.DECLINED;
        this.outcomes[v.id] = {
          line: v.line,
          departedAt: departAt,
          heldSec: Math.max(0, Math.round((departAt - v.scheduledDepartAt) / S)),
          caught: readyAt <= departAt,
          requested: wanted,
        };
        e.record(`Tram ${v.line} departed${this.outcomes[v.id].heldSec ? ` (held ${this.outcomes[v.id].heldSec}s)` : ''}`);
        e.removeVehicle(v.id);
      }
    }

    if (bus && !this.busGone && now >= bus.arriveAt + SCRIPT.busDwell * S) {
      this.busGone = true;
      this.busArrivedAt = bus.arriveAt;
      e.record('Bus 42 left Central Station');
      e.removeVehicle('bus-42');
    }

    this.emit();
  }

  scene() {
    const now = this.clock.now();
    const bus = this.engine.vehicles.get('bus-42');
    const arriveAt = bus?.arriveAt ?? this.busArrivedAt;
    const total = (SCRIPT.busEta + SCRIPT.busDelaySec) * S;
    const progress = Math.min(1, Math.max(0, 1 - (arriveAt - now) / total));
    const walkSec = NETWORK.transfers.central.walkSec;
    const walkT = (now - arriveAt) / (walkSec * S);
    return {
      t: Math.round((now - this.t0) / S),
      speed: this.clock.speed,
      paused: this.clock.paused,
      bus: { present: Boolean(bus), progress, arriveAt, atStop: now >= arriveAt },
      walk: { active: walkT >= 0 && walkT <= 1, progress: Math.min(1, Math.max(0, walkT)) },
      outcomes: this.outcomes,
    };
  }

  snapshot() { return { ...this.engine.snapshot(), scene: this.scene() }; }

  // Actions exposed to screens, identical locally and over HTTP.
  act({ type, ...p }) {
    switch (type) {
      case 'press': return this.engine.press(p.busId, p.tramId);
      case 'respond': return this.engine.respond(p.requestId, p.decision, p.reason);
      case 'reset': this.reset(); return { ok: true };
      case 'speed': this.clock.setSpeed(Number(p.speed) || 1); this.emit(); return { ok: true };
      case 'pause': this.clock.setPaused(Boolean(p.paused)); this.emit(); return { ok: true };
      default: return { ok: false, reason: 'unknown-action' };
    }
  }
}
