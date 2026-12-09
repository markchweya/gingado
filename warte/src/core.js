// Warte: the bus-to-tram hold engine.
// Pure logic with no I/O, so it runs unchanged on the server and in the browser.
// All times are epoch milliseconds from an injected clock.

export const DEFAULT_POLICY = {
  maxHoldSec: 60,          // A tram is never held longer than this past its schedule.
  delayBudgetSec: 120,     // A tram already this late gets no further holds.
  requestWindowSec: 240,   // The button unlocks when the bus is this close to the transfer stop.
  driverDecisionSec: 8,    // The tram driver may decline in this window. Silence means accept.
  boardingGraceSec: 5,     // Extra seconds after the last passenger should reach the doors.
};

export const VERDICT = {
  LOCKED: 'locked',               // Bus too far away to ask yet.
  NO_HOLD_NEEDED: 'no-hold-needed',
  HOLDABLE: 'holdable',
  TOO_LATE: 'too-late',           // Hold needed is beyond policy.
  DEPARTED: 'departed',
};

export const STATUS = {
  PENDING: 'pending',     // Driver notified, decision window open.
  HOLDING: 'holding',     // Tram is waiting.
  RELEASED: 'released',   // Hold ended and tram left.
  DECLINED: 'declined',
  CANCELLED: 'cancelled',
};

const sec = (ms) => Math.round(ms / 1000);

// Decide whether one tram can wait for one bus.
export function assess({ now, busArrivalAt, walkSec, tramDepartAt, tramDelaySec = 0 }, policy = DEFAULT_POLICY) {
  const readyAt = busArrivalAt + (walkSec + policy.boardingGraceSec) * 1000;
  const holdSec = Math.max(0, sec(readyAt - tramDepartAt));
  const base = { readyAt, holdSec };

  if (tramDepartAt <= now) return { ...base, verdict: VERDICT.DEPARTED };
  if (holdSec === 0) return { ...base, verdict: VERDICT.NO_HOLD_NEEDED };

  const budget = Math.min(policy.maxHoldSec, policy.delayBudgetSec - tramDelaySec);
  if (holdSec > budget) return { ...base, verdict: VERDICT.TOO_LATE, budgetSec: Math.max(0, budget) };

  const secondsAway = sec(busArrivalAt - now);
  if (secondsAway > policy.requestWindowSec) return { ...base, verdict: VERDICT.LOCKED, unlocksInSec: secondsAway - policy.requestWindowSec };

  return { ...base, verdict: VERDICT.HOLDABLE };
}

export class WarteEngine {
  constructor({ network, policy = {}, clock = { now: () => Date.now() } }) {
    this.network = network;            // { stops: {id: {name}}, transfers: {[stopId]: {walkSec, platform}} }
    this.policy = { ...DEFAULT_POLICY, ...policy };
    this.clock = clock;
    this.vehicles = new Map();
    this.requests = new Map();
    this.log = [];
    this.listeners = new Set();
    this.seq = 0;
  }

  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit() { for (const fn of this.listeners) fn(this.snapshot()); }
  now() { return this.clock.now(); }

  record(text, kind = 'info') {
    this.log.unshift({ at: this.now(), text, kind });
    this.log.length = Math.min(this.log.length, 40);
  }

  // Vehicle shape:
  //   bus:  { id, kind: 'bus',  line, headsign, stopId, arriveAt }
  //   tram: { id, kind: 'tram', line, headsign, stopId, scheduledDepartAt, delaySec }
  upsertVehicle(v) {
    this.vehicles.set(v.id, { ...this.vehicles.get(v.id), ...v });
    this.emit();
  }

  removeVehicle(id) {
    this.vehicles.delete(id);
    this.emit();
  }

  // When a tram actually leaves: its schedule, or later if it held (or is holding) for a bus.
  effectiveDepartAt(tram) {
    const holds = [...this.requests.values()].filter(
      (r) => r.tramId === tram.id && (r.status === STATUS.HOLDING || r.status === STATUS.RELEASED),
    );
    return Math.max(tram.scheduledDepartAt, ...holds.map((r) => r.holdUntil));
  }

  activeRequest(busId, tramId) {
    return [...this.requests.values()].find(
      (r) => r.busId === busId && r.tramId === tramId && (r.status === STATUS.PENDING || r.status === STATUS.HOLDING),
    );
  }

  latestRequest(busId, tramId) {
    return [...this.requests.values()].filter((r) => r.busId === busId && r.tramId === tramId).at(-1);
  }

  // What the passenger screen in a bus shows: every tram at the bus's next transfer stop.
  connectionsFor(busId) {
    const bus = this.vehicles.get(busId);
    if (!bus || bus.kind !== 'bus') return [];
    const transfer = this.network.transfers[bus.stopId];
    if (!transfer) return [];

    return [...this.vehicles.values()]
      .filter((v) => v.kind === 'tram' && v.stopId === bus.stopId)
      .map((tram) => {
        const request = this.latestRequest(busId, tram.id);
        const departAt = this.effectiveDepartAt(tram);
        const assessment = assess({
          now: this.now(),
          busArrivalAt: bus.arriveAt,
          walkSec: transfer.walkSec,
          tramDepartAt: request?.status === STATUS.HOLDING ? tram.scheduledDepartAt : departAt,
          tramDelaySec: tram.delaySec ?? 0,
        }, this.policy);
        return { tram, departAt, walkSec: transfer.walkSec, platform: transfer.platform, request, ...assessment };
      })
      .sort((a, b) => a.departAt - b.departAt);
  }

  press(busId, tramId) {
    const bus = this.vehicles.get(busId);
    const tram = this.vehicles.get(tramId);
    if (!bus || !tram) return { ok: false, reason: 'unknown-vehicle' };

    const existing = this.activeRequest(busId, tramId);
    if (existing) {
      existing.riders += 1;
      this.record(`+1 rider for tram ${tram.line} from bus ${bus.line} (${existing.riders} total)`);
      this.emit();
      return { ok: true, request: existing };
    }

    const conn = this.connectionsFor(busId).find((c) => c.tram.id === tramId);
    if (!conn || conn.verdict !== VERDICT.HOLDABLE) {
      return { ok: false, reason: conn?.verdict ?? 'no-connection' };
    }

    const now = this.now();
    const request = {
      id: `req-${++this.seq}`,
      busId, tramId,
      busLine: bus.line, tramLine: tram.line,
      stopId: bus.stopId,
      riders: 1,
      holdSec: conn.holdSec,
      holdUntil: conn.readyAt,
      createdAt: now,
      decideBy: now + this.policy.driverDecisionSec * 1000,
      status: STATUS.PENDING,
    };
    this.requests.set(request.id, request);
    this.record(`Bus ${bus.line} asks tram ${tram.line} to wait ${conn.holdSec}s`, 'ask');
    this.emit();
    return { ok: true, request };
  }

  respond(requestId, decision, reason = '') {
    const r = this.requests.get(requestId);
    if (!r || r.status !== STATUS.PENDING) return { ok: false, reason: 'not-pending' };
    if (decision === 'accept') {
      r.status = STATUS.HOLDING;
      r.decidedAt = this.now();
      this.record(`Tram ${r.tramLine} holds for bus ${r.busLine}`, 'ok');
    } else {
      r.status = STATUS.DECLINED;
      r.decidedAt = this.now();
      r.reason = reason || 'Driver declined';
      this.record(`Tram ${r.tramLine} declined: ${r.reason}`, 'warn');
    }
    this.emit();
    return { ok: true, request: r };
  }

  // Advance time-driven state. Call about once a second.
  tick() {
    const now = this.now();
    let changed = false;

    for (const r of this.requests.values()) {
      const tram = this.vehicles.get(r.tramId);
      const bus = this.vehicles.get(r.busId);

      if (r.status === STATUS.PENDING && now >= r.decideBy) {
        this.respond(r.id, 'accept');
        r.autoAccepted = true;
        changed = true;
      }

      if (r.status === STATUS.HOLDING) {
        // Follow the bus live: a later bus stretches the hold, capped by policy.
        if (bus && tram) {
          const walk = this.network.transfers[r.stopId]?.walkSec ?? 0;
          const readyAt = bus.arriveAt + (walk + this.policy.boardingGraceSec) * 1000;
          const cap = tram.scheduledDepartAt + this.policy.maxHoldSec * 1000;
          const next = Math.min(readyAt, cap);
          if (next !== r.holdUntil) { r.holdUntil = next; changed = true; }
        }
        if (now >= r.holdUntil) {
          r.status = STATUS.RELEASED;
          r.releasedAt = now;
          this.record(`Tram ${r.tramLine} released after hold`, 'ok');
          changed = true;
        }
      }

      if ((r.status === STATUS.PENDING || r.status === STATUS.HOLDING) && !tram) {
        r.status = STATUS.CANCELLED;
        changed = true;
      }
    }

    if (changed) this.emit();
  }

  // What a tram cab display shows.
  requestsForTram(tramId) {
    return [...this.requests.values()].filter((r) => r.tramId === tramId).sort((a, b) => b.createdAt - a.createdAt);
  }

  snapshot() {
    return {
      now: this.now(),
      policy: this.policy,
      network: this.network,
      vehicles: [...this.vehicles.values()].map((v) => (v.kind === 'tram' ? { ...v, departAt: this.effectiveDepartAt(v) } : v)),
      requests: [...this.requests.values()],
      connections: Object.fromEntries(
        [...this.vehicles.values()].filter((v) => v.kind === 'bus').map((b) => [b.id, this.connectionsFor(b.id)]),
      ),
      log: this.log,
    };
  }
}
