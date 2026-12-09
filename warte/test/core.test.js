import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assess, WarteEngine, VERDICT, STATUS, DEFAULT_POLICY } from '../src/core.js';

const S = 1000;
const T0 = 1_700_000_000_000;

function setup({ busEta = 60, tramIn = 90, walkSec = 50, delaySec = 0, policy } = {}) {
  const clock = { t: T0, now() { return this.t; } };
  const e = new WarteEngine({
    network: { stops: { c: { name: 'Central' } }, transfers: { c: { walkSec, platform: 'B' } } },
    policy, clock,
  });
  e.upsertVehicle({ id: 'bus', kind: 'bus', line: '42', headsign: 'Central', stopId: 'c', arriveAt: T0 + busEta * S });
  e.upsertVehicle({ id: 'tram', kind: 'tram', line: '4', headsign: 'Uni', stopId: 'c', scheduledDepartAt: T0 + tramIn * S, delaySec });
  return { e, clock, advance: (sec) => { clock.t += sec * S; e.tick(); } };
}

test('no hold needed when riders get there in time', () => {
  const r = assess({ now: T0, busArrivalAt: T0 + 30 * S, walkSec: 50, tramDepartAt: T0 + 120 * S });
  assert.equal(r.verdict, VERDICT.NO_HOLD_NEEDED);
  assert.equal(r.holdSec, 0);
});

test('holdable inside the policy limit', () => {
  // ready at 60 + 50 + 5 grace = 115 s, tram leaves at 90 s: 25 s hold.
  const r = assess({ now: T0, busArrivalAt: T0 + 60 * S, walkSec: 50, tramDepartAt: T0 + 90 * S });
  assert.equal(r.verdict, VERDICT.HOLDABLE);
  assert.equal(r.holdSec, 25);
});

test('too late beyond max hold', () => {
  const r = assess({ now: T0, busArrivalAt: T0 + 70 * S, walkSec: 50, tramDepartAt: T0 + 35 * S });
  assert.equal(r.verdict, VERDICT.TOO_LATE);
});

test('an already-late tram has a smaller budget', () => {
  const r = assess({ now: T0, busArrivalAt: T0 + 60 * S, walkSec: 50, tramDepartAt: T0 + 90 * S, tramDelaySec: 100 });
  assert.equal(r.verdict, VERDICT.TOO_LATE);
  assert.equal(r.budgetSec, DEFAULT_POLICY.delayBudgetSec - 100);
});

test('button locked while the bus is far away', () => {
  const r = assess({ now: T0, busArrivalAt: T0 + 400 * S, walkSec: 50, tramDepartAt: T0 + 440 * S });
  assert.equal(r.verdict, VERDICT.LOCKED);
});

test('press creates one request; more presses add riders', () => {
  const { e } = setup();
  const a = e.press('bus', 'tram');
  const b = e.press('bus', 'tram');
  assert.ok(a.ok);
  assert.equal(a.request.id, b.request.id);
  assert.equal(b.request.riders, 2);
  assert.equal(e.requests.size, 1);
});

test('press is refused when no hold is needed', () => {
  const { e } = setup({ busEta: 10, tramIn: 200 });
  assert.deepEqual(e.press('bus', 'tram'), { ok: false, reason: VERDICT.NO_HOLD_NEEDED });
});

test('driver silence auto-accepts and the tram leaves later', () => {
  const { e, advance } = setup();
  const { request } = e.press('bus', 'tram');
  advance(DEFAULT_POLICY.driverDecisionSec);
  assert.equal(request.status, STATUS.HOLDING);
  assert.ok(request.autoAccepted);
  assert.equal(e.effectiveDepartAt(e.vehicles.get('tram')), T0 + 115 * S);
});

test('driver can decline', () => {
  const { e } = setup();
  const { request } = e.press('bus', 'tram');
  e.respond(request.id, 'decline', 'Running late');
  assert.equal(request.status, STATUS.DECLINED);
  assert.equal(e.effectiveDepartAt(e.vehicles.get('tram')), T0 + 90 * S);
});

test('hold follows a delayed bus but never past the cap', () => {
  const { e, advance } = setup();
  const { request } = e.press('bus', 'tram');
  e.respond(request.id, 'accept');
  e.upsertVehicle({ id: 'bus', arriveAt: T0 + 70 * S });
  advance(1);
  assert.equal(request.holdUntil, T0 + 125 * S);
  e.upsertVehicle({ id: 'bus', arriveAt: T0 + 300 * S });
  advance(1);
  assert.equal(request.holdUntil, T0 + (90 + DEFAULT_POLICY.maxHoldSec) * S);
});

test('hold is released when its time is up', () => {
  const { e, advance } = setup();
  const { request } = e.press('bus', 'tram');
  e.respond(request.id, 'accept');
  advance(116);
  assert.equal(request.status, STATUS.RELEASED);
  // The tram's departure stays at the end of the hold, not back on schedule.
  assert.equal(e.effectiveDepartAt(e.vehicles.get('tram')), T0 + 115 * S);
});
