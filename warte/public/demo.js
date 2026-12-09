import { localTransport, remoteTransport, renderBus, renderTram, renderStreet, renderOutcomes, renderLog, bindActions, patch } from './ui.js';

{
  const params = new URLSearchParams(location.search);
  const mode = params.get('mode') ?? globalThis.WARTE_MODE ?? 'remote';
  const transport = mode === 'local' ? localTransport() : remoteTransport();
  const $ = (id) => document.getElementById(id);
  const busId = 'bus-42';
  let tramId = 'tram-4';
  let latest = null;
  let queued = false;

  $('mode').textContent = mode === 'local' ? 'Running in this page' : 'Live from server';

  const draw = () => {
    queued = false;
    const s = latest;
    if (!s) return;
    patch($('bus'), renderBus(s, busId));
    patch($('tram'), renderTram(s, tramId));
    renderStreet($('street'), s);
    patch($('outcomes'), renderOutcomes(s));
    patch($('log'), renderLog(s));
    $('pause').setAttribute('aria-pressed', String(s.scene.paused));
    $('pause').textContent = s.scene.paused ? 'Play' : 'Pause';
    for (const b of document.querySelectorAll('[data-speed]')) b.setAttribute('aria-pressed', String(Number(b.dataset.speed) === s.scene.speed));
  };

  transport.subscribe((s) => {
    latest = s;
    if (!queued) { queued = true; requestAnimationFrame(draw); }
  });

  const act = (a) => transport.act(a);
  bindActions($('bus'), act, { busId: () => busId });
  bindActions($('tram'), act, { busId: () => busId });

  $('restart').addEventListener('click', () => act({ type: 'reset' }));
  $('pause').addEventListener('click', () => act({ type: 'pause', paused: !latest?.scene.paused }));
  for (const b of document.querySelectorAll('[data-speed]')) b.addEventListener('click', () => act({ type: 'speed', speed: Number(b.dataset.speed) }));
  for (const b of document.querySelectorAll('[data-tram]')) {
    b.addEventListener('click', () => {
      tramId = b.dataset.tram;
      for (const o of document.querySelectorAll('[data-tram]')) o.setAttribute('aria-pressed', String(o === b));
      draw();
    });
  }
  const ro = new ResizeObserver(() => draw());
  ro.observe($('street'));
}
