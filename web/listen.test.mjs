import assert from 'node:assert/strict';
import test from 'node:test';
import { listen } from './listen.js';

function session(t, options = {}) {
  const stop = new EventTarget();
  const track = {stopped: false, stop() { this.stopped = true; }};
  const stream = {getTracks: () => [track], getAudioTracks: () => [track]};
  const port = {postMessage() {}, close() { this.closed = true; }};
  const ready = Promise.withResolvers();
  const state = {stop, track, stream, port, hits: 0, ready: ready.promise};
  globalThis.document = new EventTarget();
  globalThis.window = new EventTarget();
  globalThis.AudioContext = class {
    sampleRate = 16000;
    resume() {}
    createMediaStreamSource() { return {connect: node => node, disconnect() {}}; }
    close() { state.closed = true; }
  };
  globalThis.AudioWorkletNode = class {
    port = port;
    connect() {}
    disconnect() {}
  };
  t.after(() => {
    for (const key of ['document', 'window', 'AudioContext', 'AudioWorkletNode']) delete globalThis[key];
  });
  state.done = listen({
    stop, microphone: () => stream, ready: ready.resolve, hit: () => state.hits++,
    feed: async () => ({report: {events: [{}]}}), ...options,
  });
  return state;
}

test('multiple live hits do not stop the session; hiding the tab does', async t => {
  const s = session(t);
  await s.ready;
  for (let i = 0; i < 3; i++) s.port.onmessage({data: new Float32Array(1024)});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(s.hits, 3);
  assert.equal(s.track.stopped, false);
  document.hidden = true;
  document.dispatchEvent(new Event('visibilitychange'));
  await s.done;
  assert.ok(s.track.stopped && s.closed && s.port.closed);
});

test('Stop returns before permission and releases a late microphone grant', async t => {
  const prompt = Promise.withResolvers(), grant = Promise.withResolvers();
  const s = session(t, {microphone() { prompt.resolve(); return grant.promise; }});
  await prompt.promise;
  s.stop.dispatchEvent(new Event('click'));
  await s.done;
  assert.ok(s.closed);
  grant.resolve(s.stream);
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(s.track.stopped);
});

test('a failed inference releases capture and reports the error', async t => {
  const s = session(t, {feed: async samples => {
    if (samples) throw new Error('Inference failed');
  }});
  await s.ready;
  s.port.onmessage({data: new Float32Array(1024)});
  await assert.rejects(s.done, /Inference failed/);
  assert.ok(s.track.stopped && s.closed && s.port.closed);
});
