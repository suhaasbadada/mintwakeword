import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const scope = 'https://example.org/mintwakeword/';
function serviceWorker() {
  const handlers = {}, entries = new Map(), deleted = [];
  const cache = {
    addAll: requests => requests.forEach(request => entries.set(request.url, request)),
    keys: () => [...entries.values()],
  };
  runInNewContext(readFileSync(new URL('./sw.js', import.meta.url), 'utf8'), {
    URL, Request, version: 'new',
    assets: [['index.html'], ['mic-worklet.js'], ['prebuilt/kws.wasm']],
    self: {
      registration: {scope}, clients: {claim() {}},
      addEventListener: (name, handler) => { handlers[name] = handler; },
    },
    caches: {
      open: async () => cache,
      match: async url => entries.get(url),
      keys: async () => [`mintwakeword:${scope}:old`, `mintwakeword:${scope}:new`, 'mintwakeword:https://example.org/other/:old'],
      delete: key => deleted.push(key),
    },
  });
  async function run(name, args) {
    let work;
    handlers[name]({...args, waitUntil: promise => { work = promise; }});
    await work;
  }
  function request(path, method = 'GET') {
    let response;
    handlers.fetch({request: new Request(new URL(path, scope), {method}), respondWith: value => { response = value; }});
    return response;
  }
  return {run, request, deleted, entries};
}

test('offline fetch handles Pages root and version queries, bypasses APIs and other origins', async () => {
  const {run, request} = serviceWorker();
  await run('install');
  assert.equal((await request('?launch')).url, scope + 'index.html');
  assert.equal((await request('mic-worklet.js?v=listen')).url, scope + 'mic-worklet.js');
  assert.equal((await request('prebuilt/kws.wasm')).url, scope + 'prebuilt/kws.wasm');
  assert.equal(request('api/phoneme/test'), undefined);
  assert.equal(request('index.html', 'POST'), undefined);
  assert.equal(request('/index.html'), undefined);
  assert.equal(request('https://other.org/mintwakeword/index.html'), undefined);
});

test('activation keeps other scopes and readiness requires every cached asset', async () => {
  const {run, entries, deleted} = serviceWorker();
  await run('install');
  await run('activate');
  assert.deepEqual(deleted, [`mintwakeword:${scope}:old`]);
  const states = [];
  const check = () => run('message', {data: 'check-offline', source: {postMessage: data => states.push(data.ready)}});
  await check();
  entries.delete(scope + 'prebuilt/kws.wasm');
  await check();
  assert.deepEqual(states, [true, false]);
});
