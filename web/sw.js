// version and assets are generated together by build-offline.mjs.
const scope = self.registration.scope;
const prefix = `mintwakeword:${scope}:`;
const current = prefix + version;
const paths = new Set(assets.map(([name]) => new URL(name, scope).href));

self.addEventListener('install', event => {
  // Atomic and integrity-checked: a partial deployment must not replace a working version.
  event.waitUntil(caches.open(current).then(cache => cache.addAll(
    assets.map(([name, integrity]) => new Request(new URL(name, scope), {cache: 'reload', integrity}))
  )));
});

self.addEventListener('activate', event => {
  // Let existing tabs finish with their own version; do not skip waiting.
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith(prefix) && key !== current) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', event => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  url.search = '';
  if (url.href === scope) url.pathname += 'index.html';
  if (!paths.has(url.href)) return;
  event.respondWith(caches.match(url.href, {cacheName: current}).then(response => response || fetch(event.request)));
});

self.addEventListener('message', event => {
  if (event.data !== 'check-offline') return;
  event.waitUntil((async () => {
    const keys = await (await caches.open(current)).keys();
    const cached = new Set(keys.map(request => request.url));
    event.source.postMessage({type: 'offline-status', ready: [...paths].every(path => cached.has(path))});
  })());
});
