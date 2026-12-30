// GitHub Pages cannot send the COOP/COEP headers. This service worker adds them to every response, so the page is
// cross-origin isolated and WebAssembly can use threads (SharedArrayBuffer).
// To disable for one load: add ?noiso to the URL.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  const r = e.request;
  if (r.mode === 'navigate' && new URL(r.url).searchParams.has('noiso')) return;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return; // otherwise fetch() throws
  e.respondWith(fetch(r).then((res) => {
    if (res.status === 0) return res; // opaque response: headers cannot be modified
    const headers = new Headers(res.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  }));
});
