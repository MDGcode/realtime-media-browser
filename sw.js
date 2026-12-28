// GitHub Pages nu poate trimite antetele COOP/COEP. Acest service worker le adaugă la fiecare răspuns, ca pagina să fie
// izolată cross-origin și WebAssembly să poată folosi fire de execuție (SharedArrayBuffer).
// Dezactivare pentru o încărcare: adaugă ?noiso la adresă.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  const r = e.request;
  if (r.mode === 'navigate' && new URL(r.url).searchParams.has('noiso')) return;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return; // altfel fetch() aruncă eroare
  e.respondWith(fetch(r).then((res) => {
    if (res.status === 0) return res; // răspuns opac: antetele nu pot fi modificate
    const headers = new Headers(res.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
    return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
  }));
});
