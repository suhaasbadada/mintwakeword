const indicator = document.getElementById('offline');
function show(text, ready = false) {
  indicator.textContent = text;
  indicator.toggleAttribute('data-ready', ready);
}

async function register() {
  const workers = navigator.serviceWorker;
  if (!workers) return show('Offline storage unavailable');
  const url = new URL('sw.js', import.meta.url);
  const registration = await workers.register(url, {updateViaCache: 'none'});
  let timer;
  function check() {
    clearTimeout(timer);
    if (registration.waiting && workers.controller) {
      return show('Update ready · close all MintWakeWord tabs and reopen');
    }
    if (workers.controller?.scriptURL === url.href) {
      workers.controller.postMessage('check-offline');
      timer = setTimeout(() => show('Offline access unconfirmed'), 5000);
    } else if (registration.installing || registration.active?.state === 'activating') {
      show('Saving model for offline use…');
    } else {
      show('Offline setup incomplete · reload online');
    }
  }
  workers.addEventListener('message', event => {
    if (event.source !== workers.controller || event.data?.type !== 'offline-status') return;
    clearTimeout(timer);
    if (registration.waiting) return check();
    if (event.data.ready) show('Ready offline', true);
    else show('Offline files missing · clear site data and reload online');
  });
  function watchInstall() {
    registration.installing?.addEventListener('statechange', check);
    check();
  }
  registration.addEventListener('updatefound', watchInstall);
  workers.addEventListener('controllerchange', check);
  window.addEventListener('pageshow', check);
  window.addEventListener('offline', check);
  watchInstall();
}

register().catch(() => show('Offline setup unavailable · reload online'));
