import { phraseText } from './phrase.js';
import { listen } from './listen.js';

const $ = id => document.getElementById(id);
const presets = ["Hey Nova", "Hey Luna", "Hey Max", "Hey Plum", "Hey Free"];
const savedKey = "mintwakeword.phrases", attempts = [];
let worker, recordingUrl, busy = false;
let saved = loadSaved();
const micAvailable = Boolean(navigator.mediaDevices?.getUserMedia && window.AudioWorkletNode && window.AudioContext);
const localPreview = location.protocol === 'http:' && ['127.0.0.1', 'localhost'].includes(location.hostname);

function loadSaved() {
  try {
    const list = JSON.parse(localStorage.getItem(savedKey) ?? "[]");
    return (Array.isArray(list) ? list : []).filter(item => {
      try { return item.phrase === phraseText(item.phrase) && (!item.hint || item.hint === phraseText(item.hint)); }
      catch { return false; }
    }).map(({phrase, hint, phones, micPhones}) => ({
      phrase, hint: hint || "", phones: typeof phones === 'string' ? phones.slice(0, 250) : "",
      micPhones: typeof micPhones === 'string' ? micPhones.slice(0, 128) : "",
    })).slice(0, 8);
  } catch { return []; }
}

const phraseKey = text => text.trim().replace(/\s+/g, ' ').toLowerCase();
const presetName = phrase => presets.find(name => phraseKey(name) === phraseKey(phrase));
const savedPhrase = phrase => saved.find(item => phraseKey(item.phrase) === phraseKey(phrase));

function renderSaved() {
  const options = $("phraseChoices");
  options.replaceChildren();
  const phrases = [...new Map([...presets, ...saved.map(item => item.phrase)]
    .map(name => [phraseKey(name), name])).values()];
  for (const name of phrases) {
    const button = document.createElement("button");
    button.type = "button";
    button.value = name;
    button.textContent = name;
    button.disabled = busy;
    options.append(button);
  }
  markSelection();
}

function markSelection() {
  const phrase = $("phrase").value;
  $("deletePhrase").hidden = !savedPhrase(phrase);
  for (const button of $("phraseChoices").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(phraseKey(button.value) === phraseKey(phrase)));
  }
}

function persistSaved() {
  try { localStorage.setItem(savedKey, JSON.stringify(saved)); } catch {}
}

function remember(phrase, micPhones) {
  const previous = savedPhrase(phrase);
  if (!previous && presetName(phrase) && !micPhones) return;
  if (previous?.phrase === phrase && previous.micPhones === micPhones) return;
  saved = [{...previous, phrase, micPhones}, ...saved.filter(item => item !== previous)].slice(0, 8);
  persistSaved();
  renderSaved();
}

function choose() {
  const phrase = $("phrase").value, item = savedPhrase(phrase);
  $("pronunciation").value = localPreview ? item?.micPhones ?? "" : "";
  markSelection();
  $("result").hidden = true;
  $("session").hidden = true;
  controls();
  status("");
}

function status(message, error = false) {
  $("status").textContent = message;
  $("status").toggleAttribute("data-error", error);
  $("status").toggleAttribute("data-recording", message.startsWith("Speak now:"));
}

function controls() {
  for (const element of $("generator").elements) element.disabled = busy;
  $("record").disabled = busy || !micAvailable;
  $("listen").disabled = busy || !micAvailable || Boolean($("pronunciation").value.trim());
  $("clearHistory").disabled = busy;
}

function request(data, signal) {
  signal?.throwIfAborted();
  const activeWorker = worker ??= new Worker(new URL("preset-worker.js?v=shared-model-retry", import.meta.url), {type: "module"});
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => fail(new Error("The browser engine timed out. Try again.")), 90000);
    const cancel = () => fail(signal.reason);
    signal?.addEventListener('abort', cancel, {once: true});
    function cleanup() {
      clearTimeout(timer);
      signal?.removeEventListener('abort', cancel);
      activeWorker.onmessage = activeWorker.onerror = null;
    }
    function fail(error) {
      cleanup();
      activeWorker.terminate();
      if (worker === activeWorker) worker = undefined;
      reject(error);
    }
    activeWorker.onerror = () => fail(new Error("Could not start the browser engine. Check your connection and try again."));
    activeWorker.onmessage = ({data}) => {
      cleanup();
      if (data.error) reject(new Error(data.error));
      else resolve(data);
    };
    activeWorker.postMessage(data);
  });
}

async function requestPhonemes(action, phones, body) {
  const response = await fetch(`./api/phoneme/${action}`, {
    method: 'POST', mode: 'same-origin', redirect: 'error',
    headers: {'Content-Type': 'application/octet-stream', 'X-Flite-Phones': phones},
    body, signal: AbortSignal.timeout(30000),
  });
  if (!response.headers.get('Content-Type')?.includes('application/json')) {
    throw new Error('This preview is not running the local phoneme detector. Leave Pronunciation blank to use the shared model.');
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

async function task(message, work) {
  if (busy) return;
  busy = true;
  $("session").hidden = true;
  $("result").hidden = true;
  $("playback").hidden = true;
  if (recordingUrl) {
    $("recorded").removeAttribute("src");
    $("recorded").load();
    URL.revokeObjectURL(recordingUrl);
    recordingUrl = undefined;
  }
  controls();
  status(message);
  try { await work(); }
  catch (error) { status(error.message, true); }
  finally { busy = false; controls(); }
}

function show(report, label, phones, recording) {
  const n = report.events.length;
  $("mark").textContent = n ? "✓" : "✗";
  $("verdictText").textContent = n ? "Detected" : "Not detected";
  $("result").dataset.outcome = n ? "hit" : "miss";
  const notes = [`“${label}”`, phones ? "Experimental phoneme detector" : "Shared model"];
  if (recording.quiet && !n) notes.push("Very quiet audio");
  $("diagnosis").textContent = notes.join(" · ");
  if (recording.bytes.length > 44) {
    recordingUrl = URL.createObjectURL(new Blob([recording.bytes], {type: "audio/wav"}));
    $("recorded").src = recordingUrl;
    $("playback").hidden = false;
  }
  $("result").hidden = false;
  record({hit: n > 0, label, note: recording.quiet && !n ? "very quiet" : ""});
  status("");
}

function record(attempt) {
  attempts.unshift({...attempt, time: new Date()});
  attempts.length = Math.min(attempts.length, 3);
  $("history").replaceChildren(...attempts.map(item => {
    const entry = document.createElement("li");
    const text = document.createElement("span"), time = document.createElement("time");
    text.textContent = `${item.hit ? "Detected" : "Missed"} · ${item.label}${item.note ? ` · ${item.note}` : ""}`;
    time.dateTime = item.time.toISOString();
    time.textContent = item.time.toLocaleTimeString([], {hour: "numeric", minute: "2-digit", second: "2-digit"});
    entry.append(text, time);
    return entry;
  }));
  $("historyBox").hidden = false;
}

function encodeWav(samples) {
    const length = samples.length;
    const bytes = new Uint8Array(44 + 2 * length), view = new DataView(bytes.buffer);
    for (const [offset, tag] of [[0,"RIFF"],[8,"WAVEfmt "],[36,"data"]]) {
      bytes.set(new TextEncoder().encode(tag), offset);
    }
    for (const [offset, word] of [[4,36 + 2 * length],[16,16],[24,16000],[28,32000],[40,2 * length]]) view.setUint32(offset, word, true);
    for (const [offset, word] of [[20,1],[22,1],[32,2],[34,16]]) view.setUint16(offset, word, true);
    let peak = 0;
    samples.forEach((sample, i) => {
      if (!Number.isFinite(sample)) throw new Error("The recording contains invalid audio samples.");
      peak = Math.max(peak, Math.abs(sample));
      // Resampling can overshoot the input range. Score and play the same PCM.
      const pcm = Math.max(-32768, Math.min(32767, Math.round(sample * 32768)));
      view.setInt16(44 + 2 * i, pcm, true);
    });
    return {bytes, quiet: peak < 0.015};
}

async function microphone(context, signal) {
  try {
    await context.audioWorklet.addModule(new URL('mic-worklet.js?v=listen', import.meta.url));
  } catch (error) {
    console.error('Microphone worklet failed to load', error);
    throw new Error('Could not load the microphone engine. Check your connection and try again. For the local preview, check that its server is running.');
  }
  signal?.throwIfAborted();
  status("Waiting for microphone permission…");
  try { return await navigator.mediaDevices.getUserMedia({audio: true}); }
  catch (error) {
    if (error.name === "NotAllowedError") throw new Error("Microphone access was blocked. Allow it in your browser and try again.");
    if (error.name === "NotFoundError" || error.name === "NotReadableError") throw new Error("No usable microphone. Check your input device and try again.");
    throw error;
  }
}

async function capture(phrase, context, feed) {
  // Allow a brief gap between words; stopping on the first pause can clip
  // the name out of a multiword phrase like “Hey … Nova”.
  const pauseSamples = (phrase.includes(' ') ? 0.9 : 0.5) * 16000;
  const stream = await microphone(context);
  try {
    if (context.sampleRate !== 16000) throw new Error('This browser did not provide 16 kHz microphone audio.');
    const source = context.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(context, 'mint-mic', {channelCount: 1, channelCountMode: 'explicit'});
    const canvas = $("waveform"), pen = canvas.getContext('2d');
    const chunks = [];
    let report = {duration_s: 0, phrase, events: []};
    let pending = Promise.resolve(), closed = false, listening = true, finishing = false, timer, flushTimer;
    let sampleCount = 0, voiced = 0, silence = 0;
    const finishButton = $("finish");
    return await new Promise((resolve, reject) => {
      function releaseMic() {
        if (!listening) return;
        listening = false;
        clearTimeout(timer);
        clearTimeout(flushTimer);
        finishButton.onclick = null;
        finishButton.hidden = true;
        node.onprocessorerror = null;
        node.port.onmessage = null;
        node.port.close();
        source.disconnect();
        node.disconnect();
        stream.getTracks().forEach(track => track.stop());
        canvas.hidden = true;
      }
      function stop(error) {
        if (closed) return;
        closed = true;
        releaseMic();
        if (error) return reject(error);
        const samples = new Float32Array(sampleCount);
        let offset = 0;
        for (const part of chunks) { samples.set(part, offset); offset += part.length; }
        try { resolve({report, recording: encodeWav(samples)}); }
        catch (err) { reject(err); }
      }
      function drain(tail) {
        if (!listening) return;
        if (tail?.length) enqueue(tail);
        releaseMic();
        pending.then(async () => {
          if (closed) return;
          // Flush lookahead without reopening the mic or including padding in playback.
          if (feed && sampleCount) report = await feed(new Float32Array(8000));
          stop();
        }).catch(stop);
      }
      function finish() {
        if (!listening || finishing) return;
        finishing = true;
        clearTimeout(timer);
        canvas.hidden = finishButton.hidden = true;
        status('Checking…');
        node.port.postMessage('finish');
        flushTimer = setTimeout(drain, 150);
      }
      function enqueue(data) {
        const available = 64000 - sampleCount;
        if (!available) return;
        data = data.subarray(0, available);
        chunks.push(data);
        sampleCount += data.length;
        if (feed) pending = pending.then(async () => {
          if (closed) return;
          report = await feed(data);
          if (report.events.length) stop();
        }).catch(stop);
      }
      node.onprocessorerror = () => stop(new Error('Microphone audio processing stopped unexpectedly.'));
      stream.getAudioTracks().forEach(track => track.onended = () => stop(new Error('Microphone disconnected.')));
      node.port.onmessage = ({data}) => {
        if (!listening || closed) return;
        if (finishing && data.tail instanceof Float32Array) {
          drain(data.tail);
          return;
        }
        if (!(data instanceof Float32Array)) return;
        enqueue(data);
        if (finishing || sampleCount === 64000) {
          finish();
          return;
        }
        pen.clearRect(0, 0, canvas.width, canvas.height);
        pen.beginPath();
        for (let i = 0; i < data.length; i++) {
          const x = i * canvas.width / (data.length - 1), y = canvas.height * (0.5 - data[i] * 0.48);
          if (!i) pen.moveTo(x, y); else pen.lineTo(x, y);
        }
        pen.stroke();
        // A simple energy gate for ending this short test, not for detection.
        const energy = data.reduce((sum, value) => sum + value * value, 0) / data.length;
        if (energy >= 0.008 ** 2) { voiced += data.length; silence = 0; }
        else silence += data.length;
        if (voiced >= 2048 && silence >= pauseSamples) finish();
      };
      pen.clearRect(0, 0, canvas.width, canvas.height);
      pen.strokeStyle = '#242424';
      pen.lineWidth = 2;
      source.connect(node).connect(context.destination); // Worklet output is silent.
      canvas.hidden = false;
      finishButton.hidden = false;
      finishButton.onclick = finish;
      status(`Speak now: “${phrase}”`);
      timer = setTimeout(finish, 4000);
    });
  } finally { stream.getTracks().forEach(track => track.stop()); }
}

$("phraseChoices").onclick = event => {
  const button = event.target.closest('button');
  if (!button || busy) return;
  $("phrase").value = button.value;
  choose();
};
$("deletePhrase").onclick = () => {
  const item = savedPhrase($("phrase").value);
  if (busy || !item) return;
  saved = saved.filter(entry => phraseKey(entry.phrase) !== phraseKey(item.phrase));
  persistSaved();
  $("phrase").value = presetName(item.phrase) ?? "Hey Nova";
  renderSaved();
  choose();
  status(`Removed “${item.phrase}” from your saved phrases.`);
  $("phrase").focus();
};
$("phrase").oninput = choose;
$("pronunciation").oninput = () => {
  controls();
  $("session").hidden = true;
  $("result").hidden = true;
  status("");
};
$("clearHistory").onclick = () => {
  attempts.length = 0;
  $("history").replaceChildren();
  $("historyBox").hidden = true;
  $("record").focus();
};
$("listen").onclick = () => task("Loading the speech model…", async () => {
  const phrase = phraseText($("phrase").value);
  let count = 0;
  $("count").textContent = "0 detections";
  $("session").hidden = $("stop").hidden = false;
  $("stop").focus();
  try {
    await listen({
      stop: $("stop"), microphone,
      feed: (samples, signal) => request({phrase, samples}, signal),
      ready() {
        remember(phrase, "");
        status(`Listening for “${phrase}”…`);
      },
      hit() {
        count++;
        $("count").textContent = `${count} detection${count === 1 ? "" : "s"}`;
        record({hit: true, label: phrase});
      },
    });
    status("Listening stopped.");
  } finally {
    worker?.terminate();
    worker = undefined;
    $("stop").hidden = true;
    if (!count) $("session").hidden = true;
  }
}).then(() => $("listen").focus());

$("generator").onsubmit = event => {
  event.preventDefault();
  if (!micAvailable || busy) return;
  task("Loading the speech model…", async () => {
    const phrase = phraseText($("phrase").value);
    const phones = localPreview ? $("pronunciation").value.trim().toLowerCase().replace(/\s+/g, ' ') : '';
    if (phones && !/^[a-z]+(?: [a-z]+)*(?: *\| *[a-z]+(?: [a-z]+)*){0,3}$/.test(phones)) {
      throw new Error('Use space-separated Flite phones, e.g. hh ey n iy ow. Separate up to four pronunciations with |.');
    }
    const context = new AudioContext({sampleRate: 16000});
    try {
      await context.resume();
      if (phones) await requestPhonemes('prepare', phones);
      else await request({phrase});
      status("Preparing the microphone…");
      const {report, recording} = await capture(phrase, context, phones ? null : async samples => {
        const result = await request({phrase, samples});
        return result.report;
      });
      if (phones) {
        const {detected} = await requestPhonemes('test', phones, recording.bytes.subarray(44));
        report.events = detected ? [{}] : [];
      }
      show(report, phrase, phones, recording);
      remember(phrase, phones);
    } finally { await context.close(); }
  }).then(() => { if (!$("record").disabled) $("record").focus(); });
};
if (!micAvailable) $("micHint").textContent = "Microphone recording is unavailable here. Try a supported browser on localhost or HTTPS.";
renderSaved();
$("phoneField").hidden = !localPreview;
choose();
controls();
