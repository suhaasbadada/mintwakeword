const $ = id => document.getElementById(id);
const presets = {"Hey Nova":"hh ey n ow v ax", "Hey Luna":"hh ey l uw n ax", "Hey Max":"hh ey m ae k s", "Hey Plum":"hh ey p l ah m", "Hey Free":"hh ey f r iy"};
const limit = 8 * 1024 * 1024;
let worker, generated, links = [], busy = false;

function status(message, error = false) {
  $("status").textContent = message;
  $("status").toggleAttribute("data-error", error);
}

function controls() {
  const hasWake = generated || $("package").files.length;
  for (const element of $("generator").elements) element.disabled = busy;
  $("package").disabled = $("wav").disabled = busy;
  $("testFile").disabled = busy || !hasWake || !$("wav").files.length;
  $("record").disabled = busy || !hasWake || !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder;
  $("testReference").disabled = busy || !generated;
}

function request(data) {
  worker ??= new Worker(new URL("worker.js", import.meta.url));
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => fail(new Error("The browser engine timed out. Try again.")), 90000);
    function fail(error) {
      clearTimeout(timer);
      worker.terminate();
      worker = undefined;
      reject(error);
    }
    worker.onerror = () => fail(new Error("Could not start the browser engine."));
    worker.onmessage = ({data}) => {
      clearTimeout(timer);
      if (data.error) reject(new Error(data.error));
      else resolve(data);
    };
    worker.postMessage(data);
  });
}

async function task(message, work) {
  if (busy) return;
  busy = true;
  $("result").hidden = true;
  controls();
  status(message);
  try { await work(); }
  catch (error) { status(error.message, true); }
  finally { busy = false; controls(); }
}

function show(report) {
  const n = report.events.length;
  $("verdict").textContent = n ? `${n} wake ${n === 1 ? "event" : "events"}` : "No wake detected";
  $("metrics").textContent = `${report.duration_s.toFixed(2)} s · Best distance ${report.best_distance?.toFixed(3) ?? "—"} · Cutoff ${report.threshold}`;
  $("events").replaceChildren(...report.events.slice(0, 20).map(event => {
    const item = document.createElement("li");
    item.textContent = `${event.emitted_s.toFixed(2)} s · distance ${event.distance.toFixed(3)}`;
    return item;
  }));
  $("result").hidden = false;
  status("Test complete.");
}

async function pcmWav(blob) {
  if (!blob.size || blob.size > limit) throw new Error("Use a nonempty audio file under 8 MiB.");
  const ctx = new AudioContext();
  try {
    const audio = await ctx.decodeAudioData(await blob.arrayBuffer());
    if (!audio.length || audio.duration > 15) throw new Error("Use a nonempty clip up to 15 seconds.");
    const length = Math.max(1, Math.round(audio.duration * 16000));
    const offline = new OfflineAudioContext(1, length, 16000);
    const source = offline.createBufferSource();
    source.buffer = audio;
    source.connect(offline.destination);
    source.start();
    const samples = (await offline.startRendering()).getChannelData(0);
    const bytes = new Uint8Array(44 + 2 * length), view = new DataView(bytes.buffer);
    for (const [offset, tag] of [[0,"RIFF"],[8,"WAVEfmt "],[36,"data"]]) {
      bytes.set(new TextEncoder().encode(tag), offset);
    }
    for (const [offset, word] of [[4,36 + 2 * length],[16,16],[24,16000],[28,32000],[40,2 * length]]) view.setUint32(offset, word, true);
    for (const [offset, word] of [[20,1],[22,1],[32,2],[34,16]]) view.setUint16(offset, word, true);
    samples.forEach((sample, i) => view.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, Math.round(sample * 32768))), true));
    return bytes;
  } finally { await ctx.close(); }
}

async function useWake() {
  const file = $("package").files[0];
  if (!file) return generated.wake;
  if (file.size > 16384) throw new Error("That .wake file is too large.");
  return new Uint8Array(await file.arrayBuffer());
}

async function capture() {
  const stream = await navigator.mediaDevices.getUserMedia({audio: true});
  try {
    status("Recording for 4 seconds. Say the wake phrase now.");
    return await new Promise((resolve, reject) => {
      const recorder = new MediaRecorder(stream), parts = [];
      const timer = setTimeout(() => { if (recorder.state !== "inactive") recorder.stop(); }, 4000);
      recorder.ondataavailable = event => parts.push(event.data);
      recorder.onerror = () => { clearTimeout(timer); reject(new Error("Recording failed.")); };
      recorder.onstop = () => { clearTimeout(timer); resolve(new Blob(parts, {type: recorder.mimeType})); };
      recorder.start();
    });
  } finally { stream.getTracks().forEach(track => track.stop()); }
}

$("preset").onchange = () => {
  const name = $("preset").value;
  $("phrase").value = name === "Custom" ? "" : name;
  $("phones").value = presets[name] ?? "";
  $("phrase").focus();
};
for (const id of ["phrase", "phones"]) $(id).oninput = () => { $("preset").value = "Custom"; };
$("package").onchange = $("wav").onchange = controls;
$("generator").onsubmit = event => {
  event.preventDefault();
  task("Generating… The first run downloads the browser engine.", async () => {
    generated = await request({kind: "generate", phrase: $("phrase").value, phones: $("phones").value});
    links.forEach(URL.revokeObjectURL);
    links = [URL.createObjectURL(new Blob([generated.wake])), URL.createObjectURL(new Blob([generated.wav], {type: "audio/wav"}))];
    const name = $("phrase").value.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "wake-word";
    for (const [id, i, ext] of [["downloadWake", 0, "wake"], ["downloadWav", 1, "wav"]]) {
      $(id).href = links[i];
      $(id).download = `${name}.${ext}`;
    }
    $("reference").src = links[1];
    $("artifact").textContent = `${$("phrase").value.trim()} · ${generated.wake.length} bytes`;
    $("downloads").hidden = false;
    $("package").value = "";
    status("Generated. Download the package or try a test.");
  });
};
$("testReference").onclick = () => task("Testing generated reference…", async () => {
  show((await request({kind:"replay", wake: generated.wake, wav: generated.wav})).report);
});
$("testFile").onclick = () => task("Testing WAV…", async () => {
  show((await request({kind:"replay", wake: await useWake(), wav: await pcmWav($("wav").files[0])})).report);
});
$("record").onclick = () => task("Waiting for microphone permission…", async () => {
  const recording = await capture();
  status("Testing recording…");
  show((await request({kind:"replay", wake: await useWake(), wav: await pcmWav(recording)})).report);
});
controls();
