const runtime = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
let engine;

function call(py, name, ...args) {
  const fn = py.globals.get(name);
  try { return fn(...args); }
  finally { fn.destroy(); }
}

async function setup() {
  importScripts(runtime + "pyodide.js", "flite.js");
  const [py, flite] = await Promise.all([loadPyodide({indexURL: runtime}), createFlite()]);
  await py.loadPackage("numpy");
  py.FS.mkdir("mintwakeword");
  const files = ["bridge.py", ...["__init__", "audio", "detect", "generate", "package"].map(n => `mintwakeword/${n}.py`)];
  await Promise.all(files.map(async path => {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`Unable to load ${path}`);
    py.FS.writeFile(path, new Uint8Array(await response.arrayBuffer()));
  }));
  py.runPython("from bridge import validate, validate_segments, generate, replay");
  return {py, flite};
}

self.onmessage = async ({data}) => {
  try {
    const {py, flite} = await (engine ??= setup().catch(error => { engine = undefined; throw error; }));
    if (data.kind === "generate") {
      const [label, override] = JSON.parse(call(py, "validate", data.phrase, data.phones));
      const phones = override ?? call(py, "validate_segments", flite.ccall("derive", "string", ["string"], [label]));
      if (flite.ccall("render", "number", ["string"], [phones])) throw new Error("Flite could not render those phones.");
      py.FS.writeFile("render.wav", flite.FS.readFile("/reference.wav"));
      call(py, "generate", label, phones);
      const wake = py.FS.readFile("generated.wake"), wav = py.FS.readFile("generated.wav");
      self.postMessage({wake, wav, label, phones}, [wake.buffer, wav.buffer]);
    } else if (data.kind === "replay") {
      py.FS.writeFile("test.wake", data.wake);
      py.FS.writeFile("test.wav", data.wav);
      try {
        self.postMessage({report: JSON.parse(call(py, "replay"))});
      } finally {
        py.FS.unlink("test.wav");
        py.FS.unlink("test.wake");
      }
    }
  } catch (error) {
    self.postMessage({error: String(error.message ?? error).trim().split("\n").at(-1)});
  }
};
