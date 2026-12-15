import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';

// Explicit allowlist: never cache preview endpoints or accidental build leftovers.
const assets = [
  'index.html', 'style.css', 'app.js', 'listen.js', 'offline.js', 'phrase.js',
  'mic-worklet.js', 'preset-worker.js', 'prebuilt/kws.wasm', 'preset-vocabulary.json',
  'preset-model.data', 'preset-model.json', 'preset-model-README.md', 'preset-runtime-LICENSE.txt',
];
const manifest = assets.map(name => {
  const digest = createHash('sha256').update(readFileSync(`public/${name}`)).digest('base64');
  return [name, `sha256-${digest}`];
});
const source = readFileSync('web/sw.js', 'utf8');
const version = createHash('sha256').update(source).update(JSON.stringify(manifest)).digest('hex');
writeFileSync('public/sw.js', `const version = '${version}';\nconst assets = ${JSON.stringify(manifest)};\n${source}`);
