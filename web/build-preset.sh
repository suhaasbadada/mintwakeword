#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=$(mktemp -d "${TMPDIR:-/tmp}/mint-model.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
model=sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01
archive="$scratch/model.tar.bz2"
if [[ -n "${MINT_PRESET_ARCHIVE:-}" ]]; then
  cp "$MINT_PRESET_ARCHIVE" "$archive"
else
  curl -fLSs --retry 2 "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/$model.tar.bz2" -o "$archive"
fi
node -e 'const hash = require("node:crypto").createHash("sha256").update(require("node:fs").readFileSync(process.argv[1])).digest("hex"); if (hash !== "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a") throw Error("Preset model checksum mismatch");' "$archive"
tar -xjf "$archive" -C "$scratch"
npm ci --prefix web --no-audit --no-fund
node --test web/*.test.mjs
mkdir -p public/prebuilt
web/node_modules/.bin/esbuild web/preset-worker.js --bundle --platform=browser --format=esm '--external:node:*' --outfile=public/preset-worker.js
cp web/node_modules/@sherpaw/kws/dist/prebuilt/kws.wasm public/prebuilt/
cp web/node_modules/@sherpaw/kws/LICENSE public/preset-runtime-LICENSE.txt
cp "$scratch/$model/README.md" public/preset-model-README.md
node web/export-vocabulary.mjs "$scratch/$model/bpe.model" public/preset-vocabulary.json
cp web/phrase.js public/
node --input-type=module - "$scratch/$model" <<'JS'
import {readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
const model = process.argv[2];
const names = ['decoder', 'encoder', 'joiner'];
const blobs = names.map(name => readFileSync(join(model, `${name}-epoch-12-avg-2-chunk-16-left-64.int8.onnx`)));
blobs.push(readFileSync(join(model, 'tokens.txt')));
let end = 0;
const files = [...names.map(name => `/${name}.onnx`), '/tokens.txt'].map((filename, i) => ({
  filename, start: end, end: end += blobs[i].length,
}));
writeFileSync('public/preset-model.data', Buffer.concat(blobs));
writeFileSync('public/preset-model.json', JSON.stringify({files, remote_package_size: end}));
JS
