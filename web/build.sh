#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash web/build-preset.sh
cp web/{index.html,style.css,app.js,listen.js,offline.js,mic-worklet.js} public/
node web/build-offline.mjs
