#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
out="$root/public"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/mint-pages.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
git init -q "$scratch/flite"
git -C "$scratch/flite" fetch -q --depth 1 https://github.com/festvox/flite.git e9e2e37c329dbe98bfeb27a1828ef9a71fa84f88
git -C "$scratch/flite" checkout -q FETCH_HEAD
cd "$scratch/flite"
emconfigure ./configure --with-audio=none --disable-shared
emmake make -j4
mkdir -p "$out/mintwakeword"
libs=(build/*/lib/libflite.a)
emcc -O2 --no-entry -Iinclude "$root/web/flite.c" -L"$(dirname "${libs[0]}")" \
  -lflite_cmu_us_kal16 -lflite_usenglish -lflite_cmulex -lflite \
  -sMODULARIZE -sEXPORT_NAME=createFlite -sENVIRONMENT=worker \
  -sEXPORTED_FUNCTIONS=_render,_derive -sEXPORTED_RUNTIME_METHODS=ccall,FS \
  -o "$out/flite.js"
cp COPYING "$out/flite-COPYING.txt"
cp "$root"/web/{index.html,style.css,app.js,worker.js,bridge.py} "$out/"
cp "$root"/mintwakeword/{__init__,audio,detect,generate,package}.py "$out/mintwakeword/"
