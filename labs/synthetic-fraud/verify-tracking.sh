#!/usr/bin/env bash
set -euo pipefail
export DVC_NO_ANALYTICS=1
cd "$(dirname "$0")"
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp/dvc-work" "$tmp/remote" "$tmp/tracking"; rmdir "$tmp"' EXIT
mkdir "$tmp/dvc-work" "$tmp/remote"
cp model.py dvc.yaml "$tmp/dvc-work/"
cd "$tmp/dvc-work"
dvc init --no-scm
dvc config core.analytics false
dvc remote add -d lab "$tmp/remote"
dvc repro
expected=$(python -c 'import hashlib; print(hashlib.sha256(open("model.json","rb").read()).hexdigest())')
dvc repro
dvc push
rm -f model.json
if [[ -d .dvc/cache ]]; then mv .dvc/cache .dvc/cache-before-restore; fi
dvc pull
actual=$(python -c 'import hashlib; print(hashlib.sha256(open("model.json","rb").read()).hexdigest())')
test "$actual" = "$expected"
echo 'PASS: DVC local remote restore matched artifact hash'
python "$root/track.py" model.json "$tmp/tracking"
