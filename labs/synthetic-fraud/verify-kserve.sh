#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo 'Usage: bash verify-kserve.sh LOCAL_KIND_KUBECONFIG' >&2; exit 2; }
cfg=$1
context=$(kubectl --kubeconfig "$cfg" config current-context)
server=$(kubectl --kubeconfig "$cfg" config view --minify -o jsonpath='{.clusters[0].cluster.server}')
[[ $context == kind-* && $server == https://127.0.0.1:* ]] || { echo 'Use disposable local Kind only' >&2; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
k(){ kubectl --kubeconfig "$cfg" "$@"; }
image=synthetic-fraud:kserve-local
docker build -t "$image" "$root"
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
arch=$(docker image inspect "$image" --format '{{.Architecture}}')
docker image save --platform "linux/$arch" -o "$archive" "$image"
kind load image-archive --name "${context#kind-}" "$archive"
ns="ml-kserve-$(date +%s)-$$"
k create namespace "$ns"
trap 'rm -f "$archive"; k delete namespace "$ns" --wait=false >/dev/null 2>&1 || true' EXIT
k -n "$ns" apply -f "$root/kserve.yaml"
k -n "$ns" wait --for=condition=Ready inferenceservice/synthetic-fraud --timeout=240s
k -n "$ns" run probe --image=busybox:1.37 --restart=Never --command -- sleep 300
k -n "$ns" wait --for=condition=Ready pod/probe --timeout=120s
base=http://synthetic-fraud-predictor
k -n "$ns" exec probe -- wget -qO- "$base/v1/models/synthetic-fraud" | python3 -c 'import json,sys; assert json.load(sys.stdin)["ready"] is True'
k -n "$ns" exec probe -- wget -qO- --header='Content-Type: application/json' --post-data='{"instances":[[0.1,0.1,0.1],[0.9,0.9,0.9]]}' "$base/v1/models/synthetic-fraud:predict" | python3 -c 'import json,sys; a,b=json.load(sys.stdin)["predictions"]; assert 0 <= a < b <= 1'
echo 'PASS: KServe controller reconciled the local InferenceService and real V1 inference returned two synthetic predictions'
