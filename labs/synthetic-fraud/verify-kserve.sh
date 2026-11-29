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
candidate=synthetic-fraud:kserve-candidate
docker build -t "$image" "$root"
docker build --build-arg MODEL_SEED=43 -t "$candidate" "$root"
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
arch=$(docker image inspect "$image" --format '{{.Architecture}}')
docker image save --platform "linux/$arch" -o "$archive" "$image" "$candidate"
kind load image-archive --name "${context#kind-}" "$archive"
ns="ml-kserve-$(date +%s)-$$"
k create namespace "$ns"
trap 'rm -f "$archive"; k delete namespace "$ns" --wait=false >/dev/null 2>&1 || true' EXIT
k -n "$ns" apply -f "$root/kserve.yaml"
k -n "$ns" wait --for=condition=Ready inferenceservice/synthetic-fraud --timeout=240s
k -n "$ns" run probe --image=busybox:1.37 --restart=Never --command -- sleep 900
k -n "$ns" wait --for=condition=Ready pod/probe --timeout=120s
base=http://synthetic-fraud-predictor
k -n "$ns" exec probe -- wget -qO- "$base/v1/models/synthetic-fraud" | python3 -c 'import json,sys; assert json.load(sys.stdin)["ready"] is True'
k -n "$ns" exec probe -- wget -qO- --header='Content-Type: application/json' --post-data='{"instances":[[0.1,0.1,0.1],[0.9,0.9,0.9]]}' "$base/v1/models/synthetic-fraud:predict" | python3 -c 'import json,sys; a,b=json.load(sys.stdin)["predictions"]; assert 0 <= a < b <= 1'
echo 'PASS: KServe controller reconciled the local InferenceService and real V1 inference returned two synthetic predictions'
predict(){ k -n "$ns" exec probe -- wget -qO- --header='Content-Type: application/json' --post-data='{"features":[0.8,0.7,0.6]}' "$base/predict"; }
wait_model(){
  local expected=$1 result
  for _ in $(seq 1 120); do
    result=$(predict 2>/dev/null || true)
    if [[ -n "$result" ]] && printf '%s' "$result" | python3 -c 'import json,sys; assert json.load(sys.stdin)["model"]==sys.argv[1]' "$expected" 2>/dev/null; then
      printf '%s' "$result"; return
    fi
    sleep 2
  done
  echo "Expected served version $expected" >&2; return 1
}
patch_image(){ k -n "$ns" patch inferenceservice synthetic-fraud --type=json -p="[{\"op\":\"replace\",\"path\":\"/spec/predictor/containers/0/image\",\"value\":\"$1\"}]" >/dev/null; }
first=$(wait_model synthetic-logistic-v1)
patch_image "$candidate"
second=$(wait_model synthetic-logistic-v1-seed-43)
k -n "$ns" wait --for=condition=Ready inferenceservice/synthetic-fraud --timeout=240s
python3 -c 'import json,sys; a,b=map(json.loads,sys.argv[1:]); assert a["model"]!=b["model"] and a["score"]!=b["score"]' "$first" "$second"
patch_image "$image"
rollback=$(wait_model synthetic-logistic-v1)
k -n "$ns" wait --for=condition=Ready inferenceservice/synthetic-fraud --timeout=240s
python3 -c 'import json,sys; assert json.loads(sys.argv[1])==json.loads(sys.argv[2])' "$first" "$rollback"
echo 'PASS: KServe served distinct candidate version after image promotion and reproduced the original prediction after rollback'
