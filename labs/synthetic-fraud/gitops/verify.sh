#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo 'Usage: verify.sh LOCAL_KIND_KUBECONFIG' >&2; exit 2; }
cfg=$1
root=$(cd "$(dirname "$0")/.." && pwd)
k(){ kubectl --kubeconfig "$cfg" "$@"; }
context=$(k config current-context)
server=$(k config view --minify -o jsonpath='{.clusters[0].cluster.server}')
[[ $context == kind-* && $server == https://127.0.0.1:* ]]
[[ -z ${DOCKER_HOST:-} || $DOCKER_HOST == unix://* ]]
[[ $(docker context inspect --format '{{.Endpoints.docker.Host}}') == unix://* ]]
prefix="ml-gitops-$(date +%s)-$$"
tmp=$(mktemp -d)
cleanup(){
  for env in candidate release; do k -n argocd delete application "$prefix-$env" --ignore-not-found --wait=false >/dev/null 2>&1 || true; done
  for env in source candidate release; do k delete namespace "$prefix-$env" --ignore-not-found --wait=false >/dev/null 2>&1 || true; done
  rm -rf "$tmp"
}
trap cleanup EXIT
# Candidate images only exist after Dockerfile unit tests pass.
for seed in 42 43; do docker build --build-arg MODEL_SEED="$seed" -t "synthetic-fraud:gitops-$seed" "$root"; done
git init -q -b release "$tmp/source"
git -C "$tmp/source" config user.email local-lab@example.invalid
git -C "$tmp/source" config user.name 'Synthetic CI fixture'
mkdir "$tmp/source/model" "$tmp/build"
sed 's/synthetic-fraud:local/synthetic-fraud:gitops-42/; s/IfNotPresent/Never/' "$root/k8s.yaml" > "$tmp/source/model/app.yaml"
git -C "$tmp/source" add model
git -C "$tmp/source" commit -qm 'release validated model 42'
base=$(git -C "$tmp/source" rev-parse HEAD)
git -C "$tmp/source" checkout -qb candidate
sed 's/synthetic-fraud:local/synthetic-fraud:gitops-43/; s/IfNotPresent/Never/' "$root/k8s.yaml" > "$tmp/source/model/app.yaml"
git -C "$tmp/source" commit -qam 'candidate model 43'
candidate=$(git -C "$tmp/source" rev-parse HEAD)
git -C "$tmp/source" checkout -qb rollback
git -C "$tmp/source" revert --no-edit HEAD >/dev/null
rollback=$(git -C "$tmp/source" rev-parse HEAD)
git clone -q --bare "$tmp/source" "$tmp/build/repo.git"
cp "$root/gitops/git_server.py" "$root/gitops/Dockerfile" "$tmp/build/"
docker build -t synthetic-fraud-git-source:local "$tmp/build"
arch=$(docker image inspect synthetic-fraud:gitops-42 --format '{{.Architecture}}')
docker image save --platform "linux/$arch" -o "$tmp/images.tar" synthetic-fraud:gitops-42 synthetic-fraud:gitops-43 synthetic-fraud-git-source:local
kind load image-archive --name "${context#kind-}" "$tmp/images.tar"
source_ns="$prefix-source"
k create namespace "$source_ns"
k -n "$source_ns" apply -f - <<YAML
apiVersion: apps/v1
kind: Deployment
metadata: {name: git}
spec:
  replicas: 1
  selector: {matchLabels: {app: git}}
  template:
    metadata: {labels: {app: git}}
    spec:
      automountServiceAccountToken: false
      containers:
        - name: git
          image: synthetic-fraud-git-source:local
          imagePullPolicy: Never
          ports: [{containerPort: 8080}]
          readinessProbe: {tcpSocket: {port: 8080}}
---
apiVersion: v1
kind: Service
metadata: {name: git}
spec:
  selector: {app: git}
  ports: [{port: 8080, targetPort: 8080}]
YAML
k -n "$source_ns" rollout status deployment/git --timeout=180s
k -n "$source_ns" run probe --image=busybox:1.37 --restart=Never --command -- sleep 1800
k -n "$source_ns" wait --for=condition=Ready pod/probe --timeout=120s
for env in candidate release; do
  ns="$prefix-$env"
  k create namespace "$ns"
  k label namespace "$ns" pod-security.kubernetes.io/enforce=restricted --overwrite
  k apply -f - <<YAML
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata: {name: $ns, namespace: argocd}
spec:
  project: default
  source: {repoURL: 'http://git.$source_ns.svc.cluster.local:8080/repo.git', targetRevision: $env, path: model}
  destination: {server: 'https://kubernetes.default.svc', namespace: $ns}
  syncPolicy: {automated: {prune: true, selfHeal: true}}
YAML
done
refresh(){ k -n argocd annotate application "$prefix-$1" argocd.argoproj.io/refresh=hard --overwrite >/dev/null; }
predict(){ k -n "$source_ns" exec probe -- wget -qO- -T 3 --header='Content-Type: application/json' --post-data='{"features":[0.8,0.7,0.6]}' "http://synthetic-fraud.$prefix-$1.svc.cluster.local:8080/predict"; }
wait_model(){
  local env=$1 version=$2 revision=$3 result sync
  for _ in $(seq 1 100); do
    result=$(predict "$env" 2>/dev/null || true)
    sync=$(k -n argocd get application "$prefix-$env" -o jsonpath='{.status.sync.status}:{.status.health.status}:{.status.sync.revision}' 2>/dev/null || true)
    if [[ $sync == "Synced:Healthy:$revision" ]] && printf '%s' "$result" | python3 -c 'import json,sys; a=json.load(sys.stdin); assert a["model"] == sys.argv[1] and a["synthetic"] is True and 0 <= a["score"] <= 1' "$version" 2>/dev/null; then
      printf '%s' "$result"; return
    fi
    sleep 2
  done
  echo "Failed to reconcile $env at $revision ($sync)" >&2; return 1
}
refresh candidate; refresh release
first=$(wait_model release synthetic-logistic-v1 "$base")
second=$(wait_model candidate synthetic-logistic-v1-seed-43 "$candidate")
python3 -c 'import json,sys; a,b=map(json.loads,sys.argv[1:]); assert a["model"]!=b["model"] and a["score"]!=b["score"]' "$first" "$second"
# CD is conditional on actual candidate inference and exact Synced/Healthy Git SHA.
k -n "$source_ns" exec deployment/git -- git --git-dir=/git/repo.git update-ref refs/heads/release "$candidate" "$base"
refresh release
promoted=$(wait_model release synthetic-logistic-v1-seed-43 "$candidate")
test "$promoted" = "$second"
k -n "$source_ns" exec deployment/git -- git --git-dir=/git/repo.git update-ref refs/heads/release "$rollback" "$candidate"
refresh release
restored=$(wait_model release synthetic-logistic-v1 "$rollback")
test "$restored" = "$first"
echo 'PASS: Argo CD reconciled candidate and release exact commits; tested candidate promoted and Git revert restored the original prediction'
