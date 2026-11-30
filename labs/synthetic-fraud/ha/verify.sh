#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ -z ${DOCKER_HOST:-} || $DOCKER_HOST == unix://* ]]
[[ $(docker context inspect --format '{{.Endpoints.docker.Host}}') == unix://* ]]
export LAB_PASSWORD=$(openssl rand -hex 24)
project="mlflow-ha-$(date +%s)-$$"
d(){ docker compose -p "$project" "$@"; }
trap 'd down --volumes --remove-orphans' EXIT
d build
d up -d tracking-a tracking-b
d run --rm probe python probe.py write
d stop tracking-a
[[ -z $(d ps --status running -q tracking-a) ]]
d run --rm probe python probe.py failover
d start tracking-a
d run --rm probe python probe.py rejoin
