#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
project="fraud-drift-$(date +%s)-$$"
d(){ docker compose -p "$project" -f compose.yaml "$@"; }
trap 'd down -v >/dev/null 2>&1 || true' EXIT
d up -d --build model prometheus
d exec -T prometheus promtool check rules /etc/prometheus/rules.yml
d run --rm -T --no-deps probe python /fixture/verify.py
