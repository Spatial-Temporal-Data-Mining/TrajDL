#!/usr/bin/env bash
# GMVSAE evaluation（参数原样透传 scripts/evaluate.py）
set -euo pipefail

python scripts/evaluate.py "$@"
