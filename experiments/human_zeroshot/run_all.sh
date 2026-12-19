#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -u run.py prepare
python -u run.py sse
python -u run.py train
python -u run.py features --download-models
python -u run.py evaluate
