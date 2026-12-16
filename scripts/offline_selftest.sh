#!/usr/bin/env bash
# Check an installed copy with every network route blocked: run the tests, then train,
# export and synthesize end to end on a tiny synthetic dataset.
# Run from the installed project folder: scripts/offline_selftest.sh
set -euo pipefail

export HF_HUB_OFFLINE=1 UV_OFFLINE=1
# Any HTTP(S) attempt now fails at once, so a hidden download would break the test.
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy no_proxy= NO_PROXY=
PY=.venv/bin/python

$PY -m pytest -q tests
$PY scripts/offline_selftest.py
