#!/bin/sh
# Reproduce the verification reported in the manuscript.
set -e
cd "$(dirname "$0")/.."
python3 check_all.py
python3 paper-repro/verify.py
python3 paper-repro/check_paper.py
