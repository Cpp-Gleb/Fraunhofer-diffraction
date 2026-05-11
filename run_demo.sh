#!/usr/bin/env bash
set -euo pipefail
python3 scripts/generate_demo_aperture.py
python3 main.py --input examples/demo_aperture.npy --output examples/demo_output
