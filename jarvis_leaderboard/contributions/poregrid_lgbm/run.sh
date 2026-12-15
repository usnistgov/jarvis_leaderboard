#!/usr/bin/env bash
set -euo pipefail
python3 gl_hmof_parse.py
python3 gl_hmof_feats.py
python3 gl_hmof_final.py
python3 gl_hmof_min_final.py
