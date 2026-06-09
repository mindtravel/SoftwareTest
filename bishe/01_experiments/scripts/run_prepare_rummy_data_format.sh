#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"

cd "$REPO_ROOT"
python "bishe/01_experiments/scripts/prepare_rummy_data_format.py" "$@"
