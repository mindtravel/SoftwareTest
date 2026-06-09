#!/usr/bin/env bash
# Compatibility wrapper. The shared environment helper lives in scripts/env/.

__insituann_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${__insituann_repo_root}/scripts/env/activate_insituann_conda.sh"
