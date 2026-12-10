#!/usr/bin/env bash
# Compatibility entry point: the hyperparameter search now targets ANGEL.
set -euo pipefail
exec "$(dirname "${BASH_SOURCE[0]}")/run_ANGEL_tuning.sh" "$@"
