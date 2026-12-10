#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

export EMMA_DATA_ROOT="${EMMA_DATA_ROOT:-$PWD/work}"
export EMMA_RESOURCE_ROOT="${EMMA_RESOURCE_ROOT:-$PWD/runtime-install}"
models="${EMMA_MODELS:-$EMMA_DATA_ROOT/models-to-install}"

if [[ $# != 0 && !( $# == 1 && $1 == --links ) ]]; then
    echo 'Usage: bash install.sh [--links]' >&2
    exit 2
fi

mkdir -p "$models"
if [[ $# == 1 ]]; then
    exec python tools/fetch_runtime_models.py --models "$models" --links
fi
if ! command -v "${CONDA_EXE:-conda}" >/dev/null; then
    python tools/fetch_runtime_models.py --models "$models" --links
    echo 'Install conda or set CONDA_EXE to its executable, then rerun bash install.sh.' >&2
    exit 2
fi
python tools/fetch_runtime_models.py --models "$models"
python tools/install_runtime.py --models "$models" --prefix "$EMMA_RESOURCE_ROOT"
py="$EMMA_RESOURCE_ROOT/runtime/envs/emms/bin/python"
"$py" tools/fetch_case_models.py --assets "$EMMA_RESOURCE_ROOT" --parser-only
"$py" emma.py doctor --gpu "${EMMA_GPU:-0}"
echo 'Ready. Run python emma.py render-front --help for the next step.'
