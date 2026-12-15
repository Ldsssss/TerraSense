#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $(uname -s) != Linux ]]; then
    echo '本版本的安装与渲染已在 Linux 验收。' >&2
    exit 1
fi

env_dir="$root/env"
if [[ ! -x "$env_dir/bin/python" ]]; then
    python_bin=""
    for candidate in python3.11 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
            python_bin=$(command -v "$candidate")
            break
        fi
    done
    if [[ -z "$python_bin" ]] && command -v uv >/dev/null; then
        uv python install 3.11
        python_bin=$(uv python find 3.11)
    fi
    if [[ -z "$python_bin" ]]; then
        echo '请提供 Python 3.11（含 venv）或 uv。' >&2
        exit 1
    fi
    "$python_bin" -m venv "$env_dir"
fi

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir "$stage/source" "$stage/task"
cp -R -- "$root/src" "$root/docs" "$root/manifests" "$root/pyproject.toml" "$root/MANIFEST.in" "$root/README.md" "$root/LICENSE" "$root/THIRD_PARTY_NOTICES.md" "$stage/source/"
unset PYTHONPATH PYTHONHOME TERRASENSE_WORKSPACE TERRASENSE_SESSION_PATH TERRASENSE_LOG_DIR TERRASENSE_TRAJECTORY_DIR
cd -- "$stage/task"
"$env_dir/bin/python" -m pip install --disable-pip-version-check --constraint "$root/manifests/environment.freeze.txt" "$stage/source"
"$env_dir/bin/python" -m pip check
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$stage/cache"
"$env_dir/bin/terrasense" new
"$env_dir/bin/terrasense" render-frame 0 recording.jsonc check
"$env_dir/bin/python" -c 'from pathlib import Path; from TerraSense.sdk import validate_episode_hdf5; print(validate_episode_hdf5(Path("check/walk/episode.h5")))'
printf '\n安装完成。当前 shell 可执行\n  export PATH=%q:"$PATH"\n' "$env_dir/bin"
