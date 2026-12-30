#!/usr/bin/env bash
set -euo pipefail

workspace_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mujoco_python=/home/xia/ur3_mujoco/.venv-mujoco/bin/python

if [[ ! -x "$mujoco_python" ]]; then
    printf '找不到 MuJoCo 环境 %s\n' "$mujoco_python" >&2
    exit 1
fi

exec "$mujoco_python" -B -u "$workspace_dir/show_workbench.py" --demo
