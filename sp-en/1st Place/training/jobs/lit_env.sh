#!/bin/bash
# lit_env.sh: settings shared by every training job. Each job sources it first:
#   JOB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$JOB/../lit_env.sh"
#
# The jobs run as a normal user and change nothing outside two folders that you create yourself:
#   LIT_DATA   working folder: venvs, model caches, unpacked data, training checkpoints, logs (needs a lot of space)
#   LIT_STORE  local stand-in for the cloud bucket of the original runs. Put the inputs from the README's Inputs
#              table here under the same keys; each job also writes its outputs here, where later jobs read them.
# It also needs LIT_ENV, this solution's own toolchain (Python 3.12.3, ffmpeg, cmake), built once with uv by
# env/setup_env.sh. Each job creates its Python venvs under LIT_DATA from that Python with `uv venv`.
# Required system tools are checked, never installed: a missing tool stops the job with a hint.

lit_stop(){ echo "STOP: $*" >&2; exit 1; }

[ -n "${LIT_DATA:-}" ]  || lit_stop "set LIT_DATA to a folder you created for working files (e.g. export LIT_DATA=\$HOME/lit_data)"
[ -d "$LIT_DATA" ]      || lit_stop "LIT_DATA=$LIT_DATA does not exist; create it first (mkdir -p \"$LIT_DATA\")"
[ -w "$LIT_DATA" ]      || lit_stop "LIT_DATA=$LIT_DATA is not writable by $(id -un)"
[ -n "${LIT_STORE:-}" ] || lit_stop "set LIT_STORE to the folder that holds the inputs (README, Inputs table)"
[ -d "$LIT_STORE" ]     || lit_stop "LIT_STORE=$LIT_STORE does not exist"
[ -n "${LIT_ENV:-}" ] && [ -f "$LIT_ENV/activate.sh" ] || lit_stop "set LIT_ENV to the toolchain folder built by env/setup_env.sh (export LIT_ENV=...; bash env/setup_env.sh)"
# shellcheck disable=SC1091
source "$LIT_ENV/activate.sh"   # this solution's Python 3.12.3, ffmpeg/ffprobe and cmake first on PATH
LIT_DATA=$(cd "$LIT_DATA" && pwd); LIT_STORE=$(cd "$LIT_STORE" && pwd)
# the jobs use both paths unquoted (as they used s3:// URIs), so they must not contain spaces
case "$LIT_DATA$LIT_STORE" in *[[:space:]]*) lit_stop "LIT_DATA and LIT_STORE must be paths without spaces";; esac
LIT_TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LIT_DATA LIT_STORE LIT_TOOLS
mkdir -p "$LIT_DATA/logs" "$LIT_DATA/tmp"

# Replacement for `aws s3 ...`: same arguments; the jobs name store locations as $LIT_STORE/<key> (an s3://<bucket>/<key>
# argument is mapped to the same local file).
lit_s3(){ python3 -I "$LIT_TOOLS/lit_store.py" "$@"; }
export -f lit_s3

# lit_need <command>... : stop unless every command is on PATH.
lit_need(){
  local c miss=""
  for c in "$@"; do command -v "$c" >/dev/null 2>&1 || miss="$miss $c"; done
  [ -z "$miss" ] && return 0
  lit_stop "missing:$miss. python3, ffmpeg, ffprobe and cmake come from LIT_ENV (bash env/setup_env.sh). The rest are operating-system tools (README, 'Requirements'): gcc/g++/make, git, curl, tar, unzip, script, and uv (https://docs.astral.sh/uv/getting-started/installation/)"
}
# lit_need_pkg <deb package>... : stop unless each Debian/Ubuntu package is installed (libraries without a command).
lit_need_pkg(){
  local p miss=""
  for p in "$@"; do dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed' || miss="$miss $p"; done
  [ -z "$miss" ] && return 0
  lit_stop "missing system packages:$miss. Install with: sudo apt-get install$miss"
}
# lit_need_pyh : stop unless the Python headers (python3-dev) are present; triton and vLLM compile against them.
lit_need_pyh(){
  "$LIT_PYTHON" -c 'import os, sys, sysconfig; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")) else 1)' \
    || lit_stop "Python.h not found for $LIT_PYTHON; rebuild LIT_ENV with env/setup_env.sh"
}
# lit_venv <dir> : create (or keep) a job venv from this solution's Python with uv; pip is seeded so the jobs'
# own `<venv>/bin/python -m pip install ...` lines work as in the original runs.
lit_venv(){ uv venv -q --seed --allow-existing --python "$LIT_PYTHON" "$1"; }
# lit_need_docker_gpu : stop unless docker runs for this user and has the NVIDIA runtime (only the packaging job uses docker).
lit_need_docker_gpu(){
  command -v docker >/dev/null 2>&1 || lit_stop "docker not found. Install Docker Engine and the NVIDIA Container Toolkit first (https://docs.docker.com/engine/install/, https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)"
  docker info >/dev/null 2>&1 || lit_stop "docker is installed but $(id -un) cannot use it (add the user to the docker group, then log in again)"
  docker info 2>/dev/null | grep -qi 'runtimes:.*nvidia' || lit_stop "docker has no NVIDIA runtime. Install the NVIDIA Container Toolkit"
}
