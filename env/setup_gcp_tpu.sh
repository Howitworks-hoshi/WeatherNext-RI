#!/usr/bin/env bash
# Environment bootstrap for GCP Cloud TPU VM (e.g. v6e-1 / v5e-1).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WN_WORK_DIR:-$HOME/wn_work}"
VENV_DIR="${WN_VENV_DIR:-$WORK_DIR/venv}"
UPSTREAM_DIR="${WORK_DIR}/weathernext_repo"

mkdir -p "$WORK_DIR" "$WORK_DIR/out"

echo "[1/5] Checking base system tools (git, curl)..."
if ! command -v git >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq git curl
fi

echo "[2/5] Installing uv..."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

echo "[3/5] Cloning google-deepmind/weathernext..."
if [ ! -d "$UPSTREAM_DIR/.git" ]; then
  rm -rf "$UPSTREAM_DIR"
  git clone --depth 1 https://github.com/google-deepmind/weathernext.git "$UPSTREAM_DIR"
fi

echo "[4/5] Creating Python 3.12 virtualenv & installing JAX[tpu] + WeatherNext + wn-runtime..."
if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --python 3.12 "$VENV_DIR"
fi

uv pip install --python "$VENV_DIR/bin/python" \
  "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

uv pip install --python "$VENV_DIR/bin/python" \
  chex dinosaur-dycore dm-haiku dm-tree fiddle gcsfs h5py h5netcdf jraph optax \
  pyproj rtree trimesh xarray_tensorstore zarr netCDF4 google-cloud-storage \
  numpy "pandas>=2.2,<3" scipy pyyaml matplotlib \
  "git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1"

uv pip install --python "$VENV_DIR/bin/python" --no-deps \
  xarray==2026.2.0 -e "$UPSTREAM_DIR" -e "$REPO_ROOT"

echo "[5/5] Verifying TPU backend and wn_runtime CLI..."
XLA_PYTHON_CLIENT_PREALLOCATE=false "$VENV_DIR/bin/python" -m wn_runtime.cli info
