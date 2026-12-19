#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="${WN_WORK_DIR:-$HOME/wn_work}"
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
if [ ! -d "$WORK_DIR/weathernext_repo/.git" ]; then
  rm -rf "$WORK_DIR/weathernext_repo"
  git clone --depth 1 https://github.com/google-deepmind/weathernext.git "$WORK_DIR/weathernext_repo"
fi

echo "[4/5] Creating Python 3.12 virtualenv & installing JAX[tpu] + WeatherNext..."
if [ ! -x "$WORK_DIR/venv/bin/python" ]; then
  uv venv --python 3.12 "$WORK_DIR/venv"
fi

uv pip install --python "$WORK_DIR/venv/bin/python" \
  "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

uv pip install --python "$WORK_DIR/venv/bin/python" \
  chex dinosaur-dycore dm-haiku dm-tree fiddle gcsfs h5py h5netcdf jraph pyproj rtree trimesh \
  xarray_tensorstore zarr netCDF4 google-cloud-storage numpy "pandas<3" scipy \
  "git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1"

uv pip install --python "$WORK_DIR/venv/bin/python" --no-deps \
  xarray==2026.2.0 -e "$WORK_DIR/weathernext_repo"

echo "[5/5] Verifying TPU backend and WeatherNext imports..."
"$WORK_DIR/venv/bin/python" -c "
import jax, haiku, numpy, pandas, scipy, xarray, xarray_jax, gcsfs, netCDF4, h5netcdf
from google.cloud import storage
from weathernext.weathernext2 import fgn
from weathernext.utils import checkpoint, data_utils, fiddle_config_io, rollout
from weathernext.cyclones import constants, direct_tracker_6h_v1_config, ibtracs_netcdf_to_csv
devs = jax.devices()
print('TPU environment verified | backend:', jax.default_backend(), '| devices:', devs, '| kind:', devs[0].device_kind if devs else 'none')
"
