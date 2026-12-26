#!/usr/bin/env bash
# Environment bootstrap for NVIDIA GPU (Colab A100/H100/T4 or Linux CUDA host).
# Uses --system-site-packages on Colab/container images so pre-installed CUDA jaxlib
# plugins are preserved without ABI conflicts, then installs upstream WeatherNext + wn-runtime.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WN_WORK_DIR:-/content/wn_work}"
VENV_DIR="${WN_VENV_DIR:-/content/venv}"
UPSTREAM_DIR="${WORK_DIR}/weathernext_repo"

mkdir -p "$WORK_DIR"

echo "[1/4] Ensuring uv is available..."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

echo "[2/4] Cloning google-deepmind/weathernext..."
if [ ! -d "$UPSTREAM_DIR/.git" ]; then
  rm -rf "$UPSTREAM_DIR"
  git clone --depth 1 https://github.com/google-deepmind/weathernext.git "$UPSTREAM_DIR"
fi

echo "[3/4] Creating isolated venv at $VENV_DIR (preserving system CUDA JAX if present)..."
if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --system-site-packages "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" \
    chex dinosaur-dycore dm-haiku dm-tree fiddle gcsfs h5py h5netcdf jraph optax \
    pyproj rtree trimesh xarray_tensorstore zarr netCDF4 google-cloud-storage pyyaml matplotlib \
    "pandas>=2.2,<3" \
    "git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1"

  # Prevent pip from shadowing pre-installed CUDA jax/jaxlib on Colab images
  if python3 -c "import jax; assert jax.default_backend() == 'gpu'" >/dev/null 2>&1; then
    uv pip uninstall --python "$VENV_DIR/bin/python" jax jaxlib || true
  else
    uv pip install --python "$VENV_DIR/bin/python" -U "jax[cuda12]"
  fi

  uv pip install --python "$VENV_DIR/bin/python" --no-deps \
    xarray==2026.2.0 -e "$UPSTREAM_DIR" -e "$REPO_ROOT"
else
  uv pip install --python "$VENV_DIR/bin/python" --no-deps -e "$REPO_ROOT"
fi

echo "[4/4] Verifying NVIDIA GPU backend & wn_runtime CLI..."
TF_GPU_ALLOCATOR=cuda_malloc_async XLA_PYTHON_CLIENT_MEM_FRACTION=0.88 \
  "$VENV_DIR/bin/python" -m wn_runtime.cli info
