"""NVIDIA GPU & Cloud TPU backend configuration, Splash mask caching, and memory tuning.

Key hardware optimizations encapsulated here:
1. NVIDIA GPU (A100 40GB / 80GB, H100, T4):
   - Switches Mesh Transformer attention to ``triblockdiag_mha``.
   - Auto-enables official ``Bfloat16Cast`` when VRAM < 65 GiB (0.25° FP32 static HLO requires
     61.27 GiB on GPU, whereas ``Bfloat16Cast`` + ``cuda_malloc_async`` + ``MEM_FRACTION=0.88``
     cuts peak VRAM to 21.50 GiB while preserving FP32 weights, residuals, and outputs).
2. Cloud TPU (v6e-1 32GB HBM, v5e-1 16GB HBM):
   - Materializes the shared 41216x41216 CSR boolean mesh mask once into a contiguous 1.58 GiB
     NumPy ``bool_`` array and memoizes ``_make_splash_mha`` across all 24 Transformer layers,
     reducing XLA tracing latency from >10 min (~150k scipy CSR slices) to ~11 s on v6e-1.
   - Retains the v6e-optimal Splash Attention tiling ``block_q=1024, block_kv=512, compute=256``
     (149 KB SMEM, ~0.7 s/step) while allowing ``128``/``256`` overrides for 16 GB v5e chips.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import scipy.sparse as sp_sparse

_DENSE_MASK_CACHE: dict[int, np.ndarray] = {}
_SPLASH_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}


def recommended_env_vars(backend: str) -> dict[str, str]:
    """Return empirically validated XLA / allocator environment variables for a backend."""
    b = backend.lower().strip()
    if b == "gpu":
        return {
            "TF_GPU_ALLOCATOR": "cuda_malloc_async",
            "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.88",
        }
    if b == "tpu":
        return {
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        }
    return {}


def resolve_use_bf16(precision: str, backend: str, device_limit_gib: float = 0.0) -> bool:
    """Decide whether to wrap the FGN predictor with official ``Bfloat16Cast``.

    - ``"bf16"``: always True
    - ``"fp32"``: always False
    - ``"auto"``: True on GPU < 65 GiB (FP32 needs ~61.3 GiB) and TPU < 35 GiB (FP32 needs ~33.3 GiB)
    """
    mode = precision.lower().strip()
    if mode == "bf16":
        return True
    if mode == "fp32":
        return False
    if mode != "auto":
        raise ValueError(f"Unsupported precision mode: {precision!r}. Choose from 'bf16', 'fp32', 'auto'.")

    b = backend.lower().strip()
    if b == "gpu":
        return device_limit_gib <= 0.0 or device_limit_gib < 65.0
    if b == "tpu":
        return device_limit_gib <= 0.0 or device_limit_gib < 35.0
    return False


def probe_jax_hardware() -> dict[str, Any]:
    """Inspect active JAX backend, accelerator devices, HBM/VRAM limits, and host resources."""
    host_ram_gib = 0.0
    if hasattr(os, "sysconf"):
        try:
            host_ram_gib = (
                os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024.0**3)
            )
        except (ValueError, OSError):
            host_ram_gib = 0.0

    info: dict[str, Any] = {
        "jax_installed": False,
        "backend": "none",
        "device_kind": "none",
        "num_devices": 0,
        "device_memory_limit_gib": 0.0,
        "device_peak_memory_gib": 0.0,
        "vcpu_count": os.cpu_count() or 0,
        "host_ram_gib": round(host_ram_gib, 2),
    }
    try:
        import jax
    except ImportError:
        return info

    devs = jax.devices()
    backend = jax.default_backend()
    mem_stats = (devs[0].memory_stats() or {}) if devs else {}
    limit_gib = mem_stats.get("bytes_limit", 0) / (1024.0**3)
    peak_gib = mem_stats.get("peak_bytes_in_use", 0) / (1024.0**3)

    info.update(
        {
            "jax_installed": True,
            "backend": backend,
            "device_kind": devs[0].device_kind if devs else "unknown",
            "num_devices": len(devs),
            "device_memory_limit_gib": round(limit_gib, 3),
            "device_peak_memory_gib": round(peak_gib, 3),
            "recommended_env": recommended_env_vars(backend),
        }
    )
    return info


class FastWeatherMeshMask:
    """Drop-in replacement for ``sparse_transformer.WeatherMeshMask`` using a shared dense bool buffer.

    Converting the 41216x41216 CSR mask once into a contiguous ``np.bool_`` array turns ~150k
    Python CSR 2D slice operations (>10 min during TPU Splash Attention tracing) into O(1) NumPy
    views (<1 s) with bit-identical boolean values.
    """

    def __init__(self, mask: Any, verbose: bool = True) -> None:
        self._shape = mask.shape
        if sp_sparse.issparse(mask):
            key = id(mask)
            if key not in _DENSE_MASK_CACHE:
                t0 = time.time()
                _DENSE_MASK_CACHE[key] = mask.toarray().astype(np.bool_, copy=False)
                if verbose:
                    gib = _DENSE_MASK_CACHE[key].nbytes / (1024.0**3)
                    print(
                        f"  [tpu-mask] Materialized {mask.shape} bool mask once "
                        f"({gib:.2f} GiB) in {time.time() - t0:.2f}s",
                        flush=True,
                    )
            self.mask = _DENSE_MASK_CACHE[key]
        else:
            self.mask = np.asarray(mask, dtype=np.bool_)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def __getitem__(self, idx: tuple[slice, slice]) -> np.ndarray:
        if not isinstance(idx, tuple) or len(idx) != 2:
            raise NotImplementedError(f"Unsupported slice index: {idx!r}")
        q_slice, kv_slice = idx
        if not isinstance(q_slice, slice) or not isinstance(kv_slice, slice):
            raise NotImplementedError(f"Expected 2D slice tuple, got: {idx!r}")
        return np.asarray(self.mask[q_slice, kv_slice], dtype=np.bool_)


def install_tpu_splash_mask_cache(sparse_transformer_mod: Any = None, verbose: bool = True) -> None:
    """Patch ``weathernext.utils.sparse_transformer`` with dense mask slicing & Splash kernel memoization."""
    if sparse_transformer_mod is None:
        from weathernext.utils import sparse_transformer as sparse_transformer_mod

    if getattr(sparse_transformer_mod, "_wn_runtime_splash_patched", False):
        return

    orig_base = getattr(sparse_transformer_mod, "WeatherMeshMask", object)

    class _PatchedWeatherMeshMask(FastWeatherMeshMask, orig_base):  # type: ignore[misc,valid-type]
        def __init__(self, mask: Any) -> None:
            FastWeatherMeshMask.__init__(self, mask, verbose=verbose)

    orig_make_splash_mha = sparse_transformer_mod._make_splash_mha

    def _cached_make_splash_mha(
        mask: Any,
        mask_type: Any,
        num_heads: int,
        block_q: int | None = None,
        block_kv: int | None = None,
        block_kv_compute: int | None = None,
        block_q_dkv: int | None = None,
        block_kv_dkv: int | None = None,
        block_kv_dkv_compute: int | None = None,
        tanh_soft_cap: float | None = None,
    ) -> Any:
        key = (
            id(mask),
            mask_type,
            num_heads,
            block_q,
            block_kv,
            block_kv_compute,
            block_q_dkv,
            block_kv_dkv,
            block_kv_dkv_compute,
            tanh_soft_cap,
        )
        if key not in _SPLASH_KERNEL_CACHE:
            t0 = time.time()
            _SPLASH_KERNEL_CACHE[key] = orig_make_splash_mha(
                mask=mask,
                mask_type=mask_type,
                num_heads=num_heads,
                block_q=block_q,
                block_kv=block_kv,
                block_kv_compute=block_kv_compute,
                block_q_dkv=block_q_dkv,
                block_kv_dkv=block_kv_dkv,
                block_kv_dkv_compute=block_kv_dkv_compute,
                tanh_soft_cap=tanh_soft_cap,
            )
            if verbose:
                print(
                    f"  [tpu-splash] Built Splash MHA kernel once across layers in {time.time() - t0:.2f}s "
                    f"(q={block_q}, kv={block_kv}, compute={block_kv_compute})",
                    flush=True,
                )
        return _SPLASH_KERNEL_CACHE[key]

    sparse_transformer_mod.WeatherMeshMask = _PatchedWeatherMeshMask
    sparse_transformer_mod._make_splash_mha = _cached_make_splash_mha
    sparse_transformer_mod._wn_runtime_splash_patched = True


def configure_fgn_for_backend(
    fiddle_cfg: Any,
    backend: str,
    *,
    precision: str = "bf16",
    device_limit_gib: float = 0.0,
    tpu_block_q: int = 1024,
    tpu_block_kv: int = 512,
    tpu_block_kv_compute: int = 256,
    edge_remat_block_size: int = 0,
    enable_tpu_splash_cache: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Adapt an upstream WeatherNext Fiddle config for NVIDIA GPU or Cloud TPU execution.

    Returns ``(fgn.PredictorConfig, applied_summary_dict)``.
    """
    from weathernext.utils import casting
    from weathernext.weathernext2 import fgn

    b = backend.lower().strip()
    noisy_kwargs = fiddle_cfg.predictor_kwargs["noisy_function_kwargs"]
    transformer_kwargs = noisy_kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]

    applied: dict[str, Any] = {"backend": b}

    if b == "gpu":
        transformer_kwargs["attention_type"] = "triblockdiag_mha"
        applied["attention_type"] = "triblockdiag_mha"
        if edge_remat_block_size > 0:
            raise ValueError(
                "edge_remat_block_size > 0 triggers TracerArrayConversionError on GPU gather/scatter; "
                "leave edge_remat_block_size=0 and use precision='bf16' on NVIDIA GPUs."
            )
    elif b == "tpu":
        if enable_tpu_splash_cache:
            install_tpu_splash_mask_cache()
        bsz_q = int(tpu_block_q)
        bsz_kv = int(tpu_block_kv)
        bsz_comp = min(bsz_kv, int(tpu_block_kv_compute))
        transformer_kwargs.update(
            {
                "block_q": bsz_q,
                "block_kv": bsz_kv,
                "block_kv_compute": bsz_comp,
                "block_q_dkv": bsz_q,
                "block_kv_dkv": bsz_kv,
                "block_kv_dkv_compute": bsz_comp,
            }
        )
        applied["splash_blocks"] = {"block_q": bsz_q, "block_kv": bsz_kv, "block_kv_compute": bsz_comp}

        if edge_remat_block_size > 0:
            for gnn_key in (
                "points_to_mesh_model_ctor",
                "grid_to_mesh_model_ctor",
                "mesh_to_grid_model_ctor",
                "mesh_to_points_model_ctor",
            ):
                if gnn_key in noisy_kwargs and "deep_gnn_kwargs" in noisy_kwargs[gnn_key].keywords:
                    noisy_kwargs[gnn_key].keywords["deep_gnn_kwargs"]["edge_update_remat_block_size"] = int(
                        edge_remat_block_size
                    )
            applied["edge_remat_block_size"] = int(edge_remat_block_size)

    use_bf16 = resolve_use_bf16(precision, b, device_limit_gib)
    wrappers = list(fiddle_cfg.predictor_wrappers[:-1])
    if use_bf16:
        wrappers = [{"constructor": casting.Bfloat16Cast, "kwargs": {"enabled": True}}] + wrappers
    applied["precision"] = "bfloat16" if use_bf16 else "float32"

    predictor_cfg = fgn.PredictorConfig(
        task=fiddle_cfg.task,
        predictor_constructor=fiddle_cfg.predictor_constructor,
        predictor_kwargs=fiddle_cfg.predictor_kwargs,
        predictor_wrappers=wrappers,
    )
    return predictor_cfg, applied
