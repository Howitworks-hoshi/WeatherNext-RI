"""Unit tests for GPU/TPU backend adapters, Splash mask dense cache, YAML loading, and CLI."""

from pathlib import Path
import types
import numpy as np
import scipy.sparse as sp_sparse

from wn_runtime.backends import (
    FastWeatherMeshMask,
    install_tpu_splash_mask_cache,
    recommended_env_vars,
    resolve_use_bf16,
)
from wn_runtime.cli import build_parser, build_rollout_config_from_args
from wn_runtime.rollout import RolloutConfig


def test_precision_and_env_recommendations() -> None:
    assert recommended_env_vars("gpu")["TF_GPU_ALLOCATOR"] == "cuda_malloc_async"
    assert recommended_env_vars("tpu")["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"

    # Auto precision: A100-40GB -> bf16, H100-80GB -> fp32, TPU v6e-1 (31.2 GiB) -> bf16
    assert resolve_use_bf16("auto", "gpu", 39.5) is True
    assert resolve_use_bf16("auto", "gpu", 79.0) is False
    assert resolve_use_bf16("auto", "tpu", 31.24) is True
    assert resolve_use_bf16("bf16", "gpu", 80.0) is True
    assert resolve_use_bf16("fp32", "tpu", 16.0) is False


def test_fast_weather_mesh_mask_and_splash_memoization() -> None:
    """Verify bit-exact CSR-to-dense 2D slicing and 24-layer _make_splash_mha memoization."""
    rng = np.random.default_rng(7)
    dense_ref = rng.random((128, 128)) < 0.15
    csr = sp_sparse.csr_matrix(dense_ref)

    fast_mask = FastWeatherMeshMask(csr, verbose=False)
    assert fast_mask.shape == (128, 128)
    sub = fast_mask[16:64, 32:96]
    assert sub.dtype == np.bool_
    assert np.array_equal(sub, dense_ref[16:64, 32:96])

    call_counter = {"n": 0}
    dummy_mod = types.SimpleNamespace()

    class _OrigMask:
        pass

    def _fake_make_splash_mha(mask, mask_type, num_heads, **kwargs):
        call_counter["n"] += 1
        return ("kernel", num_heads, kwargs.get("block_q"), kwargs.get("block_kv"))

    dummy_mod.WeatherMeshMask = _OrigMask
    dummy_mod._make_splash_mha = _fake_make_splash_mha

    install_tpu_splash_mask_cache(dummy_mod, verbose=False)
    # Simulate 24 identical Transformer layers building Splash MHA with the same mask object
    kernels = [
        dummy_mod._make_splash_mha(
            csr, "lazy", 8, block_q=1024, block_kv=512, block_kv_compute=256
        )
        for _ in range(24)
    ]
    assert call_counter["n"] == 1
    assert all(k == ("kernel", 8, 1024, 512) for k in kernels)


def test_yaml_and_cli_rollout_config_resolution() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    yagi_cfg_path = repo_root / "examples" / "01_typhoon_yagi_2024" / "config.yaml"
    krathon_cfg_path = repo_root / "examples" / "02_typhoon_krathon_2024" / "config.yaml"

    c_yagi = RolloutConfig.from_yaml(yagi_cfg_path)
    assert c_yagi.case_tag == "yagi_2024"
    assert c_yagi.region_tag == "scs"
    assert c_yagi.num_members == 32
    assert c_yagi.lead_steps == 20
    assert c_yagi.search_lat_bounds == (12.0, 24.0)

    c_kra = RolloutConfig.from_yaml(krathon_cfg_path)
    assert c_kra.case_tag == "krathon_2024"
    assert c_kra.region_tag == "wnp"
    assert c_kra.crop_lat_min == 8.0 and c_kra.crop_lon_max == 138.0

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "rollout",
            "--config",
            str(yagi_cfg_path),
            "--model",
            "wn2",
            "--experiments",
            "ctrl,dry20,shear5",
            "--num-members",
            "16",
            "--models-to-use",
            "1,2",
        ]
    )
    merged = build_rollout_config_from_args(parsed)
    assert merged.model == "wn2"
    assert merged.experiments == ("ctrl", "dry20", "shear5")
    assert merged.num_members == 16
    assert merged.models_to_use == (1, 2)
    assert merged.crop_lat_min == 5.0


import unittest


class BackendsAndCliTestCase(unittest.TestCase):
    def test_precision_and_env(self) -> None:
        test_precision_and_env_recommendations()

    def test_splash_mask_and_memoization(self) -> None:
        test_fast_weather_mesh_mask_and_splash_memoization()

    def test_yaml_and_cli(self) -> None:
        test_yaml_and_cli_rollout_config_resolution()

