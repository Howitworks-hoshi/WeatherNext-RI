"""Unit tests for WeatherNext parameter partitioning and spherical CRPS / MSE losses."""

import numpy as np

from wn_runtime.finetune import (
    fgn_energy_score_crps_numpy,
    latitude_area_weights,
    merge_param_trees,
    partition_trainable_params,
    summarize_param_partition,
    weighted_mse_loss_numpy,
)


def test_latitude_area_weights_properties() -> None:
    lat = np.linspace(-90.0, 90.0, 181, dtype=np.float32)
    w = latitude_area_weights(lat)
    assert abs(float(np.mean(w)) - 1.0) < 1e-6
    assert w[0] < 1e-6 and w[-1] < 1e-6
    assert w[90] == float(np.max(w))


def test_parameter_partition_and_merge() -> None:
    params = {
        "grid_to_mesh_gnn/edge_mlp": {"w": np.ones((8, 8), dtype=np.float32)},
        "mesh_transformer/layer_0": {"qkv": np.ones((16, 16), dtype=np.float32)},
        "mesh_to_grid_readout/head": {
            "w": np.ones((8, 4), dtype=np.float32),
            "b": np.zeros((4,), dtype=np.float32),
        },
        "cyclone_head/logits": {"w": np.ones((8, 17), dtype=np.float32)},
    }
    trainable, frozen = partition_trainable_params(
        params,
        trainable_patterns=("readout", "cyclone"),
        frozen_patterns=("bias_only_never_match",),
    )
    assert set(trainable.keys()) == {"mesh_to_grid_readout/head", "cyclone_head/logits"}
    assert set(frozen.keys()) == {"grid_to_mesh_gnn/edge_mlp", "mesh_transformer/layer_0"}

    summary = summarize_param_partition(trainable, frozen)
    assert summary["trainable_params"] == (32 + 4 + 136)
    assert summary["frozen_params"] == (64 + 256)

    rebuilt = merge_param_trees(trainable, frozen)
    assert set(rebuilt.keys()) == set(params.keys())
    assert np.array_equal(rebuilt["cyclone_head/logits"]["w"], params["cyclone_head/logits"]["w"])


def test_weighted_mse_and_fair_crps_limits() -> None:
    lat = np.linspace(-60.0, 60.0, 25, dtype=np.float32)
    target = np.ones((25, 40), dtype=np.float32) * 3.0

    # 1. Exact prediction -> MSE == 0 and collapsed ensemble CRPS == 0
    assert weighted_mse_loss_numpy(target, target, lat) == 0.0
    exact_ens = np.stack([target, target, target], axis=0)
    assert abs(fgn_energy_score_crps_numpy(exact_ens, target, lat)) < 1e-12

    # 2. Constant shift +2.0 across all members -> spread == 0, Fair CRPS == 2.0, MSE == 4.0
    shifted = target + 2.0
    assert abs(weighted_mse_loss_numpy(shifted, target, lat) - 4.0) < 1e-6
    shifted_ens = np.stack([shifted, shifted], axis=0)
    assert abs(fgn_energy_score_crps_numpy(shifted_ens, target, lat) - 2.0) < 1e-6

    # 3. Spread reward: dispersed ensemble symmetric around target (+1 and -1) has lower Fair CRPS
    #    than a collapsed ensemble with the same MAE (+1 and +1):
    #    MAE = 1.0, pairwise diff |(+1) - (-1)| = 2.0 -> Fair CRPS = 1.0 - 0.5 * 2.0 = 0.0 < 1.0
    sym_ens = np.stack([target + 1.0, target - 1.0], axis=0)
    col_ens = np.stack([target + 1.0, target + 1.0], axis=0)
    crps_sym = fgn_energy_score_crps_numpy(sym_ens, target, lat)
    crps_col = fgn_energy_score_crps_numpy(col_ens, target, lat)
    assert crps_sym < crps_col
    assert abs(crps_sym - 0.0) < 1e-6


import unittest


class FineTuneTestCase(unittest.TestCase):
    def test_latitude_weights(self) -> None:
        test_latitude_area_weights_properties()

    def test_partition_and_merge(self) -> None:
        test_parameter_partition_and_merge()

    def test_mse_and_crps(self) -> None:
        test_weighted_mse_and_fair_crps_limits()

