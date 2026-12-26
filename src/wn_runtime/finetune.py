"""WeatherNext (Functional Generative Networks) fine-tuning skeleton for NVIDIA GPU & Cloud TPU.

Architecture & memory design:
1. Selective parameter freezing (``partition_trainable_params``):
   0.25° WeatherNext checkpoints contain ~184M parameters (~701 MB FP32). Differentiating through
   the full 24-layer Mesh Transformer + Grid<->Mesh GNN requires >64 GB HBM unless rematerialized.
   By partitioning Haiku parameter trees with regex patterns (e.g. fine-tuning readout heads
   ``cyclone`` / ``mesh_to_grid`` on 32 GB TPU v6e or 40 GB A100, or unfreezing all ``.*`` with
   ``use_grad_checkpoint=True`` on 80 GB A100/H100 or multi-chip TPU), ``jax.value_and_grad``
   only allocates gradients and optimizer states for ``trainable_params``.
2. Proper FGN probabilistic objective (``fgn_energy_score_crps``):
   Functional Generative Networks generate coordinated ensemble members by injecting a 32-D
   Gaussian noise vector ``z_k ~ N(0, I)`` per sample. Given ``K >= 2`` independent noise draws
   for the same initial condition, the unbiased Fair Continuous Ranked Probability Score (Energy
   Score) balances forecast accuracy against ensemble spread:
       L_CRPS = (1 / K) * sum_k w(lat) |y_hat^(k) - y|
                - [1 / (2 * K * (K - 1))] * sum_{k != k'} w(lat) |y_hat^(k) - y_hat^(k')|
   When ``K == 1``, falls back cleanly to latitude-weighted L1/MSE deterministic loss.
3. Hardware scaling & upstream compatibility:
   Supports single-accelerator ``jax.jit`` or multi-GPU / multi-TPU ``jax.pmap`` data parallelism
   with ``jax.lax.pmean`` gradient synchronization, ``Bfloat16Cast`` mixed-precision forward pass
   with FP32 master weights, and exports fine-tuned weights directly as upstream ``fgn.CheckPoint``
   ``.npz`` files ready for ``wn-runtime rollout``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .backends import configure_fgn_for_backend, probe_jax_hardware
from .io_era5 import (
    build_rollout_dataset,
    download_checkpoint_file,
    download_template_dataset,
    fetch_arco_era5_initial_frames,
    resolve_model_spec,
)


@dataclass
class FineTuneConfig:
    """Configuration for single-step / multi-sample WeatherNext fine-tuning."""

    model: str = "wnc_mini"
    base_slot: int = 1
    trainable_patterns: tuple[str, ...] = ("mesh_to_grid", "readout", "cyclone")
    frozen_patterns: tuple[str, ...] = ()
    loss_type: str = "crps"  # "crps" or "mse"
    num_fgn_samples: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    max_steps: int = 10
    precision: str = "bf16"
    use_grad_checkpoint: bool = True
    multi_device_pmap: bool = False
    tpu_block_q: int = 1024
    tpu_block_kv: int = 512
    tpu_block_kv_compute: int = 256
    edge_remat_block_size: int = 0
    train_init_times: tuple[str, ...] = ("2024-09-03T00:00:00",)
    target_variables: tuple[str, ...] = ()
    seed: int = 42
    cache_dir: str = "/tmp/wn_cache"
    out_dir: str = "./wn_finetune_out"
    synthetic_smoke: bool = False


def latitude_area_weights(lat_deg: np.ndarray) -> np.ndarray:
    """Compute normalized spherical area weights ``w(phi) = cos(phi) / mean(cos(phi))``."""
    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    w = np.clip(np.cos(phi), 0.0, None)
    mean_w = float(np.mean(w))
    if mean_w <= 0.0:
        raise ValueError("Latitude weights summed to zero.")
    return (w / mean_w).astype(np.float32)


def partition_trainable_params(
    params: Mapping[str, Mapping[str, Any]],
    trainable_patterns: Sequence[str] = (".*",),
    frozen_patterns: Sequence[str] = (),
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Partition a Haiku parameter dictionary ``{module_name: {param_name: array}}`` by regex.

    A parameter ``"module_name/param_name"`` is marked trainable iff it matches at least one
    regex in ``trainable_patterns`` and does NOT match any regex in ``frozen_patterns``.
    """
    inc_res = [re.compile(p) for p in trainable_patterns]
    exc_res = [re.compile(p) for p in frozen_patterns]

    trainable: dict[str, dict[str, Any]] = {}
    frozen: dict[str, dict[str, Any]] = {}

    for mod_name, leaf_dict in params.items():
        t_sub: dict[str, Any] = {}
        f_sub: dict[str, Any] = {}
        for p_name, arr in leaf_dict.items():
            full_key = f"{mod_name}/{p_name}"
            is_inc = any(r.search(full_key) for r in inc_res)
            is_exc = any(r.search(full_key) for r in exc_res)
            if is_inc and not is_exc:
                t_sub[p_name] = arr
            else:
                f_sub[p_name] = arr
        if t_sub:
            trainable[mod_name] = t_sub
        if f_sub:
            frozen[mod_name] = f_sub

    return trainable, frozen


def merge_param_trees(
    trainable: Mapping[str, Mapping[str, Any]],
    frozen: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge ``trainable`` and ``frozen`` Haiku sub-trees back into a unified parameter tree."""
    merged: dict[str, dict[str, Any]] = {mod: dict(leaves) for mod, leaves in frozen.items()}
    for mod, leaves in trainable.items():
        if mod in merged:
            merged[mod].update(leaves)
        else:
            merged[mod] = dict(leaves)
    return merged


def summarize_param_partition(
    trainable: Mapping[str, Mapping[str, Any]],
    frozen: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Count parameters and memory footprint (MB) across trainable and frozen partitions."""

    def _stats(tree: Mapping[str, Mapping[str, Any]]) -> tuple[int, int]:
        n_params = 0
        n_bytes = 0
        for leaves in tree.values():
            for arr in leaves.values():
                a = np.asarray(arr)
                n_params += int(a.size)
                n_bytes += int(a.size * a.dtype.itemsize)
        return n_params, n_bytes

    t_cnt, t_bytes = _stats(trainable)
    f_cnt, f_bytes = _stats(frozen)
    tot = max(t_cnt + f_cnt, 1)
    return {
        "trainable_params": t_cnt,
        "frozen_params": f_cnt,
        "total_params": t_cnt + f_cnt,
        "trainable_fraction": round(t_cnt / tot, 6),
        "trainable_mb": round(t_bytes / (1024.0**2), 2),
        "frozen_mb": round(f_bytes / (1024.0**2), 2),
        "trainable_modules": sorted(trainable.keys()),
    }


def weighted_mse_loss_numpy(
    pred: np.ndarray,
    target: np.ndarray,
    lat_deg: np.ndarray,
) -> float:
    """Compute spherical area-weighted MSE on ``(..., n_lat, n_lon)`` arrays (ignoring NaNs)."""
    w_lat = latitude_area_weights(lat_deg).astype(np.float64)[:, None]
    sq_err = (np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)) ** 2
    w_full = np.broadcast_to(w_lat, sq_err.shape)
    valid = np.isfinite(sq_err)
    if not np.any(valid):
        return 0.0
    return float(np.sum(sq_err[valid] * w_full[valid]) / np.sum(w_full[valid]))


def fgn_energy_score_crps_numpy(
    ensemble_preds: np.ndarray,
    target: np.ndarray,
    lat_deg: np.ndarray,
) -> float:
    """Compute unbiased Fair CRPS across ``K`` FGN ensemble draws ``(K, ..., n_lat, n_lon)``.

    When ``K == 1``, reduces to latitude-weighted MAE ``E[w(lat) |y_hat - y|]``.
    """
    preds = np.asarray(ensemble_preds, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if preds.ndim != tgt.ndim + 1:
        raise ValueError(
            f"ensemble_preds shape {preds.shape} must have leading sample axis K over target {tgt.shape}."
        )
    k_samples = preds.shape[0]
    w_lat = latitude_area_weights(lat_deg).astype(np.float64)[:, None]

    # Term 1: (1/K) sum_k E_lat[ |y_hat^(k) - y| ]
    abs_err = np.abs(preds - tgt[None, ...])
    w_err = np.broadcast_to(w_lat, abs_err.shape)
    valid = np.isfinite(abs_err)
    if not np.any(valid):
        return 0.0
    mae_term = float(np.sum(abs_err[valid] * w_err[valid]) / np.sum(w_err[valid]))

    if k_samples < 2:
        return mae_term

    # Term 2: [1 / (2 * K * (K - 1))] sum_{k != k'} E_lat[ |y_hat^(k) - y_hat^(k')| ]
    pair_sum = 0.0
    pair_count = 0
    w_tgt = np.broadcast_to(w_lat, tgt.shape)
    for i in range(k_samples):
        for j in range(k_samples):
            if i == j:
                continue
            diff_ij = np.abs(preds[i] - preds[j])
            v_ij = np.isfinite(diff_ij)
            if np.any(v_ij):
                pair_sum += float(np.sum(diff_ij[v_ij] * w_tgt[v_ij]) / np.sum(w_tgt[v_ij]))
                pair_count += 1

    spread_term = 0.5 * (pair_sum / pair_count) if pair_count > 0 else 0.0
    return float(mae_term - spread_term)


class WeatherNextFineTuner:
    """JAX / Haiku + Optax fine-tuning driver for WeatherNext on NVIDIA GPU and Cloud TPU."""

    def __init__(self, cfg: FineTuneConfig) -> None:
        self.cfg = cfg

    def run(self) -> dict[str, Any]:
        if self.cfg.synthetic_smoke:
            return self._run_synthetic_jax_smoke()
        return self._run_weathernext_finetune()

    def _build_optimizer(self) -> Any:
        try:
            import optax

            return optax.chain(
                optax.clip_by_global_norm(self.cfg.grad_clip_norm),
                optax.adamw(
                    learning_rate=self.cfg.learning_rate,
                    weight_decay=self.cfg.weight_decay,
                ),
            )
        except ImportError:
            return None

    def _run_synthetic_jax_smoke(self) -> dict[str, Any]:
        """Verify JAX parameter partitioning, Fair CRPS value_and_grad, and AdamW updates locally."""
        import jax
        import jax.numpy as jnp

        rng = jax.random.PRNGKey(self.cfg.seed)
        lat = np.linspace(-90.0, 90.0, 37, dtype=np.float32)
        lon = np.linspace(0.0, 355.0, 72, dtype=np.float32)
        w_lat = jnp.asarray(latitude_area_weights(lat))[:, None]

        fake_params = {
            "mesh_gnn_backbone/layer_0": {
                "w": jnp.ones((16, 16), dtype=jnp.float32),
                "b": jnp.zeros((16,), dtype=jnp.float32),
            },
            "mesh_to_grid_readout/linear": {
                "scale": jnp.array(1.5, dtype=jnp.float32),
                "bias": jnp.array(0.5, dtype=jnp.float32),
            },
        }
        trainable, frozen = partition_trainable_params(
            fake_params,
            trainable_patterns=self.cfg.trainable_patterns,
            frozen_patterns=self.cfg.frozen_patterns,
        )
        if not trainable:
            raise ValueError(
                f"No parameters matched trainable_patterns={self.cfg.trainable_patterns}."
            )
        part_summary = summarize_param_partition(trainable, frozen)

        x_grid = jnp.ones((lat.size, lon.size), dtype=jnp.float32)
        y_true = jnp.zeros((lat.size, lon.size), dtype=jnp.float32)

        def loss_fn(t_params: Any, f_params: Any, step_rng: Any) -> Any:
            full_p = merge_param_trees(t_params, f_params)
            scale = full_p["mesh_to_grid_readout/linear"]["scale"]
            bias = full_p["mesh_to_grid_readout/linear"]["bias"]
            backbone_norm = jnp.mean(full_p["mesh_gnn_backbone/layer_0"]["w"])

            k = max(1, int(self.cfg.num_fgn_samples))
            subkeys = jax.random.split(step_rng, k)
            preds = jnp.stack(
                [
                    scale * backbone_norm * x_grid
                    + bias
                    + 0.1 * jax.random.normal(sk, x_grid.shape)
                    for sk in subkeys
                ],
                axis=0,
            )
            mae = jnp.mean(jnp.abs(preds - y_true[None, ...]) * w_lat)
            if k < 2 or self.cfg.loss_type == "mse":
                return jnp.mean(((preds[0] - y_true) ** 2) * w_lat)
            diffs = jnp.abs(preds[:, None, ...] - preds[None, :, ...]) * w_lat
            mask = 1.0 - jnp.eye(k, dtype=jnp.float32)[:, :, None, None]
            spread = 0.5 * jnp.sum(diffs * mask) / (k * (k - 1) * lat.size * lon.size)
            return mae - spread

        grad_fn = jax.jit(jax.value_and_grad(loss_fn, argnums=0))
        opt = self._build_optimizer()
        opt_state = opt.init(trainable) if opt is not None else None

        history: list[float] = []
        for step in range(self.cfg.max_steps):
            rng, step_key = jax.random.split(rng)
            loss_val, grads = grad_fn(trainable, frozen, step_key)
            if opt is not None:
                import optax

                updates, opt_state = opt.update(grads, opt_state, trainable)
                trainable = optax.apply_updates(trainable, updates)
            else:
                trainable = jax.tree_util.tree_map(
                    lambda p, g: p - self.cfg.learning_rate * g, trainable, grads
                )
            history.append(float(loss_val))

        out_dir = Path(self.cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "mode": "synthetic_smoke",
            "backend": jax.default_backend(),
            "partition": part_summary,
            "initial_loss": round(history[0], 6),
            "final_loss": round(history[-1], 6),
            "loss_history": [round(x, 6) for x in history],
        }
        (out_dir / "finetune_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary

    def _run_weathernext_finetune(self) -> dict[str, Any]:
        """Fine-tune an upstream WeatherNext checkpoint on real ARCO-ERA5 6h transition pairs."""
        import dataclasses
        import haiku as hk
        import jax
        import jax.numpy as jnp
        import pandas as pd
        import xarray_jax
        from weathernext.utils import checkpoint
        from weathernext.utils import data_utils
        from weathernext.utils import fiddle_config_io
        from weathernext.weathernext2 import fgn

        hw = probe_jax_hardware()
        backend = hw["backend"]
        model_spec = resolve_model_spec(self.cfg.model)

        ds_template = download_template_dataset(model_spec, cache_dir=self.cfg.cache_dir)
        ckpt_path = download_checkpoint_file(
            model_spec, slot=self.cfg.base_slot, cache_dir=self.cfg.cache_dir
        )
        with ckpt_path.open("rb") as fh:
            base_ckpt = checkpoint.load(fh, fgn.CheckPoint)

        trainable, frozen = partition_trainable_params(
            base_ckpt.params,
            trainable_patterns=self.cfg.trainable_patterns,
            frozen_patterns=self.cfg.frozen_patterns,
        )
        if not trainable:
            raise ValueError(
                f"No Haiku modules matched trainable_patterns={self.cfg.trainable_patterns}."
            )
        part_summary = summarize_param_partition(trainable, frozen)
        print(f"[finetune] Parameter partition: {part_summary}", flush=True)

        fiddle_cfg = fiddle_config_io.get_fiddle_config_by_name(model_spec.fiddle_config_name)
        predictor_cfg, applied_hw = configure_fgn_for_backend(
            fiddle_cfg,
            backend,
            precision=self.cfg.precision,
            device_limit_gib=hw["device_memory_limit_gib"],
            tpu_block_q=self.cfg.tpu_block_q,
            tpu_block_kv=self.cfg.tpu_block_kv,
            tpu_block_kv_compute=self.cfg.tpu_block_kv_compute,
            edge_remat_block_size=self.cfg.edge_remat_block_size,
        )

        @hk.transform
        def forward_fn(inputs: Any, targets_template: Any, forcings: Any) -> Any:
            predictor = fgn.construct_predictor(predictor_cfg)
            return predictor(inputs, targets_template=targets_template, forcings=forcings)

        apply_fn = forward_fn.apply
        if self.cfg.use_grad_checkpoint:
            apply_fn = jax.checkpoint(apply_fn)

        # Fetch 3 consecutive 6h frames [t0-6h, t0, t0+6h] from ARCO-ERA5 for supervised 1-step training
        init_t0 = pd.Timestamp(self.cfg.train_init_times[0]).tz_localize(None)
        init_t1 = init_t0 + pd.Timedelta(hours=6)
        era5_t0, _ = fetch_arco_era5_initial_frames(
            init_time_utc=init_t0.isoformat(),
            input_variables=fiddle_cfg.task.input_variables,
            template_ds=ds_template if model_spec.resolution_deg > 0.25 else None,
        )
        era5_t1, _ = fetch_arco_era5_initial_frames(
            init_time_utc=init_t1.isoformat(),
            input_variables=fiddle_cfg.task.input_variables,
            template_ds=ds_template if model_spec.resolution_deg > 0.25 else None,
        )

        ds_pair = build_rollout_dataset(
            era5_t0,
            ds_template,
            fiddle_cfg.task,
            init_prev_utc=init_t0 - pd.Timedelta(hours=6),
            lead_steps=1,
        )
        # Fill step index 2 (+6h target) with ground-truth ERA5 frame
        for v in era5_t1.data_vars:
            if v in ds_pair.data_vars and "time" in ds_pair[v].dims:
                if "level" in ds_pair[v].dims:
                    ds_pair[v].values[0, 2] = (
                        era5_t1[v].transpose("time", "level", "lat", "lon").values[1]
                    )
                else:
                    ds_pair[v].values[0, 2] = era5_t1[v].transpose("time", "lat", "lon").values[1]

        train_in, train_tgt, train_forc = data_utils.extract_inputs_targets_forcings(
            ds_pair,
            target_lead_times=slice("6h", "6h"),
            **dataclasses.asdict(fiddle_cfg.task),
        )

        scored_vars = list(self.cfg.target_variables) or [
            v
            for v in (
                "mean_sea_level_pressure",
                "u_component_of_wind",
                "v_component_of_wind",
                "temperature",
                "specific_humidity",
            )
            if v in train_tgt.data_vars and v in era5_t1.data_vars
        ]
        w_lat = jnp.asarray(latitude_area_weights(ds_template.lat.values))[:, None]
        tgt_tmpl = train_tgt * np.nan

        trainable_dev = jax.device_put(trainable)
        frozen_dev = jax.device_put(frozen)

        def step_loss(t_p: Any, f_p: Any, step_rng: Any) -> Any:
            full_p = merge_param_trees(t_p, f_p)
            k = max(1, int(self.cfg.num_fgn_samples))
            subkeys = jax.random.split(step_rng, k)
            preds_k = [apply_fn(full_p, sk, train_in, tgt_tmpl, train_forc) for sk in subkeys]

            total_loss = jnp.array(0.0, dtype=jnp.float32)
            for v in scored_vars:
                y_true = jnp.nan_to_num(xarray_jax.unwrap_data(train_tgt[v]), nan=0.0)
                yk = jnp.stack(
                    [jnp.nan_to_num(xarray_jax.unwrap_data(pk[v]), nan=0.0) for pk in preds_k],
                    axis=0,
                )
                scale = jnp.maximum(jnp.std(y_true), 1e-3)
                if k >= 2 and self.cfg.loss_type == "crps":
                    mae = jnp.mean((jnp.abs(yk - y_true[None, ...]) / scale) * w_lat)
                    pair_acc = jnp.array(0.0, dtype=jnp.float32)
                    for i in range(k):
                        for j in range(k):
                            if i != j:
                                pair_acc = pair_acc + jnp.mean(
                                    (jnp.abs(yk[i] - yk[j]) / scale) * w_lat
                                )
                    spread = 0.5 * pair_acc / (k * (k - 1))
                    total_loss = total_loss + (mae - spread)
                else:
                    total_loss = total_loss + jnp.mean((((yk[0] - y_true) / scale) ** 2) * w_lat)
            return total_loss / max(len(scored_vars), 1)

        opt = self._build_optimizer()
        opt_state = opt.init(trainable_dev) if opt is not None else None

        if self.cfg.multi_device_pmap and jax.local_device_count() > 1:
            n_dev = jax.local_device_count()

            def _pmap_step(t_p: Any, o_st: Any, step_rng: Any) -> tuple[Any, Any, Any]:
                l_val, grads = jax.value_and_grad(step_loss)(t_p, frozen_dev, step_rng)
                l_val = jax.lax.pmean(l_val, axis_name="batch")
                grads = jax.lax.pmean(grads, axis_name="batch")
                if opt is not None:
                    import optax

                    updates, new_ost = opt.update(grads, o_st, t_p)
                    new_tp = optax.apply_updates(t_p, updates)
                    return new_tp, new_ost, l_val
                new_tp = jax.tree_util.tree_map(
                    lambda p, g: p - self.cfg.learning_rate * g, t_p, grads
                )
                return new_tp, o_st, l_val

            p_step = jax.pmap(_pmap_step, axis_name="batch")
            rep_tp = jax.device_put_replicated(trainable_dev, jax.local_devices())
            rep_ost = (
                jax.device_put_replicated(opt_state, jax.local_devices())
                if opt_state is not None
                else None
            )
            rng = jax.random.PRNGKey(self.cfg.seed)
            history = []
            for step in range(self.cfg.max_steps):
                t0 = time.time()
                rng, sk = jax.random.split(rng)
                dev_keys = jax.random.split(sk, n_dev)
                rep_tp, rep_ost, l_rep = p_step(rep_tp, rep_ost, dev_keys)
                lv = float(l_rep[0])
                history.append(lv)
                print(
                    f"  [finetune:pmapx{n_dev}] step {step + 1}/{self.cfg.max_steps} "
                    f"loss={lv:.5f} ({time.time() - t0:.2f}s)",
                    flush=True,
                )
            trainable_dev = jax.tree_util.tree_map(lambda x: x[0], rep_tp)
        else:
            grad_step = jax.jit(jax.value_and_grad(step_loss, argnums=0))
            rng = jax.random.PRNGKey(self.cfg.seed)
            history = []
            for step in range(self.cfg.max_steps):
                t0 = time.time()
                rng, sk = jax.random.split(rng)
                l_val, grads = grad_step(trainable_dev, frozen_dev, sk)
                if opt is not None:
                    import optax

                    updates, opt_state = opt.update(grads, opt_state, trainable_dev)
                    trainable_dev = optax.apply_updates(trainable_dev, updates)
                else:
                    trainable_dev = jax.tree_util.tree_map(
                        lambda p, g: p - self.cfg.learning_rate * g, trainable_dev, grads
                    )
                lv = float(l_val)
                history.append(lv)
                print(
                    f"  [finetune:{backend}] step {step + 1}/{self.cfg.max_steps} "
                    f"loss={lv:.5f} ({time.time() - t0:.2f}s)",
                    flush=True,
                )

        out_dir = Path(self.cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        merged_host = jax.device_get(merge_param_trees(trainable_dev, frozen_dev))
        new_ckpt = dataclasses.replace(base_ckpt, params=merged_host)
        out_ckpt = out_dir / f"{self.cfg.model}_finetuned_slot{self.cfg.base_slot}.npz"
        with out_ckpt.open("wb") as fh:
            checkpoint.save(fh, new_ckpt)

        summary = {
            "model": self.cfg.model,
            "backend": backend,
            "applied_settings": applied_hw,
            "partition": part_summary,
            "scored_variables": scored_vars,
            "loss_type": self.cfg.loss_type,
            "num_fgn_samples": self.cfg.num_fgn_samples,
            "loss_history": [round(x, 6) for x in history],
            "saved_checkpoint": str(out_ckpt),
        }
        (out_dir / "finetune_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[finetune] Exported fine-tuned WeatherNext checkpoint -> {out_ckpt}", flush=True)
        return summary
