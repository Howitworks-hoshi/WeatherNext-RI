"""Hardware memory watermark, XLA compilation latency, and throughput benchmark probe.

Supports both NVIDIA GPUs (A100 / H100 / L4 / T4) and Cloud TPUs (v6e / v5e), including
multi-block-size Splash Attention sweeps in isolated subprocesses on TPU so ``/dev/vfio/0``
device locks are cleanly released between trials.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

from .backends import configure_fgn_for_backend, probe_jax_hardware
from .io_era5 import (
    build_rollout_dataset,
    download_checkpoint_file,
    download_template_dataset,
    fetch_arco_era5_initial_frames,
    fetch_ibtracs_initial_storms,
    resolve_model_spec,
)


@dataclass
class BenchmarkConfig:
    """Configuration for hardware throughput and HBM/VRAM benchmarking."""

    model: str = "wnc"
    init_time: str = "2024-09-03T00:00:00"
    bench_steps: int = 3
    precision: str = "bf16"
    tpu_block_q: int = 1024
    tpu_block_kv: int = 512
    tpu_block_kv_compute: int = 256
    tpu_sweep_block_sizes: tuple[int, ...] = ()
    edge_remat_block_size: int = 0
    run_tracker: bool = True
    crop_lat: tuple[float, float] = (5.0, 35.0)
    crop_lon: tuple[float, float] = (105.0, 135.0)
    fgn_seed: int = 20240911
    cache_dir: str = "/tmp/wn_cache"
    out_json: str = "./bench_result.json"


def run_hardware_benchmark(cfg: BenchmarkConfig) -> dict[str, Any]:
    """Run an end-to-end WeatherNext compile, steady-step, and peak memory benchmark."""
    if cfg.tpu_sweep_block_sizes:
        return _run_tpu_subprocess_sweep(cfg)

    import haiku as hk
    import jax
    import pandas as pd
    import xarray as xr
    import xarray_jax
    from weathernext.cyclones import direct_tracker_6h_v1_config
    from weathernext.utils import checkpoint
    from weathernext.utils import data_utils
    from weathernext.utils import fiddle_config_io
    from weathernext.utils import rollout as wn_rollout
    from weathernext.weathernext2 import fgn

    t_global = time.time()
    hw = probe_jax_hardware()
    backend = hw["backend"]
    if backend in ("none", "cpu"):
        raise RuntimeError(
            f"Hardware benchmark requires a GPU or TPU backend, but JAX resolved to {backend!r}."
        )

    model_spec = resolve_model_spec(cfg.model)
    ds_template = download_template_dataset(model_spec, cache_dir=cfg.cache_dir)
    ckpt_path = download_checkpoint_file(model_spec, slot=1, cache_dir=cfg.cache_dir)

    with ckpt_path.open("rb") as fh:
        ckpt = checkpoint.load(fh, fgn.CheckPoint)
    params_dev = jax.device_put(ckpt.params)
    del ckpt
    gc.collect()

    fiddle_cfg = fiddle_config_io.get_fiddle_config_by_name(model_spec.fiddle_config_name)
    predictor_cfg, applied_hw = configure_fgn_for_backend(
        fiddle_cfg,
        backend,
        precision=cfg.precision,
        device_limit_gib=hw["device_memory_limit_gib"],
        tpu_block_q=cfg.tpu_block_q,
        tpu_block_kv=cfg.tpu_block_kv,
        tpu_block_kv_compute=cfg.tpu_block_kv_compute,
        edge_remat_block_size=cfg.edge_remat_block_size,
    )

    t_era = time.time()
    era5_init, _ = fetch_arco_era5_initial_frames(
        init_time_utc=cfg.init_time,
        input_variables=fiddle_cfg.task.input_variables,
        template_ds=ds_template if model_spec.resolution_deg > 0.25 else None,
    )
    era5_fetch_sec = time.time() - t_era

    init_t0_ts = pd.Timestamp(cfg.init_time).tz_localize(None)
    init_prev_ts = init_t0_ts - pd.Timedelta(hours=6)
    ds_bench = build_rollout_dataset(
        era5_init,
        ds_template,
        fiddle_cfg.task,
        init_prev_utc=init_prev_ts,
        lead_steps=cfg.bench_steps,
    )
    del ds_template, era5_init
    gc.collect()

    eval_inputs, eval_targets, eval_forcings = data_utils.extract_inputs_targets_forcings(
        ds_bench,
        target_lead_times=slice("6h", f"{cfg.bench_steps * 6}h"),
        **dataclasses.asdict(fiddle_cfg.task),
    )
    del ds_bench
    gc.collect()

    @hk.transform
    def run_forward(inputs: Any, targets_template: Any, forcings: Any) -> Any:
        return fgn.construct_predictor(predictor_cfg)(
            inputs, targets_template=targets_template, forcings=forcings
        )

    run_apply_jitted = jax.jit(run_forward.apply)
    use_pmap = backend != "tpu"

    def pred_1dev(rng: Any, inputs: Any, targets_template: Any, forcings: Any) -> Any:
        if hasattr(rng, "dims") and "sample" in rng.dims:
            rng_0 = xarray_jax.unwrap_data(rng.isel(sample=0, drop=True))
        else:
            rng_0 = rng[0] if getattr(rng, "ndim", 0) >= 2 else rng
        inp_0 = inputs.isel(sample=0, drop=True) if "sample" in inputs.dims else inputs
        tgt_0 = (
            targets_template.isel(sample=0, drop=True)
            if "sample" in targets_template.dims
            else targets_template
        )
        frc_0 = forcings.isel(sample=0, drop=True) if "sample" in forcings.dims else forcings
        out_0 = run_apply_jitted(params_dev, rng_0, inp_0, tgt_0, frc_0)
        return out_0.expand_dims(sample=[0]) if use_pmap else out_0

    rng_1 = np.stack([jax.random.fold_in(jax.random.PRNGKey(cfg.fgn_seed), 0)], axis=0)
    step_times: list[float] = []
    chunks = []
    t_step = time.time()
    for s_idx, chunk in enumerate(
        wn_rollout.chunked_prediction_generator_multiple_runs(
            predictor_fn=pred_1dev,
            rngs=rng_1,
            inputs=eval_inputs,
            targets_template=eval_targets,
            forcings=eval_forcings,
            num_steps_per_chunk=1,
            num_samples=1,
            pmap_devices=jax.local_devices()[:1] if use_pmap else None,
        )
    ):
        step_np = chunk.as_numpy()
        dt_s = time.time() - t_step
        step_times.append(dt_s)
        chunks.append(step_np)
        print(
            f"  [bench:{applied_hw['precision']}] Step {s_idx + 1}/{cfg.bench_steps} finished in {dt_s:.3f}s",
            flush=True,
        )
        t_step = time.time()

    preds_bench = xr.combine_by_coords(chunks)
    devs = jax.devices()
    mem_raw = (devs[0].memory_stats() or {}) if devs else {}
    peak_gib = mem_raw.get("peak_bytes_in_use", 0) / (1024.0**3)
    limit_gib = mem_raw.get("bytes_limit", 0) / (1024.0**3)

    tracker_sec = 0.0
    if cfg.run_tracker:
        _, initial_storms_df = fetch_ibtracs_initial_storms(init_t0_ts, cache_dir=cfg.cache_dir)
        t_trk = time.time()
        t_cfg = direct_tracker_6h_v1_config.get_config()
        tracker = t_cfg.tracker_constructor(**t_cfg.tracker_kwargs)
        d_track = preds_bench.isel(batch=0)
        if "sample" in d_track.dims:
            d_track = d_track.sel(sample=0)
        d_track = tracker.preprocess_gridded_ds(d_track)
        d_track = d_track.expand_dims(
            forecast_datetime=[np.datetime64(init_t0_ts.to_pydatetime())]
        )
        d_track = d_track.assign_coords(
            lead_time_secs=d_track.time.astype("timedelta64[s]").astype(int)
        )
        d_track = d_track.assign_coords(date_time=d_track.forecast_datetime.data + d_track.time)
        _ = tracker(
            gridded_ds=d_track.as_numpy(),
            initial_storms_df=initial_storms_df,
            do_cyclogenesis=False,
        )
        tracker_sec = time.time() - t_trk

    crop_ds = preds_bench.isel(batch=0, drop=True)
    if "sample" in crop_ds.dims:
        crop_ds = crop_ds.sel(sample=0, drop=True)
    crop_ds = crop_ds.sel(
        lat=slice(cfg.crop_lat[0], cfg.crop_lat[1]),
        lon=slice(cfg.crop_lon[0], cfg.crop_lon[1]),
    ).astype(np.float32)

    tmp_nc = Path(cfg.cache_dir) / "bench_crop_probe.nc"
    enc = {v: {"zlib": True, "complevel": 4} for v in crop_ds.data_vars}
    crop_ds.to_netcdf(tmp_nc, engine="netcdf4", encoding=enc)
    crop_mb = tmp_nc.stat().st_size / (1024.0**2)
    tmp_nc.unlink(missing_ok=True)

    steady_sec = float(np.mean(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
    est_32m_20s_min = (
        step_times[0] + (32 * 20 - 1) * steady_sec + 32 * tracker_sec * (20.0 / cfg.bench_steps)
    ) / 60.0

    summary: dict[str, Any] = {
        "model": cfg.model,
        "backend": backend,
        "device_kind": hw["device_kind"],
        "num_devices": hw["num_devices"],
        "host_ram_gib": hw["host_ram_gib"],
        "applied_settings": applied_hw,
        "device_peak_memory_gib": round(peak_gib, 3),
        "device_memory_limit_gib": round(limit_gib, 3),
        "era5_2frame_fetch_sec": round(era5_fetch_sec, 2),
        "step1_jit_plus_exec_sec": round(step_times[0], 3),
        "steady_step_sec": round(steady_sec, 3),
        "step_times_sec": [round(x, 3) for x in step_times],
        "tracker_bench_sec": round(tracker_sec, 3),
        "cropped_1mem_bench_mb": round(crop_mb, 2),
        "estimated_32mem_20steps_cropped_mb": round(
            crop_mb * (20.0 / cfg.bench_steps) * 32.0, 1
        ),
        "estimated_32mem_20steps_minutes": round(est_32m_20s_min, 2),
        "total_bench_wall_sec": round(time.time() - t_global, 1),
    }

    out_p = Path(cfg.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[bench] Saved hardware benchmark JSON -> {out_p}", flush=True)
    return summary


def _run_tpu_subprocess_sweep(cfg: BenchmarkConfig) -> dict[str, Any]:
    """Benchmark multiple Splash Attention block_q sizes in isolated child processes on Cloud TPU."""
    results = []
    out_base = Path(cfg.out_json)
    out_base.parent.mkdir(parents=True, exist_ok=True)

    for bsz in cfg.tpu_sweep_block_sizes:
        trial_json = out_base.parent / f"_bench_block_{bsz}.json"
        cmd = [
            sys.executable,
            "-m",
            "wn_runtime.cli",
            "bench",
            "--model",
            cfg.model,
            "--init-time",
            cfg.init_time,
            "--bench-steps",
            str(cfg.bench_steps),
            "--precision",
            cfg.precision,
            "--tpu-block-q",
            str(bsz),
            "--tpu-block-kv",
            str(min(bsz, cfg.tpu_block_kv)),
            "--cache-dir",
            cfg.cache_dir,
            "--out-json",
            str(trial_json),
        ]
        if not cfg.run_tracker:
            cmd.append("--no-tracker")
        rc = subprocess.call(cmd)
        if rc == 0 and trial_json.exists():
            results.append(json.loads(trial_json.read_text(encoding="utf-8")))
        else:
            results.append({"tpu_block_q": bsz, "status": "failed", "exit_code": rc})

    valid = [r for r in results if "steady_step_sec" in r]
    best = (
        min(valid, key=lambda r: r["step1_jit_plus_exec_sec"] + 159.0 * r["steady_step_sec"])
        if valid
        else None
    )
    sweep_summary = {
        "trials": results,
        "recommended_trial": best,
    }
    out_base.write_text(
        json.dumps(sweep_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return sweep_summary
