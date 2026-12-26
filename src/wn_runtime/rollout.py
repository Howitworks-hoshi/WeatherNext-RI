"""Streaming WeatherNext ensemble rollout engine for NVIDIA GPU and Cloud TPU.

Key runtime capabilities:
- Single XLA compilation reused across ``model1..4`` checkpoints with ``params`` passed as an
  explicit traced argument (prevents 4x recompilation and ~2.36 GiB HLO constant duplication).
- Shared read-only ``NaN`` targets template across paired interventions (``ctrl``, ``dry20``,
  ``shear5``, ``shear10``), saving ~8.4 GB host RAM per additional experiment.
- Step-by-step device-to-host streaming (``chunk.as_numpy()``), in-memory ``direct_tracker``
  cyclone decoding, regional domain cropping, and per-checkpoint ``part{slot}.nc`` checkpointing
  for Spot GPU/TPU preemption recovery.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import yaml

from .backends import configure_fgn_for_backend
from .constants import PRESSURE_LEVELS_13
from .interventions import apply_named_intervention_dataset
from .io_era5 import (
    build_rollout_dataset,
    download_checkpoint_file,
    download_template_dataset,
    fetch_arco_era5_initial_frames,
    fetch_ibtracs_initial_storms,
    get_anonymous_gcs_bucket,
    record_sha256_and_sync,
    resolve_model_spec,
    save_regional_era5_benchmark,
)


@dataclass
class RolloutConfig:
    """Configuration for a streaming WeatherNext ensemble rollout."""

    model: str = "wnc"
    init_time: str = "2024-09-03T00:00:00"
    experiments: tuple[str, ...] = ("ctrl",)
    num_members: int = 32
    lead_steps: int = 20
    dt_hours: int = 6
    fgn_seed: int = 20240911
    models_to_use: tuple[int, ...] | None = None
    precision: str = "bf16"
    tpu_block_q: int = 1024
    tpu_block_kv: int = 512
    tpu_block_kv_compute: int = 256
    edge_remat_block_size: int = 0
    crop_lat_min: float | None = None
    crop_lat_max: float | None = None
    crop_lon_min: float | None = None
    crop_lon_max: float | None = None
    region_tag: str = "global"
    case_tag: str = "case"
    search_lat_bounds: tuple[float, float] | None = None
    search_lon_bounds: tuple[float, float] | None = None
    run_cyclone_tracker: bool = True
    drop_raw_cyclone_vars: bool = False
    save_era5_benchmark: bool = False
    era5_start: str = ""
    era5_end: str = ""
    ibtracs_start: str = ""
    ibtracs_end: str = ""
    out_dir: str = "./wn_out"
    sync_dir: str = ""
    cache_dir: str = "/tmp/wn_cache"
    keep_checkpoints_cached: bool = False

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "RolloutConfig":
        """Build a base ``RolloutConfig`` from a case-study YAML file."""
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        exp_sec = raw.get("experiment", {})
        crop_sec = raw.get("domain_crop", {})
        era5_sec = raw.get("era5_benchmark", {})
        ib_sec = raw.get("ibtracs_window", {})
        search_sec = raw.get("storm_search_box", {})

        init_times = exp_sec.get("init_times_utc") or []
        default_init = exp_sec.get("anchor_init_utc") or (
            init_times[0] if init_times else "2024-09-03T00:00:00"
        )
        default_init = str(default_init).replace("Z", "")
        dt_h = int(exp_sec.get("dt_hours", 6))
        lead_h = int(exp_sec.get("lead_time_hours", 120))

        s_lat = (
            (float(search_sec["lat_min"]), float(search_sec["lat_max"]))
            if "lat_min" in search_sec and "lat_max" in search_sec
            else None
        )
        s_lon = (
            (float(search_sec["lon_min"]), float(search_sec["lon_max"]))
            if "lon_min" in search_sec and "lon_max" in search_sec
            else None
        )

        return cls(
            init_time=default_init,
            num_members=int(exp_sec.get("ensemble_size", 32)),
            lead_steps=lead_h // dt_h,
            dt_hours=dt_h,
            fgn_seed=int(exp_sec.get("fgn_base_seed", 20240911)),
            crop_lat_min=float(crop_sec["lat_min"]) if "lat_min" in crop_sec else None,
            crop_lat_max=float(crop_sec["lat_max"]) if "lat_max" in crop_sec else None,
            crop_lon_min=float(crop_sec["lon_min"]) if "lon_min" in crop_sec else None,
            crop_lon_max=float(crop_sec["lon_max"]) if "lon_max" in crop_sec else None,
            region_tag=str(crop_sec.get("region_tag", "crop" if "lat_min" in crop_sec else "global")),
            case_tag=str(exp_sec.get("case_tag") or exp_sec.get("name", "case")),
            search_lat_bounds=s_lat,
            search_lon_bounds=s_lon,
            era5_start=str(era5_sec.get("start_utc", "")).replace("Z", ""),
            era5_end=str(era5_sec.get("end_utc", "")).replace("Z", ""),
            ibtracs_start=str(ib_sec.get("start_utc", "")).replace("Z", ""),
            ibtracs_end=str(ib_sec.get("end_utc", "")).replace("Z", ""),
        )


def run_ensemble_rollout(cfg: RolloutConfig) -> dict[str, Any]:
    """Execute a streaming WeatherNext ensemble rollout on NVIDIA GPU or Cloud TPU."""
    import haiku as hk
    import jax
    import pandas as pd
    import xarray as xr
    import xarray_jax
    from weathernext.cyclones import constants as cyclone_constants
    from weathernext.cyclones import direct_tracker_6h_v1_config
    from weathernext.utils import checkpoint
    from weathernext.utils import data_utils
    from weathernext.utils import fiddle_config_io
    from weathernext.utils import rollout as wn_rollout
    from weathernext.weathernext2 import fgn

    model_spec = resolve_model_spec(cfg.model)
    model_ids = list(cfg.models_to_use or model_spec.default_slots)
    if cfg.num_members % len(model_ids) != 0:
        raise ValueError(
            f"num_members ({cfg.num_members}) must be divisible by len(models_to_use) ({len(model_ids)})."
        )
    members_per_model = cfg.num_members // len(model_ids)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = cfg.sync_dir or None

    init_t0_ts = pd.Timestamp(cfg.init_time).tz_localize(None)
    init_prev_ts = init_t0_ts - pd.Timedelta(hours=cfg.dt_hours)
    init_tag = init_t0_ts.strftime("%Y%m%dT%HZ")
    exp_list = [e.strip() for e in cfg.experiments if e.strip()]

    backend = jax.default_backend()
    devs = jax.devices()
    dev_limit_gib = (
        ((devs[0].memory_stats() or {}).get("bytes_limit", 0) / (1024.0**3)) if devs else 0.0
    )

    print(
        f"[rollout] model={cfg.model} ({model_spec.resolution_deg}°) | init={init_tag} | exps={exp_list} "
        f"| M={cfg.num_members} ({len(model_ids)} ckpts x {members_per_model} seeds) "
        f"| steps={cfg.lead_steps} | backend={backend}",
        flush=True,
    )

    bucket = get_anonymous_gcs_bucket()
    ds_template = download_template_dataset(model_spec, cache_dir=cfg.cache_dir, bucket=bucket)

    fiddle_cfg = fiddle_config_io.get_fiddle_config_by_name(model_spec.fiddle_config_name)
    predictor_cfg, applied_hw = configure_fgn_for_backend(
        fiddle_cfg,
        backend,
        precision=cfg.precision,
        device_limit_gib=dev_limit_gib,
        tpu_block_q=cfg.tpu_block_q,
        tpu_block_kv=cfg.tpu_block_kv,
        tpu_block_kv_compute=cfg.tpu_block_kv_compute,
        edge_remat_block_size=cfg.edge_remat_block_size,
    )
    print(f"[rollout] Applied hardware settings: {applied_hw}", flush=True)

    @hk.transform
    def run_forward(inputs: Any, targets_template: Any, forcings: Any) -> Any:
        predictor = fgn.construct_predictor(predictor_cfg)
        return predictor(inputs, targets_template=targets_template, forcings=forcings)

    run_apply_jitted = jax.jit(run_forward.apply)

    era5_init, ds_era5 = fetch_arco_era5_initial_frames(
        init_time_utc=init_t0_ts.isoformat(),
        input_variables=fiddle_cfg.task.input_variables,
        template_ds=ds_template if model_spec.resolution_deg > 0.25 else None,
        levels_hpa=PRESSURE_LEVELS_13,
        dt_hours=cfg.dt_hours,
    )

    has_crop = all(
        v is not None
        for v in (cfg.crop_lat_min, cfg.crop_lat_max, cfg.crop_lon_min, cfg.crop_lon_max)
    )

    if cfg.save_era5_benchmark and has_crop:
        era5_start_ts = (
            pd.Timestamp(cfg.era5_start).tz_localize(None)
            if cfg.era5_start
            else init_t0_ts - pd.Timedelta(hours=12)
        )
        era5_end_ts = (
            pd.Timestamp(cfg.era5_end).tz_localize(None)
            if cfg.era5_end
            else init_t0_ts + pd.Timedelta(hours=cfg.lead_steps * cfg.dt_hours + 12)
        )
        span = f"{era5_start_ts.strftime('%Y%m%d')}_{era5_end_ts.strftime('%Y%m%d')}"
        res_tag = "0p25" if model_spec.resolution_deg == 0.25 else "1p0"
        era5_nc = out_dir / f"era5_{cfg.case_tag.split('_')[0]}_{span}_{cfg.region_tag}{res_tag}.nc"
        save_regional_era5_benchmark(
            ds_era5,
            era5_nc,
            start_utc=era5_start_ts.isoformat(),
            end_utc=era5_end_ts.isoformat(),
            crop_lat=(float(cfg.crop_lat_min), float(cfg.crop_lat_max)),  # type: ignore[arg-type]
            crop_lon=(float(cfg.crop_lon_min), float(cfg.crop_lon_max)),  # type: ignore[arg-type]
            base_vars=fiddle_cfg.task.input_variables,
        )
        record_sha256_and_sync(era5_nc, out_dir, sync_dir)

    # Share single NaN targets_template & forcings across all paired interventions
    exp_inputs_only: dict[str, Any] = {}
    shared_targets_template = None
    shared_forcings = None

    search_lat = cfg.search_lat_bounds
    search_lon = cfg.search_lon_bounds
    if search_lat is None and has_crop:
        search_lat = (float(cfg.crop_lat_min), float(cfg.crop_lat_max))  # type: ignore[arg-type]
    if search_lon is None and has_crop:
        search_lon = (float(cfg.crop_lon_min), float(cfg.crop_lon_max))  # type: ignore[arg-type]

    for exp_tag in exp_list:
        pert_ds, pert_meta = apply_named_intervention_dataset(
            era5_init,
            exp_tag,
            search_lat_bounds=search_lat,
            search_lon_bounds=search_lon,
        )
        for m_rec in pert_meta:
            print(f"  [intervention:{exp_tag}] {m_rec}", flush=True)
        ds_full = build_rollout_dataset(
            pert_ds,
            ds_template,
            fiddle_cfg.task,
            init_prev_utc=init_prev_ts,
            lead_steps=cfg.lead_steps,
            dt_hours=cfg.dt_hours,
        )
        ev_in, ev_tgt, ev_forc = data_utils.extract_inputs_targets_forcings(
            ds_full,
            target_lead_times=slice(f"{cfg.dt_hours}h", f"{cfg.lead_steps * cfg.dt_hours}h"),
            **dataclasses.asdict(fiddle_cfg.task),
        )
        exp_inputs_only[exp_tag] = ev_in
        if shared_targets_template is None:
            shared_targets_template = ev_tgt
            shared_forcings = ev_forc
        else:
            del ev_tgt, ev_forc
        del ds_full, pert_ds
        gc.collect()

    del ds_template, era5_init
    gc.collect()

    tracker = None
    initial_storms_df = None
    init_np_dt = np.datetime64(init_t0_ts.to_pydatetime())

    if cfg.run_cyclone_tracker:
        all_storms_df, initial_storms_df = fetch_ibtracs_initial_storms(
            init_t0_ts, cache_dir=cfg.cache_dir
        )
        truth_csv = out_dir / f"ibtracs_{cfg.case_tag}.csv"
        ib_start = (
            pd.Timestamp(cfg.ibtracs_start)
            if cfg.ibtracs_start
            else init_t0_ts - pd.Timedelta(days=2)
        )
        ib_end = (
            pd.Timestamp(cfg.ibtracs_end)
            if cfg.ibtracs_end
            else init_t0_ts + pd.Timedelta(days=7)
        )
        if not truth_csv.exists():
            mask = (all_storms_df[cyclone_constants.VALID_TIME] >= ib_start) & (
                all_storms_df[cyclone_constants.VALID_TIME] <= ib_end
            )
            if has_crop:
                mask &= all_storms_df[cyclone_constants.LAT].between(
                    float(cfg.crop_lat_min), float(cfg.crop_lat_max)  # type: ignore[arg-type]
                )
                mask &= all_storms_df[cyclone_constants.LON].between(
                    float(cfg.crop_lon_min), float(cfg.crop_lon_max)  # type: ignore[arg-type]
                )
            all_storms_df[mask].copy().to_csv(truth_csv, index=False)
        record_sha256_and_sync(truth_csv, out_dir, sync_dir)

        t_cfg = direct_tracker_6h_v1_config.get_config()
        tracker = t_cfg.tracker_constructor(**t_cfg.tracker_kwargs)

    base_rng = jax.random.PRNGKey(cfg.fgn_seed)
    part_dir = out_dir / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    crop_lat_slice = (
        slice(float(cfg.crop_lat_min), float(cfg.crop_lat_max)) if has_crop else slice(None)  # type: ignore[arg-type]
    )
    crop_lon_slice = (
        slice(float(cfg.crop_lon_min), float(cfg.crop_lon_max)) if has_crop else slice(None)  # type: ignore[arg-type]
    )

    for slot_idx, model_num in enumerate(model_ids):
        m_start = slot_idx * members_per_model
        member_indices = list(range(m_start, m_start + members_per_model))

        pending_exps = [
            exp_tag
            for exp_tag in exp_list
            if not (part_dir / f"{cfg.model}_{exp_tag}_init{init_tag}_part{model_num}.nc").exists()
            and not (
                out_dir
                / f"{cfg.model}_{exp_tag}_init{init_tag}_ens{cfg.num_members}_{cfg.region_tag}.nc"
            ).exists()
        ]
        if not pending_exps:
            print(f"[skip] Slot {model_num} already completed for {exp_list}.", flush=True)
            continue

        local_ckpt = download_checkpoint_file(
            model_spec, slot=model_num, cache_dir=cfg.cache_dir, bucket=bucket
        )
        with local_ckpt.open("rb") as fh:
            ckpt = checkpoint.load(fh, fgn.CheckPoint)
        params_dev = jax.device_put(ckpt.params)
        del ckpt
        gc.collect()

        use_pmap = backend != "tpu"

        def run_1dev(rng: Any, inputs: Any, targets_template: Any, forcings: Any, _p: Any = params_dev) -> Any:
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
            out_0 = run_apply_jitted(_p, rng_0, inp_0, tgt_0, frc_0)
            return out_0.expand_dims(sample=[0]) if use_pmap else out_0

        for exp_tag in pending_exps:
            eval_in = exp_inputs_only[exp_tag]
            cropped_members = []
            part_tracks = []
            t_exp = time.time()

            for m_idx in member_indices:
                t_m = time.time()
                rng_m = np.stack([jax.random.fold_in(base_rng, m_idx)], axis=0)
                step_chunks = []
                for chunk in wn_rollout.chunked_prediction_generator_multiple_runs(
                    predictor_fn=run_1dev,
                    rngs=rng_m,
                    inputs=eval_in,
                    targets_template=shared_targets_template,
                    forcings=shared_forcings,
                    num_steps_per_chunk=1,
                    num_samples=1,
                    pmap_devices=jax.local_devices()[:1] if use_pmap else None,
                ):
                    step_chunks.append(chunk.as_numpy())
                pred_m = xr.combine_by_coords(step_chunks)
                del step_chunks

                if tracker is not None and initial_storms_df is not None and len(initial_storms_df) > 0:
                    d_trk = pred_m.isel(batch=0)
                    if "sample" in d_trk.dims:
                        d_trk = d_trk.sel(sample=0)
                    d_trk = tracker.preprocess_gridded_ds(d_trk)
                    d_trk = d_trk.expand_dims(forecast_datetime=[init_np_dt])
                    d_trk = d_trk.assign_coords(
                        lead_time_secs=d_trk.time.astype("timedelta64[s]").astype(int)
                    )
                    d_trk = d_trk.assign_coords(date_time=d_trk.forecast_datetime.data + d_trk.time)
                    df_t = tracker(
                        gridded_ds=d_trk.as_numpy(),
                        initial_storms_df=initial_storms_df,
                        do_cyclogenesis=False,
                    )
                    df_t[cyclone_constants.LON] = df_t[cyclone_constants.LON] % 360
                    df_t["model"] = cfg.model
                    df_t["model_slot"] = model_num
                    df_t["experiment"] = exp_tag
                    df_t["init_time"] = init_t0_ts.isoformat()
                    df_t["member"] = int(m_idx)
                    part_tracks.append(df_t)
                    del d_trk

                crop_ds = pred_m.isel(batch=0, drop=True)
                if "sample" in crop_ds.dims:
                    crop_ds = crop_ds.sel(sample=0, drop=True)
                elif "sample" in crop_ds.coords:
                    crop_ds = crop_ds.drop_vars("sample")
                if has_crop:
                    crop_ds = crop_ds.sel(lat=crop_lat_slice, lon=crop_lon_slice)
                if cfg.drop_raw_cyclone_vars:
                    drop_c = [v for v in crop_ds.data_vars if v.startswith("cyclone_")]
                    if drop_c:
                        crop_ds = crop_ds.drop_vars(drop_c)
                crop_m = crop_ds.expand_dims(member=[int(m_idx)]).astype(np.float32).load()
                cropped_members.append(crop_m)
                del pred_m, crop_ds
                gc.collect()
                print(
                    f"  [{cfg.model}:{exp_tag}:slot{model_num}] member {m_idx:02d}/{cfg.num_members - 1:02d} "
                    f"done in {time.time() - t_m:.1f}s",
                    flush=True,
                )

            ds_part = xr.concat(cropped_members, dim="member")
            enc_p = {v: {"zlib": True, "complevel": 4} for v in ds_part.data_vars}
            part_nc = part_dir / f"{cfg.model}_{exp_tag}_init{init_tag}_part{model_num}.nc"
            ds_part.to_netcdf(part_nc, engine="netcdf4", encoding=enc_p)
            if part_tracks:
                part_csv = (
                    part_dir / f"{cfg.model}_{exp_tag}_init{init_tag}_part{model_num}_tracks.csv"
                )
                pd.concat(part_tracks, ignore_index=True).to_csv(part_csv, index=False)
            print(
                f"[part-saved] {part_nc.name} ({part_nc.stat().st_size / (1024.0**2):.1f} MB, "
                f"{time.time() - t_exp:.1f}s)",
                flush=True,
            )
            del ds_part, cropped_members
            gc.collect()

        del params_dev, run_1dev
        if not cfg.keep_checkpoints_cached and local_ckpt.exists():
            local_ckpt.unlink()
        gc.collect()

    outputs: dict[str, Any] = {"init_tag": init_tag, "experiments": {}}
    for exp_tag in exp_list:
        final_nc = (
            out_dir
            / f"{cfg.model}_{exp_tag}_init{init_tag}_ens{cfg.num_members}_{cfg.region_tag}.nc"
        )
        part_files = [
            part_dir / f"{cfg.model}_{exp_tag}_init{init_tag}_part{m_id}.nc" for m_id in model_ids
        ]
        if all(p.exists() for p in part_files) and not final_nc.exists():
            parts_ds = [xr.load_dataset(p, engine="netcdf4") for p in part_files]
            merged = xr.concat(parts_ds, dim="member").sortby("member")
            enc_m = {v: {"zlib": True, "complevel": 4} for v in merged.data_vars}
            merged.to_netcdf(final_nc, engine="netcdf4", encoding=enc_m)
            for ds_p in parts_ds:
                ds_p.close()
            if final_nc.exists() and final_nc.stat().st_size > 0:
                for p in part_files:
                    p.unlink(missing_ok=True)
        nc_sha = record_sha256_and_sync(final_nc, out_dir, sync_dir)

        part_csvs = [
            part_dir / f"{cfg.model}_{exp_tag}_init{init_tag}_part{m_id}_tracks.csv"
            for m_id in model_ids
        ]
        final_csv = out_dir / f"{cfg.model}_{exp_tag}_init{init_tag}_ens{cfg.num_members}_tracks.csv"
        if all(c.exists() for c in part_csvs):
            df_merged = pd.concat([pd.read_csv(c) for c in part_csvs], ignore_index=True)
            df_merged.to_csv(final_csv, index=False)
        csv_sha = record_sha256_and_sync(final_csv, out_dir, sync_dir)

        outputs["experiments"][exp_tag] = {
            "netcdf": str(final_nc),
            "netcdf_sha256": nc_sha,
            "tracks_csv": str(final_csv) if final_csv.exists() else None,
            "tracks_sha256": csv_sha,
        }

    return outputs
