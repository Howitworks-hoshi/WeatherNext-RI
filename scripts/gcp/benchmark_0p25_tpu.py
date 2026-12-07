"""GCP TPU v6e-1 (ct6e-standard-1t) 0.25° WeatherNext Cyclones 硬件测速与显存水位探针。

在 GCP Spot TPU v6e-1（32 GB HBM, 44 vCPU, 176 GiB RAM）上完成：
1. 核验 JAX TPU 后端、设备类型、可用 HBM 容量与主机内存；
2. 下载官方 0.25° 模板与样本外权重 `WeatherNextCyclones_<2024_model1.npz`，拉取真实
   `2024-09-02T18Z` 与 `2024-09-03T00Z` 0.25° ARCO-ERA5 全球场并缓存至工作目录，
   校验 `Exp-Dry` 与 `Exp-Shear` 干预算子物理不变量；
3. 在独立子进程中依次测试不同 Splash Attention 分块尺寸（默认 `block_size = 256, 512`），
   无干扰地精确记录各自：
   - 第 1 步（冷启动 XLA JIT 编译 + 首步执行）耗时；
   - 第 2、3 步稳态单步推理耗时；
   - PJRT `peak_bytes_in_use` 与 `bytes_limit` 精确 HBM 峰值水位；
4. 调用官方 `direct_tracker` 解码 0.25° 17 项台风诊断头，裁剪南海窗口（5–35°N, 105–135°E）
   实测压缩 NetCDF 体积，并据此测算阶段 2 & 3 全部 6 组（6 × 32 成员 × 20 步）正式实验的
   总墙钟耗时与 Spot 计费成本预估，保存至 `$WN_WORK_DIR/out/bench_0p25_v6e_result.json`。
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import subprocess
import sys
import time
import urllib.request

INIT_PREV = "2024-09-02T18:00:00"
INIT_T0 = "2024-09-03T00:00:00"
FGN_SEED = 20240911
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
CROP_LAT = slice(5.0, 35.0)
CROP_LON = slice(105.0, 135.0)
EARTH_RADIUS_M = 6_371_000.0
SPOT_HOURLY_USD = 1.35  # ct6e-standard-1t approximate Spot rate in us-east1 / us-central1

STATIC_AND_CLOCK = {
    "geopotential_at_surface",
    "land_sea_mask",
    "seconds_since_epoch",
    "year_progress_sin",
    "year_progress_cos",
    "day_progress_sin",
    "day_progress_cos",
}


def great_circle_distance_km(lat_deg, lon_deg, c_lat, c_lon):
    import numpy as np

    phi1 = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    phi2 = np.deg2rad(float(c_lat))
    dphi = phi1 - phi2
    dlam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64) - float(c_lon))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * (EARTH_RADIUS_M * 1e-3) * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def shear_vertical_profile(levels_hpa, p_top=200.0, p_bot=850.0, p_zero_upper=50.0, p_zero_lower=1000.0):
    import numpy as np

    p = np.asarray(levels_hpa, dtype=np.float64)
    p_mid = 0.5 * (p_top + p_bot)
    alpha = np.zeros_like(p, dtype=np.float64)
    in_main = (p >= p_top) & (p <= p_bot)
    alpha[in_main] = (p_mid - p[in_main]) / (p_bot - p_top)
    in_upper = (p > p_zero_upper) & (p < p_top)
    alpha[in_upper] = 0.5 * (p[in_upper] - p_zero_upper) / (p_top - p_zero_upper)
    in_lower = (p > p_bot) & (p < p_zero_lower)
    alpha[in_lower] = -0.5 * (p_zero_lower - p[in_lower]) / (p_zero_lower - p_bot)
    return alpha


def raised_cosine_plateau_window(dist_km, taper_radius_km=1200.0, plateau_radius_km=800.0):
    import numpy as np

    r_p = min(float(plateau_radius_km), 0.9 * float(taper_radius_km))
    r_o = 2.0 * float(taper_radius_km) - r_p
    r = np.asarray(dist_km, dtype=np.float64)
    w = np.zeros_like(r, dtype=np.float64)
    w[r <= r_p] = 1.0
    in_taper = (r > r_p) & (r < r_o)
    w[in_taper] = 0.5 * (1.0 + np.cos(np.pi * (r[in_taper] - r_p) / (r_o - r_p)))
    return w


def annular_vws(u200, v200, u850, v850, lat2d, dist_km, annulus=(200.0, 800.0)):
    import numpy as np

    mask = (dist_km >= annulus[0]) & (dist_km <= annulus[1])
    w = np.clip(np.cos(np.deg2rad(lat2d[mask])), 0.0, None)
    du = float(np.sum((u200[mask] - u850[mask]) * w) / np.sum(w))
    dv = float(np.sum((v200[mask] - v850[mask]) * w) / np.sum(w))
    return du, dv, float(np.hypot(du, dv))


def perturb_dry_and_shear(init_ds):
    import numpy as np

    lat = init_ds.lat.values.astype(np.float64)
    lon = init_ds.lon.values.astype(np.float64)
    lev = init_ds.level.values.astype(np.float64)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    idx200 = int(np.where(lev == 200)[0][0])
    idx850 = int(np.where(lev == 850)[0][0])
    alpha_p = shear_vertical_profile(lev)[:, None, None]

    dry_ds = init_ds.copy(deep=True)
    shear_ds = init_ds.copy(deep=True)
    q_vals = dry_ds["specific_humidity"].transpose("time", "level", "lat", "lon").values.copy()
    u_vals = shear_ds["u_component_of_wind"].transpose("time", "level", "lat", "lon").values.copy()
    v_vals = shear_ds["v_component_of_wind"].transpose("time", "level", "lat", "lon").values.copy()
    mslp_vals = init_ds["mean_sea_level_pressure"].transpose("time", "lat", "lon").values

    lat_m = (lat >= 12.0) & (lat <= 24.0)
    lon_m = (lon >= 114.0) & (lon <= 126.0)
    sub_lat = lat[lat_m]
    sub_lon = lon[lon_m]

    diag_records = []
    for ti in range(2):
        sub_p = mslp_vals[ti][np.ix_(lat_m, lon_m)]
        ij = np.unravel_index(int(np.argmin(sub_p)), sub_p.shape)
        c_lat, c_lon = float(sub_lat[ij[0]]), float(sub_lon[ij[1]])
        pmin_hpa = float(sub_p[ij]) / 100.0
        dist_km = great_circle_distance_km(lat2d, lon2d, c_lat, c_lon)

        w_dry = np.exp(-0.5 * (dist_km / 350.0) ** 2)
        for lv_t in [850, 700, 600, 500]:
            li = int(np.where(lev == lv_t)[0][0])
            q_vals[ti, li] = np.clip(q_vals[ti, li] * (1.0 - 0.20 * w_dry), 1e-8, None).astype(np.float32)

        du0, dv0, vws0 = annular_vws(
            u_vals[ti, idx200].astype(np.float64),
            v_vals[ti, idx200].astype(np.float64),
            u_vals[ti, idx850].astype(np.float64),
            v_vals[ti, idx850].astype(np.float64),
            lat2d,
            dist_km,
        )
        es_u, es_v = (du0 / vws0, dv0 / vws0) if vws0 > 1e-6 else (1.0, 0.0)
        w_sh = raised_cosine_plateau_window(dist_km, taper_radius_km=1200.0, plateau_radius_km=800.0)
        ann_mask = (dist_km >= 200.0) & (dist_km <= 800.0)
        cos_w = np.clip(np.cos(np.deg2rad(lat2d[ann_mask])), 0.0, None)
        w_bar = float(np.sum(w_sh[ann_mask] * cos_w) / np.sum(cos_w))
        amp = 5.0 / w_bar
        spatial = (amp * alpha_p * w_sh[None, :, :]).astype(np.float32)
        u_vals[ti] = u_vals[ti] + spatial * np.float32(es_u)
        v_vals[ti] = v_vals[ti] + spatial * np.float32(es_v)

        _, _, vws1 = annular_vws(
            u_vals[ti, idx200].astype(np.float64),
            v_vals[ti, idx200].astype(np.float64),
            u_vals[ti, idx850].astype(np.float64),
            v_vals[ti, idx850].astype(np.float64),
            lat2d,
            dist_km,
        )
        diag_records.append(
            {
                "frame": ti,
                "center_lat": c_lat,
                "center_lon": c_lon,
                "era5_mslp_hpa": round(pmin_hpa, 2),
                "era5_du0_ms": round(du0, 3),
                "era5_dv0_ms": round(dv0, 3),
                "vws_before_ms": round(vws0, 3),
                "vws_after_ms": round(vws1, 3),
                "delta_vws_ms": round(vws1 - vws0, 4),
            }
        )

    dry_ds["specific_humidity"] = (("time", "level", "lat", "lon"), q_vals)
    shear_ds["u_component_of_wind"] = (("time", "level", "lat", "lon"), u_vals)
    shear_ds["v_component_of_wind"] = (("time", "level", "lat", "lon"), v_vals)
    return dry_ds, shear_ds, diag_records


def build_rollout_dataset(init_2frames, ds_template, model_cfg, lead_steps: int):
    import numpy as np
    import pandas as pd
    import xarray as xr
    from weathernext.utils import data_utils

    total_T = 2 + lead_steps
    all_dt = pd.date_range(INIT_PREV, periods=total_T, freq="6h")
    td_ns = pd.timedelta_range("0h", periods=total_T, freq="6h").values.astype("timedelta64[ns]")
    lat = ds_template.lat.values.astype(np.float32)
    lon = ds_template.lon.values.astype(np.float32)
    lev = ds_template.level.values.astype(np.int32)

    data_vars = {}
    for sv in ["geopotential_at_surface", "land_sea_mask"]:
        if sv in model_cfg.task.input_variables:
            data_vars[sv] = (("lat", "lon"), ds_template[sv].values.astype(np.float32))

    all_model_vars = (set(model_cfg.task.input_variables) | set(model_cfg.task.target_variables)) - STATIC_AND_CLOCK
    for v in sorted(all_model_vars):
        is_input = v in model_cfg.task.input_variables
        if is_input and v in init_2frames.data_vars and "level" in init_2frames[v].dims:
            arr = np.full((1, total_T, len(lev), len(lat), len(lon)), np.nan, dtype=np.float32)
            arr[0, :2] = init_2frames[v].transpose("time", "level", "lat", "lon").values.astype(np.float32)
            data_vars[v] = (("batch", "time", "level", "lat", "lon"), arr)
        elif is_input and v in init_2frames.data_vars:
            arr = np.full((1, total_T, len(lat), len(lon)), np.nan, dtype=np.float32)
            arr[0, :2] = init_2frames[v].transpose("time", "lat", "lon").values.astype(np.float32)
            data_vars[v] = (("batch", "time", "lat", "lon"), arr)
        elif v in ds_template.data_vars and "level" in ds_template[v].dims:
            arr = np.full((1, total_T, len(lev), len(lat), len(lon)), np.nan, dtype=np.float32)
            data_vars[v] = (("batch", "time", "level", "lat", "lon"), arr)
        else:
            arr = np.full((1, total_T, len(lat), len(lon)), np.nan, dtype=np.float32)
            data_vars[v] = (("batch", "time", "lat", "lon"), arr)

    ds_out = xr.Dataset(
        data_vars=data_vars,
        coords={
            "lat": ("lat", lat),
            "lon": ("lon", lon),
            "level": ("level", lev),
            "time": ("time", td_ns),
            "datetime": (("batch", "time"), all_dt.values.reshape(1, total_T).astype("datetime64[ns]")),
        },
    )
    data_utils.add_derived_vars(ds_out)
    return ds_out


def run_single_block_worker(args: argparse.Namespace) -> None:
    """Isolated child process for benchmarking one specific TPU Splash Attention block_size."""
    import haiku as hk
    import jax
    import numpy as np
    import xarray as xr
    import xarray_jax

    from weathernext.cyclones import direct_tracker_6h_v1_config
    from weathernext.cyclones import ibtracs_netcdf_to_csv
    from weathernext.utils import casting
    from weathernext.utils import checkpoint
    from weathernext.utils import data_utils
    from weathernext.utils import fiddle_config_io
    from weathernext.utils import rollout
    from weathernext.utils import sparse_transformer
    from weathernext.weathernext2 import fgn

    # Speed up WeatherMeshMask.__getitem__ without changing a single mask bit:
    # converting the 41216x41216 bool CSR mask once into a shared 1.7 GB dense bool ndarray
    # turns ~150k scipy CSR slices (>10 min) into O(1) NumPy views (<1s).
    import scipy.sparse as sp_sparse

    _dense_mask_cache = {}
    _OrigWeatherMeshMask = sparse_transformer.WeatherMeshMask

    class _FastWeatherMeshMask(_OrigWeatherMeshMask):
        def __init__(self, mask):
            self._shape = mask.shape
            if sp_sparse.issparse(mask):
                key = id(mask)
                if key not in _dense_mask_cache:
                    t_d = time.time()
                    _dense_mask_cache[key] = mask.toarray().astype(np.bool_, copy=False)
                    print(
                        f"      [mask-dense] materialized {mask.shape} bool mask once "
                        f"({_dense_mask_cache[key].nbytes / (1024**3):.2f} GiB) in {time.time() - t_d:.2f}s",
                        flush=True,
                    )
                self.mask = _dense_mask_cache[key]
            else:
                self.mask = mask

        def __getitem__(self, idx) -> np.ndarray:
            if len(idx) != 2:
                raise NotImplementedError(f"Unsupported slice: {idx}")
            q_slice, kv_slice = idx
            if not isinstance(q_slice, slice) or not isinstance(kv_slice, slice):
                raise NotImplementedError(f"Unsupported slice: {idx}")
            return np.asarray(self.mask[q_slice, kv_slice], dtype=np.bool_)

    sparse_transformer.WeatherMeshMask = _FastWeatherMeshMask

    # Memoize pure stateless _make_splash_mha across the 24 identical Transformer layers
    # (eliminates 24x redundant Python mask_info_lib.process_mask on the 40,962x40,962 mesh).
    _orig_make_splash_mha = sparse_transformer._make_splash_mha
    _splash_cache = {}

    def _cached_make_splash_mha(
        mask,
        mask_type,
        num_heads,
        block_q=None,
        block_kv=None,
        block_kv_compute=None,
        block_q_dkv=None,
        block_kv_dkv=None,
        block_kv_dkv_compute=None,
        tanh_soft_cap=None,
    ):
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
        if key not in _splash_cache:
            t_m = time.time()
            _splash_cache[key] = _orig_make_splash_mha(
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
            print(
                f"      [splash-cache] built mask kernel once in {time.time() - t_m:.2f}s "
                f"(q={block_q}, kv={block_kv}, kv_c={block_kv_compute})",
                flush=True,
            )
        return _splash_cache[key]

    sparse_transformer._make_splash_mha = _cached_make_splash_mha

    bsize_str = str(args.single_block_size).strip()
    cache_dir = os.path.join(args.work_dir, "cache")
    out_dir = os.path.join(args.work_dir, "out")

    backend = jax.default_backend()
    devs = jax.devices()
    if backend != "tpu":
        raise RuntimeError(f"Expected TPU backend, got {backend}")

    ds_template = xr.load_dataset(os.path.join(cache_dir, "sample_0p25.nc"), engine="h5netcdf")
    era5_shear = xr.load_dataset(os.path.join(cache_dir, "era5_shear_bench_2f.nc"), engine="h5netcdf")

    ckpt_path = os.path.join(cache_dir, "WeatherNextCyclones_lt2024_model1.npz")
    with open(ckpt_path, "rb") as f:
        ckpt = checkpoint.load(f, fgn.CheckPoint)
    params_dev = jax.device_put(ckpt.params)
    del ckpt
    gc.collect()

    cfg_wnc = fiddle_config_io.get_fiddle_config_by_name("weathernext2/configs/WeatherNextCyclones")
    noisy_kwargs = cfg_wnc.predictor_kwargs["noisy_function_kwargs"]
    # Chunk grid<->mesh GNN edge updates (millions of 768-dim edges) to eliminate peak HBM spike
    # without altering any weights or forward-pass numerical values.
    if args.edge_remat_block_size > 0:
        for gnn_key in (
            "points_to_mesh_model_ctor",
            "grid_to_mesh_model_ctor",
            "mesh_to_grid_model_ctor",
            "mesh_to_points_model_ctor",
        ):
            if gnn_key in noisy_kwargs and "deep_gnn_kwargs" in noisy_kwargs[gnn_key].keywords:
                noisy_kwargs[gnn_key].keywords["deep_gnn_kwargs"]["edge_update_remat_block_size"] = (
                    args.edge_remat_block_size
                )
                print(
                    f"      [gnn-remat] set {gnn_key}.edge_update_remat_block_size={args.edge_remat_block_size}",
                    flush=True,
                )
    transformer_kwargs = noisy_kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]
    if bsize_str != "default":
        bsize_int = int(bsize_str)
        transformer_kwargs.update(
            {
                "block_q": bsize_int,
                "block_kv": bsize_int,
                "block_kv_compute": min(bsize_int, 256),
                "block_q_dkv": bsize_int,
                "block_kv_dkv": bsize_int,
                "block_kv_dkv_compute": min(bsize_int, 256),
            }
        )
    bsize = bsize_str

    wrappers = list(cfg_wnc.predictor_wrappers[:-1])
    if args.use_bf16:
        wrappers = [{"constructor": casting.Bfloat16Cast, "kwargs": {"enabled": True}}] + wrappers
        print("      [precision] Enabled official weathernext.utils.casting.Bfloat16Cast", flush=True)

    config_inference = fgn.PredictorConfig(
        task=cfg_wnc.task,
        predictor_constructor=cfg_wnc.predictor_constructor,
        predictor_kwargs=cfg_wnc.predictor_kwargs,
        predictor_wrappers=wrappers,
    )

    @hk.transform
    def run_forward(inputs, targets_template, forcings):
        predictor = fgn.construct_predictor(config_inference)
        return predictor(inputs, targets_template=targets_template, forcings=forcings)

    # Pass params as an explicit traced argument to jax.jit instead of closure-capturing
    # params_dev (avoids ~2.36 GiB of inlined HLO constant duplication on TPU HBM).
    run_apply_jitted = jax.jit(run_forward.apply)

    def run_forward_1chip(rng, inputs, targets_template, forcings):
        # rollout.chunked_prediction_generator_multiple_runs passes rng as a JAX array
        # with leading sample=1 axis (or wrapped DataArray), and datasets with sample=1 dim.
        if hasattr(rng, "dims") and "sample" in rng.dims:
            rng_0 = xarray_jax.unwrap_data(rng.isel(sample=0, drop=True))
        else:
            rng_0 = rng[0] if getattr(rng, "ndim", 0) >= 2 else rng
        inp_0 = inputs.isel(sample=0, drop=True) if "sample" in inputs.dims else inputs
        tgt_0 = targets_template.isel(sample=0, drop=True) if "sample" in targets_template.dims else targets_template
        frc_0 = forcings.isel(sample=0, drop=True) if "sample" in forcings.dims else forcings
        out_0 = run_apply_jitted(params_dev, rng_0, inp_0, tgt_0, frc_0)
        return out_0.expand_dims(sample=[0])

    ds_bench = build_rollout_dataset(era5_shear, ds_template, cfg_wnc, args.bench_steps)
    del ds_template, era5_shear
    gc.collect()

    eval_inputs, eval_targets, eval_forcings = data_utils.extract_inputs_targets_forcings(
        ds_bench,
        target_lead_times=slice("6h", f"{args.bench_steps * 6}h"),
        **dataclasses.asdict(cfg_wnc.task),
    )
    del ds_bench
    gc.collect()

    rng_1 = np.stack([jax.random.fold_in(jax.random.PRNGKey(FGN_SEED), 0)], axis=0)
    step_times = []
    chunks = []
    t_prev = time.time()
    for s_idx, chunk in enumerate(
        rollout.chunked_prediction_generator_multiple_runs(
            predictor_fn=run_forward_1chip,
            rngs=rng_1,
            inputs=eval_inputs,
            targets_template=eval_targets,
            forcings=eval_forcings,
            num_steps_per_chunk=1,
            num_samples=1,
            pmap_devices=jax.local_devices()[:1],
        )
    ):
        _ = float(chunk["mean_sea_level_pressure"].values.ravel()[0])
        dt_s = time.time() - t_prev
        step_times.append(dt_s)
        chunks.append(chunk)
        print(f"      [block={bsize}] Step {s_idx + 1}/{args.bench_steps} finished in {dt_s:.3f}s", flush=True)
        t_prev = time.time()

    mem_stats_raw = devs[0].memory_stats() or {}
    mem_stats = {k: int(v) for k, v in mem_stats_raw.items() if isinstance(v, (int, np.integer))}
    peak_gb = mem_stats.get("peak_bytes_in_use", 0) / (1024 ** 3)
    in_use_gb = mem_stats.get("bytes_in_use", 0) / (1024 ** 3)
    limit_gb = mem_stats.get("bytes_limit", 0) / (1024 ** 3)
    print(
        f"      [block={bsize}] HBM stats: peak={peak_gb:.2f} GiB | current={in_use_gb:.2f} GiB | limit={limit_gb:.2f} GiB",
        flush=True,
    )

    preds_bench = xr.combine_by_coords(chunks)
    result = {
        "block_size": bsize,
        "precision": "bfloat16" if args.use_bf16 else "float32",
        "edge_remat_block_size": args.edge_remat_block_size,
        "step1_jit_plus_exec_sec": round(step_times[0], 3),
        "steady_step_sec": round(float(np.mean(step_times[1:])), 3) if len(step_times) > 1 else round(step_times[0], 3),
        "step_times_sec": [round(x, 3) for x in step_times],
        "hbm_peak_gib": round(peak_gb, 3),
        "hbm_in_use_gib": round(in_use_gb, 3),
        "hbm_limit_gib": round(limit_gb, 3),
        "raw_memory_stats": mem_stats,
    }

    if args.run_tracker_and_crop:
        ib_local = os.path.join(cache_dir, "IBTrACS.last3years.v04r01.nc")
        if not os.path.exists(ib_local):
            urllib.request.urlretrieve(
                "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/netcdf/IBTrACS.last3years.v04r01.nc",
                ib_local,
            )
        ds_ib = xr.open_dataset(ib_local, engine="h5netcdf").load()
        ds_ib["time"] = ds_ib["time"].dt.round("1s")
        _, initial_storms_df = ibtracs_netcdf_to_csv.prepare_ibtracs_storms_dfs(
            ibtracs_ds=ds_ib,
            init_time=np.datetime64(INIT_T0),
        )

        t_trk = time.time()
        tracker_cfg = direct_tracker_6h_v1_config.get_config()
        tracker = tracker_cfg.tracker_constructor(**tracker_cfg.tracker_kwargs)
        d_track = preds_bench.isel(batch=0).sel(sample=0)
        d_track = tracker.preprocess_gridded_ds(d_track)
        d_track = d_track.expand_dims(forecast_datetime=[np.datetime64(INIT_T0)])
        d_track = d_track.assign_coords(lead_time_secs=d_track.time.astype("timedelta64[s]").astype(int))
        d_track = d_track.assign_coords(date_time=d_track.forecast_datetime.data + d_track.time)
        df_trk = tracker(gridded_ds=d_track.as_numpy(), initial_storms_df=initial_storms_df, do_cyclogenesis=False)
        tracker_sec = time.time() - t_trk
        print(f"      [block={bsize}] direct_tracker extracted {len(df_trk)} rows in {tracker_sec:.2f}s", flush=True)

        cropped = preds_bench.isel(batch=0).sel(lat=CROP_LAT, lon=CROP_LON).astype(np.float32)
        enc = {v: {"zlib": True, "complevel": 4} for v in cropped.data_vars}
        bench_nc = os.path.join(out_dir, f"bench_0p25_b{bsize}_1mem_{args.bench_steps}steps_scs.nc")
        t_nc = time.time()
        cropped.to_netcdf(bench_nc, engine="netcdf4", encoding=enc)
        nc_write_sec = time.time() - t_nc
        sz_mb = os.path.getsize(bench_nc) / (1024 ** 2)
        result["tracker_1mem_bench_steps_sec"] = round(tracker_sec, 3)
        result["tracker_rows_extracted"] = int(len(df_trk))
        result["cropped_1mem_bench_steps_mb"] = round(sz_mb, 3)
        result["cropped_nc_write_sec"] = round(nc_write_sec, 3)

    worker_tag = f"{bsize}_{'bf16' if args.use_bf16 else 'f32'}"
    worker_json = os.path.join(out_dir, f"_worker_block_{worker_tag}.json")
    with open(worker_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def run_coordinator(args: argparse.Namespace) -> None:
    from google.cloud import storage
    import jax
    import numpy as np
    import xarray as xr
    from weathernext.utils import fiddle_config_io

    t_global = time.time()
    cache_dir = os.path.join(args.work_dir, "cache")
    out_dir = os.path.join(args.work_dir, "out")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    backend = jax.default_backend()
    devs = jax.devices()
    dev_kind = devs[0].device_kind if devs else "unknown"
    mem_raw = devs[0].memory_stats() if devs else {}
    limit_gib = (mem_raw or {}).get("bytes_limit", 0) / (1024 ** 3)
    host_ram_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
    cpu_count = os.cpu_count() or 0
    print(
        f"[1/4] Host & Device Info: backend={backend} | kind={dev_kind} | chips={len(devs)} "
        f"| HBM_limit={limit_gib:.2f} GiB | vCPU={cpu_count} | Host_RAM={host_ram_gib:.1f} GiB",
        flush=True,
    )
    if backend != "tpu":
        raise RuntimeError(f"JAX resolved to {backend} instead of TPU!")

    # Release TPU lock in coordinator before spawning child benchmark workers?
    # Note: On Cloud TPU VM, libtpu allows only ONE process at a time to hold /dev/vfio/0!
    # Therefore coordinator MUST NOT hold libtpu open while spawning child TPU processes!
    raise AssertionError("Coordinator should inspect device in subprocess so /dev/vfio is free.")


def probe_device_subprocess(work_dir: str) -> dict:
    code = (
        "import json, os, jax; "
        "devs = jax.devices(); "
        "ms = (devs[0].memory_stats() or {}) if devs else {}; "
        "print('PROBE_JSON:' + json.dumps({"
        "'backend': jax.default_backend(), "
        "'device_kind': devs[0].device_kind if devs else 'unknown', "
        "'num_devices': len(devs), "
        "'hbm_limit_gib': round(ms.get('bytes_limit', 0) / (1024**3), 3), "
        "'vcpu_count': os.cpu_count() or 0, "
        "'host_ram_gib': round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1024**3), 2)"
        "}))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    for line in out.splitlines():
        if line.startswith("PROBE_JSON:"):
            return json.loads(line[len("PROBE_JSON:") :])
    raise RuntimeError(f"Failed to parse device probe output: {out}")


def prepare_cached_inputs(work_dir: str) -> dict:
    from google.cloud import storage
    import numpy as np
    import xarray as xr
    from weathernext.utils import fiddle_config_io

    cache_dir = os.path.join(work_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    client = storage.Client.create_anonymous_client()
    bucket = client.get_bucket("dm_graphcast")
    params_blobs = sorted([b.name for b in bucket.list_blobs(prefix="weathernext2/params/")])
    dataset_blobs = sorted([b.name for b in bucket.list_blobs(prefix="weathernext2/dataset/")])

    cfg_wnc = fiddle_config_io.get_fiddle_config_by_name("weathernext2/configs/WeatherNextCyclones")
    cfg_wn2 = fiddle_config_io.get_fiddle_config_by_name("weathernext2/configs/WeatherNext2")
    wnc_in = sorted(list(cfg_wnc.task.input_variables))
    wn2_in = sorted(list(cfg_wn2.task.input_variables))
    wnc_tgt = sorted(list(cfg_wnc.task.target_variables))
    wn2_tgt = sorted(list(cfg_wn2.task.target_variables))

    sample_blob = [b for b in dataset_blobs if "res-0.25" in b and b.endswith(".nc")][0]
    sample_local = os.path.join(cache_dir, "sample_0p25.nc")
    dl_sample_sec = 0.0
    if not os.path.exists(sample_local):
        t0 = time.time()
        bucket.blob(sample_blob).download_to_filename(sample_local)
        dl_sample_sec = time.time() - t0
        print(f"      Downloaded {os.path.basename(sample_blob)} in {dl_sample_sec:.2f}s", flush=True)

    ckpt_blob = sorted([b for b in params_blobs if "WeatherNextCyclones_<2024_model1.npz" in b])[0]
    ckpt_local = os.path.join(cache_dir, "WeatherNextCyclones_lt2024_model1.npz")
    dl_ckpt_sec = 0.0
    if not os.path.exists(ckpt_local):
        t0 = time.time()
        bucket.blob(ckpt_blob).download_to_filename(ckpt_local)
        dl_ckpt_sec = time.time() - t0
        print(
            f"      Downloaded {os.path.basename(ckpt_blob)} "
            f"({os.path.getsize(ckpt_local)/(1024**2):.1f} MB) in {dl_ckpt_sec:.2f}s",
            flush=True,
        )

    t_era = time.time()
    ds_era5 = xr.open_zarr(
        "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
        chunks=None,
        storage_options={"token": "anon"},
    )
    needed_era5_vars = sorted((set(wnc_in) | set(wn2_in)) - STATIC_AND_CLOCK)
    era5_fetch_vars = [v for v in needed_era5_vars if v in ds_era5.data_vars]
    era5_init = (
        ds_era5[era5_fetch_vars]
        .sel(time=[INIT_PREV, INIT_T0], level=LEVELS)
        .load()
        .rename({"latitude": "lat", "longitude": "lon"})
        .sortby("lat")
    )
    era5_init = era5_init.assign_coords(
        lat=era5_init.lat.astype(np.float32),
        lon=era5_init.lon.astype(np.float32),
        level=era5_init.level.astype(np.int32),
    )
    era5_fetch_sec = time.time() - t_era
    print(f"      Fetched 0.25° global 2-frame ARCO-ERA5 (13 dynamic vars) in {era5_fetch_sec:.2f}s", flush=True)

    _, era5_shear, pert_diag = perturb_dry_and_shear(era5_init)
    for rec in pert_diag:
        print(f"      Perturbation check frame {rec['frame']}: {rec}", flush=True)

    shear_cache = os.path.join(cache_dir, "era5_shear_bench_2f.nc")
    era5_shear.to_netcdf(shear_cache, engine="h5netcdf")

    return {
        "wnc_lt2024_checkpoints": [os.path.basename(x) for x in params_blobs if "WeatherNextCyclones_<2024" in x],
        "wn2_checkpoints": [os.path.basename(x) for x in params_blobs if "WeatherNext2_<2025" in x],
        "wn2_minus_wnc_inputs": sorted(set(wn2_in) - set(wnc_in)),
        "wn2_exclusive_targets": sorted(set(wn2_tgt) - set(wnc_tgt)),
        "sample_download_sec": round(dl_sample_sec, 2),
        "ckpt_download_sec": round(dl_ckpt_sec, 2),
        "ckpt_size_mb": round(os.path.getsize(ckpt_local) / (1024 ** 2), 1),
        "era5_2frame_fetch_sec": round(era5_fetch_sec, 2),
        "perturbation_checks_0p25": pert_diag,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=os.environ.get("WN_WORK_DIR", os.path.expanduser("~/wn_work")))
    parser.add_argument("--block-sizes", default="256,128")
    parser.add_argument("--edge-remat-block-size", type=int, default=0)
    parser.add_argument("--bench-steps", type=int, default=3)
    parser.add_argument("--single-block-size", type=str, default=None)
    parser.add_argument("--use-bf16", action="store_true")
    parser.add_argument("--run-tracker-and-crop", action="store_true")
    args = parser.parse_args()

    if args.single_block_size is not None:
        run_single_block_worker(args)
        return

    t_start = time.time()
    out_dir = os.path.join(args.work_dir, "out")
    os.makedirs(out_dir, exist_ok=True)

    print("[1/4] Probing TPU v6e-1 hardware in isolated subprocess...", flush=True)
    hw_info = probe_device_subprocess(args.work_dir)
    print(f"      Hardware: {hw_info}", flush=True)
    if hw_info["backend"] != "tpu":
        raise RuntimeError(f"Expected TPU backend, got {hw_info['backend']}")

    print("[2/4] Downloading 0.25° template, checkpoint & ARCO-ERA5 initial frames...", flush=True)
    prep_info = prepare_cached_inputs(args.work_dir)

    block_sizes = [x.strip() for x in args.block_sizes.split(",") if x.strip()]
    block_results = []
    tracker_done = False

    def _run_one(bsize: str, use_bf16: bool) -> dict:
        nonlocal tracker_done
        prec = "bf16" if use_bf16 else "f32"
        print(
            f"[3/4] Benchmarking Splash Attention block_size={bsize} "
            f"(precision={prec}, edge_remat={args.edge_remat_block_size}, {args.bench_steps} steps)...",
            flush=True,
        )
        cmd = [
            sys.executable,
            "-u",
            os.path.abspath(__file__),
            "--work-dir",
            args.work_dir,
            "--edge-remat-block-size",
            str(args.edge_remat_block_size),
            "--bench-steps",
            str(args.bench_steps),
            "--single-block-size",
            str(bsize),
        ]
        if use_bf16:
            cmd.append("--use-bf16")
        if not tracker_done:
            cmd.append("--run-tracker-and-crop")
        rc = subprocess.call(cmd)
        worker_json = os.path.join(out_dir, f"_worker_block_{bsize}_{prec}.json")
        if rc == 0 and os.path.exists(worker_json):
            tracker_done = True
            with open(worker_json, "r", encoding="utf-8") as f:
                return json.load(f)
        print(f"      [WARN] block_size={bsize} ({prec}) exited with code {rc}; continuing.", flush=True)
        return {"block_size": bsize, "precision": prec, "status": "failed", "exit_code": rc}

    for bsize in block_sizes:
        block_results.append(_run_one(bsize, use_bf16=args.use_bf16))

    # If all float32 runs hit CompileTimeHbmOom, automatically benchmark official Bfloat16Cast
    if not args.use_bf16 and not any("steady_step_sec" in b for b in block_results):
        print("[3/4] Float32 exceeded HBM; testing official weathernext Bfloat16Cast...", flush=True)
        for bsize in block_sizes:
            block_results.append(_run_one(bsize, use_bf16=True))

    valid_blocks = [b for b in block_results if "steady_step_sec" in b]
    if not valid_blocks:
        raise RuntimeError("All tested block_sizes failed!")

    # Pick optimal block_size by lowest total time for 1 checkpoint (8 members x 20 steps = 160 steps + 1 JIT)
    best = min(
        valid_blocks,
        key=lambda b: b["step1_jit_plus_exec_sec"] + 159.0 * b["steady_step_sec"],
    )
    first_with_crop = next((b for b in valid_blocks if "cropped_1mem_bench_steps_mb" in b), best)

    step1_s = best["step1_jit_plus_exec_sec"]
    steady_s = best["steady_step_sec"]
    trk_3s = first_with_crop.get("tracker_1mem_bench_steps_sec", 0.0)
    crop_3s_mb = first_with_crop.get("cropped_1mem_bench_steps_mb", 0.0)
    nc_write_3s = first_with_crop.get("cropped_nc_write_sec", 0.0)

    trk_20s = trk_3s * (20.0 / args.bench_steps)
    est_1ens_32m_20s_mb = crop_3s_mb * (20.0 / args.bench_steps) * 32.0

    # Single 32-member ensemble (4 checkpoints x 8 members x 20 steps):
    # 4 cold/in-memory JITs + (640 - 4) steady steps + 32 trackers + netcdf I/O
    single_ens_sec = 4.0 * step1_s + (32.0 * 20.0 - 4.0) * steady_s + 32.0 * trk_20s + 32.0 * nc_write_3s * (20.0 / args.bench_steps)

    # Full formal plan (6 ensembles total):
    # - Batch 1 (anchor 2024-09-03T00Z WNC ctrl+dry20+shear5) shares 4 JITs across 3 ensembles!
    # - Batch 2 (2024-09-02T12Z WNC ctrl): 4 JITs (or 1 shared across all WNC if unified)
    # - Batch 3 (2024-09-03T12Z WNC ctrl): 4 JITs
    # - Batch 4 (2024-09-03T00Z WN2 ctrl): 4 JITs
    # Total JITs with current run_0p25_experiments.py batching = 4 (Batch 1) + 4 (Batch 2) + 4 (Batch 3) + 4 (Batch 4) = 16 JITs
    # Total forward steps = 6 * 32 * 20 = 3840 steps
    total_6ens_jits = 16
    total_6ens_steps = 6 * 32 * 20
    total_6ens_sec = (
        total_6ens_jits * step1_s
        + (total_6ens_steps - total_6ens_jits) * steady_s
        + (5 * 32) * trk_20s
        + (6 * 32) * nc_write_3s * (20.0 / args.bench_steps)
        + 4 * prep_info["era5_2frame_fetch_sec"]
        + 8 * prep_info["ckpt_download_sec"]
    )
    total_6ens_hours = total_6ens_sec / 3600.0
    est_spot_cost_usd = total_6ens_hours * SPOT_HOURLY_USD

    summary = {
        "hardware": hw_info,
        "data_and_model_prep": prep_info,
        "block_size_benchmarks": block_results,
        "recommended_block_size": best["block_size"],
        "estimates": {
            "single_32mem_20step_ensemble_minutes": round(single_ens_sec / 60.0, 2),
            "single_32mem_20step_cropped_nc_mb": round(est_1ens_32m_20s_mb, 1),
            "full_6_ensembles_total_steps": total_6ens_steps,
            "full_6_ensembles_wall_minutes": round(total_6ens_sec / 60.0, 1),
            "full_6_ensembles_wall_hours": round(total_6ens_hours, 2),
            "spot_hourly_rate_usd": SPOT_HOURLY_USD,
            "estimated_full_6_ensembles_spot_cost_usd": round(est_spot_cost_usd, 2),
        },
        "total_benchmark_wall_sec": round(time.time() - t_start, 1),
    }

    out_json = os.path.join(out_dir, "bench_0p25_v6e_result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[4/4] Saved full benchmark report to {out_json}:", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
