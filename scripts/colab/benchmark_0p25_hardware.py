"""阶段 1B：0.25° WeatherNext Cyclones 硬件显存水位、单步吞吐与初值干预算子实测探针脚本。

在单台 Colab GPU（如 H100 / A100）或 TPU（如 v6e1 / v5e1）实例上依次完成：
1. 自动检测并构建隔离虚拟环境 `/content/venv`（保留系统底层 JAX CUDA/TPU 插件）；
2. 核查 GCS 桶中 `<2024` / `<2025` 0.25° 权重列表及 `WeatherNextCyclones` / `WeatherNext2` 的输入输出变量差异；
3. 拉取 `2024-09-02T18Z` 与 `2024-09-03T00Z` 两帧真实 0.25° ARCO-ERA5 全球场，实测检验
   `Exp-Dry`（中低层水汽 -20%）与 `Exp-Shear`（200-850 hPa 环境切变同向 +5.0 m/s）在真实台风“摩羯”
   初值上的物理指标与不变量；
4. 加载 `WeatherNextCyclones_<2024_model1.npz`（0.25° 样本外权重），分别计时：
   - 首步（含 XLA JIT 编译耗时）
   - 第 2、3 步稳态单步推理耗时
   并读取 `jax.devices()[0].memory_stats()` 记录峰值显存/HBM 占用；
5. 调用 `direct_tracker` 解码 0.25° 17 项台风诊断头，裁剪南海子域（5-35°N, 105-135°E）估算正式
   32 成员 × 20 步（120 h）的精确存储体积与总墙钟耗时，输出 JSON 报告至 `/content/bench_0p25_result.json`。
"""

import os
import subprocess
import threading
import time

SETUP_SH = "/tmp/setup_wn_venv.sh"
WORKER_PATH = "/tmp/wn_0p25_bench_worker.py"

SETUP_SCRIPT = r"""#!/usr/bin/env bash
set -euo pipefail

if [ ! -d /content/weathernext_repo ]; then
  git clone --depth 1 https://github.com/google-deepmind/weathernext.git /content/weathernext_repo
fi

if [ ! -x /content/venv/bin/python ]; then
  uv venv --system-site-packages /content/venv
  uv pip install --python /content/venv/bin/python \
    chex dinosaur-dycore dm-haiku dm-tree fiddle gcsfs h5netcdf jraph pyproj rtree trimesh \
    xarray_tensorstore zarr netCDF4 google-cloud-storage \
    "git+https://github.com/google-deepmind/xarray_jax.git@v0.1.1"
  uv pip uninstall --python /content/venv/bin/python jax jaxlib numpy pandas scipy || true
  if [ -d /dev/vfio ] || [ -e /dev/accel0 ]; then
    # Official wn2_demo.ipynb Cell 3: Colab TPU images ship outdated jax/libtpu
    uv pip install --python /content/venv/bin/python -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  fi
  uv pip install --python /content/venv/bin/python --no-deps xarray==2026.2.0 -e /content/weathernext_repo
else
  /content/venv/bin/python -c "import gcsfs" 2>/dev/null || uv pip install --python /content/venv/bin/python gcsfs
fi
"""

WORKER_CODE = r'''
import dataclasses
import gc
import json
import os
import platform
import time
import urllib.request

from google.cloud import storage
import haiku as hk
import jax
import numpy as np
import pandas as pd
import xarray as xr
import xarray_jax

from weathernext.cyclones import constants as cyclone_constants
from weathernext.cyclones import direct_tracker_6h_v1_config
from weathernext.cyclones import ibtracs_netcdf_to_csv
from weathernext.utils import casting
from weathernext.utils import checkpoint
from weathernext.utils import data_utils
from weathernext.utils import fiddle_config_io
from weathernext.utils import rollout
from weathernext.weathernext2 import fgn

OUT_JSON = "/content/bench_0p25_result.json"
OUT_DIR = "/content/bench_0p25_out"
os.makedirs(OUT_DIR, exist_ok=True)

INIT_PREV = "2024-09-02T18:00:00"
INIT_T0 = "2024-09-03T00:00:00"
BENCH_STEPS = 3
FGN_SEED = 20240911
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
CROP_LAT = slice(5.0, 35.0)
CROP_LON = slice(105.0, 135.0)
EARTH_RADIUS_M = 6_371_000.0


def great_circle_distance_km(lat_deg, lon_deg, c_lat, c_lon):
    phi1 = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    phi2 = np.deg2rad(float(c_lat))
    dphi = phi1 - phi2
    dlam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64) - float(c_lon))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * (EARTH_RADIUS_M * 1e-3) * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def shear_vertical_profile(levels_hpa, p_top=200.0, p_bot=850.0, p_zero_upper=50.0, p_zero_lower=1000.0):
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
    r_p = min(float(plateau_radius_km), 0.9 * float(taper_radius_km))
    r_o = 2.0 * float(taper_radius_km) - r_p
    r = np.asarray(dist_km, dtype=np.float64)
    w = np.zeros_like(r, dtype=np.float64)
    w[r <= r_p] = 1.0
    in_taper = (r > r_p) & (r < r_o)
    w[in_taper] = 0.5 * (1.0 + np.cos(np.pi * (r[in_taper] - r_p) / (r_o - r_p)))
    return w


def annular_vws(u200, v200, u850, v850, lat2d, dist_km, annulus=(200.0, 800.0)):
    mask = (dist_km >= annulus[0]) & (dist_km <= annulus[1])
    w = np.clip(np.cos(np.deg2rad(lat2d[mask])), 0.0, None)
    du = float(np.sum((u200[mask] - u850[mask]) * w) / np.sum(w))
    dv = float(np.sum((v200[mask] - v850[mask]) * w) / np.sum(w))
    return du, dv, float(np.hypot(du, dv))


def perturb_dry_and_shear(init_ds):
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

        # Exp-Dry (-20%, sigma=350 km, 850..500 hPa)
        w_dry = np.exp(-0.5 * (dist_km / 350.0) ** 2)
        for lv_t in [850, 700, 600, 500]:
            li = int(np.where(lev == lv_t)[0][0])
            q_vals[ti, li] = np.clip(q_vals[ti, li] * (1.0 - 0.20 * w_dry), 1e-8, None).astype(np.float32)

        # Exp-Shear (+5.0 m/s along background environmental shear, plateau=800 km, half=1200 km)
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
        diag_records.append({
            "frame": ti,
            "center_lat": c_lat,
            "center_lon": c_lon,
            "era5_mslp_hpa": round(pmin_hpa, 2),
            "era5_du0_ms": round(du0, 3),
            "era5_dv0_ms": round(dv0, 3),
            "vws_before_ms": round(vws0, 3),
            "vws_after_ms": round(vws1, 3),
            "delta_vws_ms": round(vws1 - vws0, 4),
        })

    dry_ds["specific_humidity"] = (("time", "level", "lat", "lon"), q_vals)
    shear_ds["u_component_of_wind"] = (("time", "level", "lat", "lon"), u_vals)
    shear_ds["v_component_of_wind"] = (("time", "level", "lat", "lon"), v_vals)
    return dry_ds, shear_ds, diag_records


t_global = time.time()
backend = jax.default_backend()
devs = jax.devices()
dev_kind = devs[0].device_kind if devs else "unknown"
host_ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
print(f"[1/6] Backend={backend} | device_kind={dev_kind} | count={len(devs)} | host_RAM={host_ram_gb:.1f} GB", flush=True)
if backend == "cpu":
    raise RuntimeError("JAX resolved to CPU backend; aborting 0.25° benchmark.")

client = storage.Client.create_anonymous_client()
bucket = client.get_bucket("dm_graphcast")

params_blobs = sorted([b.name for b in bucket.list_blobs(prefix="weathernext2/params/")])
dataset_blobs = sorted([b.name for b in bucket.list_blobs(prefix="weathernext2/dataset/")])
print("      Available params:", [os.path.basename(x) for x in params_blobs], flush=True)
print("      Available datasets:", [os.path.basename(x) for x in dataset_blobs], flush=True)

cfg_wnc = fiddle_config_io.get_fiddle_config_by_name("weathernext2/configs/WeatherNextCyclones")
cfg_wn2 = fiddle_config_io.get_fiddle_config_by_name("weathernext2/configs/WeatherNext2")
wnc_in = sorted(list(cfg_wnc.task.input_variables))
wn2_in = sorted(list(cfg_wn2.task.input_variables))
wnc_tgt = sorted(list(cfg_wnc.task.target_variables))
wn2_tgt = sorted(list(cfg_wn2.task.target_variables))
print("      WNC vs WN2 input diff (WN2 - WNC):", sorted(set(wn2_in) - set(wnc_in)), flush=True)
print("      WNC vs WN2 input diff (WNC - WN2):", sorted(set(wnc_in) - set(wn2_in)), flush=True)
print("      WN2 exclusive targets:", sorted(set(wn2_tgt) - set(wnc_tgt)), flush=True)

sample_025_candidates = [b for b in dataset_blobs if "res-0.25" in b and b.endswith(".nc")]
if not sample_025_candidates:
    raise RuntimeError(f"No 0.25 deg sample found in {dataset_blobs}")
sample_blob_name = sample_025_candidates[0]
sample_local = "/tmp/sample_0p25.nc"
if not os.path.exists(sample_local):
    t_dl = time.time()
    bucket.blob(sample_blob_name).download_to_filename(sample_local)
    print(f"      Downloaded {os.path.basename(sample_blob_name)} in {time.time() - t_dl:.1f}s", flush=True)
ds_template = xr.load_dataset(sample_local, engine="h5netcdf")
print(f"      0.25° template dims: {dict(ds_template.sizes)}", flush=True)

wnc_lt2024_blobs = [b for b in params_blobs if "WeatherNextCyclones_<2024" in b and b.endswith(".npz")]
ckpt_blob_name = sorted(wnc_lt2024_blobs)[0]
ckpt_local = "/tmp/" + os.path.basename(ckpt_blob_name).replace("<", "lt")
if not os.path.exists(ckpt_local):
    t_dl = time.time()
    print(f"      Downloading {os.path.basename(ckpt_blob_name)}...", flush=True)
    bucket.blob(ckpt_blob_name).download_to_filename(ckpt_local)
    print(f"      Checkpoint downloaded ({os.path.getsize(ckpt_local)/(1024**2):.1f} MB in {time.time()-t_dl:.1f}s)", flush=True)

with open(ckpt_local, "rb") as f:
    ckpt = checkpoint.load(f, fgn.CheckPoint)
params_dev = jax.device_put(ckpt.params)
del ckpt
gc.collect()

print("[2/6] Fetching 0.25° ARCO-ERA5 initial frames & verifying Exp-Dry / Exp-Shear...", flush=True)
t_era = time.time()
ds_era5 = xr.open_zarr(
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    chunks=None,
    storage_options={"token": "anon"},
)
static_and_clock = {
    "geopotential_at_surface",
    "land_sea_mask",
    "seconds_since_epoch",
    "year_progress_sin",
    "year_progress_cos",
    "day_progress_sin",
    "day_progress_cos",
}
needed_era5_vars = sorted((set(wnc_in) | set(wn2_in)) - static_and_clock)
missing_in_era5 = [v for v in needed_era5_vars if v not in ds_era5.data_vars]
print(f"      Dynamic ERA5 input vars needed across WNC & WN2 ({len(needed_era5_vars)}): {needed_era5_vars}", flush=True)
if missing_in_era5:
    print(f"      WARNING: vars missing in ARCO-ERA5 zarr: {missing_in_era5}", flush=True)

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
print(f"      0.25° ERA5 2-frame global fetch completed in {era5_fetch_sec:.1f}s.", flush=True)

era5_dry, era5_shear, pert_diag = perturb_dry_and_shear(era5_init)
for rec in pert_diag:
    print(f"      Perturbation check frame {rec['frame']}: {rec}", flush=True)


def build_rollout_dataset(init_2frames: xr.Dataset, model_cfg, lead_steps: int) -> xr.Dataset:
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

    all_model_vars = (set(model_cfg.task.input_variables) | set(model_cfg.task.target_variables)) - static_and_clock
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


print("[3/6] Compiling & benchmarking 0.25° WeatherNextCyclones single-member step timing & VRAM...", flush=True)
noisy_kwargs = cfg_wnc.predictor_kwargs["noisy_function_kwargs"]
transformer_kwargs = noisy_kwargs["mesh_model_ctor"].keywords["transformer_kwargs"]
if backend == "gpu":
    transformer_kwargs["attention_type"] = "triblockdiag_mha"
elif backend == "tpu":
    transformer_kwargs.update({
        "block_q": 128,
        "block_kv": 128,
        "block_kv_compute": 128,
        "block_q_dkv": 128,
        "block_kv_dkv": 128,
        "block_kv_dkv_compute": 128,
    })

ds_bench = build_rollout_dataset(era5_shear, cfg_wnc, BENCH_STEPS)
del ds_template, era5_init, era5_dry, era5_shear
gc.collect()

eval_inputs, eval_targets, eval_forcings = data_utils.extract_inputs_targets_forcings(
    ds_bench,
    target_lead_times=slice("6h", f"{BENCH_STEPS * 6}h"),
    **dataclasses.asdict(cfg_wnc.task),
)
del ds_bench
gc.collect()

rng_1 = np.stack([jax.random.fold_in(jax.random.PRNGKey(FGN_SEED), 0)], axis=0)


def run_bench_pass(use_bf16: bool):
    wrappers = list(cfg_wnc.predictor_wrappers[:-1])
    if use_bf16:
        wrappers = [{"constructor": casting.Bfloat16Cast, "kwargs": {"enabled": True}}] + wrappers
    cfg_inf = fgn.PredictorConfig(
        task=cfg_wnc.task,
        predictor_constructor=cfg_wnc.predictor_constructor,
        predictor_kwargs=cfg_wnc.predictor_kwargs,
        predictor_wrappers=wrappers,
    )

    @hk.transform
    def _rf(inputs, targets_template, forcings):
        return fgn.construct_predictor(cfg_inf)(inputs, targets_template=targets_template, forcings=forcings)

    _rf_jit = jax.jit(_rf.apply)

    def _pred_1dev(rng, inputs, targets_template, forcings):
        if hasattr(rng, "dims") and "sample" in rng.dims:
            rng_0 = xarray_jax.unwrap_data(rng.isel(sample=0, drop=True))
        else:
            rng_0 = rng[0] if getattr(rng, "ndim", 0) >= 2 else rng
        inp_0 = inputs.isel(sample=0, drop=True) if "sample" in inputs.dims else inputs
        tgt_0 = targets_template.isel(sample=0, drop=True) if "sample" in targets_template.dims else targets_template
        frc_0 = forcings.isel(sample=0, drop=True) if "sample" in forcings.dims else forcings
        out_0 = _rf_jit(params_dev, rng_0, inp_0, tgt_0, frc_0)
        return out_0.expand_dims(sample=[0])

    s_times = []
    s_chunks = []
    t_p = time.time()
    for s_idx, chunk in enumerate(
        rollout.chunked_prediction_generator_multiple_runs(
            predictor_fn=_pred_1dev,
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
        dt_s = time.time() - t_p
        s_times.append(dt_s)
        s_chunks.append(chunk)
        print(f"      [{'bf16' if use_bf16 else 'f32'}] Step {s_idx + 1}/{BENCH_STEPS} finished in {dt_s:.2f}s", flush=True)
        t_p = time.time()
    return s_times, s_chunks


gpu_vram_gb = (devs[0].memory_stats() or {}).get("bytes_limit", 0) / (1024 ** 3)
if backend == "gpu" and (gpu_vram_gb == 0 or gpu_vram_gb < 65.0):
    # XLA proves 0.25° float32 triblockdiag_mha requires 61.27 GiB on GPU; use official Bfloat16Cast directly on 40 GB A100
    precision_used = "bfloat16"
    step_times, chunks = run_bench_pass(use_bf16=True)
else:
    precision_used = "float32"
    try:
        step_times, chunks = run_bench_pass(use_bf16=False)
    except Exception as e_f32:
        print(f"      [WARN] float32 exceeded device memory ({e_f32}); retrying with official Bfloat16Cast...", flush=True)
        jax.clear_caches()
        gc.collect()
        precision_used = "bfloat16"
        step_times, chunks = run_bench_pass(use_bf16=True)

preds_bench = xr.combine_by_coords(chunks)
mem_stats_raw = devs[0].memory_stats() or {}
mem_stats = {k: int(v) for k, v in mem_stats_raw.items() if isinstance(v, (int, np.integer))}
peak_gb = mem_stats.get("peak_bytes_in_use", 0) / (1024 ** 3)
limit_gb = mem_stats.get("bytes_limit", 0) / (1024 ** 3)
print(f"[4/6] Device memory stats: peak={peak_gb:.2f} GB / limit={limit_gb:.2f} GB", flush=True)

print("[5/6] Verifying 0.25° direct_tracker & SCS domain crop size...", flush=True)
ib_local = "/tmp/IBTrACS.last3years.v04r01.nc"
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
print(f"      0.25° direct_tracker extracted {len(df_trk)} rows in {tracker_sec:.2f}s", flush=True)

cropped = preds_bench.isel(batch=0).sel(lat=CROP_LAT, lon=CROP_LON).astype(np.float32)
enc = {v: {"zlib": True, "complevel": 4} for v in cropped.data_vars}
bench_nc = os.path.join(OUT_DIR, "bench_0p25_1mem_3steps_scs.nc")
cropped.to_netcdf(bench_nc, engine="netcdf4", encoding=enc)
sz_1m_3s_mb = os.path.getsize(bench_nc) / (1024 ** 2)
est_32m_20s_mb = sz_1m_3s_mb * (20.0 / 3.0) * 32.0

steady_step_sec = float(np.mean(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
est_32m_20s_min = (4 * step_times[0] + 32 * 20 * steady_step_sec + 32 * tracker_sec * (20.0 / 3.0)) / 60.0

summary = {
    "backend": backend,
    "device_kind": dev_kind,
    "precision": precision_used,
    "num_devices": len(devs),
    "host_ram_gb": round(host_ram_gb, 2),
    "device_peak_memory_gb": round(peak_gb, 2),
    "device_memory_limit_gb": round(limit_gb, 2),
    "wnc_lt2024_checkpoints": [os.path.basename(x) for x in sorted(wnc_lt2024_blobs)],
    "wn2_checkpoints": [os.path.basename(x) for x in params_blobs if "WeatherNext2_" in x and "Mini" not in x],
    "wn2_minus_wnc_inputs": sorted(set(wn2_in) - set(wnc_in)),
    "wn2_exclusive_targets": sorted(set(wn2_tgt) - set(wnc_tgt)),
    "era5_2frame_fetch_sec": round(era5_fetch_sec, 2),
    "perturbation_checks_0p25": pert_diag,
    "step1_jit_plus_exec_sec": round(step_times[0], 3),
    "steady_step_sec": round(steady_step_sec, 3),
    "step_times_sec": [round(x, 3) for x in step_times],
    "tracker_1mem_3steps_sec": round(tracker_sec, 3),
    "cropped_1mem_3steps_mb": round(sz_1m_3s_mb, 2),
    "estimated_32mem_20steps_cropped_mb": round(est_32m_20s_mb, 1),
    "estimated_32mem_20steps_minutes": round(est_32m_20s_min, 1),
    "total_bench_wall_sec": round(time.time() - t_global, 1),
}

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("[6/6] Benchmark summary JSON saved:", json.dumps(summary, ensure_ascii=False), flush=True)
gc.collect()
'''


def run_pipe(cmd: list[str], label: str) -> None:
    print(f"[start] {label}", flush=True)
    child_env = {
        **os.environ,
        "TF_GPU_ALLOCATOR": "cuda_malloc_async",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.88",
    }
    child_env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=child_env)
    stop_evt = threading.Event()

    def hb() -> None:
        t0 = time.time()
        while not stop_evt.wait(10.0):
            print(f"  [{label} running... {int(time.time() - t0)}s]", flush=True)

    t = threading.Thread(target=hb, daemon=True)
    t.start()
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    stop_evt.set()
    t.join(timeout=1.0)
    if rc != 0:
        raise RuntimeError(f"{label} exited with code {rc}")
    print(f"[done] {label}", flush=True)


if __name__ == "__main__":
    with open(SETUP_SH, "w", encoding="utf-8") as f:
        f.write(SETUP_SCRIPT)
    run_pipe(["bash", SETUP_SH], "setup-weathernext-venv")

    with open(WORKER_PATH, "w", encoding="utf-8") as f:
        f.write(WORKER_CODE)
    run_pipe(["/content/venv/bin/python", "-u", WORKER_PATH], "bench-0p25-hardware")
