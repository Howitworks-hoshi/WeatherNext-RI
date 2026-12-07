"""Colab 端到端冒烟测试驱动脚本：WeatherNextCyclones_Mini (1.0°, <2024 样本外权重)。

功能验证全链路：
1. 从 Google Cloud ARCO-ERA5 流式读取 2024-09-02T18Z 与 2024-09-03T00Z 两帧初值，
   严格按官方样例对齐坐标（lat 升序 -90..90、lon 0..359、13 层等压面）与海温掩膜规范；
2. 加载样本外权重 WeatherNextCyclones_Mini_<2024.npz（训练数据截止 2023 年底）；
3. 固定 FGN 随机种子（20240911），依次运行 4 成员 × 16 步（96h）控制组（ctrl）与
   中低层（850-500 hPa）平滑高斯窗比湿下调 20% 反事实干预组（dry20）；
4. 调用官方 direct_tracker 解码 17 项台风诊断头，并在内存中裁剪南海区域（5-35°N, 105-135°E）
   输出压缩 NetCDF 与轨迹 CSV 至 /content/smoke_out/。
"""

import os
import subprocess
import threading
import time

WORKER_PATH = "/tmp/wn_mini_smoke_worker.py"

WORKER_CODE = r'''
import dataclasses
import os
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
from weathernext.utils import checkpoint
from weathernext.utils import data_utils
from weathernext.utils import fiddle_config_io
from weathernext.utils import rollout
from weathernext.weathernext2 import fgn

OUT_DIR = "/content/smoke_out"
os.makedirs(OUT_DIR, exist_ok=True)

INIT_PREV = "2024-09-02T18:00:00"
INIT_T0 = "2024-09-03T00:00:00"
LEAD_STEPS = 16  # 16 * 6h = 96h -> 2024-09-07T00:00:00
NUM_MEMBERS = 4
FGN_SEED = 20240911
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
CROP_LAT = slice(5.0, 35.0)
CROP_LON = slice(105.0, 135.0)

t_start = time.time()
print(f"[1/6] JAX backend: {jax.default_backend()} | devices: {jax.devices()}", flush=True)

client = storage.Client.create_anonymous_client()
bucket = client.get_bucket("dm_graphcast")

sample_local = "/tmp/sample_1deg.nc"
if not os.path.exists(sample_local):
    bucket.blob(
        "weathernext2/dataset/source-hres_forecast_init-2024-10-07 00:00:00_res-1.0_levels-13_steps-01.nc"
    ).download_to_filename(sample_local)
ds_template = xr.load_dataset(sample_local, engine="h5netcdf")
sample_sst_has_nan = bool(np.isnan(ds_template["sea_surface_temperature"].values).any())
print(f"      Template loaded. sample SST has NaN over land: {sample_sst_has_nan}", flush=True)

ckpt_local = "/tmp/WeatherNextCyclones_Mini_lt2024.npz"
if not os.path.exists(ckpt_local):
    print("      Downloading WeatherNextCyclones_Mini_<2024.npz (216 MB)...", flush=True)
    bucket.blob("weathernext2/params/WeatherNextCyclones_Mini_<2024.npz").download_to_filename(ckpt_local)
with open(ckpt_local, "rb") as f:
    ckpt = checkpoint.load(f, fgn.CheckPoint)
config = fiddle_config_io.get_fiddle_config_by_name("weathernext2/configs/WeatherNextCyclones_Mini")
print(f"      Checkpoint loaded ({time.time() - t_start:.1f}s).", flush=True)

print("[2/6] Fetching ARCO-ERA5 initial frames & SCS verification truth...", flush=True)
ds_era5 = xr.open_zarr(
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    chunks=None,
    storage_options={"token": "anon"},
)

prog_3d = [
    "temperature",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_humidity",
]
prog_2d = [
    "2m_temperature",
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "sea_surface_temperature",
]

# Slice global 1.0 deg for the 2 input frames
era5_init = (
    ds_era5[prog_3d + prog_2d]
    .sel(time=[INIT_PREV, INIT_T0], level=LEVELS)
    .isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
    .load()
)
era5_init = era5_init.rename({"latitude": "lat", "longitude": "lon"}).sortby("lat")
era5_init = era5_init.assign_coords(
    lat=era5_init.lat.astype(np.float32),
    lon=era5_init.lon.astype(np.float32),
    level=era5_init.level.astype(np.int32),
)

# Verify no unexpected NaNs in atmospheric variables
for v in prog_3d + ["2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind"]:
    n_nan = int(np.isnan(era5_init[v].values).sum())
    if n_nan > 0:
        raise ValueError(f"Unexpected {n_nan} NaNs in ERA5 variable {v} at {INIT_T0}")
if not sample_sst_has_nan:
    era5_init["sea_surface_temperature"] = era5_init["sea_surface_temperature"].fillna(
        era5_init["2m_temperature"]
    )

# Also fetch SCS 1.0 deg ERA5 truth across the 96h forecast window for verification
verif_times = pd.date_range(INIT_T0, periods=LEAD_STEPS + 1, freq="6h")
era5_verif = (
    ds_era5[prog_3d + prog_2d]
    .sel(time=verif_times, level=LEVELS)
    .isel(latitude=slice(None, None, 4), longitude=slice(None, None, 4))
    .rename({"latitude": "lat", "longitude": "lon"})
    .sortby("lat")
    .sel(lat=CROP_LAT, lon=CROP_LON)
    .load()
)
era5_verif.to_netcdf(
    os.path.join(OUT_DIR, "era5_yagi_20240903_20240907_1deg_scs.nc"),
    engine="netcdf4",
)
print(f"      ERA5 init & SCS verification saved ({time.time() - t_start:.1f}s).", flush=True)


def build_rollout_dataset(init_2frames: xr.Dataset) -> xr.Dataset:
    """Construct full (batch=1, time=2+LEAD_STEPS, ...) dataset matching official template."""
    total_T = 2 + LEAD_STEPS
    all_dt = pd.date_range(INIT_PREV, periods=total_T, freq="6h")
    td_ns = pd.timedelta_range("0h", periods=total_T, freq="6h").values.astype("timedelta64[ns]")
    lat = ds_template.lat.values
    lon = ds_template.lon.values
    lev = ds_template.level.values

    data_vars = {}
    # Static fields directly from official template to match exact land-sea/orography grid
    for sv in ["geopotential_at_surface", "land_sea_mask"]:
        data_vars[sv] = (("lat", "lon"), ds_template[sv].values.astype(np.float32))

    # Prognostic 3D & 2D: first 2 frames from ERA5, future frames NaN template
    for v in prog_3d:
        arr = np.full((1, total_T, len(lev), len(lat), len(lon)), np.nan, dtype=np.float32)
        arr[0, :2] = init_2frames[v].transpose("time", "level", "lat", "lon").values.astype(np.float32)
        data_vars[v] = (("batch", "time", "level", "lat", "lon"), arr)

    for v in prog_2d:
        arr = np.full((1, total_T, len(lat), len(lon)), np.nan, dtype=np.float32)
        arr[0, :2] = init_2frames[v].transpose("time", "lat", "lon").values.astype(np.float32)
        data_vars[v] = (("batch", "time", "lat", "lon"), arr)

    # Target-only fields (precipitation + 17 cyclone diagnostic channels) filled with NaN
    for v in ds_template.data_vars:
        if v not in data_vars and v not in {
            "seconds_since_epoch", "year_progress_sin", "year_progress_cos",
            "day_progress_sin", "day_progress_cos"
        }:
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


def apply_moisture_perturbation(
    init_2frames: xr.Dataset,
    sigma_km: float = 350.0,
    rel_scale: float = -0.20,
    target_levels: list[int] = [850, 700, 600, 500],
) -> xr.Dataset:
    """Apply smooth radial Gaussian humidity perturbation around Yagi's initial center."""
    pert = init_2frames.copy(deep=True)
    lat2d, lon2d = np.meshgrid(pert.lat.values, pert.lon.values, indexing="ij")
    R_earth_km = 6371.0

    q_vals = pert["specific_humidity"].copy(deep=True)
    for ti in range(2):
        # Locate Yagi's MSLP minimum inside [12..24N, 115..126E]
        sub_mslp = pert["mean_sea_level_pressure"].isel(time=ti).sel(lat=slice(12.0, 24.0), lon=slice(115.0, 126.0))
        min_idx = np.unravel_index(int(np.argmin(sub_mslp.values)), sub_mslp.shape)
        c_lat = float(sub_mslp.lat.values[min_idx[0]])
        c_lon = float(sub_mslp.lon.values[min_idx[1]])
        print(f"      [dry20] Frame {ti} Yagi center located at ({c_lat:.1f}N, {c_lon:.1f}E), MSLP={float(sub_mslp.values[min_idx])/100:.1f} hPa", flush=True)

        # Great-circle distance in km
        phi1, phi2 = np.deg2rad(lat2d), np.deg2rad(c_lat)
        dphi = phi1 - phi2
        dlam = np.deg2rad(lon2d - c_lon)
        a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
        dist_km = 2.0 * R_earth_km * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
        weight = np.exp(-0.5 * (dist_km / sigma_km) ** 2).astype(np.float32)

        for lv in target_levels:
            q_slice = q_vals.isel(time=ti).sel(level=lv).values
            q_vals.loc[dict(time=pert.time.values[ti], level=lv)] = np.clip(
                q_slice * (1.0 + rel_scale * weight), 1e-8, None
            )
    pert["specific_humidity"] = q_vals
    return pert


print("[3/6] Building JIT/pmap FGN predictor...", flush=True)
backend = jax.default_backend()
transformer_kwargs = config.predictor_kwargs["noisy_function_kwargs"][
    "mesh_model_ctor"
].keywords["transformer_kwargs"]
if backend == "gpu":
    transformer_kwargs["attention_type"] = "triblockdiag_mha"

config_inference = fgn.PredictorConfig(
    task=config.task,
    predictor_constructor=config.predictor_constructor,
    predictor_kwargs=config.predictor_kwargs,
    predictor_wrappers=config.predictor_wrappers[:-1],
)


@hk.transform
def run_forward(inputs, targets_template, forcings):
    predictor = fgn.construct_predictor(config_inference)
    return predictor(inputs, targets_template=targets_template, forcings=forcings)


run_forward_jitted = jax.jit(
    lambda rng, i, t, f: run_forward.apply(ckpt.params, rng, i, t, f)
)
run_forward_pmap = xarray_jax.pmap(run_forward_jitted, dim="sample")

base_rng = jax.random.PRNGKey(FGN_SEED)
rngs = np.stack([jax.random.fold_in(base_rng, i) for i in range(NUM_MEMBERS)], axis=0)


def execute_ensemble(batch_ds: xr.Dataset, exp_tag: str) -> xr.Dataset:
    t0 = time.time()
    lead_end = f"{LEAD_STEPS * 6}h"
    eval_inputs, eval_targets, eval_forcings = data_utils.extract_inputs_targets_forcings(
        batch_ds,
        target_lead_times=slice("6h", lead_end),
        **dataclasses.asdict(config.task),
    )
    print(f"      [{exp_tag}] Starting {NUM_MEMBERS}-member x {LEAD_STEPS}-step rollout...", flush=True)
    chunks = []
    for step_idx, chunk in enumerate(
        rollout.chunked_prediction_generator_multiple_runs(
            predictor_fn=run_forward_pmap,
            rngs=rngs,
            inputs=eval_inputs,
            targets_template=eval_targets * np.nan,
            forcings=eval_forcings,
            num_steps_per_chunk=1,
            num_samples=NUM_MEMBERS,
            pmap_devices=jax.local_devices(),
        )
    ):
        chunks.append(chunk)
        if (step_idx + 1) % 4 == 0 or step_idx == 0:
            print(f"      [{exp_tag}] Step {step_idx + 1}/{LEAD_STEPS} done ({time.time() - t0:.1f}s)", flush=True)
    preds = xr.combine_by_coords(chunks)
    print(f"      [{exp_tag}] Rollout finished in {time.time() - t0:.1f}s.", flush=True)
    return preds


print("[4/6] Running Control (ctrl) & Paired Moisture-Reduction (dry20) Ensembles...", flush=True)
ds_ctrl_full = build_rollout_dataset(era5_init)
preds_ctrl = execute_ensemble(ds_ctrl_full, "ctrl")

era5_init_dry = apply_moisture_perturbation(era5_init)
ds_dry_full = build_rollout_dataset(era5_init_dry)
preds_dry = execute_ensemble(ds_dry_full, "dry20")

print("[5/6] Running official direct_tracker & IBTrACS truth extraction...", flush=True)
ibtracs_local = "/tmp/IBTrACS.WP.v04r01.nc"
init_np_dt = np.datetime64(INIT_T0)
initial_storms_df = None
if not os.path.exists(ibtracs_local):
    try:
        url = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/netcdf/IBTrACS.last3years.v04r01.nc"
        print("      Downloading IBTrACS.last3years.v04r01.nc (~12 MB)...", flush=True)
        urllib.request.urlretrieve(url, ibtracs_local)
    except Exception as e:
        print(f"      IBTrACS download warning: {e}", flush=True)

if os.path.exists(ibtracs_local):
    ds_ib = xr.open_dataset(ibtracs_local, engine="h5netcdf").load()
    ds_ib["time"] = ds_ib["time"].dt.round("1s")
    all_storms_df, initial_storms_df = ibtracs_netcdf_to_csv.prepare_ibtracs_storms_dfs(
        ibtracs_ds=ds_ib,
        init_time=init_np_dt,
    )
    # Save Yagi truth window
    yagi_truth = all_storms_df[
        (all_storms_df[cyclone_constants.VALID_TIME] >= pd.Timestamp("2024-09-01"))
        & (all_storms_df[cyclone_constants.VALID_TIME] <= pd.Timestamp("2024-09-08"))
        & (all_storms_df[cyclone_constants.LAT].between(5.0, 30.0))
        & (all_storms_df[cyclone_constants.LON].between(105.0, 135.0))
    ].copy()
    yagi_truth.to_csv(os.path.join(OUT_DIR, "ibtracs_yagi_2024_truth.csv"), index=False)
    print(f"      IBTrACS initial storms at {INIT_T0}: {len(initial_storms_df)} | Yagi rows saved: {len(yagi_truth)}", flush=True)

tracker_cfg = direct_tracker_6h_v1_config.get_config()
tracker = tracker_cfg.tracker_constructor(**tracker_cfg.tracker_kwargs)

track_rows = []
if initial_storms_df is not None and len(initial_storms_df) > 0:
    for exp_tag, preds in [("ctrl", preds_ctrl), ("dry20", preds_dry)]:
        for s_idx in preds.sample.values:
            d_track = preds.isel(batch=0).sel(sample=s_idx)
            d_track = tracker.preprocess_gridded_ds(d_track)
            d_track = d_track.expand_dims(forecast_datetime=[init_np_dt])
            d_track = d_track.assign_coords(
                lead_time_secs=d_track.time.astype("timedelta64[s]").astype(int)
            )
            d_track = d_track.assign_coords(
                date_time=d_track.forecast_datetime.data + d_track.time
            )
            d_track = d_track.as_numpy()
            df_t = tracker(
                gridded_ds=d_track,
                initial_storms_df=initial_storms_df,
                do_cyclogenesis=False,
            )
            df_t[cyclone_constants.LON] = df_t[cyclone_constants.LON] % 360
            df_t["experiment"] = exp_tag
            df_t["member"] = int(s_idx)
            track_rows.append(df_t)

if track_rows:
    df_all_tracks = pd.concat(track_rows, ignore_index=True)
    df_all_tracks.to_csv(os.path.join(OUT_DIR, "wnc_mini_yagi_tracks_smoke.csv"), index=False)
    print(f"      Direct tracker extracted {len(df_all_tracks)} rows.", flush=True)

print("[6/6] Cropping South China Sea domain (5-35N, 105-135E) & saving compressed NetCDF...", flush=True)
for exp_tag, preds in [("ctrl", preds_ctrl), ("dry20", preds_dry)]:
    cropped = preds.isel(batch=0).sel(lat=CROP_LAT, lon=CROP_LON).astype(np.float32)
    enc = {v: {"zlib": True, "complevel": 4} for v in cropped.data_vars}
    out_nc = os.path.join(OUT_DIR, f"wnc_mini_{exp_tag}_init20240903T00Z_ens{NUM_MEMBERS}_scs.nc")
    cropped.to_netcdf(out_nc, engine="netcdf4", encoding=enc)
    sz_mb = os.path.getsize(out_nc) / (1024 * 1024)
    print(f"      Saved {os.path.basename(out_nc)}: {sz_mb:.2f} MB", flush=True)

print(f"ALL DONE in {time.time() - t_start:.1f}s.", flush=True)
'''


def run_pipe(cmd: list[str], label: str) -> None:
    print(f"[start] {label}", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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
    run_pipe(
        ["uv", "pip", "install", "--python", "/content/venv/bin/python", "--no-deps", "xarray==2026.2.0"],
        "pin-xarray-2026.2.0",
    )
    with open(WORKER_PATH, "w", encoding="utf-8") as f:
        f.write(WORKER_CODE)
    run_pipe(["/content/venv/bin/python", "-u", WORKER_PATH], "wn-mini-yagi-smoke")
