"""阶段 2 & 3：0.25° WeatherNext Cyclones 与 WeatherNext 2 正式集合与配对反事实推理脚本。

核心工程设计：
1. 样本外权重与 32 成员分配：
   - 主力模型 `wnc` 默认加载全部 4 套样本外权重 `WeatherNextCyclones_<2024_model1..4.npz`，
     每套权重分配 8 个独立 FGN 随机种子（`fold_in(PRNGKey(20240911), member_idx)`，`member_idx=0..31`），
     组成完整的 32 成员集合；
   - 对照模型 `wn2` 加载 `WeatherNext2_<2025_model1..4.npz`，使用完全相同的 `member_idx=0..31`
     随机种子序列以保证跨模型逐成员严格配对；
2. 内存安全流式裁剪与即时追踪（防止 32 成员全球 0.25° 张量撑爆主机内存）：
   - 按 `model_k` 外循环、成员微批次内循环逐成员滚动推演；
   - 每个成员完成 20 步（120 h）全球积分后，立即在内存中运行 `direct_tracker` 提取台风路径/强度/四象限风圈，
     随即仅裁剪保留南海窗口（5-35°N, 105-135°E，体积缩减 98.6%）并释放全球数组；
3. 断点续跑保护：
   - 每完成一套模型权重（8 个成员），立即落盘分片文件 `part_model{k}.nc` 与轨迹表；若长任务意外中断，
     重新运行同一命令将自动跳过已落盘的分片并在收尾时合并为完整的 32 成员 `.nc` 与 `.csv`。

用法示例（在 Colab H100 / TPU 会话内通过 `colab exec` 或 `colab ssh` 调用）：
   # 锚点时刻运行主力模型全部配对实验（ctrl + dry20 + shear5，可选追加强切变梯度 shear10）
   python3 run_0p25_experiments.py --model wnc --init-time 2024-09-03T00:00:00 --experiments ctrl,dry20,shear5
   python3 run_0p25_experiments.py --model wnc --init-time 2024-09-03T00:00:00 --experiments shear10
 
   # 其余起报时刻运行主力模型控制组
   python3 run_0p25_experiments.py --model wnc --init-time 2024-09-02T12:00:00 --experiments ctrl
   python3 run_0p25_experiments.py --model wnc --init-time 2024-09-03T12:00:00 --experiments ctrl
 
   # 锚点时刻运行通用版 WeatherNext 2（含原生 100m 风场）及同截止年份 WeatherNextCyclones_<2025 对照
   python3 run_0p25_experiments.py --model wn2 --init-time 2024-09-03T00:00:00 --experiments ctrl
   python3 run_0p25_experiments.py --model wnc25 --init-time 2024-09-03T00:00:00 --experiments ctrl
"""

import argparse
import os
import subprocess
import sys
import threading
import time

SETUP_SH = "/tmp/setup_wn_venv.sh"
WORKER_PATH = "/tmp/wn_0p25_formal_worker.py"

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
import argparse
import dataclasses
import gc
import hashlib
import json
import os
import shutil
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
from weathernext.utils import sparse_transformer
from weathernext.weathernext2 import fgn
import scipy.sparse as sp_sparse

LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
EARTH_RADIUS_M = 6_371_000.0

STATIC_AND_CLOCK = {
    "geopotential_at_surface",
    "land_sea_mask",
    "seconds_since_epoch",
    "year_progress_sin",
    "year_progress_cos",
    "day_progress_sin",
    "day_progress_cos",
}

# 裁剪落盘时保留的核心分析变量（控制单批次 32 成员文件在百 MB 量级，满足 GitHub Release / Drive 共享规范）
KEEP_3D_VARS = [
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_humidity",
    "temperature",
    "geopotential",
]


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


def apply_moisture_perturbation(init_ds, sigma_km=350.0, rel_scale=-0.20):
    pert = init_ds.copy(deep=True)
    lat = pert.lat.values.astype(np.float64)
    lon = pert.lon.values.astype(np.float64)
    lev = pert.level.values.astype(np.float64)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    q_vals = pert["specific_humidity"].transpose("time", "level", "lat", "lon").values.copy()
    mslp_vals = pert["mean_sea_level_pressure"].transpose("time", "lat", "lon").values

    lat_m = (lat >= 12.0) & (lat <= 24.0)
    lon_m = (lon >= 114.0) & (lon <= 126.0)
    sub_lat, sub_lon = lat[lat_m], lon[lon_m]

    for ti in range(2):
        sub_p = mslp_vals[ti][np.ix_(lat_m, lon_m)]
        ij = np.unravel_index(int(np.argmin(sub_p)), sub_p.shape)
        c_lat, c_lon = float(sub_lat[ij[0]]), float(sub_lon[ij[1]])
        dist_km = great_circle_distance_km(lat2d, lon2d, c_lat, c_lon)
        w = np.exp(-0.5 * (dist_km / float(sigma_km)) ** 2)
        for lv_t in [850, 700, 600, 500]:
            li = int(np.where(lev == lv_t)[0][0])
            q_vals[ti, li] = np.clip(q_vals[ti, li] * (1.0 + rel_scale * w), 1e-8, None).astype(np.float32)
    pert["specific_humidity"] = (("time", "level", "lat", "lon"), q_vals)
    return pert


def apply_shear_perturbation(init_ds, shear_increase_ms=5.0, taper_radius_km=1200.0):
    pert = init_ds.copy(deep=True)
    lat = pert.lat.values.astype(np.float64)
    lon = pert.lon.values.astype(np.float64)
    lev = pert.level.values.astype(np.float64)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    idx200 = int(np.where(lev == 200)[0][0])
    idx850 = int(np.where(lev == 850)[0][0])
    alpha_p = shear_vertical_profile(lev)[:, None, None]

    u_vals = pert["u_component_of_wind"].transpose("time", "level", "lat", "lon").values.copy()
    v_vals = pert["v_component_of_wind"].transpose("time", "level", "lat", "lon").values.copy()
    mslp_vals = pert["mean_sea_level_pressure"].transpose("time", "lat", "lon").values

    lat_m = (lat >= 12.0) & (lat <= 24.0)
    lon_m = (lon >= 114.0) & (lon <= 126.0)
    sub_lat, sub_lon = lat[lat_m], lon[lon_m]

    for ti in range(2):
        sub_p = mslp_vals[ti][np.ix_(lat_m, lon_m)]
        ij = np.unravel_index(int(np.argmin(sub_p)), sub_p.shape)
        c_lat, c_lon = float(sub_lat[ij[0]]), float(sub_lon[ij[1]])
        dist_km = great_circle_distance_km(lat2d, lon2d, c_lat, c_lon)
        du0, dv0, vws0 = annular_vws(
            u_vals[ti, idx200].astype(np.float64),
            v_vals[ti, idx200].astype(np.float64),
            u_vals[ti, idx850].astype(np.float64),
            v_vals[ti, idx850].astype(np.float64),
            lat2d,
            dist_km,
        )
        es_u, es_v = (du0 / vws0, dv0 / vws0) if vws0 > 1e-6 else (1.0, 0.0)
        w_sh = raised_cosine_plateau_window(dist_km, taper_radius_km=taper_radius_km, plateau_radius_km=800.0)
        ann_mask = (dist_km >= 200.0) & (dist_km <= 800.0)
        cos_w = np.clip(np.cos(np.deg2rad(lat2d[ann_mask])), 0.0, None)
        w_bar = float(np.sum(w_sh[ann_mask] * cos_w) / np.sum(cos_w))
        amp = float(shear_increase_ms) / w_bar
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
        shear_tag = f"shear{int(round(float(shear_increase_ms)))}"
        print(
            f"      [{shear_tag}] frame={ti} center=({c_lat:.2f}N,{c_lon:.2f}E) VWS: {vws0:.2f} -> {vws1:.2f} m/s",
            flush=True,
        )
    pert["u_component_of_wind"] = (("time", "level", "lat", "lon"), u_vals)
    pert["v_component_of_wind"] = (("time", "level", "lat", "lon"), v_vals)
    return pert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["wnc", "wn2", "wnc25"], default="wnc")
    parser.add_argument("--init-time", default="2024-09-03T00:00:00")
    parser.add_argument("--experiments", default="ctrl,dry20,shear5")
    parser.add_argument("--num-members", type=int, default=32)
    parser.add_argument("--lead-steps", type=int, default=20)
    parser.add_argument("--fgn-seed", type=int, default=20240911)
    parser.add_argument("--models-to-use", default="1,2,3,4")
    parser.add_argument("--precision", choices=["bf16", "fp32", "auto"], default="bf16")
    parser.add_argument("--tpu-block-size", type=int, default=1024)
    parser.add_argument("--tpu-block-kv", type=int, default=512)
    parser.add_argument("--out-dir", default="/content/formal_0p25_out")
    parser.add_argument("--drive-dir", default="")
    parser.add_argument("--save-era5-scs", action="store_true")
    parser.add_argument("--drop-raw-cyclone-vars", action="store_true")
    parser.add_argument("--storm-tag", default="yagi_2024")
    parser.add_argument("--region-tag", default="scs")
    parser.add_argument("--crop-lat-min", type=float, default=5.0)
    parser.add_argument("--crop-lat-max", type=float, default=35.0)
    parser.add_argument("--crop-lon-min", type=float, default=105.0)
    parser.add_argument("--crop-lon-max", type=float, default=135.0)
    parser.add_argument("--era5-start", default="")
    parser.add_argument("--era5-end", default="")
    parser.add_argument("--ibtracs-start", default="")
    parser.add_argument("--ibtracs-end", default="")
    args = parser.parse_args()

    crop_lat = slice(float(args.crop_lat_min), float(args.crop_lat_max))
    crop_lon = slice(float(args.crop_lon_min), float(args.crop_lon_max))

    os.makedirs(args.out_dir, exist_ok=True)
    if args.drive_dir:
        os.makedirs(args.drive_dir, exist_ok=True)

    def sync_artifact(src_path: str) -> None:
        if not os.path.exists(src_path):
            return
        h = hashlib.sha256()
        with open(src_path, "rb") as fh:
            for blk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(blk)
        digest = h.hexdigest()
        sz_bytes = os.path.getsize(src_path)
        manifest_path = os.path.join(args.out_dir, "manifest_sha256.json")
        manifest = {}
        if args.drive_dir:
            drive_manifest = os.path.join(args.drive_dir, "manifest_sha256.json")
            if os.path.exists(drive_manifest):
                try:
                    with open(drive_manifest, "r", encoding="utf-8") as dmf:
                        manifest.update(json.load(dmf))
                except Exception:
                    pass
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    manifest.update(json.load(mf))
            except Exception:
                pass
        fname = os.path.basename(src_path)
        manifest[fname] = {"bytes": sz_bytes, "mb": round(sz_bytes / (1024 ** 2), 2), "sha256": digest}
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2, ensure_ascii=False)
        print(f"[sha256] {fname}: {digest[:16]}... ({sz_bytes / (1024 ** 2):.2f} MB)", flush=True)
        if args.drive_dir:
            dst = os.path.join(args.drive_dir, fname)
            shutil.copy2(src_path, dst)
            shutil.copy2(manifest_path, os.path.join(args.drive_dir, "manifest_sha256.json"))
            print(f"[drive-sync] Copied {fname} -> {dst}", flush=True)
    init_t0_ts = pd.Timestamp(args.init_time).tz_localize(None)
    init_prev_ts = init_t0_ts - pd.Timedelta(hours=6)
    init_tag = init_t0_ts.strftime("%Y%m%dT%HZ")
    exp_list = [x.strip() for x in args.experiments.split(",") if x.strip()]
    model_ids = [int(x.strip()) for x in args.models_to_use.split(",") if x.strip()]

    if args.num_members % len(model_ids) != 0:
        raise ValueError(f"num_members ({args.num_members}) must be divisible by len(models_to_use) ({len(model_ids)}).")
    members_per_model = args.num_members // len(model_ids)

    backend = jax.default_backend()
    print(
        f"[init] model={args.model} | init={init_tag} | exps={exp_list} | M={args.num_members} "
        f"({len(model_ids)} ckpts x {members_per_model} seeds) | steps={args.lead_steps} | backend={backend}",
        flush=True,
    )

    client = storage.Client.create_anonymous_client()
    bucket = client.get_bucket("dm_graphcast")

    # 1. Load 0.25° template
    dataset_blobs = sorted([b.name for b in bucket.list_blobs(prefix="weathernext2/dataset/")])
    sample_blob = [b for b in dataset_blobs if "res-0.25" in b and b.endswith(".nc")][0]
    sample_local = "/tmp/sample_0p25.nc"
    if not os.path.exists(sample_local):
        bucket.blob(sample_blob).download_to_filename(sample_local + ".part")
        os.replace(sample_local + ".part", sample_local)
    ds_template = xr.load_dataset(sample_local, engine="h5netcdf")

    cfg_name = (
        "weathernext2/configs/WeatherNextCyclones"
        if args.model in ("wnc", "wnc25")
        else "weathernext2/configs/WeatherNext2"
    )
    config = fiddle_config_io.get_fiddle_config_by_name(cfg_name)
    transformer_kwargs = config.predictor_kwargs["noisy_function_kwargs"][
        "mesh_model_ctor"
    ].keywords["transformer_kwargs"]
    if backend == "gpu":
        transformer_kwargs["attention_type"] = "triblockdiag_mha"
    elif backend == "tpu":
        bsz_q = int(args.tpu_block_size)
        bsz_kv = int(args.tpu_block_kv)
        bsz_comp = min(bsz_kv, 256)
        transformer_kwargs.update({
            "block_q": bsz_q,
            "block_kv": bsz_kv,
            "block_kv_compute": bsz_comp,
            "block_q_dkv": bsz_q,
            "block_kv_dkv": bsz_kv,
            "block_kv_dkv_compute": bsz_comp,
        })
        # Pre-materialize shared 41216x41216 bool mask & memoize _make_splash_mha across 24 layers
        # (mathematically identical; reduces TPU tracing from >10 min to ~11.1 s on v6e-1).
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
        print(f"[tpu] Enabled Splash Attention mask cache (block_q={bsz_q}, block_kv={bsz_kv}, compute={bsz_comp})", flush=True)

    devs = jax.devices()
    dev_limit_gb = ((devs[0].memory_stats() or {}).get("bytes_limit", 0) / (1024 ** 3)) if devs else 0.0
    wrappers = list(config.predictor_wrappers[:-1])
    use_bf16 = args.precision == "bf16" or (
        args.precision == "auto"
        and ((backend == "gpu" and (dev_limit_gb == 0 or dev_limit_gb < 65.0))
             or (backend == "tpu" and (dev_limit_gb == 0 or dev_limit_gb < 35.0)))
    )
    if use_bf16:
        wrappers = [{"constructor": casting.Bfloat16Cast, "kwargs": {"enabled": True}}] + wrappers
        print(
            f"[precision] Enabled official Bfloat16Cast on {backend.upper()} "
            f"(mode={args.precision}, pool limit={dev_limit_gb:.2f} GiB)",
            flush=True,
        )

    config_inference = fgn.PredictorConfig(
        task=config.task,
        predictor_constructor=config.predictor_constructor,
        predictor_kwargs=config.predictor_kwargs,
        predictor_wrappers=wrappers,
    )

    @hk.transform
    def run_forward(inputs, targets_template, forcings):
        predictor = fgn.construct_predictor(config_inference)
        return predictor(inputs, targets_template=targets_template, forcings=forcings)

    # Compile once across all model1..4 checkpoints (avoids 4x 262s recompilation & constant bloat)
    run_apply_jitted = jax.jit(run_forward.apply)

    # 2. Fetch ARCO-ERA5 initial condition frames
    ds_era5 = xr.open_zarr(
        "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
        chunks=None,
        storage_options={"token": "anon"},
    )
    needed_vars = sorted([v for v in (set(config.task.input_variables) - STATIC_AND_CLOCK) if v in ds_era5.data_vars])
    era5_init = (
        ds_era5[needed_vars]
        .sel(time=[init_prev_ts.isoformat(), init_t0_ts.isoformat()], level=LEVELS)
        .load()
        .rename({"latitude": "lat", "longitude": "lon"})
        .sortby("lat")
    )
    era5_init = era5_init.assign_coords(
        lat=era5_init.lat.astype(np.float32),
        lon=era5_init.lon.astype(np.float32),
        level=era5_init.level.astype(np.int32),
    )

    if args.save_era5_scs:
        if args.era5_start and args.era5_end:
            era5_start_ts = pd.Timestamp(args.era5_start).tz_localize(None)
            era5_end_ts = pd.Timestamp(args.era5_end).tz_localize(None)
        elif args.storm_tag == "yagi_2024":
            era5_start_ts = pd.Timestamp("2024-09-02T00:00:00")
            era5_end_ts = pd.Timestamp("2024-09-08T18:00:00")
        else:
            era5_start_ts = init_t0_ts - pd.Timedelta(hours=12)
            era5_end_ts = init_t0_ts + pd.Timedelta(hours=args.lead_steps * 6 + 12)
        era5_span = f"{era5_start_ts.strftime('%Y%m%d')}_{era5_end_ts.strftime('%Y%m%d')}"
        era5_scs_out = os.path.join(
            args.out_dir,
            f"era5_{args.storm_tag.split('_')[0]}_{era5_span}_{args.region_tag}0p25.nc",
        )
        if not os.path.exists(era5_scs_out):
            verif_times = pd.date_range(era5_start_ts, era5_end_ts, freq="6h")
            extra_100m = ["100m_u_component_of_wind", "100m_v_component_of_wind"]
            era5_scs_vars = sorted(set(needed_vars) | {v for v in extra_100m if v in ds_era5.data_vars})
            era5_scs = (
                ds_era5[era5_scs_vars]
                .sel(
                    time=verif_times,
                    level=LEVELS,
                    latitude=slice(float(args.crop_lat_max), float(args.crop_lat_min)),
                    longitude=slice(float(args.crop_lon_min), float(args.crop_lon_max)),
                )
                .load()
                .rename({"latitude": "lat", "longitude": "lon"})
                .sortby("lat")
                .astype(np.float32)
            )
            enc_e = {v: {"zlib": True, "complevel": 4} for v in era5_scs.data_vars}
            era5_scs.to_netcdf(era5_scs_out, engine="netcdf4", encoding=enc_e)
            print(f"[era5] Saved 0.25° {args.region_tag} benchmark {era5_scs_out} (vars={len(era5_scs_vars)})", flush=True)
        sync_artifact(era5_scs_out)

    def build_rollout_ds(init_2f: xr.Dataset) -> xr.Dataset:
        total_T = 2 + args.lead_steps
        all_dt = pd.date_range(init_prev_ts, periods=total_T, freq="6h")
        td_ns = pd.timedelta_range("0h", periods=total_T, freq="6h").values.astype("timedelta64[ns]")
        lat = ds_template.lat.values.astype(np.float32)
        lon = ds_template.lon.values.astype(np.float32)
        lev = ds_template.level.values.astype(np.int32)
        data_vars = {}
        for sv in ["geopotential_at_surface", "land_sea_mask"]:
            if sv in config.task.input_variables:
                data_vars[sv] = (("lat", "lon"), ds_template[sv].values.astype(np.float32))
        all_vars = (set(config.task.input_variables) | set(config.task.target_variables)) - STATIC_AND_CLOCK
        for v in sorted(all_vars):
            is_in = v in config.task.input_variables
            if is_in and v in init_2f.data_vars and "level" in init_2f[v].dims:
                arr = np.full((1, total_T, len(lev), len(lat), len(lon)), np.nan, dtype=np.float32)
                arr[0, :2] = init_2f[v].transpose("time", "level", "lat", "lon").values.astype(np.float32)
                data_vars[v] = (("batch", "time", "level", "lat", "lon"), arr)
            elif is_in and v in init_2f.data_vars:
                arr = np.full((1, total_T, len(lat), len(lon)), np.nan, dtype=np.float32)
                arr[0, :2] = init_2f[v].transpose("time", "lat", "lon").values.astype(np.float32)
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

    # Share a single NaN targets_template & forcings across all experiments (saves ~8.4 GB RAM per extra exp)
    exp_inputs_only = {}
    shared_targets_template = None
    shared_forcings = None
    for exp_tag in exp_list:
        if exp_tag == "ctrl":
            ds_full = build_rollout_ds(era5_init)
        elif exp_tag == "dry20":
            ds_full = build_rollout_ds(apply_moisture_perturbation(era5_init))
        elif exp_tag == "shear5":
            ds_full = build_rollout_ds(apply_shear_perturbation(era5_init, shear_increase_ms=5.0))
        elif exp_tag == "shear10":
            ds_full = build_rollout_ds(apply_shear_perturbation(era5_init, shear_increase_ms=10.0))
        else:
            raise ValueError(f"Unsupported experiment tag: {exp_tag}")
        ev_in, ev_tgt, ev_forc = data_utils.extract_inputs_targets_forcings(
            ds_full,
            target_lead_times=slice("6h", f"{args.lead_steps * 6}h"),
            **dataclasses.asdict(config.task),
        )
        exp_inputs_only[exp_tag] = ev_in
        if shared_targets_template is None:
            shared_targets_template = ev_tgt
            shared_forcings = ev_forc
        else:
            del ev_tgt, ev_forc
        del ds_full
        gc.collect()
    del ds_template, era5_init
    gc.collect()

    # 3. Prepare IBTrACS & direct_tracker (both WeatherNext Cyclones and WeatherNext 2 output the 17 cyclone channels)
    init_np_dt = np.datetime64(init_t0_ts.to_pydatetime())
    ib_local = "/tmp/IBTrACS.last3years.v04r01.nc"
    if not os.path.exists(ib_local):
        urllib.request.urlretrieve(
            "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/netcdf/IBTrACS.last3years.v04r01.nc",
            ib_local + ".part",
        )
        os.replace(ib_local + ".part", ib_local)
    ds_ib = xr.open_dataset(ib_local, engine="h5netcdf").load()
    ds_ib["time"] = ds_ib["time"].dt.round("1s")
    all_storms_df, initial_storms_df = ibtracs_netcdf_to_csv.prepare_ibtracs_storms_dfs(
        ibtracs_ds=ds_ib,
        init_time=init_np_dt,
    )
    truth_csv = os.path.join(args.out_dir, f"ibtracs_{args.storm_tag}.csv")
    if args.ibtracs_start and args.ibtracs_end:
        ib_start = pd.Timestamp(args.ibtracs_start)
        ib_end = pd.Timestamp(args.ibtracs_end)
    elif args.storm_tag == "yagi_2024":
        ib_start = pd.Timestamp("2024-09-01")
        ib_end = pd.Timestamp("2024-09-09")
    else:
        ib_start = init_t0_ts - pd.Timedelta(days=2)
        ib_end = init_t0_ts + pd.Timedelta(days=7)
    if not os.path.exists(truth_csv):
        storm_df = all_storms_df[
            (all_storms_df[cyclone_constants.VALID_TIME] >= ib_start)
            & (all_storms_df[cyclone_constants.VALID_TIME] <= ib_end)
            & (all_storms_df[cyclone_constants.LAT].between(float(args.crop_lat_min), float(args.crop_lat_max)))
            & (all_storms_df[cyclone_constants.LON].between(float(args.crop_lon_min), float(args.crop_lon_max)))
        ].copy()
        storm_df.to_csv(truth_csv, index=False)
    sync_artifact(truth_csv)
    if initial_storms_df is not None and len(initial_storms_df) > 0:
        print(f"[ibtracs] Initial storms at {init_tag}: {len(initial_storms_df)} rows", flush=True)
        print(initial_storms_df.to_string(index=False), flush=True)
    else:
        print(f"[ibtracs] WARNING: no initial storms found at {init_tag}!", flush=True)
    t_cfg = direct_tracker_6h_v1_config.get_config()
    tracker = t_cfg.tracker_constructor(**t_cfg.tracker_kwargs)

    # 4. Outer loop over model1..4 checkpoints, inner streaming loop over members
    base_rng = jax.random.PRNGKey(args.fgn_seed)
    part_dir = os.path.join(args.out_dir, "parts")
    os.makedirs(part_dir, exist_ok=True)

    for slot_idx, model_num in enumerate(model_ids):
        m_start = slot_idx * members_per_model
        m_end = m_start + members_per_model
        member_indices = list(range(m_start, m_end))

        # Skip checkpoint loading if all requested experiments already have this part or final merged file saved
        pending_exps = [
            exp_tag
            for exp_tag in exp_list
            if not os.path.exists(
                os.path.join(part_dir, f"{args.model}_{exp_tag}_init{init_tag}_part{model_num}.nc")
            )
            and not os.path.exists(
                os.path.join(args.out_dir, f"{args.model}_{exp_tag}_init{init_tag}_ens{args.num_members}_{args.region_tag}.nc")
            )
        ]
        if not pending_exps:
            print(f"[skip] Model {model_num} parts already exist for {exp_list}.", flush=True)
            continue

        if args.model == "wnc":
            blob_path = f"weathernext2/params/WeatherNextCyclones_<2024_model{model_num}.npz"
            local_ckpt = f"/tmp/WeatherNextCyclones_lt2024_model{model_num}.npz"
        elif args.model == "wnc25":
            blob_path = f"weathernext2/params/WeatherNextCyclones_<2025_model{model_num}.npz"
            local_ckpt = f"/tmp/WeatherNextCyclones_lt2025_model{model_num}.npz"
        else:
            blob_path = f"weathernext2/params/WeatherNext2_<2025_model{model_num}.npz"
            local_ckpt = f"/tmp/WeatherNext2_lt2025_model{model_num}.npz"

        if not os.path.exists(local_ckpt):
            print(f"[ckpt] Downloading {os.path.basename(blob_path)}...", flush=True)
            bucket.blob(blob_path).download_to_filename(local_ckpt + ".part")
            os.replace(local_ckpt + ".part", local_ckpt)
        with open(local_ckpt, "rb") as f:
            ckpt = checkpoint.load(f, fgn.CheckPoint)
        params_dev = jax.device_put(ckpt.params)
        del ckpt
        gc.collect()

        use_pmap = backend != "tpu"

        def run_1dev(rng, inputs, targets_template, forcings, _p=params_dev):
            if hasattr(rng, "dims") and "sample" in rng.dims:
                rng_0 = xarray_jax.unwrap_data(rng.isel(sample=0, drop=True))
            else:
                rng_0 = rng[0] if getattr(rng, "ndim", 0) >= 2 else rng
            inp_0 = inputs.isel(sample=0, drop=True) if "sample" in inputs.dims else inputs
            tgt_0 = targets_template.isel(sample=0, drop=True) if "sample" in targets_template.dims else targets_template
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
                for chunk in rollout.chunked_prediction_generator_multiple_runs(
                    predictor_fn=run_1dev,
                    rngs=rng_m,
                    inputs=eval_in,
                    targets_template=shared_targets_template,
                    forcings=shared_forcings,
                    num_steps_per_chunk=1,
                    num_samples=1,
                    pmap_devices=jax.local_devices()[:1] if use_pmap else None,
                ):
                    # Immediately move each step off TPU/GPU HBM to host RAM to prevent 20-step accumulation
                    step_chunks.append(chunk.as_numpy())
                pred_m = xr.combine_by_coords(step_chunks)
                del step_chunks

                # Run direct_tracker before discarding global tensor
                if tracker is not None and initial_storms_df is not None and len(initial_storms_df) > 0:
                    d_trk = pred_m.isel(batch=0)
                    if "sample" in d_trk.dims:
                        d_trk = d_trk.sel(sample=0)
                    d_trk = tracker.preprocess_gridded_ds(d_trk)
                    d_trk = d_trk.expand_dims(forecast_datetime=[init_np_dt])
                    d_trk = d_trk.assign_coords(lead_time_secs=d_trk.time.astype("timedelta64[s]").astype(int))
                    d_trk = d_trk.assign_coords(date_time=d_trk.forecast_datetime.data + d_trk.time)
                    df_t = tracker(
                        gridded_ds=d_trk.as_numpy(),
                        initial_storms_df=initial_storms_df,
                        do_cyclogenesis=False,
                    )
                    df_t[cyclone_constants.LON] = df_t[cyclone_constants.LON] % 360
                    df_t["model"] = args.model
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
                crop_ds = crop_ds.sel(lat=crop_lat, lon=crop_lon)
                if args.drop_raw_cyclone_vars:
                    drop_c = [v for v in crop_ds.data_vars if v.startswith("cyclone_")]
                    if drop_c:
                        crop_ds = crop_ds.drop_vars(drop_c)
                crop_m = crop_ds.expand_dims(member=[int(m_idx)]).astype(np.float32).load()
                cropped_members.append(crop_m)
                del pred_m, crop_ds
                gc.collect()
                print(
                    f"  [{args.model}:{exp_tag}:m{model_num}] member {m_idx:02d}/{args.num_members - 1:02d} "
                    f"done in {time.time() - t_m:.1f}s",
                    flush=True,
                )

            ds_part = xr.concat(cropped_members, dim="member")
            enc_p = {v: {"zlib": True, "complevel": 4} for v in ds_part.data_vars}
            part_nc = os.path.join(part_dir, f"{args.model}_{exp_tag}_init{init_tag}_part{model_num}.nc")
            ds_part.to_netcdf(part_nc, engine="netcdf4", encoding=enc_p)
            if part_tracks:
                part_csv = os.path.join(part_dir, f"{args.model}_{exp_tag}_init{init_tag}_part{model_num}_tracks.csv")
                pd.concat(part_tracks, ignore_index=True).to_csv(part_csv, index=False)
            print(
                f"[part-saved] {os.path.basename(part_nc)} ({os.path.getsize(part_nc)/(1024**2):.1f} MB, "
                f"{time.time() - t_exp:.1f}s)",
                flush=True,
            )
            del ds_part, cropped_members
            gc.collect()

        del params_dev, run_1dev
        if os.path.exists(local_ckpt):
            os.remove(local_ckpt)
        gc.collect()

    # 5. Merge model1..4 parts into final 32-member dataset & tracks CSV
    for exp_tag in exp_list:
        final_nc = os.path.join(
            args.out_dir, f"{args.model}_{exp_tag}_init{init_tag}_ens{args.num_members}_{args.region_tag}.nc"
        )
        part_files = [
            os.path.join(part_dir, f"{args.model}_{exp_tag}_init{init_tag}_part{m_id}.nc")
            for m_id in model_ids
        ]
        if all(os.path.exists(p) for p in part_files) and not os.path.exists(final_nc):
            parts_ds = [xr.load_dataset(p, engine="netcdf4") for p in part_files]
            merged = xr.concat(parts_ds, dim="member").sortby("member")
            enc_m = {v: {"zlib": True, "complevel": 4} for v in merged.data_vars}
            merged.to_netcdf(final_nc, engine="netcdf4", encoding=enc_m)
            sz_mb = os.path.getsize(final_nc) / (1024 ** 2)
            print(f"[merged] {os.path.basename(final_nc)} ({sz_mb:.1f} MB)", flush=True)
            for ds_p in parts_ds:
                ds_p.close()
            if os.path.exists(final_nc) and os.path.getsize(final_nc) > 0:
                for p in part_files:
                    if os.path.exists(p):
                        os.remove(p)
        sync_artifact(final_nc)

        part_csvs = [
            os.path.join(part_dir, f"{args.model}_{exp_tag}_init{init_tag}_part{m_id}_tracks.csv")
            for m_id in model_ids
        ]
        final_csv = os.path.join(
            args.out_dir, f"{args.model}_{exp_tag}_init{init_tag}_ens{args.num_members}_tracks.csv"
        )
        if all(os.path.exists(c) for c in part_csvs):
            df_merged = pd.concat([pd.read_csv(c) for c in part_csvs], ignore_index=True)
            df_merged.to_csv(final_csv, index=False)
            print(f"[merged-tracks] {os.path.basename(final_csv)} ({len(df_merged)} rows)", flush=True)
        sync_artifact(final_csv)


if __name__ == "__main__":
    main()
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
        while not stop_evt.wait(15.0):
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
    # Forward CLI arguments directly to the inner worker script
    worker_args = sys.argv[1:]
    with open(SETUP_SH, "w", encoding="utf-8") as f:
        f.write(SETUP_SCRIPT)
    run_pipe(["bash", SETUP_SH], "setup-weathernext-venv")

    with open(WORKER_PATH, "w", encoding="utf-8") as f:
        f.write(WORKER_CODE)
    run_pipe(["/content/venv/bin/python", "-u", WORKER_PATH, *worker_args], "run-0p25-formal")
