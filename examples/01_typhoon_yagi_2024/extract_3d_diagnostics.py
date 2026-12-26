"""阶段 1–4 统一三维网格动力诊断、台风中心二维合成与近海风电场风险提取脚本。

本脚本同时兼容远端 Google Colab（挂载 Google Drive 目录 `/content/drive/MyDrive/WeatherNext_Yagi_0p25`）
与本地环境（`--data-dir data/`），逐个流式处理 ERA5 基准场与全部 8 组 0.25° 32 成员集合切片，
将 20 GB 一级三维网格数据提炼为可直接入库 `results/tables/` 的轻量化二级表与二维合成场：

输出文件（位于 `--out-dir`）：
1. `yagi_0p25_member_diagnostics.csv`
   - 全部 8 组 32 成员集合（+6h..+120h，并补充锚点 t=0h 的真实 ERA5/初值干预态）与 ERA5 基准场（28 时次）
   - 包含路径误差、诊断头极值/RMW/四象限风圈、底层 0.25° 网格极值、850/500 hPa 球面涡度与涡管拉伸/平流、
     200 hPa 高层辐散流出、200–850 hPa 环区垂直风切变、500/300/200–850 hPa 涡旋倾侧距离、
     中低层比湿、300–500 hPa 暖心异常、6h 核心降水以及基于 ERA5 SST 掩膜的精确海岸陆地占比。
2. `yagi_0p25_offshore_wind_sites.csv`
   - 海南文昌、广东徐闻、广东阳江三座近海风电场坐标处的四象限 34/50/64 kt 风圈覆盖判定、
     双线性插值 10 m 网格风速、原生 100 m 轮毂高度风速（`wn2_ctrl` 与 `era5`）及海面幂律外推对照值。
3. `yagi_0p25_composites_2d.npz`
   - 台风中心相对经纬网格（±6°, 0.25°）上的二维合成场（`wnc_ctrl` 锚点保留全 32 成员以支持任意分岔分组，
     其余干预与跨模型实验保留 32 成员均值，ERA5 保留同期实况）、0.25° 南海精确海陆掩膜以及
     `wn2_ctrl` / `era5` 100 m 峰值风速空间分布场。

用法示例：
  python3 scripts/local/extract_3d_diagnostics.py \
      --data-dir /content/drive/MyDrive/WeatherNext_Yagi_0p25 \
      --out-dir /content/analysis_out \
      --stage-local-tmp /content/tmp_nc
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wn_runtime.constants import KT_TO_MS
from wn_runtime.diagnostics import (
    annular_wind_shear_vector,
    area_weighted_mean_in_annulus,
    azimuthal_wind_components,
    bilinear_sample_grid,
    great_circle_distance_km,
    horizontal_divergence_spherical,
    relative_vorticity_spherical,
    site_in_quadrant_wind_radius,
    storm_relative_patch,
    vortex_tilt_distance_km,
    vorticity_stretching_term,
)
from wn_runtime.interventions import (
    apply_moisture_perturbation_arrays,
    apply_vertical_wind_shear_perturbation_arrays,
)

YAGI_TRACK_ID = "2024244N09137"

ENSEMBLE_SPECS: list[dict[str, str]] = [
    {
        "dataset": "wnc_ctrl_0902T12Z",
        "model": "wnc",
        "experiment": "ctrl",
        "init_time": "2024-09-02T12:00:00",
        "nc_file": "wnc_ctrl_init20240902T12Z_ens32_scs.nc",
        "csv_file": "wnc_ctrl_init20240902T12Z_ens32_tracks.csv",
    },
    {
        "dataset": "wnc_ctrl_0903T00Z",
        "model": "wnc",
        "experiment": "ctrl",
        "init_time": "2024-09-03T00:00:00",
        "nc_file": "wnc_ctrl_init20240903T00Z_ens32_scs.nc",
        "csv_file": "wnc_ctrl_init20240903T00Z_ens32_tracks.csv",
    },
    {
        "dataset": "wnc_ctrl_0903T12Z",
        "model": "wnc",
        "experiment": "ctrl",
        "init_time": "2024-09-03T12:00:00",
        "nc_file": "wnc_ctrl_init20240903T12Z_ens32_scs.nc",
        "csv_file": "wnc_ctrl_init20240903T12Z_ens32_tracks.csv",
    },
    {
        "dataset": "wnc_dry20_0903T00Z",
        "model": "wnc",
        "experiment": "dry20",
        "init_time": "2024-09-03T00:00:00",
        "nc_file": "wnc_dry20_init20240903T00Z_ens32_scs.nc",
        "csv_file": "wnc_dry20_init20240903T00Z_ens32_tracks.csv",
    },
    {
        "dataset": "wnc_shear5_0903T00Z",
        "model": "wnc",
        "experiment": "shear5",
        "init_time": "2024-09-03T00:00:00",
        "nc_file": "wnc_shear5_init20240903T00Z_ens32_scs.nc",
        "csv_file": "wnc_shear5_init20240903T00Z_ens32_tracks.csv",
    },
    {
        "dataset": "wnc_shear10_0903T00Z",
        "model": "wnc",
        "experiment": "shear10",
        "init_time": "2024-09-03T00:00:00",
        "nc_file": "wnc_shear10_init20240903T00Z_ens32_scs.nc",
        "csv_file": "wnc_shear10_init20240903T00Z_ens32_tracks.csv",
    },
    {
        "dataset": "wnc25_ctrl_0903T00Z",
        "model": "wnc25",
        "experiment": "ctrl",
        "init_time": "2024-09-03T00:00:00",
        "nc_file": "wnc25_ctrl_init20240903T00Z_ens32_scs.nc",
        "csv_file": "wnc25_ctrl_init20240903T00Z_ens32_tracks.csv",
    },
    {
        "dataset": "wn2_ctrl_0903T00Z",
        "model": "wn2",
        "experiment": "ctrl",
        "init_time": "2024-09-03T00:00:00",
        "nc_file": "wn2_ctrl_init20240903T00Z_ens32_scs.nc",
        "csv_file": "wn2_ctrl_init20240903T00Z_ens32_tracks.csv",
    },
]

COMP_LEADS_ANCHOR = [12, 18, 24, 36, 48]


def _open_nc(path: str) -> xr.Dataset:
    for engine in ("h5netcdf", "netcdf4", None):
        try:
            return xr.open_dataset(path, engine=engine) if engine else xr.open_dataset(path)
        except Exception:
            continue
    raise RuntimeError(f"Failed to open NetCDF dataset: {path}")


def _load_sites(config_path: Path) -> list[dict[str, Any]]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sites = []
    for sid, info in cfg["offshore_wind_sites"].items():
        sites.append(
            {
                "site_id": sid,
                "label": info["label"],
                "lat": float(info["lat"]),
                "lon": float(info["lon"]),
                "cut_out_ms": float(info["cut_out_wind_ms"]),
                "extreme_ms": float(info["extreme_design_wind_ms"]),
            }
        )
    return sites


def _safe_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
        return float(val)
    except Exception:
        return float("nan")


def _compute_snapshot_diagnostics(
    ref_lat: float,
    ref_lon: float,
    lat: np.ndarray,
    lon: np.ndarray,
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    cos_lat2d: np.ndarray,
    land_mask: np.ndarray,
    land_lats: np.ndarray,
    land_lons: np.ndarray,
    mslp_2d: np.ndarray,
    u10_2d: np.ndarray,
    v10_2d: np.ndarray,
    u100_2d: np.ndarray | None,
    v100_2d: np.ndarray | None,
    u_lev: dict[int, np.ndarray],
    v_lev: dict[int, np.ndarray],
    w500_2d: np.ndarray,
    q_mid_2d: np.ndarray,
    t_warm_2d: np.ndarray,
    precip_2d: np.ndarray | None,
    sst_2d: np.ndarray | None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """对单时次单成员三维快照计算全部球面动力与结构诊断指标，并返回中间二维物理场供合成使用。"""
    # 若台风登陆后期西移移出 0.25° 南海裁剪域（5-35°N, 105-135°E），保留追踪器字段并将三维网格诊断置 NaN
    in_domain = (
        np.isfinite(ref_lat)
        and np.isfinite(ref_lon)
        and (lat[0] + 0.25 <= ref_lat <= lat[-1] - 0.25)
        and (lon[0] + 0.25 <= ref_lon <= lon[-1] - 0.25)
    )
    if not in_domain:
        nan = float("nan")
        # 西出 105°E 且位于 18°N 以北属于中南半岛/云南内陆
        inland_west = bool(np.isfinite(ref_lon) and ref_lon < lon[0] + 0.25 and ref_lat >= 18.0)
        empty_metrics = {
            "grid_center_lat": nan,
            "grid_center_lon": nan,
            "grid_mslp_hpa": nan,
            "grid_vmax_10m_ms": nan,
            "grid_vmax_100m_ms": nan,
            "grid_vmax_850_ms": nan,
            "grid_vt_max_850_ms": nan,
            "grid_rmw_850_km": nan,
            "core_zeta850_1e4s1": nan,
            "core_max_zeta850_1e4s1": nan,
            "core_div850_1e5s1": nan,
            "core_stretch850_1e9s2": nan,
            "core_adv_eta850_1e9s2": nan,
            "core_vr850_inflow_ms": nan,
            "core_zeta500_1e4s1": nan,
            "core_stretch500_1e9s2": nan,
            "core_omega500_pas": nan,
            "core_div200_300km_1e5s1": nan,
            "core_div200_500km_1e5s1": nan,
            "core_max_zeta500_1e4s1": nan,
            "core_max_zeta300_1e4s1": nan,
            "core_max_zeta200_1e4s1": nan,
            "env_vws_u_ms": nan,
            "env_vws_v_ms": nan,
            "env_vws_mag_ms": nan,
            "tilt_500_850_km": nan,
            "tilt_300_850_km": nan,
            "tilt_200_850_km": nan,
            "tilt_500_lat": nan,
            "tilt_500_lon": nan,
            "tilt_850_lat": nan,
            "tilt_850_lon": nan,
            "core_q_200km_gkg": nan,
            "core_q_350km_gkg": nan,
            "warm_core_300_500_k": nan,
            "core_precip_6hr_mm": nan,
            "core_max_precip_6hr_mm": nan,
            "core_sst_c": nan,
            "center_on_land": 1.0 if inland_west else nan,
            "core_land_frac_150km": 1.0 if inland_west else nan,
            "dist_to_land_km": 0.0 if inland_west else nan,
        }
        return empty_metrics, {}

    dist_ref = great_circle_distance_km(lat2d, lon2d, ref_lat, ref_lon)

    # 1. 在参考中心 250 km 内定位底层网格海平面最低气压与极值风速
    mslp_hpa = mslp_2d.astype(np.float64)
    if np.nanmax(mslp_hpa) > 2000.0:
        mslp_hpa = mslp_hpa / 100.0
    search_250 = dist_ref <= 250.0
    if np.any(search_250):
        masked_p = np.where(search_250, mslp_hpa, np.inf)
        p_idx = np.unravel_index(int(np.argmin(masked_p)), mslp_hpa.shape)
        grid_pmin_hpa = float(mslp_hpa[p_idx])
        grid_c_lat = float(lat2d[p_idx])
        grid_c_lon = float(lon2d[p_idx])
    else:
        grid_pmin_hpa = float("nan")
        grid_c_lat = ref_lat
        grid_c_lon = ref_lon

    spd10 = np.hypot(u10_2d.astype(np.float64), v10_2d.astype(np.float64))
    grid_vmax_10m = float(np.nanmax(spd10[search_250])) if np.any(search_250) else float("nan")

    if u100_2d is not None and v100_2d is not None:
        spd100 = np.hypot(u100_2d.astype(np.float64), v100_2d.astype(np.float64))
        grid_vmax_100m = float(np.nanmax(spd100[search_250])) if np.any(search_250) else float("nan")
    else:
        grid_vmax_100m = float("nan")

    u850 = u_lev[850].astype(np.float64)
    v850 = v_lev[850].astype(np.float64)
    spd850 = np.hypot(u850, v850)
    grid_vmax_850 = float(np.nanmax(spd850[search_250])) if np.any(search_250) else float("nan")

    vt850, vr850, dist_c = azimuthal_wind_components(u850, v850, lat, lon, ref_lat, ref_lon)
    if np.any(search_250):
        vt_masked = np.where(search_250, vt850, -np.inf)
        vt_idx = np.unravel_index(int(np.argmax(vt_masked)), vt850.shape)
        grid_vt_max_850 = float(vt850[vt_idx])
        grid_rmw_850_km = float(dist_c[vt_idx])
    else:
        grid_vt_max_850 = float("nan")
        grid_rmw_850_km = float("nan")

    # 2. 850 hPa / 500 hPa / 300 hPa / 200 hPa 球面涡度收支与高层辐散
    vb850 = vorticity_stretching_term(u850, v850, lat, lon)
    vb500 = vorticity_stretching_term(
        u_lev[500].astype(np.float64), v_lev[500].astype(np.float64), lat, lon
    )
    zeta300 = relative_vorticity_spherical(
        u_lev[300].astype(np.float64), v_lev[300].astype(np.float64), lat, lon
    )
    u200 = u_lev[200].astype(np.float64)
    v200 = v_lev[200].astype(np.float64)
    zeta200 = relative_vorticity_spherical(u200, v200, lat, lon)
    div200 = horizontal_divergence_spherical(u200, v200, lat, lon)

    def _wmean(arr_2d: np.ndarray, r_out: float, r_in: float = 0.0) -> float:
        m = (dist_ref >= r_in) & (dist_ref <= r_out) & np.isfinite(arr_2d)
        if not np.any(m):
            return float("nan")
        w = cos_lat2d[m]
        ws = float(np.sum(w))
        return float(np.sum(arr_2d[m] * w) / ws) if ws > 0.0 else float("nan")

    core_200 = dist_ref <= 200.0
    core_zeta850 = _wmean(vb850["zeta"], 200.0) * 1e4
    core_max_zeta850 = float(np.nanmax(vb850["zeta"][core_200])) * 1e4 if np.any(core_200) else float("nan")
    core_div850 = _wmean(vb850["div"], 200.0) * 1e5
    core_stretch850 = _wmean(vb850["stretching"], 200.0) * 1e9
    core_adv_eta850 = _wmean(vb850["horiz_advection"], 200.0) * 1e9
    core_vr850_inflow = _wmean(vr850, 200.0, 50.0)

    core_zeta500 = _wmean(vb500["zeta"], 200.0) * 1e4
    core_stretch500 = _wmean(vb500["stretching"], 200.0) * 1e9
    core_omega500 = _wmean(w500_2d.astype(np.float64), 200.0)

    core_div200_300 = _wmean(div200, 300.0) * 1e5
    core_div200_500 = _wmean(div200, 500.0) * 1e5
    core_max_zeta500 = float(np.nanmax(vb500["zeta"][search_250])) * 1e4 if np.any(search_250) else float("nan")
    core_max_zeta300 = float(np.nanmax(zeta300[search_250])) * 1e4 if np.any(search_250) else float("nan")
    core_max_zeta200 = float(np.nanmax(zeta200[search_250])) * 1e4 if np.any(search_250) else float("nan")

    # 3. 环境深层垂直风切变 (200-850 hPa, 200-800 km 环区)
    try:
        du_env, dv_env, vws_mag = annular_wind_shear_vector(
            u200, v200, u850, v850, lat, lon, ref_lat, ref_lon, annulus_km=(200.0, 800.0), cos_lat_weighted=True
        )
    except ValueError:
        du_env, dv_env, vws_mag = float("nan"), float("nan"), float("nan")

    # 4. 高低层涡旋垂直对齐度（500-850、300-850 与 200-850 hPa 质心水平偏移）
    nan_tilt = {"tilt_km": float("nan"), "upper_lat": float("nan"), "upper_lon": float("nan"), "lower_lat": float("nan"), "lower_lon": float("nan")}
    try:
        t500 = vortex_tilt_distance_km(vb500["zeta"], vb850["zeta"], lat, lon, ref_lat, ref_lon)
    except ValueError:
        t500 = nan_tilt
    try:
        t300 = vortex_tilt_distance_km(zeta300, vb850["zeta"], lat, lon, ref_lat, ref_lon)
    except ValueError:
        t300 = nan_tilt
    try:
        t200 = vortex_tilt_distance_km(zeta200, vb850["zeta"], lat, lon, ref_lat, ref_lon)
    except ValueError:
        t200 = nan_tilt

    # 5. 中低层水汽（850-500 hPa 比湿 g/kg）与暖心异常（300-500 hPa 内核减 500-800 km 环境）
    q_gkg = q_mid_2d.astype(np.float64) * 1000.0
    core_q_200 = _wmean(q_gkg, 200.0)
    core_q_350 = _wmean(q_gkg, 350.0)

    t_in = _wmean(t_warm_2d.astype(np.float64), 150.0)
    t_env = _wmean(t_warm_2d.astype(np.float64), 800.0, 500.0)
    warm_core_k = t_in - t_env

    # 6. 核心降水与海表温度
    if precip_2d is not None:
        pr = precip_2d.astype(np.float64)
        # WeatherNext/ERA5 total_precipitation_6hr 单位为 m，转换为 mm
        pr_mm = pr * 1000.0
        core_precip_mm = _wmean(pr_mm, 200.0)
        core_max_precip_mm = float(np.nanmax(pr_mm[core_200])) if np.any(core_200) else float("nan")
    else:
        core_precip_mm = float("nan")
        core_max_precip_mm = float("nan")

    if sst_2d is not None:
        sst_c = sst_2d.astype(np.float64)
        if np.nanmax(sst_c) > 150.0:
            sst_c = sst_c - 273.15
        core_sst_c = _wmean(sst_c, 200.0)
    else:
        core_sst_c = float("nan")

    # 7. 精确 0.25° 海岸陆地占比与距陆距离（基于 ERA5 SST NaN 掩膜）
    nearest_i = int(np.argmin(np.abs(lat - ref_lat)))
    nearest_j = int(np.argmin(np.abs(lon - ref_lon)))
    center_on_land = float(1.0 if land_mask[nearest_i, nearest_j] else 0.0)
    mask_150 = dist_ref <= 150.0
    core_land_frac_150 = float(np.mean(land_mask[mask_150])) if np.any(mask_150) else float("nan")
    if land_lats.size > 0:
        dist_to_land_km = float(np.min(great_circle_distance_km(land_lats, land_lons, ref_lat, ref_lon)))
    else:
        dist_to_land_km = float("nan")

    metrics = {
        "grid_center_lat": grid_c_lat,
        "grid_center_lon": grid_c_lon,
        "grid_mslp_hpa": grid_pmin_hpa,
        "grid_vmax_10m_ms": grid_vmax_10m,
        "grid_vmax_100m_ms": grid_vmax_100m,
        "grid_vmax_850_ms": grid_vmax_850,
        "grid_vt_max_850_ms": grid_vt_max_850,
        "grid_rmw_850_km": grid_rmw_850_km,
        "core_zeta850_1e4s1": core_zeta850,
        "core_max_zeta850_1e4s1": core_max_zeta850,
        "core_div850_1e5s1": core_div850,
        "core_stretch850_1e9s2": core_stretch850,
        "core_adv_eta850_1e9s2": core_adv_eta850,
        "core_vr850_inflow_ms": core_vr850_inflow,
        "core_zeta500_1e4s1": core_zeta500,
        "core_stretch500_1e9s2": core_stretch500,
        "core_omega500_pas": core_omega500,
        "core_div200_300km_1e5s1": core_div200_300,
        "core_div200_500km_1e5s1": core_div200_500,
        "core_max_zeta500_1e4s1": core_max_zeta500,
        "core_max_zeta300_1e4s1": core_max_zeta300,
        "core_max_zeta200_1e4s1": core_max_zeta200,
        "env_vws_u_ms": du_env,
        "env_vws_v_ms": dv_env,
        "env_vws_mag_ms": vws_mag,
        "tilt_500_850_km": t500["tilt_km"],
        "tilt_300_850_km": t300["tilt_km"],
        "tilt_200_850_km": t200["tilt_km"],
        "tilt_500_lat": t500["upper_lat"],
        "tilt_500_lon": t500["upper_lon"],
        "tilt_850_lat": t500["lower_lat"],
        "tilt_850_lon": t500["lower_lon"],
        "core_q_200km_gkg": core_q_200,
        "core_q_350km_gkg": core_q_350,
        "warm_core_300_500_k": warm_core_k,
        "core_precip_6hr_mm": core_precip_mm,
        "core_max_precip_6hr_mm": core_max_precip_mm,
        "core_sst_c": core_sst_c,
        "center_on_land": center_on_land,
        "core_land_frac_150km": core_land_frac_150,
        "dist_to_land_km": dist_to_land_km,
    }
    fields_2d = {
        "zeta850": vb850["zeta"] * 1e4,
        "stretch850": vb850["stretching"] * 1e9,
        "div200": div200 * 1e5,
        "q_mid": q_gkg,
        "u850": u850,
        "v850": v850,
        "mslp": mslp_hpa,
        "spd10": spd10,
    }
    return metrics, fields_2d


def _sample_sites_for_snapshot(
    sites: list[dict[str, Any]],
    dataset_name: str,
    model: str,
    experiment: str,
    init_time: str,
    member: int,
    lead_hours: int,
    valid_time_str: str,
    lat: np.ndarray,
    lon: np.ndarray,
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    spd10_2d: np.ndarray,
    spd100_2d: np.ndarray | None,
    trk_row: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows = []
    # 海面中性大气近似风廓线指数 alpha = 0.11 仅作 10m->100m 辅助灵敏度对照
    pow_scale = (100.0 / 10.0) ** 0.11

    for s in sites:
        slat, slon = s["lat"], s["lon"]
        v10_bilin = bilinear_sample_grid(spd10_2d, lat, lon, slat, slon)
        d_site = great_circle_distance_km(lat2d, lon2d, slat, slon)
        near25 = d_site <= 30.0
        v10_max25 = float(np.nanmax(spd10_2d[near25])) if np.any(near25) else v10_bilin

        if spd100_2d is not None:
            v100_bilin = bilinear_sample_grid(spd100_2d, lat, lon, slat, slon)
            v100_max25 = float(np.nanmax(spd100_2d[near25])) if np.any(near25) else v100_bilin
        else:
            v100_bilin = float("nan")
            v100_max25 = float("nan")

        if trk_row is not None:
            c_lat = _safe_float(trk_row["lat"])
            c_lon = _safe_float(trk_row["lon"])
            r34_chk = site_in_quadrant_wind_radius(
                slat, slon, c_lat, c_lon,
                _safe_float(trk_row.get("radius_34_knot_winds_ne_km")),
                _safe_float(trk_row.get("radius_34_knot_winds_se_km")),
                _safe_float(trk_row.get("radius_34_knot_winds_sw_km")),
                _safe_float(trk_row.get("radius_34_knot_winds_nw_km")),
            )
            r50_chk = site_in_quadrant_wind_radius(
                slat, slon, c_lat, c_lon,
                _safe_float(trk_row.get("radius_50_knot_winds_ne_km")),
                _safe_float(trk_row.get("radius_50_knot_winds_se_km")),
                _safe_float(trk_row.get("radius_50_knot_winds_sw_km")),
                _safe_float(trk_row.get("radius_50_knot_winds_nw_km")),
            )
            r64_chk = site_in_quadrant_wind_radius(
                slat, slon, c_lat, c_lon,
                _safe_float(trk_row.get("radius_64_knot_winds_ne_km")),
                _safe_float(trk_row.get("radius_64_knot_winds_se_km")),
                _safe_float(trk_row.get("radius_64_knot_winds_sw_km")),
                _safe_float(trk_row.get("radius_64_knot_winds_nw_km")),
            )
            dist_c = r50_chk["distance_km"]
            quad = r50_chk["quadrant"]
            r34_q = r34_chk["quadrant_radius_km"]
            r50_q = r50_chk["quadrant_radius_km"]
            r64_q = r64_chk["quadrant_radius_km"]
            in_r34 = int(r34_chk["covered"])
            in_r50 = int(r50_chk["covered"])
            in_r64 = int(r64_chk["covered"])
            head_vmax_ms = _safe_float(trk_row.get("maximum_sustained_wind_speed_knots")) * KT_TO_MS
        else:
            dist_c = float("nan")
            quad = ""
            r34_q = 0.0
            r50_q = 0.0
            r64_q = 0.0
            in_r34 = 0
            in_r50 = 0
            in_r64 = 0
            head_vmax_ms = float("nan")

        rows.append(
            {
                "dataset": dataset_name,
                "model": model,
                "experiment": experiment,
                "init_time": init_time,
                "member": int(member),
                "lead_hours": int(lead_hours),
                "valid_time": valid_time_str,
                "site_id": s["site_id"],
                "dist_to_center_km": round(dist_c, 2) if np.isfinite(dist_c) else np.nan,
                "quadrant": quad,
                "r34_quad_km": round(r34_q, 2),
                "r50_quad_km": round(r50_q, 2),
                "r64_quad_km": round(r64_q, 2),
                "in_r34": in_r34,
                "in_r50": in_r50,
                "in_r64": in_r64,
                "head_vmax_ms": round(head_vmax_ms, 3) if np.isfinite(head_vmax_ms) else np.nan,
                "grid_v10m_ms": round(v10_bilin, 3) if np.isfinite(v10_bilin) else np.nan,
                "grid_v10m_max30km_ms": round(v10_max25, 3) if np.isfinite(v10_max25) else np.nan,
                "grid_v100m_ms": round(v100_bilin, 3) if np.isfinite(v100_bilin) else np.nan,
                "grid_v100m_max30km_ms": round(v100_max25, 3) if np.isfinite(v100_max25) else np.nan,
                "grid_v100m_powerlaw_ms": round(v10_bilin * pow_scale, 3) if np.isfinite(v10_bilin) else np.nan,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Stage 1-4 3D diagnostics and offshore wind risk tables.")
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "data"),
        help="Directory containing .nc and track .csv files.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(EXAMPLE_DIR / "results" / "tables"),
        help="Output directory for secondary CSVs and 2D composites.",
    )
    parser.add_argument(
        "--config",
        default=str(EXAMPLE_DIR / "config.yaml"),
        help="Experiment YAML configuration path.",
    )
    parser.add_argument(
        "--stage-local-tmp",
        default="",
        help="Optional local fast SSD directory to copy each 2.5 GB .nc before reading (recommended on Drive FUSE).",
    )
    args = parser.parse_args()

    t_global = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.stage_local_tmp:
        os.makedirs(args.stage_local_tmp, exist_ok=True)

    sites = _load_sites(Path(args.config))

    # 1. Load IBTrACS truth for Typhoon Yagi
    ib_path = os.path.join(args.data_dir, "ibtracs_yagi_2024.csv")
    df_ib = pd.read_csv(ib_path)
    df_ib = df_ib[df_ib["track_id"] == YAGI_TRACK_ID].copy()
    df_ib["valid_dt"] = pd.to_datetime(df_ib["valid_time"])
    df_ib = df_ib.sort_values("valid_dt").reset_index(drop=True)
    ib_by_time: dict[pd.Timestamp, dict[str, Any]] = {
        pd.Timestamp(r["valid_dt"]): r.to_dict() for _, r in df_ib.iterrows()
    }
    print(f"[ibtracs] Loaded {len(df_ib)} Yagi records ({df_ib['valid_dt'].min()} .. {df_ib['valid_dt'].max()})", flush=True)

    # 2. Load ERA5 0.25° SCS benchmark & build exact 0.25° land mask from SST NaN mask
    era5_src = os.path.join(args.data_dir, "era5_yagi_20240902_20240908_scs0p25.nc")
    ds_era5 = _open_nc(era5_src).load()
    lat = ds_era5["lat"].values.astype(np.float64)
    lon = ds_era5["lon"].values.astype(np.float64)
    levels_all = ds_era5["level"].values.astype(np.int32)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    cos_lat2d = np.clip(np.cos(np.deg2rad(lat2d)), 0.0, None)

    sst0 = ds_era5["sea_surface_temperature"].isel(time=0).values
    land_mask = ~np.isfinite(sst0)
    land_lats = lat2d[land_mask]
    land_lons = lon2d[land_mask]
    print(
        f"[era5] Loaded 0.25° SCS benchmark: shape=({ds_era5.sizes['time']}, {len(levels_all)}, {len(lat)}, {len(lon)}), "
        f"land_frac={land_mask.mean():.3f}",
        flush=True,
    )

    diag_rows: list[dict[str, Any]] = []
    site_rows: list[dict[str, Any]] = []
    comp_store: dict[str, np.ndarray] = {
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "land_mask": land_mask.astype(np.uint8),
        "comp_leads_anchor": np.array(COMP_LEADS_ANCHOR, dtype=np.int32),
    }

    # 2a. Process ERA5 across all valid times matching IBTrACS
    anchor_dt = pd.Timestamp("2024-09-03T00:00:00")
    era5_spd100_stack = []
    era5_comp_times = {anchor_dt + pd.Timedelta(hours=lh): lh for lh in COMP_LEADS_ANCHOR}
    era5_comp_fields: dict[str, list[np.ndarray]] = {
        k: [np.full((49, 49), np.nan, dtype=np.float32) for _ in COMP_LEADS_ANCHOR]
        for k in ("zeta850", "stretch850", "div200", "q_mid", "u850", "v850", "mslp", "spd10")
    }

    for ti, vt_np in enumerate(ds_era5["time"].values):
        vt = pd.Timestamp(vt_np)
        ib_r = ib_by_time.get(vt)
        spd100_e = np.hypot(
            ds_era5["100m_u_component_of_wind"].isel(time=ti).values.astype(np.float64),
            ds_era5["100m_v_component_of_wind"].isel(time=ti).values.astype(np.float64),
        )
        era5_spd100_stack.append(spd100_e)
        spd10_e = np.hypot(
            ds_era5["10m_u_component_of_wind"].isel(time=ti).values.astype(np.float64),
            ds_era5["10m_v_component_of_wind"].isel(time=ti).values.astype(np.float64),
        )
        lead_from_anchor = int(round((vt - anchor_dt).total_seconds() / 3600.0))

        # Offshore site sampling for ERA5 + IBTrACS
        site_rows.extend(
            _sample_sites_for_snapshot(
                sites=sites,
                dataset_name="era5_ibtracs_truth",
                model="era5",
                experiment="truth",
                init_time="2024-09-03T00:00:00",
                member=-1,
                lead_hours=lead_from_anchor,
                valid_time_str=vt.strftime("%Y-%m-%d %H:%M:%S"),
                lat=lat,
                lon=lon,
                lat2d=lat2d,
                lon2d=lon2d,
                spd10_2d=spd10_e,
                spd100_2d=spd100_e,
                trk_row=ib_r,
            )
        )

        if ib_r is None:
            continue

        ref_lat = float(ib_r["lat"])
        ref_lon = float(ib_r["lon"])
        u_lev = {
            lv: ds_era5["u_component_of_wind"].isel(time=ti).sel(level=lv).values
            for lv in (850, 500, 300, 200)
        }
        v_lev = {
            lv: ds_era5["v_component_of_wind"].isel(time=ti).sel(level=lv).values
            for lv in (850, 500, 300, 200)
        }
        q_mid = ds_era5["specific_humidity"].isel(time=ti).sel(level=[850, 700, 600, 500]).mean(dim="level").values
        t_warm = ds_era5["temperature"].isel(time=ti).sel(level=[500, 400, 300]).mean(dim="level").values
        w500 = ds_era5["vertical_velocity"].isel(time=ti).sel(level=500).values
        metrics, f2d = _compute_snapshot_diagnostics(
            ref_lat=ref_lat,
            ref_lon=ref_lon,
            lat=lat,
            lon=lon,
            lat2d=lat2d,
            lon2d=lon2d,
            cos_lat2d=cos_lat2d,
            land_mask=land_mask,
            land_lats=land_lats,
            land_lons=land_lons,
            mslp_2d=ds_era5["mean_sea_level_pressure"].isel(time=ti).values,
            u10_2d=ds_era5["10m_u_component_of_wind"].isel(time=ti).values,
            v10_2d=ds_era5["10m_v_component_of_wind"].isel(time=ti).values,
            u100_2d=ds_era5["100m_u_component_of_wind"].isel(time=ti).values,
            v100_2d=ds_era5["100m_v_component_of_wind"].isel(time=ti).values,
            u_lev=u_lev,
            v_lev=v_lev,
            w500_2d=w500,
            q_mid_2d=q_mid,
            t_warm_2d=t_warm,
            precip_2d=None,
            sst_2d=ds_era5["sea_surface_temperature"].isel(time=ti).values,
        )
        ib_vmax_kt = _safe_float(ib_r.get("maximum_sustained_wind_speed_knots"))
        row = {
            "dataset": "era5_truth",
            "model": "era5",
            "experiment": "truth",
            "init_time": "2024-09-03T00:00:00",
            "member": -1,
            "model_slot": -1,
            "lead_hours": lead_from_anchor,
            "valid_time": vt.strftime("%Y-%m-%d %H:%M:%S"),
            "lat": ref_lat,
            "lon": ref_lon,
            "ib_lat": ref_lat,
            "ib_lon": ref_lon,
            "track_err_km": 0.0,
            "ib_vmax_kt": ib_vmax_kt,
            "ib_vmax_ms": ib_vmax_kt * KT_TO_MS,
            "ib_pmin_hpa": _safe_float(ib_r.get("minimum_sea_level_pressure_hpa")),
            "ib_rmw_km": _safe_float(ib_r.get("radius_of_maximum_winds_km")),
            "head_vmax_kt": ib_vmax_kt,
            "head_vmax_ms": ib_vmax_kt * KT_TO_MS,
            "head_pmin_hpa": _safe_float(ib_r.get("minimum_sea_level_pressure_hpa")),
            "head_rmw_km": _safe_float(ib_r.get("radius_of_maximum_winds_km")),
        }
        row.update(metrics)
        diag_rows.append(row)

        if vt in era5_comp_times:
            c_idx = COMP_LEADS_ANCHOR.index(era5_comp_times[vt])
            for fk, arr2d in f2d.items():
                patch, rel_lat, rel_lon = storm_relative_patch(
                    arr2d, lat, lon, ref_lat, ref_lon, half_width_deg=6.0, step_deg=0.25
                )
                era5_comp_fields[fk][c_idx] = patch.astype(np.float32)
                comp_store["rel_lat"] = rel_lat.astype(np.float32)
                comp_store["rel_lon"] = rel_lon.astype(np.float32)

    comp_store["era5_max_v100m"] = np.max(np.stack(era5_spd100_stack, axis=0), axis=0).astype(np.float32)
    for fk, lst in era5_comp_fields.items():
        comp_store[f"era5_{fk}"] = np.stack(lst, axis=0)

    # 2b. Record exact t=0h initial condition diagnostics for anchor (ctrl, dry20, shear5, shear10)
    #     using the identical perturbation operators on ERA5 2024-09-03T00Z so relaxation curves start at t=0h
    ti_anchor = int(np.where(ds_era5["time"].values == np.datetime64("2024-09-03T00:00:00"))[0][0])
    ib_a0 = ib_by_time[anchor_dt]
    ref_lat0, ref_lon0 = float(ib_a0["lat"]), float(ib_a0["lon"])
    u0_3d = ds_era5["u_component_of_wind"].isel(time=ti_anchor).values
    v0_3d = ds_era5["v_component_of_wind"].isel(time=ti_anchor).values
    q0_3d = ds_era5["specific_humidity"].isel(time=ti_anchor).values
    mslp0 = ds_era5["mean_sea_level_pressure"].isel(time=ti_anchor).values
    u10_0 = ds_era5["10m_u_component_of_wind"].isel(time=ti_anchor).values
    v10_0 = ds_era5["10m_v_component_of_wind"].isel(time=ti_anchor).values
    u100_0 = ds_era5["100m_u_component_of_wind"].isel(time=ti_anchor).values
    v100_0 = ds_era5["100m_v_component_of_wind"].isel(time=ti_anchor).values
    w500_0 = ds_era5["vertical_velocity"].isel(time=ti_anchor).sel(level=500).values
    t_warm_0 = ds_era5["temperature"].isel(time=ti_anchor).sel(level=[500, 400, 300]).mean(dim="level").values
    sst0_2d = ds_era5["sea_surface_temperature"].isel(time=ti_anchor).values

    q_dry_3d, _ = apply_moisture_perturbation_arrays(q0_3d, mslp0, lat, lon, levels_all, sigma_km=350.0, rel_scale=-0.20)
    u_sh5_3d, v_sh5_3d, _ = apply_vertical_wind_shear_perturbation_arrays(
        u0_3d, v0_3d, mslp0, lat, lon, levels_all, shear_increase_ms=5.0, taper_radius_km=1200.0
    )
    u_sh10_3d, v_sh10_3d, _ = apply_vertical_wind_shear_perturbation_arrays(
        u0_3d, v0_3d, mslp0, lat, lon, levels_all, shear_increase_ms=10.0, taper_radius_km=1200.0
    )
    lev_idx = {int(lv): idx for idx, lv in enumerate(levels_all)}
    q_mid_idx = [lev_idx[lv] for lv in (850, 700, 600, 500)]

    init_states = [
        ("wnc_ctrl_0903T00Z", "wnc", "ctrl", u0_3d, v0_3d, q0_3d),
        ("wnc_dry20_0903T00Z", "wnc", "dry20", u0_3d, v0_3d, q_dry_3d),
        ("wnc_shear5_0903T00Z", "wnc", "shear5", u_sh5_3d, v_sh5_3d, q0_3d),
        ("wnc_shear10_0903T00Z", "wnc", "shear10", u_sh10_3d, v_sh10_3d, q0_3d),
        ("wnc25_ctrl_0903T00Z", "wnc25", "ctrl", u0_3d, v0_3d, q0_3d),
        ("wn2_ctrl_0903T00Z", "wn2", "ctrl", u0_3d, v0_3d, q0_3d),
    ]
    for ds_tag, mod_tag, exp_tag, u3, v3, q3 in init_states:
        u_lv = {lv: u3[lev_idx[lv]] for lv in (850, 500, 300, 200)}
        v_lv = {lv: v3[lev_idx[lv]] for lv in (850, 500, 300, 200)}
        qm = np.mean(q3[q_mid_idx], axis=0)
        m0, _ = _compute_snapshot_diagnostics(
            ref_lat=ref_lat0, ref_lon=ref_lon0, lat=lat, lon=lon, lat2d=lat2d, lon2d=lon2d,
            cos_lat2d=cos_lat2d, land_mask=land_mask, land_lats=land_lats, land_lons=land_lons,
            mslp_2d=mslp0, u10_2d=u10_0, v10_2d=v10_0,
            u100_2d=u100_0 if mod_tag == "wn2" else None,
            v100_2d=v100_0 if mod_tag == "wn2" else None,
            u_lev=u_lv, v_lev=v_lv, w500_2d=w500_0, q_mid_2d=qm, t_warm_2d=t_warm_0,
            precip_2d=None, sst_2d=sst0_2d,
        )
        ib_vk0 = _safe_float(ib_a0.get("maximum_sustained_wind_speed_knots"))
        row0 = {
            "dataset": ds_tag,
            "model": mod_tag,
            "experiment": exp_tag,
            "init_time": "2024-09-03T00:00:00",
            "member": -1,  # shared deterministic t=0h initial condition
            "model_slot": 0,
            "lead_hours": 0,
            "valid_time": anchor_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "lat": ref_lat0,
            "lon": ref_lon0,
            "ib_lat": ref_lat0,
            "ib_lon": ref_lon0,
            "track_err_km": 0.0,
            "ib_vmax_kt": ib_vk0,
            "ib_vmax_ms": ib_vk0 * KT_TO_MS,
            "ib_pmin_hpa": _safe_float(ib_a0.get("minimum_sea_level_pressure_hpa")),
            "ib_rmw_km": _safe_float(ib_a0.get("radius_of_maximum_winds_km")),
            "head_vmax_kt": ib_vk0,
            "head_vmax_ms": ib_vk0 * KT_TO_MS,
            "head_pmin_hpa": _safe_float(ib_a0.get("minimum_sea_level_pressure_hpa")),
            "head_rmw_km": _safe_float(ib_a0.get("radius_of_maximum_winds_km")),
        }
        row0.update(m0)
        diag_rows.append(row0)
        print(
            f"  [t=0h] {ds_tag:22s} | VWS={m0['env_vws_mag_ms']:.2f} m/s | q200={m0['core_q_200km_gkg']:.2f} g/kg "
            f"| Stretch850={m0['core_stretch850_1e9s2']:.2f} | Tilt500={m0['tilt_500_850_km']:.1f} km",
            flush=True,
        )

    ds_era5.close()
    del ds_era5
    gc.collect()

    # 3. Stream through all 8 ensemble .nc datasets one by one
    for spec in ENSEMBLE_SPECS:
        ds_name = spec["dataset"]
        nc_src = os.path.join(args.data_dir, spec["nc_file"])
        csv_src = os.path.join(args.data_dir, spec["csv_file"])
        if not os.path.exists(nc_src) or not os.path.exists(csv_src):
            print(f"[skip] Missing {ds_name}: {nc_src}", flush=True)
            continue

        t0 = time.time()
        if args.stage_local_tmp:
            local_nc = os.path.join(args.stage_local_tmp, "active_work.nc")
            shutil.copyfile(nc_src, local_nc)
            copy_sec = time.time() - t0
            print(f"\n[{ds_name}] Staged {os.path.getsize(local_nc)/(1024**2):.1f} MB in {copy_sec:.1f}s", flush=True)
        else:
            local_nc = nc_src
            print(f"\n[{ds_name}] Opening directly: {local_nc}", flush=True)

        df_tr = pd.read_csv(csv_src)
        df_tr = df_tr[df_tr["track_id"] == YAGI_TRACK_ID].copy()
        df_tr["lead_hours"] = (pd.to_timedelta(df_tr["lead_time"]).dt.total_seconds() // 3600).astype(int)
        trk_lookup: dict[tuple[int, int], dict[str, Any]] = {
            (int(r["member"]), int(r["lead_hours"])): r.to_dict() for _, r in df_tr.iterrows()
        }

        ds = _open_nc(local_nc)
        init_dt = pd.Timestamp(spec["init_time"])
        has_100m = "100m_u_component_of_wind" in ds.data_vars and "100m_v_component_of_wind" in ds.data_vars
        has_precip = "total_precipitation_6hr" in ds.data_vars
        has_sst = "sea_surface_temperature" in ds.data_vars
        members = [int(m) for m in ds["member"].values]
        leads_nc = [int(round(pd.to_timedelta(td).total_seconds() / 3600.0)) for td in ds["time"].values]

        # Prepare 2D composite accumulators for anchor datasets
        is_anchor = spec["init_time"] == "2024-09-03T00:00:00"
        save_all_members_comp = ds_name == "wnc_ctrl_0903T00Z"
        comp_keys = ("zeta850", "stretch850", "div200", "q_mid", "u850", "v850", "mslp", "spd10")
        if save_all_members_comp:
            comp_arrs = {
                k: np.full((len(members), len(COMP_LEADS_ANCHOR), 49, 49), np.nan, dtype=np.float32)
                for k in comp_keys
            }
        elif is_anchor:
            comp_sum = {k: np.zeros((len(COMP_LEADS_ANCHOR), 49, 49), dtype=np.float64) for k in comp_keys}
            comp_cnt = {k: np.zeros((len(COMP_LEADS_ANCHOR), 49, 49), dtype=np.int32) for k in comp_keys}

        # For wn2_ctrl, accumulate 2D peak 100m wind speed footprint & exceedance map across all 32 members
        wn2_member_max100 = [] if has_100m else None

        # 一次性按变量整块读入所需等压面（单组仅占 ~850 MB 内存，避免逐成员重复解压 HDF5 zlib 分块）
        t_load = time.time()
        u_all = ds["u_component_of_wind"].sel(level=[850, 500, 300, 200]).values
        v_all = ds["v_component_of_wind"].sel(level=[850, 500, 300, 200]).values
        w500_all = ds["vertical_velocity"].sel(level=500).values
        q_mid_all = ds["specific_humidity"].sel(level=[850, 700, 600, 500]).values.mean(axis=2)
        t_warm_all = ds["temperature"].sel(level=[500, 400, 300]).values.mean(axis=2)
        mslp_all = ds["mean_sea_level_pressure"].values
        u10_all = ds["10m_u_component_of_wind"].values
        v10_all = ds["10m_v_component_of_wind"].values
        u100_all = ds["100m_u_component_of_wind"].values if has_100m else None
        v100_all = ds["100m_v_component_of_wind"].values if has_100m else None
        precip_all = ds["total_precipitation_6hr"].values if has_precip else None
        sst_all = ds["sea_surface_temperature"].values if has_sst else None
        ds.close()
        del ds
        print(f"  [{ds_name}] Loaded required 3D slices in {time.time() - t_load:.1f}s", flush=True)

        t_comp = time.time()
        for mi, m_id in enumerate(members):
            u_m = u_all[mi]
            v_m = v_all[mi]
            w500_m = w500_all[mi]
            q_mid_m = q_mid_all[mi]
            t_warm_m = t_warm_all[mi]
            mslp_m = mslp_all[mi]
            u10_m = u10_all[mi]
            v10_m = v10_all[mi]
            u100_m = u100_all[mi] if u100_all is not None else None
            v100_m = v100_all[mi] if v100_all is not None else None
            precip_m = precip_all[mi] if precip_all is not None else None
            sst_m = sst_all[mi] if sst_all is not None else None

            if has_100m and u100_m is not None and v100_m is not None:
                spd100_all_t = np.hypot(u100_m.astype(np.float64), v100_m.astype(np.float64))
                wn2_member_max100.append(np.max(spd100_all_t, axis=0).astype(np.float32))

            for ti, lh in enumerate(leads_nc):
                vt = init_dt + pd.Timedelta(hours=lh)
                vt_str = vt.strftime("%Y-%m-%d %H:%M:%S")
                trk_r = trk_lookup.get((m_id, lh))
                spd10_2d = np.hypot(u10_m[ti].astype(np.float64), v10_m[ti].astype(np.float64))
                spd100_2d = (
                    np.hypot(u100_m[ti].astype(np.float64), v100_m[ti].astype(np.float64))
                    if (has_100m and u100_m is not None and v100_m is not None)
                    else None
                )

                # Offshore wind farm sampling (always evaluated for all 32 members at every timestep)
                site_rows.extend(
                    _sample_sites_for_snapshot(
                        sites=sites,
                        dataset_name=ds_name,
                        model=spec["model"],
                        experiment=spec["experiment"],
                        init_time=spec["init_time"],
                        member=m_id,
                        lead_hours=lh,
                        valid_time_str=vt_str,
                        lat=lat,
                        lon=lon,
                        lat2d=lat2d,
                        lon2d=lon2d,
                        spd10_2d=spd10_2d,
                        spd100_2d=spd100_2d,
                        trk_row=trk_r,
                    )
                )

                if trk_r is None:
                    continue

                ref_lat = float(trk_r["lat"])
                ref_lon = float(trk_r["lon"])
                u_lv = {850: u_m[ti, 0], 500: u_m[ti, 1], 300: u_m[ti, 2], 200: u_m[ti, 3]}
                v_lv = {850: v_m[ti, 0], 500: v_m[ti, 1], 300: v_m[ti, 2], 200: v_m[ti, 3]}
                metrics, f2d = _compute_snapshot_diagnostics(
                    ref_lat=ref_lat,
                    ref_lon=ref_lon,
                    lat=lat,
                    lon=lon,
                    lat2d=lat2d,
                    lon2d=lon2d,
                    cos_lat2d=cos_lat2d,
                    land_mask=land_mask,
                    land_lats=land_lats,
                    land_lons=land_lons,
                    mslp_2d=mslp_m[ti],
                    u10_2d=u10_m[ti],
                    v10_2d=v10_m[ti],
                    u100_2d=u100_m[ti] if u100_m is not None else None,
                    v100_2d=v100_m[ti] if v100_m is not None else None,
                    u_lev=u_lv,
                    v_lev=v_lv,
                    w500_2d=w500_m[ti],
                    q_mid_2d=q_mid_m[ti],
                    t_warm_2d=t_warm_m[ti],
                    precip_2d=precip_m[ti] if precip_m is not None else None,
                    sst_2d=sst_m[ti] if sst_m is not None else None,
                )

                ib_r = ib_by_time.get(vt)
                if ib_r is not None:
                    ib_lat = float(ib_r["lat"])
                    ib_lon = float(ib_r["lon"])
                    trk_err_km = float(great_circle_distance_km(ref_lat, ref_lon, ib_lat, ib_lon))
                    ib_vk = _safe_float(ib_r.get("maximum_sustained_wind_speed_knots"))
                    ib_pm = _safe_float(ib_r.get("minimum_sea_level_pressure_hpa"))
                    ib_rmw = _safe_float(ib_r.get("radius_of_maximum_winds_km"))
                else:
                    ib_lat = float("nan")
                    ib_lon = float("nan")
                    trk_err_km = float("nan")
                    ib_vk = float("nan")
                    ib_pm = float("nan")
                    ib_rmw = float("nan")

                head_vk = _safe_float(trk_r.get("maximum_sustained_wind_speed_knots"))
                row = {
                    "dataset": ds_name,
                    "model": spec["model"],
                    "experiment": spec["experiment"],
                    "init_time": spec["init_time"],
                    "member": m_id,
                    "model_slot": int(trk_r.get("model_slot", (m_id // 8) + 1)),
                    "lead_hours": lh,
                    "valid_time": vt_str,
                    "lat": ref_lat,
                    "lon": ref_lon,
                    "ib_lat": ib_lat,
                    "ib_lon": ib_lon,
                    "track_err_km": trk_err_km,
                    "ib_vmax_kt": ib_vk,
                    "ib_vmax_ms": ib_vk * KT_TO_MS if np.isfinite(ib_vk) else float("nan"),
                    "ib_pmin_hpa": ib_pm,
                    "ib_rmw_km": ib_rmw,
                    "head_vmax_kt": head_vk,
                    "head_vmax_ms": head_vk * KT_TO_MS if np.isfinite(head_vk) else float("nan"),
                    "head_pmin_hpa": _safe_float(trk_r.get("minimum_sea_level_pressure_hpa")),
                    "head_rmw_km": _safe_float(trk_r.get("radius_of_maximum_winds_km")),
                }
                row.update(metrics)
                diag_rows.append(row)

                if is_anchor and lh in COMP_LEADS_ANCHOR and f2d:
                    ci = COMP_LEADS_ANCHOR.index(lh)
                    for fk in comp_keys:
                        patch, _, _ = storm_relative_patch(
                            f2d[fk], lat, lon, ref_lat, ref_lon, half_width_deg=6.0, step_deg=0.25
                        )
                        if save_all_members_comp:
                            comp_arrs[fk][mi, ci] = patch.astype(np.float32)
                        else:
                            fin = np.isfinite(patch)
                            comp_sum[fk][ci, fin] += patch[fin]
                            comp_cnt[fk][ci, fin] += 1

            del u_m, v_m, w500_m, q_mid_m, t_warm_m, mslp_m, u10_m, v10_m, u100_m, v100_m, precip_m, sst_m

        if save_all_members_comp:
            for fk in comp_keys:
                comp_store[f"{ds_name}_members_{fk}"] = comp_arrs[fk]
                comp_store[f"{ds_name}_mean_{fk}"] = np.nanmean(comp_arrs[fk], axis=0).astype(np.float32)
        elif is_anchor:
            for fk in comp_keys:
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean_arr = np.where(comp_cnt[fk] > 0, comp_sum[fk] / comp_cnt[fk], np.nan)
                comp_store[f"{ds_name}_mean_{fk}"] = mean_arr.astype(np.float32)

        if has_100m and wn2_member_max100:
            stack100 = np.stack(wn2_member_max100, axis=0)  # (32, 121, 121)
            comp_store[f"{ds_name}_max_v100m_ensmean"] = np.mean(stack100, axis=0).astype(np.float32)
            comp_store[f"{ds_name}_max_v100m_p90"] = np.quantile(stack100, 0.90, axis=0).astype(np.float32)
            comp_store[f"{ds_name}_prob_v100m_ge25"] = np.mean(stack100 >= 25.0, axis=0).astype(np.float32)
            comp_store[f"{ds_name}_prob_v100m_ge32p9"] = np.mean(stack100 >= 32.92, axis=0).astype(np.float32)

        del u_all, v_all, w500_all, q_mid_all, t_warm_all, mslp_all, u10_all, v10_all, u100_all, v100_all, precip_all, sst_all
        if args.stage_local_tmp and os.path.exists(local_nc):
            os.remove(local_nc)
        gc.collect()
        print(
            f"[{ds_name}] Completed in {time.time() - t0:.1f}s (compute={time.time() - t_comp:.1f}s, total diag rows={len(diag_rows)})",
            flush=True,
        )

    # 4. Save secondary tables and 2D composites
    df_diag = pd.DataFrame(diag_rows)
    diag_out = os.path.join(args.out_dir, "yagi_0p25_member_diagnostics.csv")
    df_diag.to_csv(diag_out, index=False, float_format="%.5f")
    print(f"\n[saved] {diag_out} ({len(df_diag)} rows, {os.path.getsize(diag_out)/(1024**2):.2f} MB)", flush=True)

    df_sites = pd.DataFrame(site_rows)
    sites_out = os.path.join(args.out_dir, "yagi_0p25_offshore_wind_sites.csv")
    df_sites.to_csv(sites_out, index=False, float_format="%.4f")
    print(f"[saved] {sites_out} ({len(df_sites)} rows, {os.path.getsize(sites_out)/(1024**2):.2f} MB)", flush=True)

    comp_out = os.path.join(args.out_dir, "yagi_0p25_composites_2d.npz")
    np.savez_compressed(comp_out, **comp_store)
    print(f"[saved] {comp_out} ({len(comp_store)} arrays, {os.path.getsize(comp_out)/(1024**2):.2f} MB)", flush=True)
    print(f"\n[ALL DONE] Total wall time: {time.time() - t_global:.1f}s", flush=True)


if __name__ == "__main__":
    main()
