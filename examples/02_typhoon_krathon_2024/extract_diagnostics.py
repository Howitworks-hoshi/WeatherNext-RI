"""2024 台风“山陀儿”（Krathon, 2418）0.25° 样本外压力测试三维动力、引导气流与台湾海峡风电诊断提取脚本。

设计目标：
1. 与“摩羯”（Yagi）主线脚本 `extract_3d_diagnostics.py` 保持完全一致的球面涡度收支、环区切变、
   涡旋倾侧与四象限风圈口径，以便开展严格同口径的双台风对照；
2. 针对山陀儿的传统数值模式高误差特征（弱引导鞍型场停滞、罕见 90° 急转向登陆台湾西岸高雄、
   巴士海峡 RI 与登陆前意外衰减），补充提取：
   - 6 h 移速与移向（量化停滞与急转向）；
   - 850–300 hPa 气压加权深层环境引导气流（300–800 km 环区）与 500 hPa 引导风；
   - 500 hPa 关键天气尺度区位势高度（东侧副高、北侧西风槽、西侧大陆高压）；
   - 核心海表温度（SST，用于检验未耦合海洋模式在滞留期是否缺失冷尾流降温）；
   - 台湾海峡海上风电走廊（高雄、云林、彰化）四象限风圈与 10 m 网格风速风险表；
   - 关键转向/停滞时次的 500 hPa 位势高度与风场二维场（供合成对比）。

输出文件（位于 `--out-dir`）：
- `krathon_0p25_member_diagnostics.csv`
- `krathon_0p25_offshore_wind_sites.csv`
- `krathon_0p25_synoptic_2d.npz`
"""

from __future__ import annotations

import argparse
import gc
import os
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

G0 = 9.80665
STEER_LEVELS = [300, 400, 500, 600, 700, 850]

KRATHON_ENSEMBLE_SPECS: list[dict[str, str]] = [
    {
        "dataset": "krathon_wnc_ctrl_0928T12Z",
        "model": "wnc",
        "experiment": "ctrl",
        "init_time": "2024-09-28T12:00:00",
        "nc_file": "wnc_ctrl_init20240928T12Z_ens32_wnp.nc",
        "csv_file": "wnc_ctrl_init20240928T12Z_ens32_tracks.csv",
    },
    {
        "dataset": "krathon_wnc_ctrl_0930T00Z",
        "model": "wnc",
        "experiment": "ctrl",
        "init_time": "2024-09-30T00:00:00",
        "nc_file": "wnc_ctrl_init20240930T00Z_ens32_wnp.nc",
        "csv_file": "wnc_ctrl_init20240930T00Z_ens32_tracks.csv",
    },
]

SYNOPTIC_VALID_TIMES = [
    "2024-09-30T00:00:00",
    "2024-10-01T00:00:00",
    "2024-10-02T00:00:00",
    "2024-10-03T00:00:00",
]


def _open_nc(path: str) -> xr.Dataset:
    for engine in ("h5netcdf", "netcdf4", None):
        try:
            return xr.open_dataset(path, engine=engine) if engine else xr.open_dataset(path)
        except Exception:
            continue
    raise RuntimeError(f"Failed to open NetCDF dataset: {path}")


def _safe_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    try:
        if pd.isna(val):
            return float("nan")
        return float(val)
    except Exception:
        return float("nan")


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


def _identify_krathon_track_id(ib_df: pd.DataFrame) -> str:
    """从 IBTrACS 区域表中动态识别 2024 台风“山陀儿”（Krathon）的 track_id。"""
    tcol = "valid_time"
    ib = ib_df.copy()
    ib[tcol] = pd.to_datetime(ib[tcol])
    # 山陀儿在 2024-09-29 ~ 2024-10-03 位于 16–25°N, 117–126°E 且达到强台风/超强台风强度
    sub = ib[
        (ib[tcol] >= pd.Timestamp("2024-09-28"))
        & (ib[tcol] <= pd.Timestamp("2024-10-04"))
        & (ib["lat"].between(15.0, 26.0))
        & (ib["lon"].between(115.0, 128.0))
    ]
    if sub.empty:
        raise RuntimeError("Could not locate Typhoon Krathon in IBTrACS CSV.")
    best = (
        sub.groupby("track_id")["maximum_sustained_wind_speed_knots"]
        .agg(["max", "count"])
        .sort_values(["max", "count"], ascending=False)
    )
    tid = str(best.index[0])
    print(f"[ibtracs] Identified Krathon track_id={tid} (max_kt={best.iloc[0]['max']}, rows={int(best.iloc[0]['count'])})", flush=True)
    return tid


def _pressure_weighted_mean(arr_by_lev: dict[int, np.ndarray], levels: list[int]) -> np.ndarray:
    """对升序气压层数组做梯形气压积分平均（deep-layer mean）。"""
    levs = sorted(levels)
    stack = np.stack([arr_by_lev[lv].astype(np.float64) for lv in levs], axis=0)
    p = np.asarray(levs, dtype=np.float64)
    # 梯形权重
    w = np.zeros_like(p)
    w[0] = 0.5 * (p[1] - p[0])
    w[-1] = 0.5 * (p[-1] - p[-2])
    for i in range(1, len(p) - 1):
        w[i] = 0.5 * (p[i + 1] - p[i - 1])
    w = w / np.sum(w)
    return np.tensordot(w, stack, axes=([0], [0]))


def _box_mean(field2d: np.ndarray, lat2d: np.ndarray, lon2d: np.ndarray, cos_lat2d: np.ndarray,
              lat_rng: tuple[float, float], lon_rng: tuple[float, float]) -> float:
    m = (
        (lat2d >= lat_rng[0]) & (lat2d <= lat_rng[1])
        & (lon2d >= lon_rng[0]) & (lon2d <= lon_rng[1])
        & np.isfinite(field2d)
    )
    if not np.any(m):
        return float("nan")
    w = cos_lat2d[m]
    ws = float(np.sum(w))
    return float(np.sum(field2d[m] * w) / ws) if ws > 0.0 else float("nan")


def _compute_snapshot(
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
    u_lev: dict[int, np.ndarray],
    v_lev: dict[int, np.ndarray],
    w500_2d: np.ndarray,
    q_mid_2d: np.ndarray,
    t_warm_2d: np.ndarray,
    z500_gpm_2d: np.ndarray,
    precip_2d: np.ndarray | None,
    sst_2d: np.ndarray | None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """计算单时次单成员的全部内核动力学、深层环境引导气流、副高/西风槽位势高度及陆地指标。"""
    # 天气尺度 500 hPa 关键区高度不依赖风暴是否在域内
    z500_east = _box_mean(z500_gpm_2d, lat2d, lon2d, cos_lat2d, (20.0, 30.0), (125.0, 137.0))
    z500_north = _box_mean(z500_gpm_2d, lat2d, lon2d, cos_lat2d, (28.0, 36.0), (115.0, 128.0))
    z500_west = _box_mean(z500_gpm_2d, lat2d, lon2d, cos_lat2d, (22.0, 32.0), (108.0, 118.0))

    in_domain = (
        np.isfinite(ref_lat)
        and np.isfinite(ref_lon)
        and (lat[0] + 0.25 <= ref_lat <= lat[-1] - 0.25)
        and (lon[0] + 0.25 <= ref_lon <= lon[-1] - 0.25)
    )
    if not in_domain:
        nan = float("nan")
        return {
            "grid_center_lat": nan, "grid_center_lon": nan,
            "grid_mslp_hpa": nan, "grid_vmax_10m_ms": nan,
            "grid_vmax_850_ms": nan, "grid_vt_max_850_ms": nan, "grid_rmw_850_km": nan,
            "core_zeta850_1e4s1": nan, "core_max_zeta850_1e4s1": nan,
            "core_div850_1e5s1": nan, "core_stretch850_1e9s2": nan,
            "core_adv_eta850_1e9s2": nan, "core_vr850_inflow_ms": nan,
            "core_zeta500_1e4s1": nan, "core_stretch500_1e9s2": nan,
            "core_omega500_pas": nan, "core_div200_300km_1e5s1": nan, "core_div200_500km_1e5s1": nan,
            "env_vws_u_ms": nan, "env_vws_v_ms": nan, "env_vws_mag_ms": nan,
            "steer_deep_u_ms": nan, "steer_deep_v_ms": nan, "steer_deep_mag_ms": nan,
            "steer_500_u_ms": nan, "steer_500_v_ms": nan, "steer_500_mag_ms": nan,
            "z500_east_ridge_gpm": z500_east, "z500_north_trough_gpm": z500_north, "z500_west_high_gpm": z500_west,
            "tilt_500_850_km": nan, "tilt_300_850_km": nan, "tilt_200_850_km": nan,
            "core_q_200km_gkg": nan, "core_q_350km_gkg": nan, "warm_core_300_500_k": nan,
            "core_precip_6hr_mm": nan, "core_max_precip_6hr_mm": nan, "core_sst_c": nan,
            "center_on_land": nan, "core_land_frac_150km": nan, "dist_to_land_km": nan,
        }, {}

    dist_ref = great_circle_distance_km(lat2d, lon2d, ref_lat, ref_lon)

    def _wmean(arr_2d: np.ndarray, r_out: float, r_in: float = 0.0) -> float:
        m = (dist_ref >= r_in) & (dist_ref <= r_out) & np.isfinite(arr_2d)
        if not np.any(m):
            return float("nan")
        w = cos_lat2d[m]
        ws = float(np.sum(w))
        return float(np.sum(arr_2d[m] * w) / ws) if ws > 0.0 else float("nan")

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
        grid_pmin_hpa, grid_c_lat, grid_c_lon = float("nan"), ref_lat, ref_lon

    spd10 = np.hypot(u10_2d.astype(np.float64), v10_2d.astype(np.float64))
    grid_vmax_10m = float(np.nanmax(spd10[search_250])) if np.any(search_250) else float("nan")

    u850 = u_lev[850].astype(np.float64)
    v850 = v_lev[850].astype(np.float64)
    u500 = u_lev[500].astype(np.float64)
    v500 = v_lev[500].astype(np.float64)
    u300 = u_lev[300].astype(np.float64)
    v300 = v_lev[300].astype(np.float64)
    u200 = u_lev[200].astype(np.float64)
    v200 = v_lev[200].astype(np.float64)

    spd850 = np.hypot(u850, v850)
    grid_vmax_850 = float(np.nanmax(spd850[search_250])) if np.any(search_250) else float("nan")

    vt850, vr850, dist_c = azimuthal_wind_components(u850, v850, lat, lon, ref_lat, ref_lon)
    if np.any(search_250):
        vt_idx = np.unravel_index(int(np.argmax(np.where(search_250, vt850, -np.inf))), vt850.shape)
        grid_vt_max_850 = float(vt850[vt_idx])
        grid_rmw_850_km = float(dist_c[vt_idx])
    else:
        grid_vt_max_850, grid_rmw_850_km = float("nan"), float("nan")

    vb850 = vorticity_stretching_term(u850, v850, lat, lon)
    vb500 = vorticity_stretching_term(u500, v500, lat, lon)
    zeta300 = relative_vorticity_spherical(u300, v300, lat, lon)
    zeta200 = relative_vorticity_spherical(u200, v200, lat, lon)
    div200 = horizontal_divergence_spherical(u200, v200, lat, lon)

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

    try:
        du_env, dv_env, vws_mag = annular_wind_shear_vector(
            u200, v200, u850, v850, lat, lon, ref_lat, ref_lon, annulus_km=(200.0, 800.0), cos_lat_weighted=True
        )
    except ValueError:
        du_env, dv_env, vws_mag = float("nan"), float("nan"), float("nan")

    # 850–300 hPa 气压加权深层引导气流（300–800 km 环区，剔除内核轴对称环流）
    u_deep = _pressure_weighted_mean(u_lev, STEER_LEVELS)
    v_deep = _pressure_weighted_mean(v_lev, STEER_LEVELS)
    steer_deep_u = _wmean(u_deep, 800.0, 300.0)
    steer_deep_v = _wmean(v_deep, 800.0, 300.0)
    steer_deep_mag = float(np.hypot(steer_deep_u, steer_deep_v)) if np.isfinite(steer_deep_u) else float("nan")
    steer_500_u = _wmean(u500, 800.0, 300.0)
    steer_500_v = _wmean(v500, 800.0, 300.0)
    steer_500_mag = float(np.hypot(steer_500_u, steer_500_v)) if np.isfinite(steer_500_u) else float("nan")

    nan_tilt = {"tilt_km": float("nan")}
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

    q_gkg = q_mid_2d.astype(np.float64) * 1000.0
    core_q_200 = _wmean(q_gkg, 200.0)
    core_q_350 = _wmean(q_gkg, 350.0)
    warm_core_k = _wmean(t_warm_2d.astype(np.float64), 150.0) - _wmean(t_warm_2d.astype(np.float64), 800.0, 500.0)

    if precip_2d is not None:
        pr_mm = precip_2d.astype(np.float64) * 1000.0
        core_precip_mm = _wmean(pr_mm, 200.0)
        core_max_precip_mm = float(np.nanmax(pr_mm[core_200])) if np.any(core_200) else float("nan")
    else:
        core_precip_mm, core_max_precip_mm = float("nan"), float("nan")

    if sst_2d is not None:
        sst_c = sst_2d.astype(np.float64)
        if np.nanmax(sst_c) > 150.0:
            sst_c = sst_c - 273.15
        core_sst_c = _wmean(sst_c, 200.0)
    else:
        core_sst_c = float("nan")

    ni = int(np.argmin(np.abs(lat - ref_lat)))
    nj = int(np.argmin(np.abs(lon - ref_lon)))
    center_on_land = float(1.0 if land_mask[ni, nj] else 0.0)
    mask_150 = dist_ref <= 150.0
    core_land_frac_150 = float(np.mean(land_mask[mask_150])) if np.any(mask_150) else float("nan")
    dist_to_land_km = (
        float(np.min(great_circle_distance_km(land_lats, land_lons, ref_lat, ref_lon)))
        if land_lats.size > 0
        else float("nan")
    )

    metrics = {
        "grid_center_lat": grid_c_lat,
        "grid_center_lon": grid_c_lon,
        "grid_mslp_hpa": grid_pmin_hpa,
        "grid_vmax_10m_ms": grid_vmax_10m,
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
        "env_vws_u_ms": du_env,
        "env_vws_v_ms": dv_env,
        "env_vws_mag_ms": vws_mag,
        "steer_deep_u_ms": steer_deep_u,
        "steer_deep_v_ms": steer_deep_v,
        "steer_deep_mag_ms": steer_deep_mag,
        "steer_500_u_ms": steer_500_u,
        "steer_500_v_ms": steer_500_v,
        "steer_500_mag_ms": steer_500_mag,
        "z500_east_ridge_gpm": z500_east,
        "z500_north_trough_gpm": z500_north,
        "z500_west_high_gpm": z500_west,
        "tilt_500_850_km": float(t500["tilt_km"]),
        "tilt_300_850_km": float(t300["tilt_km"]),
        "tilt_200_850_km": float(t200["tilt_km"]),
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
    fields = {
        "spd10": spd10,
        "zeta850": vb850["zeta"] * 1e4,
        "stretch850": vb850["stretching"] * 1e9,
        "q_mid_gkg": q_gkg,
    }
    return metrics, fields


def _add_translation_motion(df: pd.DataFrame) -> pd.DataFrame:
    """按 (dataset, member) 计算 6 h 移速与经/纬向移速分量，用于识别滞留（<2.5 m/s）与转向角。"""
    out = df.sort_values(["dataset", "member", "valid_time"]).copy()
    out["trans_speed_ms"] = np.nan
    out["trans_u_ms"] = np.nan
    out["trans_v_ms"] = np.nan
    out["heading_deg"] = np.nan

    for (_, _), grp in out.groupby(["dataset", "member"], sort=False):
        idx = grp.index.to_numpy()
        lats = grp["center_lat"].to_numpy(dtype=np.float64)
        lons = grp["center_lon"].to_numpy(dtype=np.float64)
        ts = pd.to_datetime(grp["valid_time"]).to_numpy()
        n = len(idx)
        for i in range(n):
            i0 = max(0, i - 1)
            i1 = min(n - 1, i + 1)
            if i1 == i0:
                continue
            dt_s = float((ts[i1] - ts[i0]) / np.timedelta64(1, "s"))
            if dt_s <= 0 or not (np.isfinite(lats[i0]) and np.isfinite(lats[i1]) and np.isfinite(lons[i0]) and np.isfinite(lons[i1])):
                continue
            dist_m = float(great_circle_distance_km(lats[i0], lons[i0], lats[i1], lons[i1])) * 1000.0
            mid_lat = 0.5 * (lats[i0] + lats[i1])
            dx_m = np.deg2rad(lons[i1] - lons[i0]) * 6_371_000.0 * np.cos(np.deg2rad(mid_lat))
            dy_m = np.deg2rad(lats[i1] - lats[i0]) * 6_371_000.0
            u_m = dx_m / dt_s
            v_m = dy_m / dt_s
            # 气象移向角：0°=正北, 90°=正东, 180°=正南, 270°=正西
            hdg = float((np.rad2deg(np.arctan2(u_m, v_m)) + 360.0) % 360.0)
            out.loc[idx[i], "trans_speed_ms"] = dist_m / dt_s
            out.loc[idx[i], "trans_u_ms"] = u_m
            out.loc[idx[i], "trans_v_ms"] = v_m
            out.loc[idx[i], "heading_deg"] = hdg
    return out


def _extract_site_rows(
    dataset_name: str,
    model: str,
    experiment: str,
    init_time: str,
    member: int,
    lead_h: int,
    valid_time_str: str,
    ref_lat: float,
    ref_lon: float,
    r34_q: tuple[float, float, float, float],
    r50_q: tuple[float, float, float, float],
    r64_q: tuple[float, float, float, float],
    lat: np.ndarray,
    lon: np.ndarray,
    spd10: np.ndarray | None,
    sites: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for s in sites:
        slat, slon = s["lat"], s["lon"]
        if np.isfinite(ref_lat) and np.isfinite(ref_lon):
            res34 = site_in_quadrant_wind_radius(slat, slon, ref_lat, ref_lon, *r34_q)
            res50 = site_in_quadrant_wind_radius(slat, slon, ref_lat, ref_lon, *r50_q)
            res64 = site_in_quadrant_wind_radius(slat, slon, ref_lat, ref_lon, *r64_q)
            in34, dist_km, qname = res34["covered"], res34["distance_km"], res34["quadrant"]
            in50, in64 = res50["covered"], res64["covered"]
        else:
            in34, in50, in64, dist_km, qname = False, False, False, float("nan"), "NA"
        v10 = bilinear_sample_grid(spd10, lat, lon, slat, slon) if spd10 is not None else float("nan")
        rows.append(
            {
                "dataset": dataset_name,
                "model": model,
                "experiment": experiment,
                "init_time": init_time,
                "member": int(member),
                "lead_hours": int(lead_h),
                "valid_time": valid_time_str,
                "site_id": s["site_id"],
                "site_label": s["label"],
                "dist_to_center_km": dist_km,
                "quadrant": qname,
                "in_r34": int(in34),
                "in_r50": int(in50),
                "in_r64": int(in64),
                "grid_v10_ms": v10,
                "grid_v100_powerlaw_ms": v10 * (10.0 ** 0.11) if np.isfinite(v10) else float("nan"),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Krathon 2024 3D & steering-flow diagnostics.")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "krathon_2024"), help="Directory with Krathon .nc, *_tracks.csv, ERA5 & IBTrACS.")
    parser.add_argument("--out-dir", default=str(EXAMPLE_DIR / "results" / "tables"), help="Output directory for secondary CSV/NPZ diagnostics.")
    parser.add_argument("--config", default=str(EXAMPLE_DIR / "config.yaml"))
    args = parser.parse_args()

    t_start = time.time()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sites = _load_sites(Path(args.config))

    # 1. 加载 IBTrACS 真值并识别山陀儿
    ib_path = data_dir / "ibtracs_krathon_2024.csv"
    ib_all = pd.read_csv(ib_path)
    krathon_tid = _identify_krathon_track_id(ib_all)
    ib_df = ib_all[ib_all["track_id"].astype(str) == krathon_tid].copy()
    ib_df["valid_time"] = pd.to_datetime(ib_df["valid_time"])
    ib_df = ib_df.sort_values("valid_time").drop_duplicates(subset=["valid_time"]).reset_index(drop=True)
    ib_lookup: dict[pd.Timestamp, dict[str, float]] = {}
    for _, r in ib_df.iterrows():
        ib_lookup[pd.Timestamp(r["valid_time"])] = {
            "lat": _safe_float(r["lat"]),
            "lon": _safe_float(r["lon"]),
            "vmax_kt": _safe_float(r["maximum_sustained_wind_speed_knots"]),
            "mslp_hpa": _safe_float(r["minimum_sea_level_pressure_hpa"]),
            "rmw_km": _safe_float(r.get("radius_of_maximum_winds_km")),
            "r34_ne": _safe_float(r.get("radius_34_knot_winds_ne_km")),
            "r34_se": _safe_float(r.get("radius_34_knot_winds_se_km")),
            "r34_sw": _safe_float(r.get("radius_34_knot_winds_sw_km")),
            "r34_nw": _safe_float(r.get("radius_34_knot_winds_nw_km")),
            "r50_ne": _safe_float(r.get("radius_50_knot_winds_ne_km")),
            "r50_se": _safe_float(r.get("radius_50_knot_winds_se_km")),
            "r50_sw": _safe_float(r.get("radius_50_knot_winds_sw_km")),
            "r50_nw": _safe_float(r.get("radius_50_knot_winds_nw_km")),
            "r64_ne": _safe_float(r.get("radius_64_knot_winds_ne_km")),
            "r64_se": _safe_float(r.get("radius_64_knot_winds_se_km")),
            "r64_sw": _safe_float(r.get("radius_64_knot_winds_sw_km")),
            "r64_nw": _safe_float(r.get("radius_64_knot_winds_nw_km")),
        }

    # 2. 加载 0.25° WNP ERA5 基准场
    era5_candidates = sorted(data_dir.glob("era5_krathon_*_wnp0p25.nc"))
    if not era5_candidates:
        raise FileNotFoundError(f"No era5_krathon_*_wnp0p25.nc found in {data_dir}")
    era5_path = era5_candidates[0]
    print(f"[1/3] Processing ERA5 benchmark: {era5_path.name}", flush=True)
    ds_era5 = _open_nc(str(era5_path)).load()
    lat = ds_era5["lat"].values.astype(np.float64)
    lon = ds_era5["lon"].values.astype(np.float64)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    cos_lat2d = np.clip(np.cos(np.deg2rad(lat2d)), 0.0, None)
    sst0 = ds_era5["sea_surface_temperature"].isel(time=0).values
    land_mask = ~np.isfinite(sst0)
    land_lats = lat2d[land_mask]
    land_lons = lon2d[land_mask]

    diag_rows: list[dict[str, Any]] = []
    site_rows: list[dict[str, Any]] = []
    synoptic_store: dict[str, np.ndarray] = {
        "lat": lat.astype(np.float32),
        "lon": lon.astype(np.float32),
        "land_mask": land_mask.astype(np.uint8),
        "synoptic_valid_times": np.array(SYNOPTIC_VALID_TIMES, dtype="U20"),
    }

    era5_times = pd.to_datetime(ds_era5["time"].values)
    era5_z500_sync = np.full((len(SYNOPTIC_VALID_TIMES), len(lat), len(lon)), np.nan, dtype=np.float32)
    era5_u500_sync = np.full_like(era5_z500_sync, np.nan)
    era5_v500_sync = np.full_like(era5_z500_sync, np.nan)
    era5_mslp_sync = np.full_like(era5_z500_sync, np.nan)

    for ti, vt in enumerate(era5_times):
        vt_ts = pd.Timestamp(vt)
        vt_iso = vt_ts.strftime("%Y-%m-%dT%H:%M:%S")
        z500_gpm = ds_era5["geopotential"].sel(level=500).isel(time=ti).values.astype(np.float64) / G0
        u_lev = {lv: ds_era5["u_component_of_wind"].sel(level=lv).isel(time=ti).values for lv in [200, 300, 400, 500, 600, 700, 850]}
        v_lev = {lv: ds_era5["v_component_of_wind"].sel(level=lv).isel(time=ti).values for lv in [200, 300, 400, 500, 600, 700, 850]}
        mslp_2d = ds_era5["mean_sea_level_pressure"].isel(time=ti).values
        if vt_iso in SYNOPTIC_VALID_TIMES:
            si = SYNOPTIC_VALID_TIMES.index(vt_iso)
            era5_z500_sync[si] = z500_gpm.astype(np.float32)
            era5_u500_sync[si] = u_lev[500].astype(np.float32)
            era5_v500_sync[si] = v_lev[500].astype(np.float32)
            era5_mslp_sync[si] = (mslp_2d / 100.0 if np.nanmax(mslp_2d) > 2000.0 else mslp_2d).astype(np.float32)

        if vt_ts not in ib_lookup:
            continue
        obs = ib_lookup[vt_ts]
        q_mid = np.mean([ds_era5["specific_humidity"].sel(level=lv).isel(time=ti).values for lv in [850, 700, 600, 500]], axis=0)
        t_warm = np.mean([ds_era5["temperature"].sel(level=lv).isel(time=ti).values for lv in [500, 400, 300]], axis=0)
        w500 = ds_era5["vertical_velocity"].sel(level=500).isel(time=ti).values
        u10 = ds_era5["10m_u_component_of_wind"].isel(time=ti).values
        v10 = ds_era5["10m_v_component_of_wind"].isel(time=ti).values
        sst_2d = ds_era5["sea_surface_temperature"].isel(time=ti).values
        pr_2d = ds_era5["total_precipitation_6hr"].isel(time=ti).values if "total_precipitation_6hr" in ds_era5 else None

        snap, flds = _compute_snapshot(
            obs["lat"], obs["lon"], lat, lon, lat2d, lon2d, cos_lat2d, land_mask, land_lats, land_lons,
            mslp_2d, u10, v10, u_lev, v_lev, w500, q_mid, t_warm, z500_gpm, pr_2d, sst_2d,
        )
        row = {
            "dataset": "era5_benchmark",
            "model": "era5",
            "experiment": "reanalysis",
            "init_time": "",
            "member": -1,
            "model_slot": -1,
            "lead_hours": -1,
            "valid_time": vt_iso,
            "center_lat": obs["lat"],
            "center_lon": obs["lon"],
            "track_error_km": 0.0,
            "head_vmax_kt": obs["vmax_kt"],
            "head_vmax_ms": obs["vmax_kt"] * KT_TO_MS if np.isfinite(obs["vmax_kt"]) else float("nan"),
            "head_mslp_hpa": obs["mslp_hpa"],
            "head_rmw_km": obs["rmw_km"],
            "head_r50_ne_km": obs["r50_ne"], "head_r50_se_km": obs["r50_se"],
            "head_r50_sw_km": obs["r50_sw"], "head_r50_nw_km": obs["r50_nw"],
            "ibtracs_lat": obs["lat"], "ibtracs_lon": obs["lon"],
            "ibtracs_vmax_kt": obs["vmax_kt"],
            "ibtracs_vmax_ms": obs["vmax_kt"] * KT_TO_MS if np.isfinite(obs["vmax_kt"]) else float("nan"),
            "ibtracs_mslp_hpa": obs["mslp_hpa"],
            **snap,
        }
        diag_rows.append(row)
        site_rows.extend(
            _extract_site_rows(
                "era5_benchmark", "era5", "reanalysis", "", -1, -1, vt_iso,
                obs["lat"], obs["lon"],
                (obs["r34_ne"], obs["r34_se"], obs["r34_sw"], obs["r34_nw"]),
                (obs["r50_ne"], obs["r50_se"], obs["r50_sw"], obs["r50_nw"]),
                (obs["r64_ne"], obs["r64_se"], obs["r64_sw"], obs["r64_nw"]),
                lat, lon, flds.get("spd10"), sites,
            )
        )

    synoptic_store["era5_z500_gpm"] = era5_z500_sync
    synoptic_store["era5_u500_ms"] = era5_u500_sync
    synoptic_store["era5_v500_ms"] = era5_v500_sync
    synoptic_store["era5_mslp_hpa"] = era5_mslp_sync
    ds_era5.close()
    del ds_era5
    gc.collect()

    # 3. 逐组处理两套山陀儿 0.25° WNC <2024 32 成员集合
    for idx_s, spec in enumerate(KRATHON_ENSEMBLE_SPECS, start=1):
        ds_name = spec["dataset"]
        nc_path = data_dir / spec["nc_file"]
        csv_path = data_dir / spec["csv_file"]
        if not nc_path.exists() or not csv_path.exists():
            print(f"[skip] Missing {nc_path.name} or {csv_path.name}", flush=True)
            continue

        t0_ds = time.time()
        print(f"[{idx_s + 1}/3] Processing {ds_name} ({nc_path.name})...", flush=True)
        trk_all = pd.read_csv(csv_path)
        trk = trk_all[trk_all["track_id"].astype(str) == krathon_tid].copy()
        trk["valid_time"] = pd.to_datetime(trk["valid_time"])
        init_ts = pd.Timestamp(spec["init_time"])
        trk["lead_hours"] = ((trk["valid_time"] - init_ts).dt.total_seconds() / 3600.0).round().astype(int)
        trk_lookup: dict[tuple[int, int], pd.Series] = {}
        for _, r in trk.iterrows():
            trk_lookup[(int(r["member"]), int(r["lead_hours"]))] = r

        ds = _open_nc(str(nc_path))
        members = [int(m) for m in ds["member"].values]
        td_hours = [int(round(float(t / np.timedelta64(1, "h")))) for t in ds["time"].values]
        ds_lat = ds["lat"].values.astype(np.float64)
        ds_lon = ds["lon"].values.astype(np.float64)
        assert np.allclose(ds_lat, lat) and np.allclose(ds_lon, lon), "Ensemble lat/lon grid mismatch vs ERA5!"

        # 按变量批量加载，避免跨成员重复解压
        mslp_all = ds["mean_sea_level_pressure"].transpose("member", "time", "lat", "lon").values
        u10_all = ds["10m_u_component_of_wind"].transpose("member", "time", "lat", "lon").values
        v10_all = ds["10m_v_component_of_wind"].transpose("member", "time", "lat", "lon").values
        pr_all = ds["total_precipitation_6hr"].transpose("member", "time", "lat", "lon").values if "total_precipitation_6hr" in ds else None
        sst_all = ds["sea_surface_temperature"].transpose("member", "time", "lat", "lon").values if "sea_surface_temperature" in ds else None

        u_all = {lv: ds["u_component_of_wind"].sel(level=lv).transpose("member", "time", "lat", "lon").values for lv in [200, 300, 400, 500, 600, 700, 850]}
        v_all = {lv: ds["v_component_of_wind"].sel(level=lv).transpose("member", "time", "lat", "lon").values for lv in [200, 300, 400, 500, 600, 700, 850]}
        w500_all = ds["vertical_velocity"].sel(level=500).transpose("member", "time", "lat", "lon").values
        q_mid_all = np.mean([ds["specific_humidity"].sel(level=lv).transpose("member", "time", "lat", "lon").values for lv in [850, 700, 600, 500]], axis=0)
        t_warm_all = np.mean([ds["temperature"].sel(level=lv).transpose("member", "time", "lat", "lon").values for lv in [500, 400, 300]], axis=0)
        z500_all = ds["geopotential"].sel(level=500).transpose("member", "time", "lat", "lon").values.astype(np.float32) / np.float32(G0)
        ds.close()

        # 保存关键同步时刻的全 32 成员 500 hPa 位势高度与风场（支持任意轨迹分群合成）
        z500_sync = np.full((len(SYNOPTIC_VALID_TIMES), len(members), len(lat), len(lon)), np.nan, dtype=np.float32)
        u500_sync = np.full_like(z500_sync, np.nan)
        v500_sync = np.full_like(z500_sync, np.nan)
        for ti, lh in enumerate(td_hours):
            vt_iso = (init_ts + pd.Timedelta(hours=lh)).strftime("%Y-%m-%dT%H:%M:%S")
            if vt_iso in SYNOPTIC_VALID_TIMES:
                si = SYNOPTIC_VALID_TIMES.index(vt_iso)
                z500_sync[si] = z500_all[:, ti]
                u500_sync[si] = u_all[500][:, ti].astype(np.float32)
                v500_sync[si] = v_all[500][:, ti].astype(np.float32)
        synoptic_store[f"{ds_name}_z500_gpm"] = z500_sync
        synoptic_store[f"{ds_name}_u500_ms"] = u500_sync
        synoptic_store[f"{ds_name}_v500_ms"] = v500_sync

        for mi, m_id in enumerate(members):
            for ti, lh in enumerate(td_hours):
                vt_ts = init_ts + pd.Timedelta(hours=lh)
                vt_iso = vt_ts.strftime("%Y-%m-%dT%H:%M:%S")
                tr = trk_lookup.get((m_id, lh))
                if tr is not None:
                    c_lat = _safe_float(tr["lat"])
                    c_lon = _safe_float(tr["lon"])
                    h_vmax_kt = _safe_float(tr["maximum_sustained_wind_speed_knots"])
                    h_mslp = _safe_float(tr["minimum_sea_level_pressure_hpa"])
                    h_rmw = _safe_float(tr.get("radius_of_maximum_winds_km"))
                    r34_q = tuple(_safe_float(tr.get(f"radius_34_knot_winds_{q}_km")) for q in ("ne", "se", "sw", "nw"))
                    r50_q = tuple(_safe_float(tr.get(f"radius_50_knot_winds_{q}_km")) for q in ("ne", "se", "sw", "nw"))
                    r64_q = tuple(_safe_float(tr.get(f"radius_64_knot_winds_{q}_km")) for q in ("ne", "se", "sw", "nw"))
                    m_slot = int(tr.get("model_slot", m_id // 8 + 1))
                else:
                    c_lat = c_lon = h_vmax_kt = h_mslp = h_rmw = float("nan")
                    r34_q = r50_q = r64_q = (float("nan"),) * 4
                    m_slot = m_id // 8 + 1

                obs = ib_lookup.get(vt_ts)
                if obs is not None and np.isfinite(c_lat) and np.isfinite(c_lon):
                    trk_err = float(great_circle_distance_km(c_lat, c_lon, obs["lat"], obs["lon"]))
                else:
                    trk_err = float("nan")

                u_slice = {lv: u_all[lv][mi, ti] for lv in u_all}
                v_slice = {lv: v_all[lv][mi, ti] for lv in v_all}
                snap, flds = _compute_snapshot(
                    c_lat, c_lon, lat, lon, lat2d, lon2d, cos_lat2d, land_mask, land_lats, land_lons,
                    mslp_all[mi, ti], u10_all[mi, ti], v10_all[mi, ti],
                    u_slice, v_slice, w500_all[mi, ti], q_mid_all[mi, ti], t_warm_all[mi, ti],
                    z500_all[mi, ti].astype(np.float64),
                    pr_all[mi, ti] if pr_all is not None else None,
                    sst_all[mi, ti] if sst_all is not None else None,
                )
                diag_rows.append(
                    {
                        "dataset": ds_name,
                        "model": spec["model"],
                        "experiment": spec["experiment"],
                        "init_time": spec["init_time"],
                        "member": m_id,
                        "model_slot": m_slot,
                        "lead_hours": lh,
                        "valid_time": vt_iso,
                        "center_lat": c_lat,
                        "center_lon": c_lon,
                        "track_error_km": trk_err,
                        "head_vmax_kt": h_vmax_kt,
                        "head_vmax_ms": h_vmax_kt * KT_TO_MS if np.isfinite(h_vmax_kt) else float("nan"),
                        "head_mslp_hpa": h_mslp,
                        "head_rmw_km": h_rmw,
                        "head_r50_ne_km": r50_q[0], "head_r50_se_km": r50_q[1],
                        "head_r50_sw_km": r50_q[2], "head_r50_nw_km": r50_q[3],
                        "ibtracs_lat": obs["lat"] if obs else float("nan"),
                        "ibtracs_lon": obs["lon"] if obs else float("nan"),
                        "ibtracs_vmax_kt": obs["vmax_kt"] if obs else float("nan"),
                        "ibtracs_vmax_ms": obs["vmax_kt"] * KT_TO_MS if (obs and np.isfinite(obs["vmax_kt"])) else float("nan"),
                        "ibtracs_mslp_hpa": obs["mslp_hpa"] if obs else float("nan"),
                        **snap,
                    }
                )
                site_rows.extend(
                    _extract_site_rows(
                        ds_name, spec["model"], spec["experiment"], spec["init_time"],
                        m_id, lh, vt_iso, c_lat, c_lon, r34_q, r50_q, r64_q,
                        lat, lon, flds.get("spd10"), sites,
                    )
                )

        del mslp_all, u10_all, v10_all, pr_all, sst_all, u_all, v_all, w500_all, q_mid_all, t_warm_all, z500_all
        gc.collect()
        print(f"  [done] {ds_name} in {time.time() - t0_ds:.1f}s", flush=True)

    df_diag = _add_translation_motion(pd.DataFrame(diag_rows))
    df_sites = pd.DataFrame(site_rows)

    diag_csv = out_dir / "krathon_0p25_member_diagnostics.csv"
    sites_csv = out_dir / "krathon_0p25_offshore_wind_sites.csv"
    npz_path = out_dir / "krathon_0p25_synoptic_2d.npz"

    df_diag.to_csv(diag_csv, index=False)
    df_sites.to_csv(sites_csv, index=False)
    np.savez_compressed(npz_path, **synoptic_store)
    print(
        f"[complete] Saved {diag_csv.name} ({len(df_diag)} rows), {sites_csv.name} ({len(df_sites)} rows), "
        f"{npz_path.name} ({npz_path.stat().st_size / (1024**2):.2f} MB) in {time.time() - t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
