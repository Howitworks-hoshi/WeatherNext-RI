"""2024 台风“山陀儿”（Krathon, 2418）样本外压力测试统计分析、双台风（摩羯 vs 山陀儿）对比与论文级出图脚本。

输入：
- `krathon_0p25_member_diagnostics.csv`
- `krathon_0p25_offshore_wind_sites.csv`
- `krathon_0p25_synoptic_2d.npz`
- （可选）`yagi_0p25_member_diagnostics.csv` 与 `stage1_track_intensity_skill.csv`（用于同口径双台风对比）

输出表格（`--out-tables-dir`）：
1. `krathon_track_intensity_skill.csv` — 按起报时刻与预报时效汇总的路径误差、集合离散度、移速、诊断头/网格强度、切变、水汽、海温与深层引导气流
2. `krathon_member_summary.csv` — 逐成员（64 成员）RI 达标、停滞最低移速、最西经度、高雄最近距离与到达时间误差、登陆前衰减幅度及关键天气尺度高度
3. `krathon_vs_yagi_comparison.csv` — 严格样本外 `WNC <2024` 在“摩羯（稳定副高）”与“山陀儿（弱引导鞍型场急转向）”上的同口径预报表现对照表
4. `krathon_offshore_wind_risk.csv` — 高雄/云林/彰化三点位的四象限 R34/R50/R64 覆盖概率与峰值触发时效分布
5. `krathon_key_metrics.json` — 全部核心定量指标（供报告撰写直接核查引用）

输出图件（`--out-fig-dir`，300-DPI PNG + PDF）：
- `fig7_krathon_stress_test.{png,pdf}` — (a) 路径集合与 90° 急转向登陆高雄；(b) 急剧增强与登陆前意外衰减双阶段强度演变；(c) 停滞移速与深层引导气流坍塌；(d) 滞留衰减期物理因子（切变、中低层水汽、核心 SST vs ERA5）
- `fig8_krathon_steering_yagi_compare.{png,pdf}` — (a) 2024-10-01/02 500 hPa 鞍型场位势高度 ERA5 vs WNC 合成与偏差；(b) 成员路径分岔与 500 hPa 副高/北槽引导相关性；(c) 摩羯 vs 山陀儿路径误差与集合离散度对比；(d) 台湾海峡风电走廊 R50 切出预警概率与时间离散度
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import yaml

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[1]
KT_TO_MS = 0.514444
KAOHSIUNG_LAT, KAOHSIUNG_LON = 22.55, 120.28  # 高雄小港/旗津登陆海岸参考点
KAOHSIUNG_LANDFALL_UTC = pd.Timestamp("2024-10-03T06:00:00")

PAL = {
    "black": "#1A1A1A",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "vermilion": "#D55E00",
    "orange": "#E69F00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gray": "#666666",
    "lightgray": "#D9D9D9",
}


def great_circle_km(lat1, lon1, lat2, lon2):
    phi1 = np.deg2rad(np.asarray(lat1, dtype=np.float64))
    phi2 = np.deg2rad(np.asarray(lat2, dtype=np.float64))
    dphi = phi2 - phi1
    dlam = np.deg2rad(np.asarray(lon2, dtype=np.float64) - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  [fig] Saved {stem}.png / .pdf", flush=True)


def _compute_track_spread_km(lats: np.ndarray, lons: np.ndarray) -> float:
    m = np.isfinite(lats) & np.isfinite(lons)
    if np.sum(m) < 2:
        return float("nan")
    mlat, mlon = float(np.mean(lats[m])), float(np.mean(lons[m]))
    d = great_circle_km(lats[m], lons[m], mlat, mlon)
    return float(np.sqrt(np.mean(d ** 2)))


def _add_24h_dvmax(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["dataset", "member", "valid_time"]).copy()
    out["dvmax_24h_kt"] = np.nan
    for (_, _), grp in out.groupby(["dataset", "member"], sort=False):
        vt = pd.to_datetime(grp["valid_time"])
        vmap = dict(zip(vt, grp["head_vmax_kt"]))
        vals = []
        for t, cur_v in zip(vt, grp["head_vmax_kt"]):
            prev = vmap.get(t - pd.Timedelta(hours=24), np.nan)
            vals.append(float(cur_v - prev) if (np.isfinite(cur_v) and np.isfinite(prev)) else np.nan)
        out.loc[grp.index, "dvmax_24h_kt"] = vals
    return out


def compute_tables(
    df_k: pd.DataFrame,
    df_sites: pd.DataFrame,
    df_yagi: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    df_k = _add_24h_dvmax(df_k)
    df_k["valid_dt"] = pd.to_datetime(df_k["valid_time"])

    era5 = df_k[df_k["dataset"] == "era5_benchmark"].sort_values("valid_dt").copy()
    era5_by_vt = {pd.Timestamp(r["valid_dt"]): r for _, r in era5.iterrows()}

    # 1. Lead-by-lead skill table
    skill_rows = []
    for ds_name in ["krathon_wnc_ctrl_0928T12Z", "krathon_wnc_ctrl_0930T00Z"]:
        sub_ds = df_k[df_k["dataset"] == ds_name]
        if sub_ds.empty:
            continue
        for lh, g in sub_ds.groupby("lead_hours"):
            vt = pd.Timestamp(g["valid_dt"].iloc[0])
            er = era5_by_vt.get(vt)
            tr_err = g["track_error_km"].dropna()
            spread_km = _compute_track_spread_km(g["center_lat"].to_numpy(), g["center_lon"].to_numpy())
            rmse_trk = float(np.sqrt(np.mean(tr_err ** 2))) if len(tr_err) else float("nan")
            ib_v = float(g["ibtracs_vmax_kt"].dropna().iloc[0]) if g["ibtracs_vmax_kt"].notna().any() else float("nan")
            ib_p = float(g["ibtracs_mslp_hpa"].dropna().iloc[0]) if g["ibtracs_mslp_hpa"].notna().any() else float("nan")
            skill_rows.append(
                {
                    "dataset": ds_name,
                    "init_time": str(g["init_time"].iloc[0]),
                    "lead_hours": int(lh),
                    "valid_time": vt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "n_tracked": int(g["center_lat"].notna().sum()),
                    "track_error_mean_km": float(tr_err.mean()) if len(tr_err) else float("nan"),
                    "track_error_median_km": float(tr_err.median()) if len(tr_err) else float("nan"),
                    "track_error_rmse_km": rmse_km if (rmse_km := rmse_trk) else float("nan"),
                    "track_spread_km": spread_km,
                    "spread_skill_ratio": float(spread_km / rmse_trk) if (np.isfinite(spread_km) and np.isfinite(rmse_trk) and rmse_trk > 0) else float("nan"),
                    "ens_mean_lat": float(g["center_lat"].mean()),
                    "ens_mean_lon": float(g["center_lon"].mean()),
                    "ibtracs_lat": float(g["ibtracs_lat"].dropna().iloc[0]) if g["ibtracs_lat"].notna().any() else float("nan"),
                    "ibtracs_lon": float(g["ibtracs_lon"].dropna().iloc[0]) if g["ibtracs_lon"].notna().any() else float("nan"),
                    "head_vmax_mean_kt": float(g["head_vmax_kt"].mean()),
                    "head_vmax_std_kt": float(g["head_vmax_kt"].std(ddof=1)),
                    "head_vmax_q25_kt": float(g["head_vmax_kt"].quantile(0.25)),
                    "head_vmax_q75_kt": float(g["head_vmax_kt"].quantile(0.75)),
                    "head_vmax_bias_kt": float(g["head_vmax_kt"].mean() - ib_v) if np.isfinite(ib_v) else float("nan"),
                    "ibtracs_vmax_kt": ib_v,
                    "head_mslp_mean_hpa": float(g["head_mslp_hpa"].mean()),
                    "head_mslp_bias_hpa": float(g["head_mslp_hpa"].mean() - ib_p) if np.isfinite(ib_p) else float("nan"),
                    "ibtracs_mslp_hpa": ib_p,
                    "grid_vmax_10m_mean_ms": float(g["grid_vmax_10m_ms"].mean()),
                    "grid_mslp_mean_hpa": float(g["grid_mslp_hpa"].mean()),
                    "era5_grid_vmax_10m_ms": float(er["grid_vmax_10m_ms"]) if er is not None else float("nan"),
                    "era5_grid_mslp_hpa": float(er["grid_mslp_hpa"]) if er is not None else float("nan"),
                    "trans_speed_mean_ms": float(g["trans_speed_ms"].mean()),
                    "trans_speed_q25_ms": float(g["trans_speed_ms"].quantile(0.25)),
                    "trans_speed_q75_ms": float(g["trans_speed_ms"].quantile(0.75)),
                    "ibtracs_trans_speed_ms": float(er["trans_speed_ms"]) if er is not None else float("nan"),
                    "steer_deep_u_mean_ms": float(g["steer_deep_u_ms"].mean()),
                    "steer_deep_v_mean_ms": float(g["steer_deep_v_ms"].mean()),
                    "steer_deep_mag_mean_ms": float(g["steer_deep_mag_ms"].mean()),
                    "era5_steer_deep_u_ms": float(er["steer_deep_u_ms"]) if er is not None else float("nan"),
                    "era5_steer_deep_v_ms": float(er["steer_deep_v_ms"]) if er is not None else float("nan"),
                    "era5_steer_deep_mag_ms": float(er["steer_deep_mag_ms"]) if er is not None else float("nan"),
                    "env_vws_mean_ms": float(g["env_vws_mag_ms"].mean()),
                    "era5_vws_ms": float(er["env_vws_mag_ms"]) if er is not None else float("nan"),
                    "core_q_200km_mean_gkg": float(g["core_q_200km_gkg"].mean()),
                    "era5_q_200km_gkg": float(er["core_q_200km_gkg"]) if er is not None else float("nan"),
                    "core_sst_mean_c": float(g["core_sst_c"].mean()),
                    "era5_sst_c": float(er["core_sst_c"]) if er is not None else float("nan"),
                    "core_max_zeta850_mean": float(g["core_max_zeta850_1e4s1"].mean()),
                    "era5_max_zeta850": float(er["core_max_zeta850_1e4s1"]) if er is not None else float("nan"),
                    "z500_east_ridge_mean": float(g["z500_east_ridge_gpm"].mean()),
                    "z500_north_trough_mean": float(g["z500_north_trough_gpm"].mean()),
                    "era5_z500_east_ridge": float(er["z500_east_ridge_gpm"]) if er is not None else float("nan"),
                    "era5_z500_north_trough": float(er["z500_north_trough_gpm"]) if er is not None else float("nan"),
                    "ri_prob_24h": float((g["dvmax_24h_kt"] >= 30.0).mean()) if g["dvmax_24h_kt"].notna().any() else float("nan"),
                }
            )
    df_skill = pd.DataFrame(skill_rows)

    # 2. Per-member summary table (track regimes, stall, Kaohsiung timing, RI, pre-landfall decay)
    mem_rows = []
    for ds_name in ["krathon_wnc_ctrl_0928T12Z", "krathon_wnc_ctrl_0930T00Z"]:
        sub_ds = df_k[df_k["dataset"] == ds_name]
        for m_id, g in sub_ds.groupby("member"):
            g = g.sort_values("valid_dt")
            valid_pos = g.dropna(subset=["center_lat", "center_lon"])
            if valid_pos.empty:
                continue
            d_khh = great_circle_km(valid_pos["center_lat"], valid_pos["center_lon"], KAOHSIUNG_LAT, KAOHSIUNG_LON)
            i_min = int(np.argmin(d_khh))
            min_d_khh = float(d_khh[i_min])
            t_min_khh = pd.Timestamp(valid_pos["valid_dt"].iloc[i_min])
            timing_err_h = float((t_min_khh - KAOHSIUNG_LANDFALL_UTC).total_seconds() / 3600.0)

            # 2024-10-01 00Z..2024-10-02 18Z 滞留窗口
            stall_win = g[(g["valid_dt"] >= pd.Timestamp("2024-10-01T00:00:00")) & (g["valid_dt"] <= pd.Timestamp("2024-10-02T18:00:00"))]
            min_spd_stall = float(stall_win["trans_speed_ms"].min()) if stall_win["trans_speed_ms"].notna().any() else float("nan")
            mean_spd_stall = float(stall_win["trans_speed_ms"].mean()) if stall_win["trans_speed_ms"].notna().any() else float("nan")

            # 最西经度与 10-03 06Z 位置（判断转向到台湾西岸 vs 偏东掠过台湾东岸 vs 偏西进大陆/台湾海峡）
            westmost_lon = float(valid_pos["center_lon"].min())
            at_lf = g[g["valid_dt"] == KAOHSIUNG_LANDFALL_UTC]
            lat_lf = float(at_lf["center_lat"].iloc[0]) if len(at_lf) else float("nan")
            lon_lf = float(at_lf["center_lon"].iloc[0]) if len(at_lf) else float("nan")
            vmax_lf = float(at_lf["head_vmax_kt"].iloc[0]) if len(at_lf) else float("nan")

            # 经过 22.5°N（高雄纬度）时的插值经度（判断是否命中台湾西岸/高雄 119.5–121.0°E）
            lon_at_22p5 = float("nan")
            lats_arr = valid_pos["center_lat"].to_numpy()
            lons_arr = valid_pos["center_lon"].to_numpy()
            for ii in range(len(lats_arr) - 1):
                if (lats_arr[ii] <= 22.5 <= lats_arr[ii + 1]) or (lats_arr[ii] >= 22.5 >= lats_arr[ii + 1]):
                    frac = (22.5 - lats_arr[ii]) / (lats_arr[ii + 1] - lats_arr[ii] + 1e-12)
                    lon_at_22p5 = float(lons_arr[ii] + frac * (lons_arr[ii + 1] - lons_arr[ii]))
                    break

            # 客观路径分群：
            # - "SW_Taiwan_Recurve"：先西行进入 120.8°E 以西（或距高雄 <=150 km）且在 22.5°N 穿过 119.5–121.5°E
            # - "East_of_Taiwan"：穿过 22.5°N 时在 121.5°E 以东（或始终在 121.5°E 以东）
            # - "West_SCS_Strait"：穿过 22.5°N 时在 119.5°E 以西，或未越过 22.5°N 且最终偏西 (<119.5°E)
            if min_d_khh <= 150.0 or (np.isfinite(lon_at_22p5) and 119.5 <= lon_at_22p5 <= 121.5):
                regime = "SW_Taiwan_Hit"
            elif (np.isfinite(lon_at_22p5) and lon_at_22p5 > 121.5) or (not np.isfinite(lon_at_22p5) and float(valid_pos["center_lon"].iloc[-1]) > 121.5):
                regime = "East_of_Taiwan"
            else:
                regime = "West_SCS_Strait"

            peak_vmax_kt = float(g["head_vmax_kt"].max())
            max_dv24 = float(g["dvmax_24h_kt"].max()) if g["dvmax_24h_kt"].notna().any() else float("nan")
            # 登陆前衰减：2024-09-30 18Z~10-01 06Z 峰值至 2024-10-03 06Z 的风速降幅
            peak_pre = g[(g["valid_dt"] >= pd.Timestamp("2024-09-30T06:00:00")) & (g["valid_dt"] <= pd.Timestamp("2024-10-01T12:00:00"))]["head_vmax_kt"].max()
            decay_kt = float(vmax_lf - peak_pre) if (np.isfinite(vmax_lf) and np.isfinite(peak_pre)) else float("nan")

            # 2024-10-01 00Z..10-02 00Z 引导气流与 500 hPa 高度（用于路径分岔归因）
            st_win = g[(g["valid_dt"] >= pd.Timestamp("2024-10-01T00:00:00")) & (g["valid_dt"] <= pd.Timestamp("2024-10-02T00:00:00"))]
            mem_rows.append(
                {
                    "dataset": ds_name,
                    "member": int(m_id),
                    "model_slot": int(g["model_slot"].iloc[0]),
                    "regime": regime,
                    "westmost_lon": westmost_lon,
                    "lon_at_22p5N": lon_at_22p5,
                    "lat_oct03_06Z": lat_lf,
                    "lon_oct03_06Z": lon_lf,
                    "min_dist_kaohsiung_km": min_d_khh,
                    "time_min_dist_kaohsiung": t_min_khh.strftime("%Y-%m-%dT%H:%M:%S"),
                    "kaohsiung_timing_err_h": timing_err_h,
                    "min_trans_speed_stall_ms": min_spd_stall,
                    "mean_trans_speed_stall_ms": mean_spd_stall,
                    "peak_vmax_kt": peak_vmax_kt,
                    "max_dvmax_24h_kt": max_dv24,
                    "ri_hit_30kt": int(np.isfinite(max_dv24) and max_dv24 >= 30.0),
                    "vmax_oct03_06Z_kt": vmax_lf,
                    "decay_peak_to_lf_kt": decay_kt,
                    "stall_steer_u_ms": float(st_win["steer_deep_u_ms"].mean()),
                    "stall_steer_v_ms": float(st_win["steer_deep_v_ms"].mean()),
                    "stall_steer_mag_ms": float(st_win["steer_deep_mag_ms"].mean()),
                    "stall_z500_east_gpm": float(st_win["z500_east_ridge_gpm"].mean()),
                    "stall_z500_north_gpm": float(st_win["z500_north_trough_gpm"].mean()),
                    "stall_vws_ms": float(stall_win["env_vws_mag_ms"].mean()),
                    "stall_q200_gkg": float(stall_win["core_q_200km_gkg"].mean()),
                    "stall_sst_c": float(stall_win["core_sst_c"].mean()),
                }
            )
    df_mem = pd.DataFrame(mem_rows)

    # 3. Offshore wind risk table (Kaohsiung / Yunlin / Changhua)
    site_summary_rows = []
    for ds_name in ["krathon_wnc_ctrl_0928T12Z", "krathon_wnc_ctrl_0930T00Z"]:
        s_ds = df_sites[df_sites["dataset"] == ds_name]
        for site_id, g_s in s_ds.groupby("site_id"):
            # Any-time trigger probability across 120h + peak single-time probability + timing spread of first R50 hit
            mem_any_r34 = g_s.groupby("member")["in_r34"].max()
            mem_any_r50 = g_s.groupby("member")["in_r50"].max()
            mem_any_r64 = g_s.groupby("member")["in_r64"].max()
            by_t = g_s.groupby("valid_time")[["in_r34", "in_r50", "in_r64", "grid_v10_ms"]].mean()
            peak_r50_t = str(by_t["in_r50"].idxmax()) if len(by_t) else ""
            peak_r50_p = float(by_t["in_r50"].max()) if len(by_t) else float("nan")
            first_r50_leads = []
            for _, gm in g_s.groupby("member"):
                hits = gm[gm["in_r50"] == 1].sort_values("lead_hours")
                if not hits.empty:
                    first_r50_leads.append(int(hits["lead_hours"].iloc[0]))
            site_summary_rows.append(
                {
                    "dataset": ds_name,
                    "site_id": site_id,
                    "site_label": str(g_s["site_label"].iloc[0]),
                    "any_r34_prob": float(mem_any_r34.mean()),
                    "any_r50_prob": float(mem_any_r50.mean()),
                    "any_r64_prob": float(mem_any_r64.mean()),
                    "peak_single_time_r50_prob": peak_r50_p,
                    "peak_r50_valid_time": peak_r50_t,
                    "first_r50_lead_mean_h": float(np.mean(first_r50_leads)) if first_r50_leads else float("nan"),
                    "first_r50_lead_std_h": float(np.std(first_r50_leads, ddof=1)) if len(first_r50_leads) >= 2 else float("nan"),
                    "first_r50_lead_iqr_h": float(np.percentile(first_r50_leads, 75) - np.percentile(first_r50_leads, 25)) if len(first_r50_leads) >= 2 else float("nan"),
                    "max_grid_v10_mean_ms": float(g_s.groupby("member")["grid_v10_ms"].max().mean()),
                }
            )
    df_site_risk = pd.DataFrame(site_summary_rows)

    # 4. Yagi vs Krathon strict <2024 OOS comparison table
    comp_rows = []
    target_leads = [24, 48, 72, 96, 120]
    for ds_name in ["krathon_wnc_ctrl_0928T12Z", "krathon_wnc_ctrl_0930T00Z"]:
        sk = df_skill[df_skill["dataset"] == ds_name]
        for lh in target_leads:
            r = sk[sk["lead_hours"] == lh]
            if r.empty:
                continue
            r0 = r.iloc[0]
            comp_rows.append(
                {
                    "storm": "Krathon (2024)",
                    "synoptic_regime": "Weak steering col + 90-deg recurvature",
                    "dataset": ds_name,
                    "lead_hours": lh,
                    "track_error_mean_km": float(r0["track_error_mean_km"]),
                    "track_spread_km": float(r0["track_spread_km"]),
                    "spread_skill_ratio": float(r0["spread_skill_ratio"]),
                    "head_vmax_bias_kt": float(r0["head_vmax_bias_kt"]),
                    "head_vmax_mean_kt": float(r0["head_vmax_mean_kt"]),
                    "ibtracs_vmax_kt": float(r0["ibtracs_vmax_kt"]),
                }
            )
    if df_yagi is not None:
        for ds_name in ["wnc_ctrl_0902T12Z", "wnc_ctrl_0903T00Z", "wnc_ctrl_0903T12Z"]:
            sub_y = df_yagi[df_yagi["dataset"] == ds_name]
            for lh in target_leads:
                g = sub_y[sub_y["lead_hours"] == lh]
                if g.empty:
                    continue
                tr_err = g["track_err_km"].dropna()
                spr = _compute_track_spread_km(g["lat"].to_numpy(), g["lon"].to_numpy())
                rmse = float(np.sqrt(np.mean(tr_err ** 2))) if len(tr_err) else float("nan")
                ib_v = float(g["ib_vmax_kt"].dropna().iloc[0]) if g["ib_vmax_kt"].notna().any() else float("nan")
                comp_rows.append(
                    {
                        "storm": "Yagi (2024)",
                        "synoptic_regime": "Stable subtropical ridge (straight WNW)",
                        "dataset": ds_name,
                        "lead_hours": lh,
                        "track_error_mean_km": float(tr_err.mean()) if len(tr_err) else float("nan"),
                        "track_spread_km": spr,
                        "spread_skill_ratio": float(spr / rmse) if (np.isfinite(spr) and np.isfinite(rmse) and rmse > 0) else float("nan"),
                        "head_vmax_bias_kt": float(g["head_vmax_kt"].mean() - ib_v) if np.isfinite(ib_v) else float("nan"),
                        "head_vmax_mean_kt": float(g["head_vmax_kt"].mean()),
                        "ibtracs_vmax_kt": ib_v,
                    }
                )
    df_comp = pd.DataFrame(comp_rows)

    # 5. Key metrics JSON for exact verification
    ib_peak_idx = era5["ibtracs_vmax_kt"].idxmax()
    ib_peak_row = era5.loc[ib_peak_idx]
    era5_dv = _add_24h_dvmax(era5)
    ib_max_dv24_idx = era5_dv["dvmax_24h_kt"].idxmax()
    ib_max_dv24_row = era5_dv.loc[ib_max_dv24_idx]

    era5_stall = era5[(era5["valid_dt"] >= pd.Timestamp("2024-10-01T00:00:00")) & (era5["valid_dt"] <= pd.Timestamp("2024-10-02T18:00:00"))]
    era5_lf = era5[era5["valid_dt"] == KAOHSIUNG_LANDFALL_UTC]

    key_metrics: dict[str, Any] = {
        "ibtracs_truth": {
            "peak_vmax_kt": float(ib_peak_row["ibtracs_vmax_kt"]),
            "peak_mslp_hpa": float(era5["ibtracs_mslp_hpa"].min()),
            "peak_valid_time": str(ib_peak_row["valid_time"]),
            "max_24h_dvmax_kt": float(ib_max_dv24_row["dvmax_24h_kt"]),
            "max_24h_dvmax_time": str(ib_max_dv24_row["valid_time"]),
            "stall_min_trans_speed_ms": float(era5_stall["trans_speed_ms"].min()),
            "stall_mean_trans_speed_ms": float(era5_stall["trans_speed_ms"].mean()),
            "stall_mean_steer_deep_ms": float(era5_stall["steer_deep_mag_ms"].mean()),
            "stall_mean_vws_ms": float(era5_stall["env_vws_mag_ms"].mean()),
            "stall_mean_q200_gkg": float(era5_stall["core_q_200km_gkg"].mean()),
            "stall_mean_sst_c": float(era5_stall["core_sst_c"].mean()),
            "oct03_06Z_vmax_kt": float(era5_lf["ibtracs_vmax_kt"].iloc[0]) if len(era5_lf) else float("nan"),
        },
        "ensembles": {},
    }
    for ds_name in ["krathon_wnc_ctrl_0928T12Z", "krathon_wnc_ctrl_0930T00Z"]:
        sk = df_skill[df_skill["dataset"] == ds_name]
        mm = df_mem[df_mem["dataset"] == ds_name]
        if sk.empty or mm.empty:
            continue
        sk_stall = sk[(pd.to_datetime(sk["valid_time"]) >= pd.Timestamp("2024-10-01T00:00:00")) & (pd.to_datetime(sk["valid_time"]) <= pd.Timestamp("2024-10-02T18:00:00"))]
        reg_counts = mm["regime"].value_counts().to_dict()
        # 成员相关性（10-03 06Z 经度或高雄最近距离 vs 10-01..02 引导气流/副高/北槽）
        corrs = {}
        for xcol in ["stall_steer_u_ms", "stall_steer_v_ms", "stall_z500_east_gpm", "stall_z500_north_gpm"]:
            valid_c = mm[["lon_oct03_06Z", xcol]].dropna()
            if len(valid_c) >= 5:
                r_val, p_val = stats.pearsonr(valid_c[xcol], valid_c["lon_oct03_06Z"])
                corrs[f"lon_lf_vs_{xcol}"] = {"r": round(float(r_val), 4), "p": round(float(p_val), 6)}
        # 24h RI Brier Score (at observed RI valid times where IBTrACS dvmax_24h >= 30 kt)
        obs_ri_map = dict(zip(era5_dv["valid_time"], (era5_dv["dvmax_24h_kt"] >= 30.0).astype(float)))
        bs_vals = []
        for _, rsk in sk.iterrows():
            vt = rsk["valid_time"]
            if vt in obs_ri_map and np.isfinite(rsk["ri_prob_24h"]) and np.isfinite(obs_ri_map[vt]):
                bs_vals.append((float(rsk["ri_prob_24h"]) - float(obs_ri_map[vt])) ** 2)
        key_metrics["ensembles"][ds_name] = {
            "track_err_km_by_lead": {int(r["lead_hours"]): round(float(r["track_error_mean_km"]), 1) for _, r in sk[sk["lead_hours"].isin([24, 48, 72, 96, 120])].iterrows()},
            "track_spread_km_by_lead": {int(r["lead_hours"]): round(float(r["track_spread_km"]), 1) for _, r in sk[sk["lead_hours"].isin([24, 48, 72, 96, 120])].iterrows()},
            "spread_skill_by_lead": {int(r["lead_hours"]): round(float(r["spread_skill_ratio"]), 3) for _, r in sk[sk["lead_hours"].isin([24, 48, 72, 96, 120])].iterrows()},
            "ri_any_prob": round(float(mm["ri_hit_30kt"].mean()), 4),
            "ri_brier_score": round(float(np.mean(bs_vals)), 4) if bs_vals else None,
            "peak_vmax_mean_kt": round(float(mm["peak_vmax_kt"].mean()), 2),
            "peak_vmax_std_kt": round(float(mm["peak_vmax_kt"].std(ddof=1)), 2),
            "regime_counts": reg_counts,
            "min_dist_kaohsiung_median_km": round(float(mm["min_dist_kaohsiung_km"].median()), 1),
            "kaohsiung_timing_err_mean_h": round(float(mm["kaohsiung_timing_err_h"].mean()), 1),
            "kaohsiung_timing_err_median_h": round(float(mm["kaohsiung_timing_err_h"].median()), 1),
            "kaohsiung_timing_err_iqr_h": round(float(mm["kaohsiung_timing_err_h"].quantile(0.75) - mm["kaohsiung_timing_err_h"].quantile(0.25)), 1),
            "stall_trans_speed_mean_ms": round(float(sk_stall["trans_speed_mean_ms"].mean()), 2),
            "stall_steer_deep_mean_ms": round(float(sk_stall["steer_deep_mag_mean_ms"].mean()), 2),
            "stall_vws_mean_ms": round(float(sk_stall["env_vws_mean_ms"].mean()), 2),
            "stall_q200_mean_gkg": round(float(sk_stall["core_q_200km_mean_gkg"].mean()), 2),
            "stall_sst_mean_c": round(float(sk_stall["core_sst_mean_c"].mean()), 2),
            "oct03_06Z_vmax_mean_kt": round(float(mm["vmax_oct03_06Z_kt"].mean()), 2),
            "decay_peak_to_lf_mean_kt": round(float(mm["decay_peak_to_lf_kt"].mean()), 2),
            "steering_correlations": corrs,
        }

    return df_skill, df_mem, df_comp, df_site_risk, key_metrics


def plot_fig7(
    df_k: pd.DataFrame,
    df_skill: pd.DataFrame,
    syn: Any,
    sites: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), constrained_layout=True)

    lat = syn["lat"]
    lon = syn["lon"]
    land_mask = syn["land_mask"]
    era5 = df_k[df_k["dataset"] == "era5_benchmark"].copy()
    era5["valid_dt"] = pd.to_datetime(era5["valid_time"])
    era5 = era5.sort_values("valid_dt")

    # (a) Track Spaghetti & 90° Recurvature
    ax = axes[0, 0]
    ax.contourf(lon, lat, land_mask, levels=[0.5, 1.5], colors=["#E9E4D8"], zorder=0)
    ax.contour(lon, lat, land_mask, levels=[0.5], colors=["#7A7265"], linewidths=0.7, zorder=1)
    for ds_name, col, lbl in [
        ("krathon_wnc_ctrl_0928T12Z", PAL["blue"], "WNC <2024 init 09-28 12Z (M=32)"),
        ("krathon_wnc_ctrl_0930T00Z", PAL["vermilion"], "WNC <2024 init 09-30 00Z (M=32)"),
    ]:
        sub = df_k[df_k["dataset"] == ds_name]
        for _, gm in sub.groupby("member"):
            gm = gm.sort_values("lead_hours")
            ax.plot(gm["center_lon"], gm["center_lat"], color=col, alpha=0.22, lw=0.8, zorder=2)
        sk = df_skill[df_skill["dataset"] == ds_name].sort_values("lead_hours")
        ax.plot(sk["ens_mean_lon"], sk["ens_mean_lat"], color=col, lw=2.3, label=lbl, zorder=4)
    ax.plot(era5["center_lon"], era5["center_lat"], color=PAL["black"], lw=2.6, label="IBTrACS Best Track", zorder=5)
    daily = era5[era5["valid_dt"].dt.hour == 0]
    ax.scatter(daily["center_lon"], daily["center_lat"], s=36, color=PAL["black"], zorder=6)
    for _, r in daily.iterrows():
        ax.annotate(
            r["valid_dt"].strftime("%m-%d"),
            (r["center_lon"], r["center_lat"]),
            xytext=(5, -9),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold",
            color=PAL["black"],
        )
    for s in sites:
        ax.scatter([s["lon"]], [s["lat"]], marker="^", s=58, color=PAL["green"], edgecolor="white", lw=0.6, zorder=7)
    ax.scatter([], [], marker="^", s=55, color=PAL["green"], label="Taiwan Strait Offshore Wind Sites")
    ax.set_xlim(114.5, 128.0)
    ax.set_ylim(16.0, 27.5)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("(a) Typhoon Krathon (2418) Track Spaghetti & Sharp Recurvature")
    ax.legend(loc="lower left")

    # (b) Intensity Evolution (RI + Pre-Landfall Decay)
    ax = axes[0, 1]
    ax.axvspan(pd.Timestamp("2024-09-29T00:00:00"), pd.Timestamp("2024-09-30T18:00:00"), color="#FDEBD0", alpha=0.45, label="RI Phase")
    ax.axvspan(pd.Timestamp("2024-10-01T00:00:00"), pd.Timestamp("2024-10-03T06:00:00"), color="#D6EAF8", alpha=0.45, label="Stall & Decay Phase")
    for ds_name, col, lbl in [
        ("krathon_wnc_ctrl_0928T12Z", PAL["blue"], "WNC 09-28 12Z Head Vmax (mean ± IQR)"),
        ("krathon_wnc_ctrl_0930T00Z", PAL["vermilion"], "WNC 09-30 00Z Head Vmax (mean ± IQR)"),
    ]:
        sk = df_skill[df_skill["dataset"] == ds_name].copy()
        sk["vt"] = pd.to_datetime(sk["valid_time"])
        ax.plot(sk["vt"], sk["head_vmax_mean_kt"], color=col, lw=2.2, label=lbl)
        ax.fill_between(sk["vt"], sk["head_vmax_q25_kt"], sk["head_vmax_q75_kt"], color=col, alpha=0.18)
        ax.plot(sk["vt"], sk["grid_vmax_10m_mean_ms"] / KT_TO_MS, color=col, lw=1.3, ls=":",
                label=f"{lbl[:10]} 0.25° Grid V10m")
    ax.plot(era5["valid_dt"], era5["ibtracs_vmax_kt"], color=PAL["black"], lw=2.5, marker="o", ms=3.5, label="IBTrACS Vmax (kt)")
    ax.plot(era5["valid_dt"], era5["grid_vmax_10m_ms"] / KT_TO_MS, color=PAL["gray"], lw=1.5, ls="--", label="ERA5 0.25° Grid V10m (kt eq.)")
    ax.axvline(KAOHSIUNG_LANDFALL_UTC, color=PAL["black"], ls=":", lw=1.2)
    ax.text(KAOHSIUNG_LANDFALL_UTC - pd.Timedelta(hours=2), 112, "Actual Landfall\n(10-03 06Z) ", fontsize=7.4, ha="right", va="top", color=PAL["black"])
    ax.set_ylabel("Max Wind Speed (kt)")
    ax.set_ylim(15, 162)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))
    ax.set_title("(b) Dual Intensity Test: RI Explosion & Premature-Landfall Decay")
    ax.legend(loc="upper right", fontsize=6.9, ncol=1)

    # (c) Translation Speed (Stalling) & Deep-Layer Steering Speed
    ax = axes[1, 0]
    ax.axvspan(pd.Timestamp("2024-10-01T00:00:00"), pd.Timestamp("2024-10-02T18:00:00"), color="#D6EAF8", alpha=0.45)
    for ds_name, col, lbl in [
        ("krathon_wnc_ctrl_0928T12Z", PAL["blue"], "WNC 09-28 12Z Translation Speed"),
        ("krathon_wnc_ctrl_0930T00Z", PAL["vermilion"], "WNC 09-30 00Z Translation Speed"),
    ]:
        sk = df_skill[df_skill["dataset"] == ds_name].copy()
        sk["vt"] = pd.to_datetime(sk["valid_time"])
        ax.plot(sk["vt"], sk["trans_speed_mean_ms"], color=col, lw=2.1, label=lbl)
        ax.fill_between(sk["vt"], sk["trans_speed_q25_ms"], sk["trans_speed_q75_ms"], color=col, alpha=0.16)
        ax.plot(sk["vt"], sk["steer_deep_mag_mean_ms"], color=col, lw=1.3, ls="--", label=f"{lbl[:13]} Deep Steering")
    ax.plot(era5["valid_dt"], era5["trans_speed_ms"], color=PAL["black"], lw=2.4, marker="o", ms=3.5, label="IBTrACS Translation Speed")
    ax.plot(era5["valid_dt"], era5["steer_deep_mag_ms"], color=PAL["gray"], lw=1.7, ls="--", label="ERA5 850–300 hPa Steering")
    ax.axhline(2.5, color=PAL["purple"], ls=":", lw=1.2, label="Stall Threshold (2.5 m/s)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_ylim(0, 9.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))
    ax.set_title("(c) Weak-Steering Col & Stalling Speed Fidelity")
    ax.legend(loc="upper left", fontsize=7.0, ncol=2)

    # (d) Physical Decay Drivers during Stall: VWS, Mid-Level Moisture, Core SST
    ax = axes[1, 1]
    sk30 = df_skill[df_skill["dataset"] == "krathon_wnc_ctrl_0930T00Z"].copy()
    sk28 = df_skill[df_skill["dataset"] == "krathon_wnc_ctrl_0928T12Z"].copy()
    sk30["vt"] = pd.to_datetime(sk30["valid_time"])
    sk28["vt"] = pd.to_datetime(sk28["valid_time"])
    ax.axvspan(pd.Timestamp("2024-10-01T00:00:00"), pd.Timestamp("2024-10-03T06:00:00"), color="#D6EAF8", alpha=0.45)
    ax.plot(era5["valid_dt"], era5["env_vws_mag_ms"], color=PAL["black"], lw=2.2, label="ERA5 VWS (200–850 hPa, m/s)")
    ax.plot(sk28["vt"], sk28["env_vws_mean_ms"], color=PAL["blue"], lw=1.8, label="WNC 09-28 VWS (m/s)")
    ax.plot(sk30["vt"], sk30["env_vws_mean_ms"], color=PAL["vermilion"], lw=1.8, label="WNC 09-30 VWS (m/s)")
    ax.plot(era5["valid_dt"], era5["core_q_200km_gkg"], color=PAL["black"], lw=1.7, ls="--", label="ERA5 Core q (850–500 hPa, g/kg)")
    ax.plot(sk30["vt"], sk30["core_q_200km_mean_gkg"], color=PAL["green"], lw=1.8, ls="--", label="WNC 09-30 Core q (g/kg)")
    ax.set_ylabel("VWS (m/s) & Specific Humidity (g/kg)")
    ax.set_ylim(2.2, 13.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(era5["valid_dt"], era5["core_sst_c"], color=PAL["purple"], lw=1.9, ls=":", marker="s", ms=3.0, label="ERA5 Core SST (°C)")
    if sk30["core_sst_mean_c"].notna().any():
        ax2.plot(sk30["vt"], sk30["core_sst_mean_c"], color=PAL["orange"], lw=1.8, ls=":", label="WNC 09-30 Core SST (°C)")
    ax2.set_ylabel("Core SST (°C)", color=PAL["purple"])
    ax2.tick_params(axis="y", labelcolor=PAL["purple"])
    ax2.set_ylim(25.5, 31.8)
    ax.set_title("(d) Pre-Landfall Decay Drivers: VWS, Dry-Air Intrusion & Core SST")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7, ncol=2)

    save_fig(fig, out_dir, "fig7_krathon_stress_test")


def plot_fig8(
    df_mem: pd.DataFrame,
    df_comp: pd.DataFrame,
    df_sites: pd.DataFrame,
    syn: Any,
    out_dir: Path,
) -> None:
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), constrained_layout=True)

    lat = syn["lat"]
    lon = syn["lon"]
    land_mask = syn["land_mask"]
    sync_times = list(syn["synoptic_valid_times"])

    # (a) 2024-10-01 00Z (or 10-02 00Z) 500 hPa Z500 Saddle: WNC 09-28 mean - ERA5 bias + ERA5 contours
    ax = axes[0, 0]
    ti_sync = sync_times.index("2024-10-02T00:00:00") if "2024-10-02T00:00:00" in sync_times else 1
    z_era5 = syn["era5_z500_gpm"][ti_sync]
    u_era5 = syn["era5_u500_ms"][ti_sync]
    v_era5 = syn["era5_v500_ms"][ti_sync]
    z_wnc = np.nanmean(syn["krathon_wnc_ctrl_0928T12Z_z500_gpm"][ti_sync], axis=0)
    diff_z = z_wnc - z_era5
    vlim = max(25.0, float(np.nanpercentile(np.abs(diff_z), 97)))
    cf = ax.contourf(lon, lat, diff_z, levels=np.linspace(-vlim, vlim, 17), cmap="RdBu_r", extend="both", zorder=1)
    ax.contour(lon, lat, land_mask, levels=[0.5], colors=["#333333"], linewidths=0.7, zorder=2)
    cs_e = ax.contour(lon, lat, z_era5, levels=np.arange(5640, 5940, 20), colors=[PAL["black"]], linewidths=1.2, zorder=3)
    ax.clabel(cs_e, fmt="%d", fontsize=7.0, inline=True)
    cs_w = ax.contour(lon, lat, z_wnc, levels=[5860, 5880], colors=[PAL["vermilion"]], linewidths=1.5, linestyles="--", zorder=4)
    ax.clabel(cs_w, fmt="%d", fontsize=7.0, inline=True)
    sl = slice(None, None, 8)
    ax.quiver(lon[sl], lat[sl], u_era5[sl, sl], v_era5[sl, sl], scale=220, width=0.0025, color="#333333", alpha=0.7, zorder=5)
    cb = fig.colorbar(cf, ax=ax, shrink=0.88, pad=0.02)
    cb.set_label("Z500 Bias: WNC 09-28 − ERA5 (gpm)")
    ax.set_xlim(108, 138)
    ax.set_ylim(10, 38)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"(a) 500 hPa Saddle Field at {sync_times[ti_sync][:13]}Z (Solid: ERA5, Dashed: WNC)")

    # (b) Track Bifurcation Attribution: Member Oct03 06Z Longitude vs Stall Deep-Layer U Steering
    ax = axes[0, 1]
    for ds_name, col, mk, lbl in [
        ("krathon_wnc_ctrl_0928T12Z", PAL["blue"], "o", "Init 09-28 12Z"),
        ("krathon_wnc_ctrl_0930T00Z", PAL["vermilion"], "^", "Init 09-30 00Z"),
    ]:
        mm = df_mem[df_mem["dataset"] == ds_name].dropna(subset=["stall_steer_u_ms", "lon_oct03_06Z"])
        if mm.empty:
            continue
        r_val, p_val = stats.pearsonr(mm["stall_steer_u_ms"], mm["lon_oct03_06Z"])
        ax.scatter(mm["stall_steer_u_ms"], mm["lon_oct03_06Z"], c=col, marker=mk, s=42, alpha=0.82,
                   label=f"{lbl} (r={r_val:+.2f}, p={p_val:.1e})")
        # Linear fit line
        m_sl, b_int = np.polyfit(mm["stall_steer_u_ms"], mm["lon_oct03_06Z"], 1)
        xs = np.linspace(mm["stall_steer_u_ms"].min(), mm["stall_steer_u_ms"].max(), 50)
        ax.plot(xs, m_sl * xs + b_int, color=col, lw=1.6, ls="--", alpha=0.8)
    ax.axhline(KAOHSIUNG_LON, color=PAL["black"], ls=":", lw=1.3, label=f"Kaohsiung Landfall Lon ({KAOHSIUNG_LON:.2f}°E)")
    ax.set_xlabel("Stall-Window (Oct 01–02) Deep-Layer Steering U (m/s)")
    ax.set_ylabel("Forecast Center Longitude at Oct 03 06Z (°E)")
    ax.set_title("(b) Synoptic Attribution of Ensemble Track Bifurcation")
    ax.legend(loc="upper left", fontsize=7.6)

    # (c) Direct Yagi vs Krathon Track Error & Spread Contrast (WNC <2024 OOS)
    ax = axes[1, 0]
    y_sub = df_comp[df_comp["storm"] == "Yagi (2024)"]
    k_sub = df_comp[df_comp["storm"] == "Krathon (2024)"]
    if not y_sub.empty:
        yg = y_sub.groupby("lead_hours")[["track_error_mean_km", "track_spread_km"]].mean().reset_index()
        ax.plot(yg["lead_hours"], yg["track_error_mean_km"], color=PAL["green"], lw=2.4, marker="o", label="Yagi (Stable Ridge): Mean Track Error")
        ax.plot(yg["lead_hours"], yg["track_spread_km"], color=PAL["green"], lw=1.6, ls="--", marker="o", ms=4, label="Yagi: Ensemble Spread")
    for ds_name, col, lbl in [
        ("krathon_wnc_ctrl_0928T12Z", PAL["blue"], "Krathon 09-28 12Z (Pre-Turn)"),
        ("krathon_wnc_ctrl_0930T00Z", PAL["vermilion"], "Krathon 09-30 00Z (Pre-Stall)"),
    ]:
        kg = k_sub[k_sub["dataset"] == ds_name].sort_values("lead_hours")
        if kg.empty:
            continue
        ax.plot(kg["lead_hours"], kg["track_error_mean_km"], color=col, lw=2.3, marker="s", label=f"{lbl}: Mean Error")
        ax.plot(kg["lead_hours"], kg["track_spread_km"], color=col, lw=1.5, ls="--", marker="s", ms=4, label=f"{lbl}: Spread")
    ax.set_xticks([24, 48, 72, 96, 120])
    ax.set_xlabel("Forecast Lead Time (hours)")
    ax.set_ylabel("Distance (km)")
    ax.set_title("(c) Regime Contrast (WNC <2024 OOS): Yagi vs. Krathon Track Skill")
    ax.legend(loc="upper left", fontsize=7.2)

    # (d) Taiwan Strait Offshore Wind Cut-Out (R50 >= 25.7 m/s) Probability Curves
    ax = axes[1, 1]
    site_styles = [
        ("kaohsiung_offshore", "Kaohsiung Offshore", PAL["vermilion"]),
        ("yunlin_offshore", "Yunlin Offshore", PAL["blue"]),
        ("changhua_offshore", "Changhua Corridor", PAL["green"]),
    ]
    for ds_name, ls, tag in [
        ("krathon_wnc_ctrl_0928T12Z", "--", "09-28"),
        ("krathon_wnc_ctrl_0930T00Z", "-", "09-30"),
    ]:
        s_ds = df_sites[df_sites["dataset"] == ds_name]
        for sid, slbl, col in site_styles:
            sub_s = s_ds[s_ds["site_id"] == sid]
            if sub_s.empty:
                continue
            prob = sub_s.groupby("valid_time")["in_r50"].mean() * 100.0
            vt = pd.to_datetime(prob.index)
            ax.plot(vt, prob.values, color=col, ls=ls, lw=1.9 if ls == "-" else 1.4, label=f"{slbl} ({tag})")
    ax.axvline(KAOHSIUNG_LANDFALL_UTC, color=PAL["black"], ls=":", lw=1.3)
    ax.text(KAOHSIUNG_LANDFALL_UTC + pd.Timedelta(hours=2), 92, "Actual Kaohsiung\nLandfall (10-03 06Z)\n(WNC peaked 24–36 h early)", fontsize=7.3, va="top", color=PAL["black"])
    ax.set_ylim(-3, 108)
    ax.set_ylabel("R50 (≥25.7 m/s) Cut-Out Probability (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))
    ax.set_title("(d) Taiwan Strait Offshore Wind Cut-Out Risk & Timing Spread")
    ax.legend(loc="upper left", fontsize=7.2, ncol=2)

    save_fig(fig, out_dir, "fig8_krathon_steering_yagi_compare")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze and plot Krathon 2024 stress-test vs Yagi 2024.")
    default_tables = str(EXAMPLE_DIR / "results" / "tables")
    default_yagi = str(REPO_ROOT / "examples" / "01_typhoon_yagi_2024" / "results" / "tables")
    parser.add_argument("--krathon-diag-dir", default=default_tables)
    parser.add_argument("--yagi-tables-dir", default=default_yagi)
    parser.add_argument("--out-tables-dir", default=default_tables)
    parser.add_argument("--out-fig-dir", default=str(EXAMPLE_DIR / "results" / "figures"))
    parser.add_argument("--config", default=str(EXAMPLE_DIR / "config.yaml"))
    args = parser.parse_args()

    k_dir = Path(args.krathon_diag_dir)
    t_dir = Path(args.out_tables_dir)
    f_dir = Path(args.out_fig_dir)
    t_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sites = [
        {"site_id": k, "label": v["label"], "lat": float(v["lat"]), "lon": float(v["lon"])}
        for k, v in cfg["offshore_wind_sites"].items()
    ]

    df_k = pd.read_csv(k_dir / "krathon_0p25_member_diagnostics.csv")
    df_sites = pd.read_csv(k_dir / "krathon_0p25_offshore_wind_sites.csv")
    syn = np.load(k_dir / "krathon_0p25_synoptic_2d.npz")

    df_yagi = None
    if args.yagi_tables_dir:
        yp = Path(args.yagi_tables_dir) / "yagi_0p25_member_diagnostics.csv"
        if yp.exists():
            df_yagi = pd.read_csv(yp)

    df_skill, df_mem, df_comp, df_site_risk, key_metrics = compute_tables(df_k, df_sites, df_yagi)
    df_skill.to_csv(t_dir / "krathon_track_intensity_skill.csv", index=False)
    df_mem.to_csv(t_dir / "krathon_member_summary.csv", index=False)
    df_comp.to_csv(t_dir / "krathon_vs_yagi_comparison.csv", index=False)
    df_site_risk.to_csv(t_dir / "krathon_offshore_wind_risk.csv", index=False)
    with open(t_dir / "krathon_key_metrics.json", "w", encoding="utf-8") as f:
        json.dump(key_metrics, f, indent=2, ensure_ascii=False)

    plot_fig7(df_k, df_skill, syn, sites, f_dir)
    plot_fig8(df_mem, df_comp, df_sites, syn, f_dir)
    print("[done] Krathon statistical analysis & figures complete.", flush=True)
    print(json.dumps(key_metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
