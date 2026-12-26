"""阶段 1–4 统计检验、集合分岔动力对比、配对反事实因果推断与近海风电风险汇总脚本。

输入为 `extract_3d_diagnostics.py` 生成的轻量化二级诊断表与原始追踪表（无需再次读取 20 GB 三维 `.nc`），
在本地环境或 Colab 上均可在数秒内复现全部统计表与关键指标摘要 `stage1_4_key_metrics.json`：

输出文件（位于 `--out-dir`）：
1. `stage1_track_intensity_skill.csv`       — 5 组控制集合逐时次路径/强度误差、Spread-Skill Ratio 及网格-诊断头对比
2. `stage1_ri_prob_brier.csv`               — 滚动 24 h 快速增强概率（≥30 kt / ≥50 kt）与 Brier Score
3. `stage1_ablation_decomposition.csv`      — 锚点三向消融配对分解（训练截止年份效应 vs 模型/微调配方效应）
4. `stage2_bifurcation_groups.csv`          — 强增强组（Top 25%）vs 弱增强组（Bottom 25%）vs ERA5 逐时次动力诊断检验
5. `stage2_bifurcation_correlations.csv`    — 32 成员早期动力因子与后续 RI 强度的相关系数（Pearson / Spearman）
6. `stage3_counterfactual_ace.csv`          — 固定 FGN 种子配对反事实干预（Exp-Dry / Exp-Shear5 / Exp-Shear10）逐时次 ACE
7. `stage3_window_summary.csv`              — 开阔洋面因果窗（+6..+54h）与近岸登陆窗（+78..+108h）汇总因果效应与松弛率
8. `stage4_offshore_wind_risk.csv`          — 文昌/徐闻/阳江近海风电场逐时次暴风圈概率与 100 m 轮毂风速超越概率
9. `stage4_warning_leadtime_summary.csv`    — 各风电场切出预警提前量、持续时长与 0.25° 网格低估幅度汇总
10. `stage1_4_key_metrics.json`             — 全部核心定量结果机器可读摘要（用于报告/PPT 直接核数）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wn_runtime.constants import KT_TO_MS
from wn_runtime.diagnostics import great_circle_distance_km, paired_causal_summary

YAGI_TRACK_ID = "2024244N09137"

CONTROL_DATASETS = [
    "wnc_ctrl_0902T12Z",
    "wnc_ctrl_0903T00Z",
    "wnc_ctrl_0903T12Z",
    "wnc25_ctrl_0903T00Z",
    "wn2_ctrl_0903T00Z",
]

DATASET_TO_TRACK_CSV = {
    "wnc_ctrl_0902T12Z": "wnc_ctrl_init20240902T12Z_ens32_tracks.csv",
    "wnc_ctrl_0903T00Z": "wnc_ctrl_init20240903T00Z_ens32_tracks.csv",
    "wnc_ctrl_0903T12Z": "wnc_ctrl_init20240903T12Z_ens32_tracks.csv",
    "wnc_dry20_0903T00Z": "wnc_dry20_init20240903T00Z_ens32_tracks.csv",
    "wnc_shear5_0903T00Z": "wnc_shear5_init20240903T00Z_ens32_tracks.csv",
    "wnc_shear10_0903T00Z": "wnc_shear10_init20240903T00Z_ens32_tracks.csv",
    "wnc25_ctrl_0903T00Z": "wnc25_ctrl_init20240903T00Z_ens32_tracks.csv",
    "wn2_ctrl_0903T00Z": "wn2_ctrl_init20240903T00Z_ens32_tracks.csv",
}


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if (np.isnan(obj) or np.isinf(obj)) else round(float(obj), 5)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def compute_stage1_skill(df_diag: pd.DataFrame) -> pd.DataFrame:
    df_era5 = df_diag[df_diag["dataset"] == "era5_truth"].set_index("valid_time")
    rows = []
    for ds_name in CONTROL_DATASETS:
        sub = df_diag[(df_diag["dataset"] == ds_name) & (df_diag["member"] >= 0)].copy()
        if sub.empty:
            continue
        for lh, grp in sub.groupby("lead_hours"):
            vt = str(grp["valid_time"].iloc[0])
            n = len(grp)
            mean_lat = float(grp["lat"].mean())
            mean_lon = float(grp["lon"].mean())
            ib_lat = float(grp["ib_lat"].iloc[0])
            ib_lon = float(grp["ib_lon"].iloc[0])
            ib_vk = float(grp["ib_vmax_kt"].iloc[0])
            ib_vms = float(grp["ib_vmax_ms"].iloc[0])
            ib_pm = float(grp["ib_pmin_hpa"].iloc[0])
            ib_rmw = float(grp["ib_rmw_km"].iloc[0])

            ens_mean_trk_err = (
                float(great_circle_distance_km(mean_lat, mean_lon, ib_lat, ib_lon))
                if np.isfinite(ib_lat)
                else float("nan")
            )
            mem_dists = great_circle_distance_km(grp["lat"].values, grp["lon"].values, mean_lat, mean_lon)
            # 无偏样本集合离散度与有限集合订正 sqrt((M+1)/M)
            trk_spread = float(np.sqrt(np.sum(mem_dists ** 2) / max(n - 1, 1)))
            trk_spread_adj = trk_spread * float(np.sqrt((n + 1.0) / n)) if n > 1 else trk_spread
            ssr = trk_spread / ens_mean_trk_err if (np.isfinite(ens_mean_trk_err) and ens_mean_trk_err > 1e-6) else float("nan")
            ssr_adj = trk_spread_adj / ens_mean_trk_err if (np.isfinite(ens_mean_trk_err) and ens_mean_trk_err > 1e-6) else float("nan")

            hv_kt = grp["head_vmax_kt"].values
            hv_ms = grp["head_vmax_ms"].values
            hp = grp["head_pmin_hpa"].values
            hrmw = grp["head_rmw_km"].values
            gp = grp["grid_mslp_hpa"].values
            gv10 = grp["grid_vmax_10m_ms"].values
            gv100 = grp["grid_vmax_100m_ms"].values

            vmax_bias_kt = float(np.nanmean(hv_kt) - ib_vk) if np.isfinite(ib_vk) else float("nan")
            vmax_rmse_kt = float(np.sqrt(np.nanmean((hv_kt - ib_vk) ** 2))) if np.isfinite(ib_vk) else float("nan")
            pmin_bias = float(np.nanmean(hp) - ib_pm) if np.isfinite(ib_pm) else float("nan")
            pmin_rmse = float(np.sqrt(np.nanmean((hp - ib_pm) ** 2))) if np.isfinite(ib_pm) else float("nan")

            e_row = df_era5.loc[vt] if vt in df_era5.index else None
            rows.append(
                {
                    "dataset": ds_name,
                    "model": str(grp["model"].iloc[0]),
                    "init_time": str(grp["init_time"].iloc[0]),
                    "lead_hours": int(lh),
                    "valid_time": vt,
                    "n_members": n,
                    "ens_mean_lat": mean_lat,
                    "ens_mean_lon": mean_lon,
                    "ib_lat": ib_lat,
                    "ib_lon": ib_lon,
                    "ens_mean_track_err_km": ens_mean_trk_err,
                    "member_mean_track_err_km": float(grp["track_err_km"].mean()),
                    "track_spread_km": trk_spread,
                    "track_spread_adj_km": trk_spread_adj,
                    "track_ssr": ssr,
                    "track_ssr_adj": ssr_adj,
                    "ib_vmax_kt": ib_vk,
                    "ib_vmax_ms": ib_vms,
                    "ib_pmin_hpa": ib_pm,
                    "ib_rmw_km": ib_rmw,
                    "head_vmax_kt_mean": float(np.nanmean(hv_kt)),
                    "head_vmax_kt_std": float(np.nanstd(hv_kt, ddof=1)),
                    "head_vmax_kt_q25": float(np.nanquantile(hv_kt, 0.25)),
                    "head_vmax_kt_median": float(np.nanmedian(hv_kt)),
                    "head_vmax_kt_q75": float(np.nanquantile(hv_kt, 0.75)),
                    "head_vmax_ms_mean": float(np.nanmean(hv_ms)),
                    "head_vmax_ms_std": float(np.nanstd(hv_ms, ddof=1)),
                    "head_vmax_bias_kt": vmax_bias_kt,
                    "head_vmax_rmse_kt": vmax_rmse_kt,
                    "head_pmin_hpa_mean": float(np.nanmean(hp)),
                    "head_pmin_hpa_std": float(np.nanstd(hp, ddof=1)),
                    "head_pmin_bias_hpa": pmin_bias,
                    "head_pmin_rmse_hpa": pmin_rmse,
                    "head_rmw_km_mean": float(np.nanmean(hrmw)),
                    "head_rmw_km_std": float(np.nanstd(hrmw, ddof=1)),
                    "grid_mslp_hpa_mean": float(np.nanmean(gp)),
                    "grid_mslp_hpa_std": float(np.nanstd(gp, ddof=1)),
                    "grid_vmax_10m_ms_mean": float(np.nanmean(gv10)),
                    "grid_vmax_10m_ms_std": float(np.nanstd(gv10, ddof=1)),
                    "grid_vmax_100m_ms_mean": float(np.nanmean(gv100)) if np.any(np.isfinite(gv100)) else float("nan"),
                    "grid_vmax_850_ms_mean": float(grp["grid_vmax_850_ms"].mean()),
                    "grid_vt_max_850_ms_mean": float(grp["grid_vt_max_850_ms"].mean()),
                    "core_zeta850_1e4s1_mean": float(grp["core_zeta850_1e4s1"].mean()),
                    "core_stretch850_1e9s2_mean": float(grp["core_stretch850_1e9s2"].mean()),
                    "env_vws_mag_ms_mean": float(grp["env_vws_mag_ms"].mean()),
                    "tilt_500_850_km_mean": float(grp["tilt_500_850_km"].mean()),
                    "core_land_frac_150km_mean": float(grp["core_land_frac_150km"].mean()),
                    "head_minus_grid_vmax_ms": float(np.nanmean(hv_ms - gv10)),
                    "head_minus_grid_pmin_hpa": float(np.nanmean(hp - gp)),
                    "grid_to_ib_vmax_ratio": float(np.nanmean(gv10) / ib_vms) if (np.isfinite(ib_vms) and ib_vms > 0) else float("nan"),
                    "era5_grid_mslp_hpa": float(e_row["grid_mslp_hpa"]) if e_row is not None else float("nan"),
                    "era5_grid_vmax_10m_ms": float(e_row["grid_vmax_10m_ms"]) if e_row is not None else float("nan"),
                    "era5_grid_vmax_100m_ms": float(e_row["grid_vmax_100m_ms"]) if e_row is not None else float("nan"),
                    "era5_core_zeta850_1e4s1": float(e_row["core_zeta850_1e4s1"]) if e_row is not None else float("nan"),
                    "era5_core_stretch850_1e9s2": float(e_row["core_stretch850_1e9s2"]) if e_row is not None else float("nan"),
                    "era5_env_vws_mag_ms": float(e_row["env_vws_mag_ms"]) if e_row is not None else float("nan"),
                    "era5_tilt_500_850_km": float(e_row["tilt_500_850_km"]) if e_row is not None else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def compute_stage1_ri_brier(tracks_dir: str, ib_csv: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    df_ib = pd.read_csv(ib_csv)
    df_ib = df_ib[df_ib["track_id"] == YAGI_TRACK_ID].copy()
    df_ib["valid_dt"] = pd.to_datetime(df_ib["valid_time"])
    df_ib = df_ib.sort_values("valid_dt")
    ib_vmap = dict(zip(df_ib["valid_dt"], df_ib["maximum_sustained_wind_speed_knots"]))

    rows = []
    ds_summary: dict[str, Any] = {}
    for ds_name in CONTROL_DATASETS:
        csv_path = os.path.join(tracks_dir, DATASET_TO_TRACK_CSV[ds_name])
        if not os.path.exists(csv_path):
            continue
        df_t = pd.read_csv(csv_path)
        df_t = df_t[df_t["track_id"] == YAGI_TRACK_ID].copy()
        df_t["lead_hours"] = (pd.to_timedelta(df_t["lead_time"]).dt.total_seconds() // 3600).astype(int)
        df_t["valid_dt"] = pd.to_datetime(df_t["valid_time"])
        init_dt = pd.Timestamp(df_t["init_time"].iloc[0])

        piv = df_t.pivot(index="member", columns="lead_hours", values="maximum_sustained_wind_speed_knots")
        # 逐成员最大 24h 增幅（登陆前 2024-09-06 00Z 以前）
        member_max_dv24 = pd.Series(-np.inf, index=piv.index)
        first_alert_lead50 = None
        first_alert_vt50 = None
        brier_scs_list = []

        for lh in sorted(piv.columns):
            if lh < 24 or (lh - 24) not in piv.columns:
                continue
            vt = init_dt + pd.Timedelta(hours=int(lh))
            vt_prev = vt - pd.Timedelta(hours=24)
            dv24 = piv[lh] - piv[lh - 24]
            valid_dv = dv24.dropna()
            if valid_dv.empty:
                continue
            if vt <= pd.Timestamp("2024-09-06 00:00:00"):
                member_max_dv24 = np.maximum(member_max_dv24, dv24.fillna(-np.inf))

            ib_cur = ib_vmap.get(vt, np.nan)
            ib_prv = ib_vmap.get(vt_prev, np.nan)
            ib_dv24 = float(ib_cur - ib_prv) if (np.isfinite(ib_cur) and np.isfinite(ib_prv)) else float("nan")
            ib_ri30 = int(ib_dv24 >= 30.0) if np.isfinite(ib_dv24) else np.nan
            ib_eri50 = int(ib_dv24 >= 50.0) if np.isfinite(ib_dv24) else np.nan

            p_ri30 = float((valid_dv >= 30.0).mean())
            p_eri50 = float((valid_dv >= 50.0).mean())
            brier30 = float((p_ri30 - ib_ri30) ** 2) if np.isfinite(ib_ri30) else float("nan")

            if first_alert_lead50 is None and p_ri30 >= 0.50:
                first_alert_lead50 = int(lh)
                first_alert_vt50 = vt.strftime("%Y-%m-%d %H:%M:%S")

            if pd.Timestamp("2024-09-03 12:00:00") <= vt <= pd.Timestamp("2024-09-07 00:00:00") and np.isfinite(brier30):
                brier_scs_list.append(brier30)

            rows.append(
                {
                    "dataset": ds_name,
                    "init_time": init_dt.isoformat(),
                    "lead_hours_end": int(lh),
                    "valid_time_end": vt.strftime("%Y-%m-%d %H:%M:%S"),
                    "n_members": int(len(valid_dv)),
                    "dvmax_24h_kt_mean": float(valid_dv.mean()),
                    "dvmax_24h_kt_std": float(valid_dv.std(ddof=1)),
                    "dvmax_24h_ms_mean": float(valid_dv.mean() * KT_TO_MS),
                    "ib_dvmax_24h_kt": ib_dv24,
                    "ib_ri_30kt": ib_ri30,
                    "ib_eri_50kt": ib_eri50,
                    "prob_ri_30kt": p_ri30,
                    "prob_eri_50kt": p_eri50,
                    "brier_ri_30kt": brier30,
                }
            )

        # 动态由 IBTrACS 实况确定南海首次 24h RI 达成时刻与 24h 增速峰值时刻
        ib_dv24_series = df_ib.set_index("valid_dt")["maximum_sustained_wind_speed_knots"].diff(4)
        ib_ri_times = ib_dv24_series[ib_dv24_series >= 30.0]
        obs_first_ri = pd.Timestamp(ib_ri_times.index[0]) if not ib_ri_times.empty else pd.Timestamp("2024-09-03 18:00:00")
        obs_peak_ri = pd.Timestamp(ib_dv24_series.idxmax()) if ib_dv24_series.notna().any() else pd.Timestamp("2024-09-04 18:00:00")
        ds_summary[ds_name] = {
            "init_time": init_dt.isoformat(),
            "any_scs_ri_30kt_prob": float((member_max_dv24 >= 30.0).mean()),
            "any_scs_eri_50kt_prob": float((member_max_dv24 >= 50.0).mean()),
            "member_peak_dv24_kt_mean": float(member_max_dv24.mean()),
            "member_peak_dv24_kt_std": float(member_max_dv24.std(ddof=1)),
            "scs_window_brier_ri30": float(np.mean(brier_scs_list)) if brier_scs_list else float("nan"),
            "first_p50_ri_window_end": first_alert_vt50,
            "obs_first_ri_time": obs_first_ri.strftime("%Y-%m-%d %H:%M:%S"),
            "obs_peak_ri_time": obs_peak_ri.strftime("%Y-%m-%d %H:%M:%S"),
            "obs_peak_dv24_kt": float(ib_dv24_series.max()) if ib_dv24_series.notna().any() else float("nan"),
            "lead_before_obs_first_ri_h": float((obs_first_ri - init_dt).total_seconds() / 3600.0),
            "lead_before_obs_peak_ri_h": float((obs_peak_ri - init_dt).total_seconds() / 3600.0),
        }

    return pd.DataFrame(rows), ds_summary


def compute_stage1_ablation(df_diag: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    sub_wnc = df_diag[(df_diag["dataset"] == "wnc_ctrl_0903T00Z") & (df_diag["member"] >= 0)]
    sub_wnc25 = df_diag[(df_diag["dataset"] == "wnc25_ctrl_0903T00Z") & (df_diag["member"] >= 0)]
    sub_wn2 = df_diag[(df_diag["dataset"] == "wn2_ctrl_0903T00Z") & (df_diag["member"] >= 0)]

    metrics = [
        "head_vmax_kt",
        "head_vmax_ms",
        "head_pmin_hpa",
        "head_rmw_km",
        "grid_mslp_hpa",
        "grid_vmax_10m_ms",
        "grid_vmax_850_ms",
        "grid_vt_max_850_ms",
        "core_zeta850_1e4s1",
        "core_max_zeta850_1e4s1",
        "core_stretch850_1e9s2",
        "env_vws_mag_ms",
        "tilt_500_850_km",
        "track_err_km",
    ]
    comparisons = [
        ("cutoff_wnc25_minus_wnc", sub_wnc25, sub_wnc),
        ("recipe_wn2_minus_wnc25", sub_wn2, sub_wnc25),
        ("total_wn2_minus_wnc", sub_wn2, sub_wnc),
    ]

    rows = []
    # 逐时次配对分解
    for comp_name, df_a, df_b in comparisons:
        merged = pd.merge(
            df_a[["member", "lead_hours", "valid_time"] + metrics],
            df_b[["member", "lead_hours"] + metrics],
            on=["member", "lead_hours"],
            suffixes=("_a", "_b"),
        )
        for lh, grp in merged.groupby("lead_hours"):
            for col in metrics:
                diff = (grp[f"{col}_a"] - grp[f"{col}_b"]).values
                st = paired_causal_summary(diff, n_boot=5000, seed=20240911 + int(lh))
                rows.append(
                    {
                        "comparison": comp_name,
                        "window": f"lead_{int(lh):03d}h",
                        "lead_hours": int(lh),
                        "metric": col,
                        "mean_a": float(grp[f"{col}_a"].mean()),
                        "mean_b": float(grp[f"{col}_b"].mean()),
                        **st,
                    }
                )
        # 窗口平均配对分解（开阔海面 RI 窗 +12..+54h 与峰值窗 +48..+66h）
        for wname, (l0, l1) in [
            ("open_ocean_ri_12_54h", (12, 54)),
            ("open_ocean_peak_48_66h", (48, 66)),
        ]:
            w_sub = merged[(merged["lead_hours"] >= l0) & (merged["lead_hours"] <= l1)]
            by_mem = w_sub.groupby("member").mean(numeric_only=True)
            for col in metrics:
                diff = (by_mem[f"{col}_a"] - by_mem[f"{col}_b"]).values
                st = paired_causal_summary(diff, n_boot=10000, seed=20240911)
                rows.append(
                    {
                        "comparison": comp_name,
                        "window": wname,
                        "lead_hours": -1,
                        "metric": col,
                        "mean_a": float(by_mem[f"{col}_a"].mean()),
                        "mean_b": float(by_mem[f"{col}_b"].mean()),
                        **st,
                    }
                )

    # 额外核验：model1..4 权重槽间方差 vs 同槽 FGN 噪声方差（锚点 wnc_ctrl +36h / +48h）
    slot_decomp: dict[str, Any] = {}
    for lh in (24, 36, 48, 60):
        s_lh = sub_wnc[sub_wnc["lead_hours"] == lh]
        slot_means = s_lh.groupby("model_slot")["head_vmax_kt"].mean()
        total_var = float(s_lh["head_vmax_kt"].var(ddof=1))
        within_var = float(s_lh.groupby("model_slot")["head_vmax_kt"].var(ddof=1).mean())
        f_res = stats.f_oneway(*[g["head_vmax_kt"].values for _, g in s_lh.groupby("model_slot")])
        slot_decomp[f"lead_{lh}h"] = {
            "slot_means_kt": {f"model{int(k)}": float(v) for k, v in slot_means.items()},
            "total_var_kt2": total_var,
            "within_slot_fgn_var_kt2": within_var,
            "within_slot_var_share": float(within_var / total_var) if total_var > 0 else float("nan"),
            "anova_f": float(f_res.statistic),
            "anova_p": float(f_res.pvalue),
        }

    return pd.DataFrame(rows), slot_decomp


def compute_stage2_bifurcation(
    df_diag: pd.DataFrame, tracks_dir: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    df_era5 = df_diag[df_diag["dataset"] == "era5_truth"].set_index("valid_time")
    sub_wn2 = df_diag[(df_diag["dataset"] == "wn2_ctrl_0903T00Z") & (df_diag["member"] >= 0)]

    diag_cols = [
        "head_vmax_kt",
        "head_vmax_ms",
        "head_pmin_hpa",
        "head_rmw_km",
        "grid_mslp_hpa",
        "grid_vmax_10m_ms",
        "grid_vmax_850_ms",
        "grid_vt_max_850_ms",
        "core_zeta850_1e4s1",
        "core_max_zeta850_1e4s1",
        "core_div850_1e5s1",
        "core_stretch850_1e9s2",
        "core_adv_eta850_1e9s2",
        "core_vr850_inflow_ms",
        "core_zeta500_1e4s1",
        "core_stretch500_1e9s2",
        "core_omega500_pas",
        "core_div200_300km_1e5s1",
        "core_div200_500km_1e5s1",
        "env_vws_mag_ms",
        "tilt_500_850_km",
        "tilt_300_850_km",
        "tilt_200_850_km",
        "core_q_200km_gkg",
        "warm_core_300_500_k",
        "core_precip_6hr_mm",
        "lat",
        "lon",
    ]

    group_rows = []
    corr_rows = []
    meta_summary: dict[str, Any] = {}

    # 同时对锚点 09-03T00Z（主分岔）与更早期 09-02T12Z（吕宋出岛前宽离散度分岔）进行分组分析
    bif_specs = [
        ("wnc_ctrl_0903T00Z", 48, (36, 54), 72),  # 09-03 00Z -> 09-05 00Z (+48h)
        ("wnc_ctrl_0902T12Z", 60, (48, 66), 84),  # 09-02 12Z -> 09-05 00Z (+60h)
    ]

    for ds_name, target_lh, win_lh, max_lh in bif_specs:
        sub = df_diag[(df_diag["dataset"] == ds_name) & (df_diag["member"] >= 0)].copy()
        if sub.empty:
            continue

        # 按开阔洋面 RI 爆发结束时刻（2024-09-05 00Z）强度排序，划分 Top 25% (8) vs Bottom 25% (8)
        at_target = sub[sub["lead_hours"] == target_lh].set_index("member")["head_vmax_kt"]
        win_mean = (
            sub[(sub["lead_hours"] >= win_lh[0]) & (sub["lead_hours"] <= win_lh[1])]
            .groupby("member")["head_vmax_kt"]
            .mean()
        )
        # 检查单时刻排序与窗口均值排序的一致性（Spearman rho）
        rho_rank, p_rank = stats.spearmanr(at_target.loc[win_mean.index], win_mean)

        ranked = win_mean.sort_values(ascending=False)
        strong_ids = [int(m) for m in ranked.index[:8].tolist()]
        weak_ids = [int(m) for m in ranked.index[-8:].tolist()]

        # 顺带核验：如果按单时刻 target_lh 排序，重合度有多高
        ranked_single = at_target.sort_values(ascending=False)
        overlap_strong = len(set(strong_ids) & set(ranked_single.index[:8]))
        overlap_weak = len(set(weak_ids) & set(ranked_single.index[-8:]))

        # 若为锚点，检验同一批 FGN 随机种子在 WN2 中的可迁移性
        seed_transfer = {}
        if ds_name == "wnc_ctrl_0903T00Z" and not sub_wn2.empty:
            wn2_win = (
                sub_wn2[(sub_wn2["lead_hours"] >= win_lh[0]) & (sub_wn2["lead_hours"] <= win_lh[1])]
                .groupby("member")["head_vmax_kt"]
                .mean()
            )
            r_tr, p_tr = stats.pearsonr(win_mean.loc[wn2_win.index], wn2_win)
            seed_transfer = {
                "pearson_r_wnc_vs_wn2_same_seed": float(r_tr),
                "p_val": float(p_tr),
                "wn2_on_wnc_strong_seeds_kt": float(wn2_win.loc[strong_ids].mean()),
                "wn2_on_wnc_weak_seeds_kt": float(wn2_win.loc[weak_ids].mean()),
            }

        meta_summary[ds_name] = {
            "ranking_metric": f"mean_head_vmax_kt_lead_{win_lh[0]}_to_{win_lh[1]}h",
            "strong_members": strong_ids,
            "weak_members": weak_ids,
            "strong_rank_mean_kt": float(win_mean.loc[strong_ids].mean()),
            "weak_rank_mean_kt": float(win_mean.loc[weak_ids].mean()),
            "spearman_vs_single_lead": float(rho_rank),
            "spearman_p": float(p_rank),
            "top8_overlap_with_single_lead": int(overlap_strong),
            "bot8_overlap_with_single_lead": int(overlap_weak),
            "seed_transfer_to_wn2": seed_transfer,
        }

        for lh in sorted(sub["lead_hours"].unique()):
            if lh > max_lh:
                continue
            g_lh = sub[sub["lead_hours"] == lh]
            vt = str(g_lh["valid_time"].iloc[0])
            g_str = g_lh[g_lh["member"].isin(strong_ids)]
            g_wk = g_lh[g_lh["member"].isin(weak_ids)]
            e_row = df_era5.loc[vt] if vt in df_era5.index else None

            for col in diag_cols:
                a = g_str[col].dropna().values
                b = g_wk[col].dropna().values
                if a.size < 2 or b.size < 2:
                    continue
                diff = float(np.mean(a) - np.mean(b))
                t_res = stats.ttest_ind(a, b, equal_var=False)
                u_res = stats.mannwhitneyu(a, b, alternative="two-sided")
                pooled_sd = float(np.sqrt(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1))))
                cohens_d = diff / pooled_sd if pooled_sd > 1e-12 else 0.0

                group_rows.append(
                    {
                        "dataset": ds_name,
                        "lead_hours": int(lh),
                        "valid_time": vt,
                        "metric": col,
                        "strong_mean": float(np.mean(a)),
                        "strong_std": float(np.std(a, ddof=1)),
                        "strong_q25": float(np.quantile(a, 0.25)),
                        "strong_q75": float(np.quantile(a, 0.75)),
                        "weak_mean": float(np.mean(b)),
                        "weak_std": float(np.std(b, ddof=1)),
                        "weak_q25": float(np.quantile(b, 0.25)),
                        "weak_q75": float(np.quantile(b, 0.75)),
                        "diff_strong_minus_weak": diff,
                        "welch_t": float(t_res.statistic),
                        "p_welch": float(t_res.pvalue),
                        "p_mwu": float(u_res.pvalue),
                        "cohens_d": cohens_d,
                        "era5_val": float(e_row[col]) if (e_row is not None and col in e_row.index) else float("nan"),
                    }
                )

        # 成员级动力因子与目标 RI 强度的领先-滞后相关（覆盖全部 32 成员）
        pred_cols = [
            "core_max_zeta850_1e4s1",
            "grid_vt_max_850_ms",
            "grid_mslp_hpa",
            "core_stretch850_1e9s2",
            "core_zeta850_1e4s1",
            "core_div850_1e5s1",
            "core_adv_eta850_1e9s2",
            "core_div200_300km_1e5s1",
            "env_vws_mag_ms",
            "tilt_500_850_km",
            "tilt_300_850_km",
            "core_q_200km_gkg",
            "warm_core_300_500_k",
            "core_omega500_pas",
            "head_rmw_km",
            "core_precip_6hr_mm",
        ]
        for lh in [12, 18, 24, 30, 36, 42, 48, 54]:
            g_lh = sub[sub["lead_hours"] == lh].set_index("member")
            if g_lh.empty:
                continue
            common_m = g_lh.index.intersection(win_mean.index)
            y = win_mean.loc[common_m].values
            for pcol in pred_cols:
                x = g_lh.loc[common_m, pcol].values
                fin = np.isfinite(x) & np.isfinite(y)
                if np.sum(fin) < 6 or np.std(x[fin]) < 1e-12:
                    continue
                pr, pp = stats.pearsonr(x[fin], y[fin])
                sr, sp = stats.spearmanr(x[fin], y[fin])
                corr_rows.append(
                    {
                        "dataset": ds_name,
                        "predictor_lead_hours": int(lh),
                        "target": f"mean_vmax_kt_{win_lh[0]}_{win_lh[1]}h",
                        "predictor": pcol,
                        "n": int(np.sum(fin)),
                        "pearson_r": float(pr),
                        "pearson_p": float(pp),
                        "spearman_rho": float(sr),
                        "spearman_p": float(sp),
                    }
                )

    return pd.DataFrame(group_rows), pd.DataFrame(corr_rows), meta_summary


def compute_stage3_counterfactual(df_diag: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    sub_ctrl = df_diag[(df_diag["dataset"] == "wnc_ctrl_0903T00Z") & (df_diag["member"] >= 0)]
    sub_dry = df_diag[(df_diag["dataset"] == "wnc_dry20_0903T00Z") & (df_diag["member"] >= 0)]
    sub_sh5 = df_diag[(df_diag["dataset"] == "wnc_shear5_0903T00Z") & (df_diag["member"] >= 0)]
    sub_sh10 = df_diag[(df_diag["dataset"] == "wnc_shear10_0903T00Z") & (df_diag["member"] >= 0)]

    t0_rows = df_diag[(df_diag["lead_hours"] == 0) & (df_diag["member"] == -1)].set_index("dataset")

    metrics = [
        "head_vmax_kt",
        "head_vmax_ms",
        "head_pmin_hpa",
        "head_rmw_km",
        "grid_mslp_hpa",
        "grid_vmax_10m_ms",
        "grid_vmax_850_ms",
        "grid_vt_max_850_ms",
        "core_zeta850_1e4s1",
        "core_max_zeta850_1e4s1",
        "core_div850_1e5s1",
        "core_stretch850_1e9s2",
        "core_adv_eta850_1e9s2",
        "core_omega500_pas",
        "core_div200_300km_1e5s1",
        "env_vws_mag_ms",
        "tilt_500_850_km",
        "tilt_300_850_km",
        "core_q_200km_gkg",
        "core_q_350km_gkg",
        "warm_core_300_500_k",
        "core_precip_6hr_mm",
        "lat",
        "lon",
        "core_land_frac_150km",
        "dist_to_land_km",
    ]

    pairs = [
        ("dry20_minus_ctrl", "wnc_dry20_0903T00Z", "wnc_ctrl_0903T00Z", sub_dry, sub_ctrl),
        ("shear5_minus_ctrl", "wnc_shear5_0903T00Z", "wnc_ctrl_0903T00Z", sub_sh5, sub_ctrl),
        ("shear10_minus_ctrl", "wnc_shear10_0903T00Z", "wnc_ctrl_0903T00Z", sub_sh10, sub_ctrl),
        ("shear10_minus_shear5", "wnc_shear10_0903T00Z", "wnc_shear5_0903T00Z", sub_sh10, sub_sh5),
    ]

    lead_rows = []
    win_rows = []
    relaxation: dict[str, Any] = {}

    windows = [
        ("early_onset_6_24h", 6, 24),
        ("open_ocean_ri_12_48h", 12, 48),
        ("open_ocean_prelandfall_6_54h", 6, 54),
        ("peak_approach_54_72h", 54, 72),
        ("coastal_landfall_78_108h", 78, 108),
    ]

    for pname, ds_a, ds_b, df_a, df_b in pairs:
        # t=0h 确定性初值差
        if ds_a in t0_rows.index and ds_b in t0_rows.index:
            for col in metrics:
                va = float(t0_rows.loc[ds_a, col])
                vb = float(t0_rows.loc[ds_b, col])
                lead_rows.append(
                    {
                        "pair": pname,
                        "lead_hours": 0,
                        "valid_time": "2024-09-03 00:00:00",
                        "metric": col,
                        "mean_treated": va,
                        "mean_control": vb,
                        "n": 32,
                        "mean": va - vb,
                        "std": 0.0,
                        "median": va - vb,
                        "ci_low": va - vb,
                        "ci_high": va - vb,
                        "t_stat": 0.0,
                        "p_ttest": 1.0,
                        "p_wilcoxon": 1.0,
                        "n_neg": 32 if (va - vb) < 0 else 0,
                        "n_pos": 32 if (va - vb) > 0 else 0,
                        "frac_neg": 1.0 if (va - vb) < 0 else 0.0,
                    }
                )

        merged = pd.merge(
            df_a[["member", "lead_hours", "valid_time"] + metrics],
            df_b[["member", "lead_hours"] + metrics],
            on=["member", "lead_hours"],
            suffixes=("_a", "_b"),
        )
        for lh, grp in merged.groupby("lead_hours"):
            vt = str(grp["valid_time"].iloc[0])
            for col in metrics:
                diff = (grp[f"{col}_a"] - grp[f"{col}_b"]).values
                st = paired_causal_summary(diff, n_boot=5000, seed=20240911 + int(lh))
                lead_rows.append(
                    {
                        "pair": pname,
                        "lead_hours": int(lh),
                        "valid_time": vt,
                        "metric": col,
                        "mean_treated": float(grp[f"{col}_a"].mean()),
                        "mean_control": float(grp[f"{col}_b"].mean()),
                        **st,
                    }
                )

        for wname, l0, l1 in windows:
            w_sub = merged[(merged["lead_hours"] >= l0) & (merged["lead_hours"] <= l1)]
            by_mem = w_sub.groupby("member").mean(numeric_only=True)
            for col in metrics:
                diff = (by_mem[f"{col}_a"] - by_mem[f"{col}_b"]).values
                st = paired_causal_summary(diff, n_boot=10000, seed=20240911)
                win_rows.append(
                    {
                        "pair": pname,
                        "window": wname,
                        "lead_start": l0,
                        "lead_end": l1,
                        "metric": col,
                        "mean_treated": float(by_mem[f"{col}_a"].mean()),
                        "mean_control": float(by_mem[f"{col}_b"].mean()),
                        **st,
                    }
                )

    df_lead = pd.DataFrame(lead_rows)
    df_win = pd.DataFrame(win_rows)

    # 计算初值扰动残留比例（松弛轨迹）：干湿扰动 q_350km 与切变扰动 env_vws_mag_ms
    for pname, mcol in [
        ("dry20_minus_ctrl", "core_q_350km_gkg"),
        ("dry20_minus_ctrl", "core_q_200km_gkg"),
        ("shear5_minus_ctrl", "env_vws_mag_ms"),
        ("shear10_minus_ctrl", "env_vws_mag_ms"),
    ]:
        s = df_lead[(df_lead["pair"] == pname) & (df_lead["metric"] == mcol)].set_index("lead_hours")
        d0 = float(s.loc[0, "mean"]) if 0 in s.index else float("nan")
        traj = {}
        for lh in [0, 6, 12, 18, 24, 30, 36, 48, 60]:
            if lh in s.index:
                val = float(s.loc[lh, "mean"])
                traj[f"lead_{lh}h"] = {
                    "delta": val,
                    "retained_frac": float(val / d0) if (np.isfinite(d0) and abs(d0) > 1e-9) else float("nan"),
                }
        relaxation[f"{pname}__{mcol}"] = traj

    return df_lead, df_win, relaxation


def compute_stage4_offshore_risk(df_sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rows = []
    for (ds_name, site_id, valid_time), grp in df_sites.groupby(["dataset", "site_id", "valid_time"]):
        v10 = grp["grid_v10m_ms"].values
        v100 = grp["grid_v100m_ms"].values
        v100_max30 = grp["grid_v100m_max30km_ms"].values
        v100_pl = grp["grid_v100m_powerlaw_ms"].values
        has_100 = bool(np.any(np.isfinite(v100)))
        rows.append(
            {
                "dataset": ds_name,
                "model": str(grp["model"].iloc[0]),
                "experiment": str(grp["experiment"].iloc[0]),
                "init_time": str(grp["init_time"].iloc[0]),
                "lead_hours": int(grp["lead_hours"].iloc[0]),
                "valid_time": valid_time,
                "site_id": site_id,
                "n_members": int(len(grp)),
                "dist_to_center_km_mean": float(grp["dist_to_center_km"].mean()),
                "prob_in_r34": float(grp["in_r34"].mean()),
                "prob_in_r50": float(grp["in_r50"].mean()),
                "prob_in_r64": float(grp["in_r64"].mean()),
                "prob_v10m_ge25": float(np.nanmean(v10 >= 25.0)),
                "prob_v100m_ge25": float(np.nanmean(v100 >= 25.0)) if has_100 else float("nan"),
                "prob_v100m_ge32p9": float(np.nanmean(v100 >= 32.92)) if has_100 else float("nan"),
                "prob_v100m_max30km_ge25": float(np.nanmean(v100_max30 >= 25.0)) if has_100 else float("nan"),
                "prob_v100m_powerlaw_ge25": float(np.nanmean(v100_pl >= 25.0)),
                "v10m_mean_ms": float(np.nanmean(v10)),
                "v10m_p90_ms": float(np.nanquantile(v10, 0.90)),
                "v10m_max_ms": float(np.nanmax(v10)),
                "v100m_mean_ms": float(np.nanmean(v100)) if has_100 else float("nan"),
                "v100m_p90_ms": float(np.nanquantile(v100, 0.90)) if has_100 else float("nan"),
                "v100m_max_ms": float(np.nanmax(v100)) if has_100 else float("nan"),
                "v100m_powerlaw_mean_ms": float(np.nanmean(v100_pl)),
            }
        )
    df_risk = pd.DataFrame(rows).sort_values(["site_id", "dataset", "valid_time"]).reset_index(drop=True)

    # 站点级汇总与预警提前量计算
    truth = df_risk[df_risk["dataset"] == "era5_ibtracs_truth"].copy()
    sum_rows = []
    site_digest: dict[str, Any] = {}

    for site_id, tr_s in truth.groupby("site_id"):
        tr_s = tr_s.sort_values("valid_time")
        r50_hits = tr_s[tr_s["prob_in_r50"] >= 0.5]
        r64_hits = tr_s[tr_s["prob_in_r64"] >= 0.5]
        obs_r50_first = str(r50_hits["valid_time"].iloc[0]) if not r50_hits.empty else None
        obs_r50_dur_h = int(len(r50_hits) * 6)
        obs_r64_dur_h = int(len(r64_hits) * 6)
        era5_peak_100 = float(tr_s["v100m_mean_ms"].max())
        era5_peak_10 = float(tr_s["v10m_mean_ms"].max())
        obs_min_dist = float(tr_s["dist_to_center_km_mean"].min())

        site_digest[site_id] = {
            "obs_ibtracs_r50_first": obs_r50_first,
            "obs_ibtracs_r50_duration_h": obs_r50_dur_h,
            "obs_ibtracs_r64_duration_h": obs_r64_dur_h,
            "obs_min_center_dist_km": obs_min_dist,
            "era5_peak_v100m_ms": era5_peak_100,
            "era5_peak_v10m_ms": era5_peak_10,
            "forecasts": {},
        }

        for ds_name in sorted(df_risk["dataset"].unique()):
            if ds_name == "era5_ibtracs_truth":
                continue
            sub_r = df_risk[(df_risk["dataset"] == ds_name) & (df_risk["site_id"] == site_id)].sort_values("valid_time")
            sub_raw = df_sites[(df_sites["dataset"] == ds_name) & (df_sites["site_id"] == site_id)]
            init_dt = pd.Timestamp(sub_r["init_time"].iloc[0])

            # 成员级是否全程至少一次触发 R50 / R64 / V100m>=25 / V100m_pl>=25
            by_mem = sub_raw.groupby("member")
            ever_r50 = float((by_mem["in_r50"].max() > 0).mean())
            ever_r64 = float((by_mem["in_r64"].max() > 0).mean())
            dur_r50_mean_h = float((by_mem["in_r50"].sum() * 6.0).mean())
            has_100 = bool(sub_raw["grid_v100m_ms"].notna().any())
            ever_v100_25 = float((by_mem["grid_v100m_ms"].max() >= 25.0).mean()) if has_100 else float("nan")
            ever_v100_32p9 = float((by_mem["grid_v100m_ms"].max() >= 32.92).mean()) if has_100 else float("nan")
            dur_v100_25_mean_h = float(((sub_raw["grid_v100m_ms"] >= 25.0).groupby(sub_raw["member"]).sum() * 6.0).mean()) if has_100 else float("nan")
            ever_v100_pl_25 = float((by_mem["grid_v100m_powerlaw_ms"].max() >= 25.0).mean())

            peak_p_r50 = float(sub_r["prob_in_r50"].max())
            peak_p_r64 = float(sub_r["prob_in_r64"].max())
            peak_p_v100_25 = float(sub_r["prob_v100m_ge25"].max()) if has_100 else float("nan")
            peak_v100_mean = float(sub_r["v100m_mean_ms"].max()) if has_100 else float("nan")
            peak_v100_p90 = float(sub_r["v100m_p90_ms"].max()) if has_100 else float("nan")
            peak_v100_max = float(sub_r["v100m_max_ms"].max()) if has_100 else float("nan")
            peak_v10_mean = float(sub_r["v10m_mean_ms"].max())
            peak_v100_pl_mean = float(sub_r["v100m_powerlaw_mean_ms"].max())

            lead_to_obs_r50_h = (
                float((pd.Timestamp(obs_r50_first) - init_dt).total_seconds() / 3600.0)
                if obs_r50_first is not None
                else float("nan")
            )
            row_s = {
                "site_id": site_id,
                "dataset": ds_name,
                "init_time": init_dt.isoformat(),
                "obs_r50_first": obs_r50_first or "",
                "obs_r50_duration_h": obs_r50_dur_h,
                "era5_peak_v100m_ms": era5_peak_100,
                "lead_to_obs_r50_h": lead_to_obs_r50_h,
                "ever_prob_r50": ever_r50,
                "ever_prob_r64": ever_r64,
                "peak_prob_r50": peak_p_r50,
                "peak_prob_r64": peak_p_r64,
                "mean_r50_duration_h": dur_r50_mean_h,
                "ever_prob_v100m_ge25": ever_v100_25,
                "ever_prob_v100m_ge32p9": ever_v100_32p9,
                "peak_prob_v100m_ge25": peak_p_v100_25,
                "mean_v100m_ge25_duration_h": dur_v100_25_mean_h,
                "peak_v100m_mean_ms": peak_v100_mean,
                "peak_v100m_p90_ms": peak_v100_p90,
                "peak_v100m_max_ms": peak_v100_max,
                "peak_v10m_mean_ms": peak_v10_mean,
                "peak_v100m_powerlaw_mean_ms": peak_v100_pl_mean,
                "ever_prob_v100m_powerlaw_ge25": ever_v100_pl_25,
                "underest_gap_ever_r50_minus_v100": (ever_r50 - ever_v100_25) if has_100 else float("nan"),
                "underest_gap_peak_r50_minus_v100": (peak_p_r50 - peak_p_v100_25) if has_100 else float("nan"),
            }
            sum_rows.append(row_s)
            site_digest[site_id]["forecasts"][ds_name] = row_s

    return df_risk, pd.DataFrame(sum_rows), site_digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1-4 statistical analysis on extracted diagnostics.")
    default_tables = str(EXAMPLE_DIR / "results" / "tables")
    parser.add_argument("--in-dir", default=default_tables, help="Directory with yagi_0p25_member_diagnostics.csv and offshore_wind_sites.csv")
    parser.add_argument("--tracks-dir", default=default_tables, help="Directory with *_ens32_tracks.csv and ibtracs_yagi_2024.csv")
    parser.add_argument("--out-dir", default=default_tables, help="Directory to write Stage 1-4 summary CSVs and JSON.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df_diag = pd.read_csv(os.path.join(args.in_dir, "yagi_0p25_member_diagnostics.csv"))
    df_sites = pd.read_csv(os.path.join(args.in_dir, "yagi_0p25_offshore_wind_sites.csv"))
    ib_csv = os.path.join(args.tracks_dir, "ibtracs_yagi_2024.csv")

    print("[stage 1] Track/intensity skill, RI Brier Score & 3-way ablation...", flush=True)
    df_s1_skill = compute_stage1_skill(df_diag)
    df_s1_ri, ri_summary = compute_stage1_ri_brier(args.tracks_dir, ib_csv)
    df_s1_abl, slot_decomp = compute_stage1_ablation(df_diag)

    print("[stage 2] Ensemble bifurcation dynamics & predictor correlations...", flush=True)
    df_s2_grp, df_s2_corr, bif_summary = compute_stage2_bifurcation(df_diag, args.tracks_dir)

    print("[stage 3] Paired counterfactual causal effects & relaxation curves...", flush=True)
    df_s3_lead, df_s3_win, relax_summary = compute_stage3_counterfactual(df_diag)

    print("[stage 4] Offshore wind farm cut-out risk & warning lead-time summary...", flush=True)
    df_s4_risk, df_s4_sum, site_digest = compute_stage4_offshore_risk(df_sites)

    outputs = {
        "stage1_track_intensity_skill.csv": df_s1_skill,
        "stage1_ri_prob_brier.csv": df_s1_ri,
        "stage1_ablation_decomposition.csv": df_s1_abl,
        "stage2_bifurcation_groups.csv": df_s2_grp,
        "stage2_bifurcation_correlations.csv": df_s2_corr,
        "stage3_counterfactual_ace.csv": df_s3_lead,
        "stage3_window_summary.csv": df_s3_win,
        "stage4_offshore_wind_risk.csv": df_s4_risk,
        "stage4_warning_leadtime_summary.csv": df_s4_sum,
    }
    for fname, df_out in outputs.items():
        p = os.path.join(args.out_dir, fname)
        df_out.to_csv(p, index=False, float_format="%.5f")
        print(f"  [saved] {fname:40s} ({len(df_out):5d} rows)", flush=True)

    # 构建核心定量摘要 JSON（便于核数与撰写报告）
    key_ablation = {}
    for wname in ("open_ocean_ri_12_54h", "open_ocean_peak_48_66h"):
        key_ablation[wname] = {}
        sub_w = df_s1_abl[df_s1_abl["window"] == wname]
        for comp in ("cutoff_wnc25_minus_wnc", "recipe_wn2_minus_wnc25", "total_wn2_minus_wnc"):
            key_ablation[wname][comp] = {}
            for col in ("head_vmax_kt", "head_pmin_hpa", "grid_mslp_hpa", "grid_vmax_10m_ms", "core_zeta850_1e4s1", "core_max_zeta850_1e4s1", "core_stretch850_1e9s2"):
                r = sub_w[(sub_w["comparison"] == comp) & (sub_w["metric"] == col)]
                if not r.empty:
                    rr = r.iloc[0]
                    key_ablation[wname][comp][col] = {
                        "mean_a": float(rr["mean_a"]),
                        "mean_b": float(rr["mean_b"]),
                        "diff": float(rr["mean"]),
                        "ci95": [float(rr["ci_low"]), float(rr["ci_high"])],
                        "p_ttest": float(rr["p_ttest"]),
                        "p_wilcoxon": float(rr["p_wilcoxon"]),
                    }

    key_cf = {}
    for wname in ("early_onset_6_24h", "open_ocean_ri_12_48h", "open_ocean_prelandfall_6_54h", "coastal_landfall_78_108h"):
        key_cf[wname] = {}
        sub_w = df_s3_win[df_s3_win["window"] == wname]
        for pair in ("dry20_minus_ctrl", "shear5_minus_ctrl", "shear10_minus_ctrl", "shear10_minus_shear5"):
            key_cf[wname][pair] = {}
            for col in (
                "head_vmax_kt",
                "head_vmax_ms",
                "head_pmin_hpa",
                "grid_mslp_hpa",
                "grid_vmax_10m_ms",
                "core_zeta850_1e4s1",
                "core_max_zeta850_1e4s1",
                "core_stretch850_1e9s2",
                "env_vws_mag_ms",
                "tilt_500_850_km",
                "core_q_200km_gkg",
                "lat",
                "lon",
                "core_land_frac_150km",
            ):
                r = sub_w[(sub_w["pair"] == pair) & (sub_w["metric"] == col)]
                if not r.empty:
                    rr = r.iloc[0]
                    key_cf[wname][pair][col] = {
                        "ace": float(rr["mean"]),
                        "ci95": [float(rr["ci_low"]), float(rr["ci_high"])],
                        "p_ttest": float(rr["p_ttest"]),
                        "p_wilcoxon": float(rr["p_wilcoxon"]),
                        "n_neg": int(rr["n_neg"]),
                        "n_pos": int(rr["n_pos"]),
                    }

    digest = {
        "stage1_ri_summary": ri_summary,
        "stage1_ablation_windows": key_ablation,
        "stage1_checkpoint_slot_variance": slot_decomp,
        "stage2_bifurcation_meta": bif_summary,
        "stage3_counterfactual_windows": key_cf,
        "stage3_perturbation_relaxation": relax_summary,
        "stage4_offshore_sites": site_digest,
    }
    json_path = os.path.join(args.out_dir, "stage1_4_key_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_clean_json(digest), f, indent=2, ensure_ascii=False)
    print(f"  [saved] stage1_4_key_metrics.json", flush=True)


if __name__ == "__main__":
    main()
