"""阶段 1–4 论文级成稿图绘制脚本（图 1 至图 6，输出 300-DPI PNG 与矢量 PDF）。

输入为 `extract_3d_diagnostics.py` 与 `run_statistical_analysis.py` 生成的二级表与二维合成场，
不依赖 `cartopy`，采用从 ERA5 海温掩膜提取的精确 0.25° 海岸线，确保在本地与 Colab 环境完全一致复现。

生成图表（位于 `--fig-dir`）：
- `fig1_stage1_track_intensity_ri.{png,pdf}`      — 多起报时次路径集合、诊断头强度演变、24h RI 概率/Brier Score 与 Spread-Skill Ratio
- `fig2_stage1_ablation_grid_vs_head.{png,pdf}`   — 锚点三向消融（<2024 vs <2025 vs WN2）、网格平滑低估量化与动力-诊断头双轨检验
- `fig3_stage2_bifurcation_dynamics.{png,pdf}`    — 强增强组（Top 25%）vs 弱增强组（Bottom 25%）vs ERA5 涡度拉伸、倾侧、切变与相关热图
- `fig4_stage3_counterfactual_causal.{png,pdf}`   — 固定 FGN 种子配对反事实干预（Exp-Dry / Exp-Shear5 / Exp-Shear10）双轨 ACE、扰动松弛与 β 漂移机制
- `fig5_stage4_offshore_wind_risk.{png,pdf}`      — 琼州海峡与粤西三座近海风电场空间风险图、四象限 50/64 kt 暴风圈概率 vs 原生 100 m 轮毂风速对比
- `fig6_stage2_3_spatial_composites.{png,pdf}`    — 台风中心相对坐标二维合成机制图谱（ERA5 / Strong-RI / Strong-Weak / Exp-Dry / Exp-Shear5 / Exp-Shear10）
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[1]
KT_TO_MS = 0.514444

# Colorblind-safe Okabe-Ito inspired palette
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
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.90,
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


def save_fig(fig: plt.Figure, out_dir: str, stem: str) -> None:
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p, dpi=300)
    plt.close(fig)
    print(f"  [fig] Saved {stem}.png / .pdf", flush=True)


def draw_coastline(ax: plt.Axes, lat: np.ndarray, lon: np.ndarray, land_mask: np.ndarray, land_color: str = "#EAE6DC") -> None:
    ax.contourf(lon, lat, land_mask.astype(float), levels=[0.5, 1.5], colors=[land_color], zorder=1)
    ax.contour(lon, lat, land_mask.astype(float), levels=[0.5], colors=["#555555"], linewidths=0.85, zorder=2)


def plot_fig1(
    df_diag: pd.DataFrame,
    df_s1: pd.DataFrame,
    df_ri: pd.DataFrame,
    comp: dict[str, np.ndarray],
    sites: list[dict],
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))

    inits = [
        ("wnc_ctrl_0902T12Z", "WNC <2024 Init 09-02 12Z", PAL["sky"]),
        ("wnc_ctrl_0903T00Z", "WNC <2024 Init 09-03 00Z (Anchor)", PAL["vermilion"]),
        ("wnc_ctrl_0903T12Z", "WNC <2024 Init 09-03 12Z", PAL["green"]),
    ]

    # (a) Track map
    ax = axes[0, 0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    draw_coastline(ax, comp["lat"], comp["lon"], comp["land_mask"])
    for ds_name, lbl, col in inits:
        sub = df_diag[(df_diag["dataset"] == ds_name) & (df_diag["member"] >= 0)]
        for _, g in sub.groupby("member"):
            g = g.sort_values("lead_hours")
            ax.plot(g["lon"], g["lat"], color=col, alpha=0.14, lw=0.75, zorder=3)
        s1_d = df_s1[df_s1["dataset"] == ds_name].sort_values("lead_hours")
        ax.plot(s1_d["ens_mean_lon"], s1_d["ens_mean_lat"], color=col, lw=2.2, label=lbl, zorder=5)

    ib = df_diag[df_diag["dataset"] == "era5_truth"].sort_values("valid_time")
    ax.plot(ib["ib_lon"], ib["ib_lat"], color=PAL["black"], lw=2.3, marker="o", ms=3.2, label="IBTrACS Best Track", zorder=6)

    for s in sites:
        ax.scatter(s["lon"], s["lat"], marker="*", s=110, color="#FFD700", edgecolor="#1A1A1A", lw=0.8, zorder=7)
        short = s["site_id"].replace("_offshore", "").capitalize()
        dy = 0.45 if short == "Yangjiang" else (-0.65 if short == "Wenchang" else 0.40)
        dx = 0.15 if short != "Xuwen" else -1.15
        ax.text(s["lon"] + dx, s["lat"] + dy, short, fontsize=7.8, fontweight="bold", color="#222222", zorder=8)

    ax.set_xlim(105.5, 123.5)
    ax.set_ylim(15.0, 24.5)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("(a) WNC <2024 Multi-Init Track Plumes & Offshore Wind Sites")
    ax.legend(loc="lower left", fontsize=7.6)

    # (b) Diagnostic Head Vmax evolution vs Calendar Time
    ax = axes[0, 1]
    ib_dt = pd.to_datetime(ib["valid_time"])
    ax.axvspan(pd.Timestamp("2024-09-03 12:00"), pd.Timestamp("2024-09-05 00:00"), color="#FFF3CD", alpha=0.55, label="Observed Explosive RI")
    for ds_name, lbl, col in inits:
        s1_d = df_s1[df_s1["dataset"] == ds_name].sort_values("lead_hours")
        dts = pd.to_datetime(s1_d["valid_time"])
        ax.fill_between(
            dts,
            s1_d["head_vmax_kt_q25"] * KT_TO_MS,
            s1_d["head_vmax_kt_q75"] * KT_TO_MS,
            color=col,
            alpha=0.18,
        )
        ax.plot(dts, s1_d["head_vmax_ms_mean"], color=col, lw=2.2, label=f"{lbl} (mean & IQR)")
    ax.plot(ib_dt, ib["ib_vmax_ms"], color=PAL["black"], lw=2.3, marker="o", ms=3.5, label="IBTrACS Vmax")
    ax.set_xlim(pd.Timestamp("2024-09-02 12:00"), pd.Timestamp("2024-09-08 00:00"))
    ax.set_ylim(10, 84)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))
    ax.set_ylabel("Max Sustained Wind $V_{\\max}$ (m s$^{-1}$)")
    ax.set_xlabel("Valid Time (UTC)")
    ax.set_title("(b) Calibrated Diagnostic-Head Intensity Across Lead Times")
    ax.legend(loc="upper left", fontsize=7.3)
    ax2 = ax.twinx()
    ax2.set_ylim(10 / KT_TO_MS, 84 / KT_TO_MS)
    ax2.set_ylabel("Max Sustained Wind (kt)", color=PAL["gray"])
    ax2.tick_params(axis="y", colors=PAL["gray"])
    ax2.spines["top"].set_visible(False)

    # (c) Rolling 24h RI Probability & Brier Score
    ax = axes[1, 0]
    ri_obs = df_ri[df_ri["dataset"] == "wnc_ctrl_0903T00Z"].sort_values("valid_time_end")
    obs_dts = pd.to_datetime(ri_obs["valid_time_end"])
    obs_ri_mask = ri_obs["ib_ri_30kt"] >= 0.5
    if obs_ri_mask.any():
        ax.fill_between(
            obs_dts, 0, np.where(obs_ri_mask, 1.0, 0.0), step="mid", color="#FDEBD0", alpha=0.75, label="Observed 24h RI (≥30 kt)"
        )
    for ds_name, lbl, col in inits:
        sub_r = df_ri[df_ri["dataset"] == ds_name].sort_values("valid_time_end")
        dts = pd.to_datetime(sub_r["valid_time_end"])
        scs_b = sub_r[
            (dts >= pd.Timestamp("2024-09-03 12:00")) & (dts <= pd.Timestamp("2024-09-07 00:00"))
        ]["brier_ri_30kt"].mean()
        ax.plot(dts, sub_r["prob_ri_30kt"], color=col, lw=2.2, marker="s", ms=3.5, label=f"{lbl.split('Init ')[1]} (BS={scs_b:.3f})")
    ax.axhline(0.5, color=PAL["gray"], ls=":", lw=1.0)
    ax.set_xlim(pd.Timestamp("2024-09-03 12:00"), pd.Timestamp("2024-09-07 06:00"))
    ax.set_ylim(-0.04, 1.08)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))
    ax.set_ylabel("Ensemble 24h RI Probability $P(\\Delta V_{24h} \\geq 30\\text{ kt})$")
    ax.set_xlabel("24h Window Ending Time (UTC)")
    ax.set_title("(c) Rolling 24h RI Probability & SCS-Window Brier Score")
    ax.legend(loc="upper right", fontsize=7.6)

    # (d) Track Skill, Ensemble Spread & Spread-Skill Ratio (SSR)
    ax = axes[1, 1]
    for ds_name, lbl, col in inits:
        s1_d = df_s1[(df_s1["dataset"] == ds_name) & (df_s1["lead_hours"] <= 108)].sort_values("lead_hours")
        short = lbl.split("Init ")[1].replace(" (Anchor)", "")
        ax.plot(s1_d["lead_hours"], s1_d["ens_mean_track_err_km"], color=col, lw=2.2, label=f"{short} Ens-Mean Error")
        ax.plot(s1_d["lead_hours"], s1_d["track_spread_adj_km"], color=col, lw=1.6, ls="--", label=f"{short} Spread (adj)")
    ax.set_xlabel("Forecast Lead Time (hours)")
    ax.set_ylabel("Distance (km)")
    ax.set_xlim(6, 108)
    ax.set_ylim(0, max(220, float(df_s1["ens_mean_track_err_km"].quantile(0.95) * 1.25)))
    ax.set_title("(d) Track Error vs. Finite-Ensemble Adjusted Spread")
    ax.legend(loc="upper left", ncol=2, fontsize=7.2)

    fig.suptitle("Stage 1: Typhoon Yagi (2024) Out-of-Sample Probabilistic RI Forecast Skill (WeatherNext Cyclones <2024, M=32)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, out_dir, "fig1_stage1_track_intensity_ri")


def plot_fig2(
    df_diag: pd.DataFrame,
    df_s1: pd.DataFrame,
    df_abl: pd.DataFrame,
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))

    models = [
        ("wnc_ctrl_0903T00Z", "WNC <2024 (OOS, ERA5+IBTrACS)", PAL["vermilion"]),
        ("wnc25_ctrl_0903T00Z", "WNC <2025 (In-yr, ERA5+IBTrACS)", PAL["orange"]),
        ("wn2_ctrl_0903T00Z", "WN2 <2025 (In-yr, HRES-finetuned)", PAL["blue"]),
    ]

    # (a) Diagnostic Head Vmax comparison at anchor
    ax = axes[0, 0]
    s_ref = df_s1[df_s1["dataset"] == "wnc_ctrl_0903T00Z"].sort_values("lead_hours")
    ax.axvspan(6, 54, color="#E8F6F3", alpha=0.55, label="Open-Ocean Window (+6..+54h)")
    for ds_name, lbl, col in models:
        d = df_s1[df_s1["dataset"] == ds_name].sort_values("lead_hours")
        ax.fill_between(d["lead_hours"], d["head_vmax_kt_q25"] * KT_TO_MS, d["head_vmax_kt_q75"] * KT_TO_MS, color=col, alpha=0.15)
        ax.plot(d["lead_hours"], d["head_vmax_ms_mean"], color=col, lw=2.2, label=lbl)
    ax.plot(s_ref["lead_hours"], s_ref["ib_vmax_ms"], color=PAL["black"], lw=2.3, marker="o", ms=3.5, label="IBTrACS Best Track")
    ax.set_xlim(6, 108)
    ax.set_ylim(12, 82)
    ax.set_xlabel("Forecast Lead Time from 2024-09-03 00Z (h)")
    ax.set_ylabel("Diagnostic Head $V_{\\max}$ (m s$^{-1}$)")
    ax.set_title("(a) 3-Way Ablation: Calibrated Diagnostic Head $V_{\\max}$")
    ax.legend(loc="upper left", fontsize=7.4)

    # (b) Underlying 0.25° Grid 10m Vmax & MSLP vs ERA5 & IBTrACS
    ax = axes[0, 1]
    for ds_name, lbl, col in models:
        d = df_s1[df_s1["dataset"] == ds_name].sort_values("lead_hours")
        short = lbl.split(" (")[0]
        ax.plot(d["lead_hours"], d["grid_vmax_10m_ms_mean"], color=col, lw=2.2, label=f"{short} Grid 10m Max")
    ax.plot(s_ref["lead_hours"], s_ref["era5_grid_vmax_10m_ms"], color=PAL["green"], lw=2.2, ls="--", marker="s", ms=3.2, label="ERA5 0.25° Grid 10m Max")
    ax.plot(s_ref["lead_hours"], s_ref["ib_vmax_ms"], color=PAL["black"], lw=2.0, ls=":", label="IBTrACS True $V_{\\max}$")
    # Also plot WN2 native 100m max wind
    d_wn2 = df_s1[df_s1["dataset"] == "wn2_ctrl_0903T00Z"].sort_values("lead_hours")
    ax.plot(d_wn2["lead_hours"], d_wn2["grid_vmax_100m_ms_mean"], color=PAL["sky"], lw=1.8, ls="-.", label="WN2 0.25° Native 100m Max")
    ax.set_xlim(6, 108)
    ax.set_ylim(10, 82)
    ax.set_xlabel("Forecast Lead Time from 2024-09-03 00Z (h)")
    ax.set_ylabel("Max Wind Speed (m s$^{-1}$)")
    ax.set_title("(b) 0.25° Grid-Scale Smoothing Deficit vs. IBTrACS Truth")
    ax.legend(loc="upper right", fontsize=7.3)

    # (c) Paired Bootstrap Decomposition (Open-Ocean Peak Window +48..+66h)
    ax = axes[1, 0]
    w_abl = df_abl[df_abl["window"] == "open_ocean_peak_48_66h"]
    metric_specs = [
        ("head_vmax_ms", "Head $V_{\\max}$\n(m/s)", 1.0),
        ("grid_vmax_10m_ms", "Grid $V_{10m}$\n(m/s)", 1.0),
        ("head_pmin_hpa", "Head $-P_{\\min}$\n(hPa / 2)", -0.5),
        ("grid_mslp_hpa", "Grid $-\\mathrm{MSLP}$\n(hPa / 2)", -0.5),
        ("core_max_zeta850_1e4s1", "Peak $\\zeta_{850}$\n($10^{-4}$ s$^{-1}$)", 1.0),
        ("core_stretch850_1e9s2", "Core Stretch\n($10^{-9}$ s$^{-2}$)", 1.0),
    ]
    x = np.arange(len(metric_specs))
    width = 0.26
    comp_cfg = [
        ("cutoff_wnc25_minus_wnc", "Training Cutoff (<2025 − <2024)", PAL["orange"], -width),
        ("recipe_wn2_minus_wnc25", "Model/HRES Recipe (WN2 − WNC25)", PAL["blue"], 0.0),
        ("total_wn2_minus_wnc", "Total (WN2 − WNC <2024)", PAL["purple"], width),
    ]
    for cname, clbl, ccol, offset in comp_cfg:
        means, err_lo, err_hi = [], [], []
        for mcol, _, scale in metric_specs:
            r = w_abl[(w_abl["comparison"] == cname) & (w_abl["metric"] == mcol)]
            if not r.empty:
                rr = r.iloc[0]
                m_val = float(rr["mean"]) * scale
                lo_v = float(rr["ci_low"]) * scale
                hi_v = float(rr["ci_high"]) * scale
                if scale < 0:
                    lo_v, hi_v = hi_v, lo_v
                means.append(m_val)
                err_lo.append(max(0.0, m_val - lo_v))
                err_hi.append(max(0.0, hi_v - m_val))
            else:
                means.append(0.0)
                err_lo.append(0.0)
                err_hi.append(0.0)
        ax.bar(x + offset, means, width=width, color=ccol, alpha=0.85, label=clbl, yerr=[err_lo, err_hi], capsize=2.5, error_kw={"lw": 1.0})
    ax.axhline(0, color=PAL["black"], lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metric_specs], fontsize=8.0)
    ax.set_ylabel("Paired Difference (Positive = Stronger Vortex)")
    ax.set_title("(c) Peak-Window Paired Attribution (+48..+66h, 95% CI)")
    ax.legend(loc="lower left", fontsize=7.3)

    # (d) Dual-Track Scatter: 3D Grid Stretching vs Diagnostic Head & Grid Vmax (+12..+60h)
    ax = axes[1, 1]
    for ds_name, lbl, col in models:
        sub = df_diag[(df_diag["dataset"] == ds_name) & (df_diag["member"] >= 0) & (df_diag["lead_hours"].between(12, 60))]
        short = lbl.split(" (")[0]
        ax.scatter(sub["core_zeta850_1e4s1"], sub["head_vmax_ms"], color=col, alpha=0.22, s=18, marker="o")
        ax.scatter(sub["core_zeta850_1e4s1"], sub["grid_vmax_10m_ms"], color=col, alpha=0.22, s=16, marker="^")
        # Binned trend lines
        bins = np.linspace(1.0, 5.5, 10)
        idx_b = np.digitize(sub["core_zeta850_1e4s1"], bins)
        bx, by_h, by_g = [], [], []
        for b in range(1, len(bins)):
            sb = sub[idx_b == b]
            if len(sb) >= 5:
                bx.append(sb["core_zeta850_1e4s1"].mean())
                by_h.append(sb["head_vmax_ms"].mean())
                by_g.append(sb["grid_vmax_10m_ms"].mean())
        ax.plot(bx, by_h, color=col, lw=2.3, label=f"{short} Head $V_{{\\max}}$")
        ax.plot(bx, by_g, color=col, lw=1.7, ls="--", label=f"{short} Grid $V_{{10m}}$")

    e_sub = df_diag[(df_diag["dataset"] == "era5_truth") & (df_diag["lead_hours"].between(12, 60))]
    ax.scatter(e_sub["core_zeta850_1e4s1"], e_sub["grid_vmax_10m_ms"], color=PAL["black"], s=48, marker="s", zorder=7, label="ERA5 0.25° Grid $V_{10m}$")
    ax.scatter(e_sub["core_zeta850_1e4s1"], e_sub["ib_vmax_ms"], color=PAL["black"], s=52, marker="D", facecolors="none", lw=1.5, zorder=7, label="ERA5 $\\zeta_{850}$ vs IBTrACS $V_{\\max}$")
    ax.set_xlabel("Inner-Core 850 hPa Relative Vorticity $\\zeta_{850}$ ($10^{-4}$ s$^{-1}$, r ≤ 200 km)")
    ax.set_ylabel("Wind Speed (m s$^{-1}$)")
    ax.set_title("(d) Dual-Track Coupling: 3D Grid Vorticity vs. Head & Grid Wind")
    ax.legend(loc="upper left", ncol=2, fontsize=6.9)

    fig.suptitle("Stage 1: Cross-Model & Training-Cutoff Ablation — Diagnostic Head Calibration vs. 3D Grid Vortex Structure", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, out_dir, "fig2_stage1_ablation_grid_vs_head")


def plot_fig3(df_s2_grp: pd.DataFrame, df_s2_corr: pd.DataFrame, out_dir: str) -> None:
    ds_name = "wnc_ctrl_0903T00Z"
    sub = df_s2_grp[df_s2_grp["dataset"] == ds_name].copy()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    def _plot_bif_panel(ax: plt.Axes, metric: str, ylabel: str, title: str, show_era5: bool = True, invert_y: bool = False):
        d = sub[sub["metric"] == metric].sort_values("lead_hours")
        lh = d["lead_hours"].values
        ax.fill_between(lh, d["strong_q25"], d["strong_q75"], color=PAL["vermilion"], alpha=0.18)
        ax.plot(lh, d["strong_mean"], color=PAL["vermilion"], lw=2.3, marker="o", ms=3.5, label="Strong-RI (Top 25%, n=8)")
        ax.fill_between(lh, d["weak_q25"], d["weak_q75"], color=PAL["blue"], alpha=0.18)
        ax.plot(lh, d["weak_mean"], color=PAL["blue"], lw=2.3, marker="s", ms=3.5, label="Weak-RI (Bottom 25%, n=8)")
        if show_era5 and d["era5_val"].notna().any():
            ax.plot(lh, d["era5_val"], color=PAL["black"], lw=1.9, ls="--", label="ERA5 0.25° Truth")
        # Mark statistically significant timesteps (Welch p < 0.05)
        sig = d["p_welch"] < 0.05
        if sig.any():
            y_hi = np.nanmax([d["strong_q75"].max(), d["weak_q75"].max(), d["era5_val"].max() if show_era5 else -np.inf])
            y_lo = np.nanmin([d["strong_q25"].min(), d["weak_q25"].min(), d["era5_val"].min() if show_era5 else np.inf])
            span = max(y_hi - y_lo, 1e-6)
            y_star = y_hi + 0.06 * span if not invert_y else y_lo - 0.06 * span
            ax.scatter(lh[sig], np.full(int(sig.sum()), y_star), marker="*", s=38, color="#333333", label="Welch p < 0.05", zorder=6)
        ax.set_xlim(6, 72)
        ax.set_xlabel("Lead Time from 09-03 00Z (h)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if invert_y:
            ax.invert_yaxis()
        ax.legend(loc="best", fontsize=7.4)

    _plot_bif_panel(axes[0, 0], "head_vmax_ms", "$V_{\\max}$ (m s$^{-1}$)", "(a) Intensity Bifurcation (Diagnostic Head $V_{\\max}$)", show_era5=True)
    _plot_bif_panel(axes[0, 1], "core_max_zeta850_1e4s1", "Peak $\\zeta_{850}$ ($10^{-4}$ s$^{-1}$)", "(b) Eyewall Peak Vorticity $\\max\\,\\zeta_{850}$ (r ≤ 200 km)")
    _plot_bif_panel(axes[0, 2], "grid_vt_max_850_ms", "$v_{t,\\max}$ at 850 hPa (m s$^{-1}$)", "(c) 850 hPa Max Tangential Wind & Inner-Core Spin-Up")
    _plot_bif_panel(axes[1, 0], "tilt_500_850_km", "500–850 hPa Tilt (km)", "(d) Vortex Vertical Alignment (500–850 hPa Tilt)")
    _plot_bif_panel(axes[1, 1], "env_vws_mag_ms", "200–850 hPa VWS (m s$^{-1}$)", "(e) Shared Synoptic VWS Drop (200–800 km)")

    # (f) Lead-lag Pearson r correlation heatmap across all 32 members
    ax = axes[1, 2]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    c_sub = df_s2_corr[df_s2_corr["dataset"] == ds_name].copy()
    pred_order = [
        ("core_max_zeta850_1e4s1", "Peak ζ850"),
        ("grid_vt_max_850_ms", "Max vt 850"),
        ("grid_mslp_hpa", "Grid MSLP"),
        ("head_rmw_km", "RMW (Head)"),
        ("tilt_500_850_km", "Tilt 500–850"),
        ("core_div850_1e5s1", "Div 850"),
        ("core_stretch850_1e9s2", "Disk Stretch 850"),
        ("core_div200_300km_1e5s1", "Outflow Div 200"),
        ("core_q_200km_gkg", "Moisture q850–500"),
        ("env_vws_mag_ms", "Env VWS 200–850"),
    ]
    leads_h = [12, 18, 24, 30, 36, 42, 48]
    mat = np.full((len(pred_order), len(leads_h)), np.nan)
    pmat = np.full((len(pred_order), len(leads_h)), np.nan)
    for i, (pcol, _) in enumerate(pred_order):
        for j, lh in enumerate(leads_h):
            r = c_sub[(c_sub["predictor"] == pcol) & (c_sub["predictor_lead_hours"] == lh)]
            if not r.empty:
                mat[i, j] = float(r["pearson_r"].iloc[0])
                pmat[i, j] = float(r["pearson_p"].iloc[0])

    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.9, vmax=0.9, aspect="auto")
    ax.set_xticks(range(len(leads_h)))
    ax.set_xticklabels([f"+{lh}h" for lh in leads_h], fontsize=8.0)
    ax.set_yticks(range(len(pred_order)))
    ax.set_yticklabels([p[1] for p in pred_order], fontsize=8.0)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                star = "*" if pmat[i, j] < 0.05 else ""
                txt_col = "white" if abs(mat[i, j]) > 0.52 else "#1A1A1A"
                ax.text(j, i, f"{mat[i, j]:+.2f}{star}", ha="center", va="center", fontsize=6.7, color=txt_col)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Pearson r (M=32)", fontsize=8.0)
    ax.set_xlabel("Predictor Lead Time")
    ax.set_title("(f) Predictor Correlation vs. Mean $V_{\\max}$ (+36..+54h)")

    fig.suptitle("Stage 2: Ensemble Bifurcation Dynamics — Strong-RI vs. Weak-RI Groups & Spherical Vorticity Chain (WNC <2024, Anchor 09-03 00Z)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, out_dir, "fig3_stage2_bifurcation_dynamics")


def plot_fig4(df_s3: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.4))

    cf_specs = [
        ("dry20_minus_ctrl", "Exp-Dry (850–500 hPa q −20%)", PAL["vermilion"]),
        ("shear5_minus_ctrl", "Exp-Shear5 (VWS +5 m/s)", PAL["sky"]),
        ("shear10_minus_ctrl", "Exp-Shear10 (VWS +10 m/s)", PAL["blue"]),
    ]

    def _shade_windows(ax: plt.Axes, max_lh: int = 108):
        ax.axvspan(6, 54, color="#E8F6F3", alpha=0.55, zorder=0)
        if max_lh >= 96:
            ax.axvspan(78, min(108, max_lh), color="#FCF3CF", alpha=0.55, zorder=0)
        ax.axhline(0.0, color=PAL["black"], lw=0.9, ls=":", zorder=1)

    def _plot_ace(ax: plt.Axes, metric: str, ylabel: str, title: str, max_lh: int = 108, include_t0: bool = False):
        _shade_windows(ax, max_lh=max_lh)
        for pname, lbl, col in cf_specs:
            d = df_s3[(df_s3["pair"] == pname) & (df_s3["metric"] == metric)].sort_values("lead_hours")
            if not include_t0:
                d = d[d["lead_hours"] >= 6]
            d = d[d["lead_hours"] <= max_lh]
            lh = d["lead_hours"].values
            ax.fill_between(lh, d["ci_low"], d["ci_high"], color=col, alpha=0.17)
            ax.plot(lh, d["mean"], color=col, lw=2.1, marker="o", ms=3.0, label=lbl)
            sig = (d["p_ttest"] < 0.05) & (d["lead_hours"] >= 6)
            if sig.any():
                ax.scatter(lh[sig], d["mean"].values[sig], color=col, edgecolor="#1A1A1A", lw=0.7, s=26, zorder=6)
        ax.set_xlim(0 if include_t0 else 6, max_lh)
        ax.set_xlabel("Lead Time from 09-03 00Z (h)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=7.3)

    # (a) Diagnostic head Vmax ACE (full 6..108h showing open-ocean suppression + coastal sign reversal)
    _plot_ace(axes[0, 0], "head_vmax_ms", "Paired ACE $\\Delta V_{\\max}$ (m s$^{-1}$)", "(a) Diagnostic Head $\\Delta V_{\\max}$ (Cyan: Open Ocean; Tan: Coastal)", max_lh=108)

    # (b) Dual-track pressure ACE: Head Pmin (solid) vs Grid MSLP (dashed)
    ax = axes[0, 1]
    _shade_windows(ax, max_lh=108)
    for pname, lbl, col in cf_specs:
        short = lbl.split(" (")[0]
        d_h = df_s3[(df_s3["pair"] == pname) & (df_s3["metric"] == "head_pmin_hpa") & (df_s3["lead_hours"].between(6, 108))].sort_values("lead_hours")
        d_g = df_s3[(df_s3["pair"] == pname) & (df_s3["metric"] == "grid_mslp_hpa") & (df_s3["lead_hours"].between(6, 108))].sort_values("lead_hours")
        ax.fill_between(d_h["lead_hours"], d_h["ci_low"], d_h["ci_high"], color=col, alpha=0.14)
        ax.plot(d_h["lead_hours"], d_h["mean"], color=col, lw=2.1, label=f"{short} Head $\\Delta P_{{\\min}}$")
        ax.plot(d_g["lead_hours"], d_g["mean"], color=col, lw=1.7, ls="--", label=f"{short} Grid $\\Delta\\mathrm{{MSLP}}$")
    ax.set_xlim(6, 108)
    ax.set_xlabel("Lead Time from 09-03 00Z (h)")
    ax.set_ylabel("$\\Delta$ Central Pressure (hPa, >0 = Weaker)")
    ax.set_title("(b) Dual-Track Pressure Response: Head vs. 0.25° Grid")
    ax.legend(loc="upper right", ncol=2, fontsize=6.8)

    # (c) 850 hPa Core Vorticity Stretching ACE
    _plot_ace(axes[0, 2], "core_stretch850_1e9s2", "Paired ACE $\\Delta$Stretch$_{850}$ ($10^{-9}$ s$^{-2}$)", "(c) 850 hPa Core Vorticity Stretching Response", max_lh=72)

    # (d) Perturbation Persistence vs Dynamical Relaxation (t=0h to +60h, retained fraction!)
    ax = axes[1, 0]
    ax.axhline(0.0, color=PAL["black"], lw=0.9, ls=":")
    ax.axhline(np.exp(-1.0), color=PAL["gray"], lw=1.0, ls="--", label="$e^{-1}$ (36.8%) Reference")
    relax_items = [
        ("dry20_minus_ctrl", "core_q_350km_gkg", "Exp-Dry $\\Delta q_{850-500}$ (r≤350 km)", PAL["vermilion"], "-"),
        ("dry20_minus_ctrl", "core_q_200km_gkg", "Exp-Dry $\\Delta q_{850-500}$ (r≤200 km)", PAL["orange"], "--"),
        ("shear5_minus_ctrl", "env_vws_mag_ms", "Exp-Shear5 $\\Delta$VWS (+5 m/s)", PAL["sky"], "-"),
        ("shear10_minus_ctrl", "env_vws_mag_ms", "Exp-Shear10 $\\Delta$VWS (+10 m/s)", PAL["blue"], "-"),
    ]
    for pname, mcol, lbl, col, ls in relax_items:
        d = df_s3[(df_s3["pair"] == pname) & (df_s3["metric"] == mcol) & (df_s3["lead_hours"] <= 60)].sort_values("lead_hours")
        d0 = float(d[d["lead_hours"] == 0]["mean"].iloc[0])
        frac = d["mean"].values / d0
        ax.plot(d["lead_hours"].values, frac * 100.0, color=col, lw=2.2, ls=ls, marker="o", ms=3.2, label=lbl)
    ax.set_xlim(0, 60)
    ax.set_ylim(-25, 110)
    ax.set_xlabel("Lead Time from 09-03 00Z (h)")
    ax.set_ylabel("Retained Initial Perturbation (%)")
    ax.set_title("(d) Perturbation Persistence vs. Dynamical Relaxation")
    ax.legend(loc="upper right", fontsize=7.3)

    # (e) Vortex Vertical Tilt Response (500-850 hPa)
    _plot_ace(axes[1, 1], "tilt_500_850_km", "Paired ACE $\\Delta$Tilt$_{500-850}$ (km)", "(e) Vortex Vertical Alignment Tilt Response", max_lh=72, include_t0=True)

    # (f) Intensity -> Beta-Drift -> Landfall Timing Coupling
    ax = axes[1, 2]
    _shade_windows(ax, max_lh=108)
    for pname, lbl, col in cf_specs:
        short = lbl.split(" (")[0]
        d_lat = df_s3[(df_s3["pair"] == pname) & (df_s3["metric"] == "lat") & (df_s3["lead_hours"].between(6, 108))].sort_values("lead_hours")
        ax.fill_between(d_lat["lead_hours"], d_lat["ci_low"], d_lat["ci_high"], color=col, alpha=0.16)
        ax.plot(d_lat["lead_hours"], d_lat["mean"], color=col, lw=2.2, label=f"{short} $\\Delta$Lat (°N)")
    ax.set_xlim(6, 108)
    ax.set_xlabel("Lead Time from 09-03 00Z (h)")
    ax.set_ylabel("Meridional Track Shift $\\Delta$Lat (°N, <0 = Southward)")
    ax.set_title("(f) $\\beta$-Drift Southward Shift & Coastal Friction Delay")
    ax2 = ax.twinx()
    d_lf = df_s3[(df_s3["pair"] == "dry20_minus_ctrl") & (df_s3["metric"] == "core_land_frac_150km") & (df_s3["lead_hours"].between(6, 108))].sort_values("lead_hours")
    ax2.plot(d_lf["lead_hours"], d_lf["mean"] * 100.0, color=PAL["purple"], lw=1.8, ls="-.", label="Exp-Dry $\\Delta$LandFrac (%)")
    ax2.set_ylabel("Exp-Dry $\\Delta$Land Fraction (r≤150 km, %)", color=PAL["purple"])
    ax2.tick_params(axis="y", colors=PAL["purple"])
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.0)

    fig.suptitle("Stage 3: Paired Counterfactual Causal Verification (Fixed FGN Seeds, M=32; Solid Markers: Paired t-test p < 0.05)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, out_dir, "fig4_stage3_counterfactual_causal")


def plot_fig5(
    df_s4: pd.DataFrame,
    df_s1: pd.DataFrame,
    comp: dict[str, np.ndarray],
    sites: list[dict],
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))

    # (a) Spatial risk map of WN2 native 100m P(max >= 25 m/s) over Qiongzhou Strait & Western Guangdong
    ax = axes[0, 0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    lat = comp["lat"]
    lon = comp["lon"]
    if "wn2_ctrl_0903T00Z_prob_v100m_ge25" in comp:
        prob_map = comp["wn2_ctrl_0903T00Z_prob_v100m_ge25"] * 100.0
        cf = ax.contourf(lon, lat, prob_map, levels=np.linspace(10, 100, 10), cmap="YlOrRd", alpha=0.82, zorder=1)
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("WN2 $P(\\max V_{100m} \\geq 25\\text{ m/s})$ (%)", fontsize=8.0)
    ax.contour(lon, lat, comp["land_mask"].astype(float), levels=[0.5], colors=["#222222"], linewidths=1.1, zorder=3)
    # Overlay ERA5 25 m/s contour
    if "era5_max_v100m" in comp:
        ax.contour(lon, lat, comp["era5_max_v100m"], levels=[25.0], colors=["#009E73"], linewidths=1.6, linestyles="--", zorder=4)
        ax.plot([], [], color="#009E73", lw=1.6, ls="--", label="ERA5 Peak $V_{100m} = 25$ m/s")

    # Overlay IBTrACS & ensemble-mean tracks
    s1_wnc = df_s1[df_s1["dataset"] == "wnc_ctrl_0903T00Z"].sort_values("lead_hours")
    s1_wn2 = df_s1[df_s1["dataset"] == "wn2_ctrl_0903T00Z"].sort_values("lead_hours")
    ax.plot(s1_wnc["ib_lon"], s1_wnc["ib_lat"], color=PAL["black"], lw=2.3, marker="o", ms=3.5, label="IBTrACS Best Track", zorder=5)
    ax.plot(s1_wnc["ens_mean_lon"], s1_wnc["ens_mean_lat"], color=PAL["vermilion"], lw=2.0, label="WNC <2024 Mean Track", zorder=5)
    ax.plot(s1_wn2["ens_mean_lon"], s1_wn2["ens_mean_lat"], color=PAL["blue"], lw=2.0, ls="-.", label="WN2 <2025 Mean Track", zorder=5)

    for s in sites:
        ax.scatter(s["lon"], s["lat"], marker="*", s=160, color="#00E5FF", edgecolor="#111111", lw=0.9, zorder=7)
        short = s["site_id"].replace("_offshore", "").capitalize()
        dy = 0.28 if short != "Wenchang" else -0.45
        dx = 0.16 if short != "Xuwen" else -1.15
        ax.text(s["lon"] + dx, s["lat"] + dy, short, fontsize=8.5, fontweight="bold", color="#111111",
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.2}, zorder=8)

    ax.set_xlim(108.0, 115.5)
    ax.set_ylim(17.5, 23.0)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("(a) Cut-Out Wind Swath Map ($V_{100m} \\geq 25$ m/s) & Wind Farms")
    ax.legend(loc="lower left", fontsize=7.4)

    # (b)-(d) Time-series risk curves for Wenchang, Xuwen, Yangjiang
    site_panels = [
        (axes[0, 1], "wenchang_offshore", "(b) Hainan Wenchang Offshore (19.65°N, 111.15°E)"),
        (axes[1, 0], "xuwen_offshore", "(c) Zhanjiang Xuwen Offshore (20.35°N, 110.55°E)"),
        (axes[1, 1], "yangjiang_offshore", "(d) Yangjiang Offshore Base (21.45°N, 111.85°E)"),
    ]
    t_lo = pd.Timestamp("2024-09-05 00:00")
    t_hi = pd.Timestamp("2024-09-07 12:00")

    for ax, sid, title in site_panels:
        sub = df_s4[df_s4["site_id"] == sid].copy()
        sub["vdt"] = pd.to_datetime(sub["valid_time"])
        sub = sub[(sub["vdt"] >= t_lo) & (sub["vdt"] <= t_hi)]

        tr = sub[sub["dataset"] == "era5_ibtracs_truth"].sort_values("vdt")
        if not tr.empty:
            ax.fill_between(tr["vdt"], 0, tr["prob_in_r50"] * 100.0, step="mid", color="#FADBD8", alpha=0.55, label="IBTrACS Obs R50 Hit")

        curves = [
            ("wnc_ctrl_0902T12Z", "prob_in_r50", "WNC <2024 09-02 12Z R50", PAL["sky"], "--", "o"),
            ("wnc_ctrl_0903T00Z", "prob_in_r50", "WNC <2024 09-03 00Z R50", PAL["vermilion"], "-", "o"),
            ("wnc_ctrl_0903T12Z", "prob_in_r50", "WNC <2024 09-03 12Z R50", PAL["green"], "-.", "^"),
            ("wn2_ctrl_0903T00Z", "prob_in_r50", "WN2 <2025 R50 (collapsed)", PAL["purple"], "-", "s"),
            ("wn2_ctrl_0903T00Z", "prob_v100m_ge25", "WN2 Native 100m ≥25 m/s", PAL["blue"], "-", "D"),
            ("wn2_ctrl_0903T00Z", "prob_v100m_ge32p9", "WN2 Native 100m ≥32.9 m/s", "#1B4F72", "--", "v"),
            ("wnc_ctrl_0903T00Z", "prob_in_r64", "WNC <2024 09-03 00Z R64", PAL["orange"], ":", None),
        ]
        for ds_n, col_p, lbl, col, ls, mk in curves:
            d = sub[sub["dataset"] == ds_n].sort_values("vdt")
            if d.empty or d[col_p].isna().all():
                continue
            ax.plot(d["vdt"], d[col_p] * 100.0, color=col, lw=1.9, ls=ls, marker=mk, ms=3.3 if mk else 0, label=lbl)

        ax.axhline(50.0, color=PAL["gray"], ls=":", lw=0.9)
        ax.set_xlim(t_lo, t_hi)
        ax.set_ylim(-4, 118)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%HZ"))
        ax.set_xlabel("Valid Time (UTC)")
        ax.set_ylabel("Exceedance Probability (%)")
        ax.set_title(title)

        # Twin axis: ERA5 & WN2 mean 100m wind speed (m/s)
        ax2 = ax.twinx()
        if not tr.empty:
            ax2.plot(tr["vdt"], tr["v100m_mean_ms"], color=PAL["black"], lw=1.5, ls="--", alpha=0.80, label="ERA5 100m Wind (m/s)")
        ax2.axhline(25.0, color=PAL["black"], lw=0.8, ls="-.", alpha=0.45)
        ax2.set_ylim(0, 50)
        ax2.set_ylabel("ERA5 100m Wind (m s$^{-1}$)", color=PAL["gray"])
        ax2.tick_params(axis="y", colors=PAL["gray"])
        ax2.spines["top"].set_visible(False)

        if sid == "wenchang_offshore":
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax2.get_legend_handles_labels()
            ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=6.4, ncol=1)
        else:
            ax.legend(loc="upper right", fontsize=6.5)

    fig.suptitle("Stage 4: Offshore Wind Farm Cut-Out Risk — Calibrated 50/64 kt Quadrant Radii vs. 0.25° Native 100 m Hub-Height Wind", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, out_dir, "fig5_stage4_offshore_wind_risk")


def plot_fig6(
    comp: dict[str, np.ndarray],
    key_metrics: dict,
    out_dir: str,
) -> None:
    rel_lat = comp["rel_lat"]
    rel_lon = comp["rel_lon"]
    leads = comp["comp_leads_anchor"].tolist()  # [12, 18, 24, 36, 48]

    strong_ids = key_metrics["stage2_bifurcation_meta"]["wnc_ctrl_0903T00Z"]["strong_members"]
    weak_ids = key_metrics["stage2_bifurcation_meta"]["wnc_ctrl_0903T00Z"]["weak_members"]

    idx_ri = [leads.index(36), leads.index(48)]
    idx_cf = [leads.index(18), leads.index(24)]

    # Crop to ±4° for crisp inner-core resolution
    m_ax = (rel_lat >= -4.0) & (rel_lat <= 4.0)
    rl = rel_lat[m_ax]
    sl = np.ix_(m_ax, m_ax)

    def _sub(arr2d: np.ndarray) -> np.ndarray:
        return arr2d[sl]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2))
    theta = np.linspace(0, 2 * np.pi, 180)
    r200_deg = 200.0 / 111.0

    # Top Row: Stage 2 RI Peak (+36..+48h mean)
    era5_str = _sub(np.nanmean(comp["era5_stretch850"][idx_ri], axis=0))
    era5_u = _sub(np.nanmean(comp["era5_u850"][idx_ri], axis=0))
    era5_v = _sub(np.nanmean(comp["era5_v850"][idx_ri], axis=0))

    wnc_mem_str = comp["wnc_ctrl_0903T00Z_members_stretch850"]
    wnc_mem_u = comp["wnc_ctrl_0903T00Z_members_u850"]
    wnc_mem_v = comp["wnc_ctrl_0903T00Z_members_v850"]

    str_s = _sub(np.nanmean(wnc_mem_str[strong_ids][:, idx_ri], axis=(0, 1)))
    str_u = _sub(np.nanmean(wnc_mem_u[strong_ids][:, idx_ri], axis=(0, 1)))
    str_v = _sub(np.nanmean(wnc_mem_v[strong_ids][:, idx_ri], axis=(0, 1)))
    wk_s = _sub(np.nanmean(wnc_mem_str[weak_ids][:, idx_ri], axis=(0, 1)))
    diff_sw = str_s - wk_s

    top_panels = [
        (axes[0, 0], era5_str, era5_u, era5_v, "(a) ERA5 0.25° (+36–48h): 850 hPa Stretching", "RdBu_r", (-15, 15)),
        (axes[0, 1], str_s, str_u, str_v, "(b) WNC Strong-RI Top 8 (+36–48h): 850 hPa Stretching", "RdBu_r", (-15, 15)),
        (axes[0, 2], diff_sw, str_u - _sub(np.nanmean(wnc_mem_u[weak_ids][:, idx_ri], axis=(0, 1))),
         str_v - _sub(np.nanmean(wnc_mem_v[weak_ids][:, idx_ri], axis=(0, 1))),
         "(c) Strong-RI minus Weak-RI (+36–48h): $\\Delta$Stretching", "RdBu_r", (-8, 8)),
    ]
    step_q = 3
    for ax, fld, uu, vv, title, cmap, (vmin, vmax) in top_panels:
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        cf = ax.contourf(rl, rl, fld, levels=np.linspace(vmin, vmax, 17), cmap=cmap, extend="both")
        ax.quiver(rl[::step_q], rl[::step_q], uu[::step_q, ::step_q], vv[::step_q, ::step_q], color="#1A1A1A", alpha=0.68, scale=280 if "minus" not in title else 80, width=0.004)
        ax.plot(r200_deg * np.cos(theta), r200_deg * np.sin(theta), color="#1A1A1A", ls="--", lw=1.1)
        ax.scatter(0, 0, marker="+", s=70, color="#1A1A1A", lw=1.4)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("$10^{-9}$ s$^{-2}$", fontsize=8.0)
        ax.set_aspect("equal")
        ax.set_xlabel("$\\Delta$Lon (°)")
        ax.set_ylabel("$\\Delta$Lat (°)")
        ax.set_title(title)

    # Bottom Row: Stage 3 Counterfactual Anomalies (+18..+24h mean)
    ctrl_q = _sub(np.nanmean(comp["wnc_ctrl_0903T00Z_mean_q_mid"][idx_cf], axis=0))
    dry_q = _sub(np.nanmean(comp["wnc_dry20_0903T00Z_mean_q_mid"][idx_cf], axis=0))
    ctrl_s_cf = _sub(np.nanmean(comp["wnc_ctrl_0903T00Z_mean_stretch850"][idx_cf], axis=0))
    dry_s_cf = _sub(np.nanmean(comp["wnc_dry20_0903T00Z_mean_stretch850"][idx_cf], axis=0))
    sh5_s_cf = _sub(np.nanmean(comp["wnc_shear5_0903T00Z_mean_stretch850"][idx_cf], axis=0))
    sh10_s_cf = _sub(np.nanmean(comp["wnc_shear10_0903T00Z_mean_stretch850"][idx_cf], axis=0))
    ctrl_u_cf = _sub(np.nanmean(comp["wnc_ctrl_0903T00Z_mean_u850"][idx_cf], axis=0))
    ctrl_v_cf = _sub(np.nanmean(comp["wnc_ctrl_0903T00Z_mean_v850"][idx_cf], axis=0))
    sh5_u_cf = _sub(np.nanmean(comp["wnc_shear5_0903T00Z_mean_u850"][idx_cf], axis=0))
    sh5_v_cf = _sub(np.nanmean(comp["wnc_shear5_0903T00Z_mean_v850"][idx_cf], axis=0))
    sh10_u_cf = _sub(np.nanmean(comp["wnc_shear10_0903T00Z_mean_u850"][idx_cf], axis=0))
    sh10_v_cf = _sub(np.nanmean(comp["wnc_shear10_0903T00Z_mean_v850"][idx_cf], axis=0))

    # (d) Exp-Dry - Ctrl moisture anomaly + stretching anomaly contours
    ax = axes[1, 0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    cf = ax.contourf(rl, rl, dry_q - ctrl_q, levels=np.linspace(-1.6, 1.6, 17), cmap="BrBG", extend="both")
    ax.contour(rl, rl, dry_s_cf - ctrl_s_cf, levels=[-4, -2, -1, 1, 2, 4], colors="#1A1A1A", linewidths=0.9)
    ax.plot(r200_deg * np.cos(theta), r200_deg * np.sin(theta), color="#1A1A1A", ls="--", lw=1.1)
    ax.scatter(0, 0, marker="+", s=70, color="#1A1A1A", lw=1.4)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("$\\Delta q_{850-500}$ (g kg$^{-1}$)", fontsize=8.0)
    ax.set_aspect("equal")
    ax.set_xlabel("$\\Delta$Lon (°)")
    ax.set_ylabel("$\\Delta$Lat (°)")
    ax.set_title("(d) Exp-Dry − Ctrl (+18–24h): $\\Delta q$ & $\\Delta$Stretch Contours")

    # (e) Exp-Shear5 - Ctrl & (f) Exp-Shear10 - Ctrl stretching & wind anomaly
    for ax, ds_fld, du_fld, dv_fld, title in [
        (axes[1, 1], sh5_s_cf - ctrl_s_cf, sh5_u_cf - ctrl_u_cf, sh5_v_cf - ctrl_v_cf, "(e) Exp-Shear5 − Ctrl (+18–24h): $\\Delta$Stretching & $\\Delta\\mathbf{V}_{850}$"),
        (axes[1, 2], sh10_s_cf - ctrl_s_cf, sh10_u_cf - ctrl_u_cf, sh10_v_cf - ctrl_v_cf, "(f) Exp-Shear10 − Ctrl (+18–24h): $\\Delta$Stretching & $\\Delta\\mathbf{V}_{850}$"),
    ]:
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        cf = ax.contourf(rl, rl, ds_fld, levels=np.linspace(-5, 5, 21), cmap="RdBu_r", extend="both")
        ax.quiver(rl[::step_q], rl[::step_q], du_fld[::step_q, ::step_q], dv_fld[::step_q, ::step_q], color="#1A1A1A", alpha=0.72, scale=40, width=0.004)
        ax.plot(r200_deg * np.cos(theta), r200_deg * np.sin(theta), color="#1A1A1A", ls="--", lw=1.1)
        ax.scatter(0, 0, marker="+", s=70, color="#1A1A1A", lw=1.4)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("$10^{-9}$ s$^{-2}$", fontsize=8.0)
        ax.set_aspect("equal")
        ax.set_xlabel("$\\Delta$Lon (°)")
        ax.set_ylabel("$\\Delta$Lat (°)")
        ax.set_title(title)

    fig.suptitle("Stages 2 & 3: Storm-Relative 2D Dynamical Mechanism Composites (Dashed Circle: r = 200 km Inner Core)", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    save_fig(fig, out_dir, "fig6_stage2_3_spatial_composites")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figs 1-6 for Typhoon Yagi 2024 case study.")
    parser.add_argument("--tables-dir", default=str(EXAMPLE_DIR / "results" / "tables"), help="Directory with secondary CSVs, JSON and 2D composites .npz")
    parser.add_argument("--fig-dir", default=str(EXAMPLE_DIR / "results" / "figures"), help="Directory to output PNG/PDF figures.")
    parser.add_argument("--config", default=str(EXAMPLE_DIR / "config.yaml"))
    args = parser.parse_args()

    setup_style()
    os.makedirs(args.fig_dir, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sites = [
        {"site_id": sid, "label": info["label"], "lat": float(info["lat"]), "lon": float(info["lon"])}
        for sid, info in cfg["offshore_wind_sites"].items()
    ]

    df_diag = pd.read_csv(os.path.join(args.tables_dir, "yagi_0p25_member_diagnostics.csv"))
    df_s1 = pd.read_csv(os.path.join(args.tables_dir, "stage1_track_intensity_skill.csv"))
    df_ri = pd.read_csv(os.path.join(args.tables_dir, "stage1_ri_prob_brier.csv"))
    df_abl = pd.read_csv(os.path.join(args.tables_dir, "stage1_ablation_decomposition.csv"))
    df_s2_grp = pd.read_csv(os.path.join(args.tables_dir, "stage2_bifurcation_groups.csv"))
    df_s2_corr = pd.read_csv(os.path.join(args.tables_dir, "stage2_bifurcation_correlations.csv"))
    df_s3 = pd.read_csv(os.path.join(args.tables_dir, "stage3_counterfactual_ace.csv"))
    df_s4 = pd.read_csv(os.path.join(args.tables_dir, "stage4_offshore_wind_risk.csv"))
    with open(os.path.join(args.tables_dir, "stage1_4_key_metrics.json"), "r", encoding="utf-8") as f:
        key_metrics = json.load(f)
    comp = dict(np.load(os.path.join(args.tables_dir, "yagi_0p25_composites_2d.npz")))

    print("[plot] Generating Figs 1-6...", flush=True)
    plot_fig1(df_diag, df_s1, df_ri, comp, sites, args.fig_dir)
    plot_fig2(df_diag, df_s1, df_abl, args.fig_dir)
    plot_fig3(df_s2_grp, df_s2_corr, args.fig_dir)
    plot_fig4(df_s3, args.fig_dir)
    plot_fig5(df_s4, df_s1, comp, sites, args.fig_dir)
    plot_fig6(comp, key_metrics, args.fig_dir)
    print("[plot] All 6 figures generated cleanly.", flush=True)


if __name__ == "__main__":
    main()
