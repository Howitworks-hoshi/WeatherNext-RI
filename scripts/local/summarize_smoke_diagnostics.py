"""汇总冒烟测试结果：计算球面 850 hPa 涡管拉伸项、环境垂直风切变与配对反事实差异，生成二级 CSV 与检验图。"""

import os
import subprocess
import tarfile

WORKER = "/tmp/run_diag_summary.py"

CODE = r'''
import os
import tarfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

EARTH_RADIUS_M = 6_371_000.0
EARTH_OMEGA = 7.292115e-5
KT_TO_MS = 0.514444
OUT_DIR = "/content/smoke_out"


def vorticity_and_stretching(u: np.ndarray, v: np.ndarray, lat_deg: np.ndarray, lon_deg: np.ndarray):
    phi = np.deg2rad(lat_deg.astype(np.float64))
    lam = np.deg2rad(lon_deg.astype(np.float64))
    cos_phi = np.cos(phi)[:, None]
    dv_dlam = np.gradient(v, lam, axis=-1)
    du_cosphi_dphi = np.gradient(u * cos_phi, phi, axis=-2)
    zeta = (dv_dlam - du_cosphi_dphi) / (EARTH_RADIUS_M * cos_phi)

    du_dlam = np.gradient(u, lam, axis=-1)
    dv_cosphi_dphi = np.gradient(v * cos_phi, phi, axis=-2)
    div = (du_dlam + dv_cosphi_dphi) / (EARTH_RADIUS_M * cos_phi)

    f_cor = (2.0 * EARTH_OMEGA * np.sin(phi))[:, None]
    stretch = -(zeta + f_cor) * div
    return zeta, div, stretch


def great_circle_km(lat2d, lon2d, c_lat, c_lon):
    phi1, phi2 = np.deg2rad(lat2d), np.deg2rad(c_lat)
    dphi = phi1 - phi2
    dlam = np.deg2rad(lon2d - c_lon)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


ds_ctrl = xr.load_dataset(os.path.join(OUT_DIR, "wnc_mini_ctrl_init20240903T00Z_ens4_scs.nc"))
ds_dry = xr.load_dataset(os.path.join(OUT_DIR, "wnc_mini_dry20_init20240903T00Z_ens4_scs.nc"))
ds_era5 = xr.load_dataset(os.path.join(OUT_DIR, "era5_yagi_20240903_20240907_1deg_scs.nc"))

init_dt = pd.Timestamp("2024-09-03T00:00:00")
rows = []

for exp_name, ds in [("ctrl", ds_ctrl), ("dry20", ds_dry)]:
    lat = ds.lat.values
    lon = ds.lon.values
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    for m in ds.sample.values:
        dsm = ds.sel(sample=m)
        for ti, td in enumerate(dsm.time.values):
            valid_dt = init_dt + pd.to_timedelta(td)
            # Search Yagi MSLP minimum in South China Sea / Luzon box [14..24N, 107..123E]
            mslp_box = dsm["mean_sea_level_pressure"].isel(time=ti).sel(lat=slice(14.0, 24.0), lon=slice(107.0, 123.0))
            idx = np.unravel_index(int(np.argmin(mslp_box.values)), mslp_box.shape)
            c_lat = float(mslp_box.lat.values[idx[0]])
            c_lon = float(mslp_box.lon.values[idx[1]])
            grid_pmin_hpa = float(mslp_box.values[idx]) / 100.0

            dist = great_circle_km(lat2d, lon2d, c_lat, c_lon)
            core_mask = dist <= 250.0
            shear_mask = (dist >= 200.0) & (dist <= 800.0)

            u850 = dsm["u_component_of_wind"].isel(time=ti).sel(level=850).values
            v850 = dsm["v_component_of_wind"].isel(time=ti).sel(level=850).values
            u200 = dsm["u_component_of_wind"].isel(time=ti).sel(level=200).values
            v200 = dsm["v_component_of_wind"].isel(time=ti).sel(level=200).values

            zeta850, div850, stretch850 = vorticity_and_stretching(u850, v850, lat, lon)
            vws = float(np.hypot(np.mean(u200[shear_mask] - u850[shear_mask]), np.mean(v200[shear_mask] - v850[shear_mask])))

            # Also read raw diagnostic head at grid center
            head_pmin = float(dsm["cyclone_usa_pres_disc"].isel(time=ti).sel(lat=c_lat, lon=c_lon, method="nearest").values)
            head_vmax_kt = float(dsm["cyclone_usa_wind_disc"].isel(time=ti).sel(lat=c_lat, lon=c_lon, method="nearest").values)
            head_rmw_km = float(dsm["cyclone_usa_rmw_disc"].isel(time=ti).sel(lat=c_lat, lon=c_lon, method="nearest").values)

            rows.append({
                "source": f"wnc_mini_{exp_name}",
                "member": int(m),
                "valid_time": str(valid_dt),
                "lead_hours": int(pd.to_timedelta(td).total_seconds() // 3600),
                "center_lat": c_lat,
                "center_lon": c_lon,
                "grid_mslp_hpa": round(grid_pmin_hpa, 2),
                "diag_head_pres_hpa": round(head_pmin, 2),
                "diag_head_vmax_ms": round(head_vmax_kt * KT_TO_MS, 2),
                "diag_head_rmw_km": round(head_rmw_km, 2),
                "core_zeta850_1e4s1": round(float(np.mean(zeta850[core_mask])) * 1e4, 4),
                "core_stretch850_1e9s2": round(float(np.mean(stretch850[core_mask])) * 1e9, 4),
                "env_vws_200_850_ms": round(vws, 2),
            })

# Also compute ERA5 1-deg benchmark over the same window
lat_e = ds_era5.lat.values
lon_e = ds_era5.lon.values
lat2d_e, lon2d_e = np.meshgrid(lat_e, lon_e, indexing="ij")
for ti, vt in enumerate(ds_era5.time.values):
    valid_dt = pd.Timestamp(vt)
    if valid_dt == init_dt:
        continue
    mslp_box = ds_era5["mean_sea_level_pressure"].isel(time=ti).sel(lat=slice(14.0, 24.0), lon=slice(107.0, 123.0))
    idx = np.unravel_index(int(np.argmin(mslp_box.values)), mslp_box.shape)
    c_lat = float(mslp_box.lat.values[idx[0]])
    c_lon = float(mslp_box.lon.values[idx[1]])
    grid_pmin_hpa = float(mslp_box.values[idx]) / 100.0
    dist = great_circle_km(lat2d_e, lon2d_e, c_lat, c_lon)
    core_mask = dist <= 250.0
    shear_mask = (dist >= 200.0) & (dist <= 800.0)
    u850 = ds_era5["u_component_of_wind"].isel(time=ti).sel(level=850).values
    v850 = ds_era5["v_component_of_wind"].isel(time=ti).sel(level=850).values
    u200 = ds_era5["u_component_of_wind"].isel(time=ti).sel(level=200).values
    v200 = ds_era5["v_component_of_wind"].isel(time=ti).sel(level=200).values
    zeta850, div850, stretch850 = vorticity_and_stretching(u850, v850, lat_e, lon_e)
    vws = float(np.hypot(np.mean(u200[shear_mask] - u850[shear_mask]), np.mean(v200[shear_mask] - v850[shear_mask])))
    rows.append({
        "source": "era5_1deg",
        "member": -1,
        "valid_time": str(valid_dt),
        "lead_hours": int((valid_dt - init_dt).total_seconds() // 3600),
        "center_lat": c_lat,
        "center_lon": c_lon,
        "grid_mslp_hpa": round(grid_pmin_hpa, 2),
        "diag_head_pres_hpa": np.nan,
        "diag_head_vmax_ms": np.nan,
        "diag_head_rmw_km": np.nan,
        "core_zeta850_1e4s1": round(float(np.mean(zeta850[core_mask])) * 1e4, 4),
        "core_stretch850_1e9s2": round(float(np.mean(stretch850[core_mask])) * 1e9, 4),
        "env_vws_200_850_ms": round(vws, 2),
    })

df_diag = pd.DataFrame(rows)
diag_csv = os.path.join(OUT_DIR, "wnc_mini_smoke_diagnostics.csv")
df_diag.to_csv(diag_csv, index=False)
print("Saved diagnostics CSV:", len(df_diag), "rows", flush=True)

# Load IBTrACS & tracker outputs for plotting
df_ib = pd.read_csv(os.path.join(OUT_DIR, "ibtracs_yagi_2024_truth.csv"))
df_tr = pd.read_csv(os.path.join(OUT_DIR, "wnc_mini_yagi_tracks_smoke.csv"))
print("Tracker storm IDs:", df_tr["track_id"].unique().tolist(), flush=True)

# Filter Yagi in IBTrACS (storm near 15-22N, 118-124E on 2024-09-03)
df_ib["valid_time_dt"] = pd.to_datetime(df_ib["valid_time"])
yagi_ids = df_ib[
    (df_ib["valid_time_dt"] == init_dt)
    & (df_ib["lat"].between(14.0, 22.0))
    & (df_ib["lon"].between(116.0, 125.0))
]["track_id"].unique()
print("Identified Yagi IBTrACS ID:", yagi_ids, flush=True)
yagi_id = yagi_ids[0] if len(yagi_ids) > 0 else df_ib["track_id"].iloc[0]

ib_yagi = df_ib[(df_ib["track_id"] == yagi_id) & (df_ib["valid_time_dt"].between("2024-09-03", "2024-09-07"))].sort_values("valid_time_dt")
tr_yagi = df_tr[df_tr["track_id"] == yagi_id].copy()
tr_yagi["valid_time_dt"] = pd.to_datetime(tr_yagi["valid_time"])
tr_yagi["lead_hours"] = (tr_yagi["valid_time_dt"] - init_dt).dt.total_seconds() / 3600.0

fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=160)

# Panel A: Tracks (IBTrACS vs ctrl vs dry20)
ax = axes[0, 0]
ax.plot(ib_yagi["lon"], ib_yagi["lat"], "k-o", lw=2.2, ms=4, label="IBTrACS Truth (Yagi)")
for exp_tag, color, lbl in [("ctrl", "#d95f02", "WN-Cyclones Mini Ctrl"), ("dry20", "#1f78b4", "WN-Cyclones Mini Dry-20%")]:
    sub = tr_yagi[tr_yagi["experiment"] == exp_tag]
    for idx_m, (m, g) in enumerate(sub.groupby("member")):
        g = g.sort_values("lead_hours")
        ax.plot(g["lon"], g["lat"], color=color, alpha=0.65, lw=1.3, label=lbl if idx_m == 0 else None)
ax.set_title("(a) Track Smoke Check (Init: 2024-09-03 00Z)")
ax.set_xlabel("Longitude (°E)")
ax.set_ylabel("Latitude (°N)")
ax.grid(True, ls="--", alpha=0.35)
ax.legend(fontsize=8.5)

# Panel B: Calibrated TC Diagnostic Head Vmax (m/s)
ax = axes[0, 1]
ib_lead = (ib_yagi["valid_time_dt"] - init_dt).dt.total_seconds() / 3600.0
ax.plot(ib_lead, ib_yagi["maximum_sustained_wind_speed_knots"] * KT_TO_MS, "k-o", lw=2.2, ms=4, label="IBTrACS Vmax")
for exp_tag, color, lbl in [("ctrl", "#d95f02", "Ctrl Diag Head"), ("dry20", "#1f78b4", "Dry-20% Diag Head")]:
    sub = tr_yagi[tr_yagi["experiment"] == exp_tag]
    for idx_m, (m, g) in enumerate(sub.groupby("member")):
        g = g.sort_values("lead_hours")
        ax.plot(g["lead_hours"], g["maximum_sustained_wind_speed_knots"] * KT_TO_MS, color=color, alpha=0.55, lw=1.3, label=lbl if idx_m == 0 else None)
ax.set_title("(b) Direct-Tracker Vmax (1.0° Mini Smoke Test)")
ax.set_xlabel("Lead Time (hours)")
ax.set_ylabel("Max Sustained Wind (m/s)")
ax.grid(True, ls="--", alpha=0.35)
ax.legend(fontsize=8.5)

# Panel C: 850 hPa Core Vorticity Stretching Term
ax = axes[1, 0]
era5_d = df_diag[df_diag["source"] == "era5_1deg"].sort_values("lead_hours")
ax.plot(era5_d["lead_hours"], era5_d["core_stretch850_1e9s2"], "k--s", lw=1.8, ms=3.5, label="ERA5 (1.0° subsampled)")
for src, color, lbl in [("wnc_mini_ctrl", "#d95f02", "Ctrl Mean ± Members"), ("wnc_mini_dry20", "#1f78b4", "Dry-20% Mean ± Members")]:
    sub = df_diag[df_diag["source"] == src]
    grp = sub.groupby("lead_hours")["core_stretch850_1e9s2"]
    mean_s = grp.mean()
    ax.plot(mean_s.index, mean_s.values, color=color, lw=2.2, label=lbl)
    for _, g in sub.groupby("member"):
        g = g.sort_values("lead_hours")
        ax.plot(g["lead_hours"], g["core_stretch850_1e9s2"], color=color, alpha=0.25, lw=0.9)
ax.axhline(0.0, color="gray", lw=0.8)
ax.set_title("(c) 850 hPa Core Vorticity Stretching (r <= 250 km)")
ax.set_xlabel("Lead Time (hours)")
ax.set_ylabel("Stretching Term (10^-9 s^-2)")
ax.grid(True, ls="--", alpha=0.35)
ax.legend(fontsize=8.5)

# Panel D: Paired Counterfactual Difference (Dry20 - Ctrl, same FGN noise seed)
ax = axes[1, 1]
piv_p = df_diag[df_diag["source"].isin(["wnc_mini_ctrl", "wnc_mini_dry20"])].pivot(
    index=["member", "lead_hours"], columns="source", values="diag_head_pres_hpa"
)
diff_p = piv_p["wnc_mini_dry20"] - piv_p["wnc_mini_ctrl"]
for m in diff_p.index.get_level_values(0).unique():
    s_m = diff_p.loc[m]
    ax.plot(s_m.index, s_m.values, color="#7570b3", alpha=0.45, lw=1.1)
mean_dp = diff_p.groupby("lead_hours").mean()
ax.plot(mean_dp.index, mean_dp.values, color="#542788", lw=2.4, label="Paired Mean ΔPmin (Dry20 - Ctrl)")
ax.axhline(0.0, color="k", ls=":", lw=1.0)
ax.set_title("(d) Paired Counterfactual Effect on Pmin (Fixed FGN Seed)")
ax.set_xlabel("Lead Time (hours)")
ax.set_ylabel("Δ Central Pressure (hPa, >0 = weaker)")
ax.grid(True, ls="--", alpha=0.35)
ax.legend(fontsize=8.5)

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "wnc_mini_yagi_smoke_summary.png")
plt.savefig(fig_path)
print("Saved summary figure:", fig_path, flush=True)

# Pack the 3 .nc files into a single archive for clean optional Google Drive upload
tar_path = "/content/wnc_mini_smoke_scs_nc.tar.gz"
with tarfile.open(tar_path, "w:gz") as tar:
    for fn in os.listdir(OUT_DIR):
        if fn.endswith(".nc"):
            tar.add(os.path.join(OUT_DIR, fn), arcname=fn)
print(f"Packed NetCDFs: {os.path.getsize(tar_path)/(1024*1024):.2f} MB", flush=True)

# Print quick numerical summary table
print("\n=== Paired Counterfactual Summary at Lead 48h & 72h ===")
for lh in [24, 48, 72]:
    c_sub = df_diag[(df_diag["source"] == "wnc_mini_ctrl") & (df_diag["lead_hours"] == lh)]
    d_sub = df_diag[(df_diag["source"] == "wnc_mini_dry20") & (df_diag["lead_hours"] == lh)]
    print(
        f"Lead {lh:2d}h | Ctrl Pmin={c_sub['diag_head_pres_hpa'].mean():.1f} hPa, Vmax={c_sub['diag_head_vmax_ms'].mean():.1f} m/s, Stretch={c_sub['core_stretch850_1e9s2'].mean():.2f} "
        f"| Dry20 Pmin={d_sub['diag_head_pres_hpa'].mean():.1f} hPa, Vmax={d_sub['diag_head_vmax_ms'].mean():.1f} m/s, Stretch={d_sub['core_stretch850_1e9s2'].mean():.2f}",
        flush=True,
    )
'''

if __name__ == "__main__":
    with open(WORKER, "w", encoding="utf-8") as f:
        f.write(CODE)
    p = subprocess.Popen(
        ["/content/venv/bin/python", "-u", WORKER],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Diagnostics failed with {rc}")
