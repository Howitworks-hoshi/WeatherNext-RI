"""台风快速增强（RI）配对反事实实验的初值平滑物理扰动构造模块。

包含两组与 `configs/yagi_2024_exp.yaml` 严格对应的初值干预算子：

1. 中低层水汽削减实验（`Exp-Dry`）：
   以每帧初始场的台风海平面最低气压（MSLP）中心为原点，按球面大圆距离施加径向高斯平滑窗
   w(r) = exp(-0.5 * (r / sigma_km)^2)（默认 sigma_km = 350 km），将 850-500 hPa
   比湿 q 按比例下调（默认 -20%），下限截断于 q_min = 1e-8 kg kg^-1。

2. 环境垂直风切变增强实验（`Exp-Shear`）：
   为避免人为反向削弱南海背景东/东北风切变，也不引入深层平均引导气流偏移或地面初始风速偏置，
   本算子满足以下四项物理与数学约束：
   - **切变方向对齐**：先计算 200-800 km 环形区域面积加权平均的初始 200-850 hPa 环境风切变矢量
     S_0 = (du_0, dv_0)，沿单位方向 e_s = S_0 / ||S_0||（当 ||S_0|| < 1e-6 m/s 时退化为西风切变
     (1, 0)）同向叠加切变增量，确保环形区环境风切变模长严格增大 +shear_increase_ms；
   - **零引导气流偏移（整层与深层质量加权均值为零）**：垂直廓线 alpha(p) 采用分段线性反对称构造：
       * p in [200, 850] hPa: alpha(p) = (525 - p) / 650，满足 alpha(200) = +0.5，
         alpha(850) = -0.5，alpha(200) - alpha(850) = 1.0，且在 [200, 850] hPa 上的气压积分
         （含 13 层离散梯形积分）恒等于 0；
       * p in [50, 200] hPa 与 [850, 1000] hPa：对称线性衰减至 alpha(50) = 0 与
         alpha(1000) = 0，使整层 [50, 1000] hPa 质量加权积分同样精确为 0，且不扰动 1000 hPa
         与 10 m 近地面初始风速；
   - **平顶余弦紧支集平滑窗口**：水平采用半幅半径为 `taper_radius_km`（默认 1200 km）的平顶升余弦窗：
     在台风内核及整个环境切变诊断环区 `r <= r_flat`（默认 800 km）内权重恒为 `w(r) = 1.0`
     （无水平切变梯度、不扭曲内核流场，仅存在量级 ~1e-7 s^-1 的球面度规项 `u * tan(phi) / a`），
     在 `[r_flat, 2 * taper_radius_km - r_flat]`（800-1600 km，在 1200 km 处精确衰减至 0.5）
     按升余弦 C^1 平滑过渡至 0，远场 `r >= 1600 km` 严格为 0；
   - **热带弱热成风近似说明**：在 18°-19°N 低纬海域（f ~ 4.7e-5 s^-1），变形半径远大于平滑尺度，
     |Delta U| ~ 2.8 m/s 对应的热成风位势厚度差仅约 14 gpm（温度异常 < 0.5 K），故不额外改动
     初始温度与位势场，以免在内核引入人为静力稳定度或 CAPE 混杂扰动。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .diagnostics import annular_wind_shear_vector, great_circle_distance_km


def locate_storm_center_mslp(
    mslp_2d: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    lat_bounds: tuple[float, float] = (12.0, 24.0),
    lon_bounds: tuple[float, float] = (114.0, 126.0),
) -> tuple[float, float, float]:
    """在指定经纬度子框内寻找海平面最低气压格点位置。

    返回 (center_lat_deg, center_lon_deg, min_mslp_hpa)。自动兼容 Pa 或 hPa 输入单位。
    """
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    mslp_arr = np.asarray(mslp_2d, dtype=np.float64)

    lat_mask = (lat_arr >= min(lat_bounds)) & (lat_arr <= max(lat_bounds))
    lon_mask = (lon_arr >= min(lon_bounds)) & (lon_arr <= max(lon_bounds))
    if not np.any(lat_mask) or not np.any(lon_mask):
        raise ValueError(
            f"Search box lat={lat_bounds}, lon={lon_bounds} does not overlap grid."
        )

    sub = mslp_arr[np.ix_(lat_mask, lon_mask)]
    sub_lat = lat_arr[lat_mask]
    sub_lon = lon_arr[lon_mask]

    idx = np.unravel_index(int(np.nanargmin(sub)), sub.shape)
    c_lat = float(sub_lat[idx[0]])
    c_lon = float(sub_lon[idx[1]])
    raw_min = float(sub[idx])
    min_hpa = raw_min / 100.0 if raw_min > 2000.0 else raw_min
    return c_lat, c_lon, min_hpa


def shear_vertical_profile(
    levels_hpa: Sequence[float] | np.ndarray,
    p_top: float = 200.0,
    p_bot: float = 850.0,
    p_zero_upper: float = 50.0,
    p_zero_lower: float = 1000.0,
) -> np.ndarray:
    """构造深层与整层质量积分均为零的分段线性风切变垂直权重廓线 alpha(p) (无量纲)。

    满足 alpha(200) = +0.5, alpha(850) = -0.5, alpha(50) = 0.0, alpha(1000) = 0.0。
    """
    p = np.asarray(levels_hpa, dtype=np.float64)
    p_mid = 0.5 * (p_top + p_bot)
    dp_main = p_bot - p_top
    if dp_main <= 0.0:
        raise ValueError("p_bot must be strictly greater than p_top.")

    alpha = np.zeros_like(p, dtype=np.float64)

    # 主切变层 [p_top, p_bot]: 线性从 +0.5 过渡至 -0.5
    in_main = (p >= p_top) & (p <= p_bot)
    alpha[in_main] = (p_mid - p[in_main]) / dp_main

    # 高层缓冲层 (p_zero_upper, p_top): 线性衰减至 0
    if p_top > p_zero_upper:
        in_upper = (p > p_zero_upper) & (p < p_top)
        alpha[in_upper] = 0.5 * (p[in_upper] - p_zero_upper) / (p_top - p_zero_upper)

    # 低层缓冲层 (p_bot, p_zero_lower): 线性衰减至 0
    if p_zero_lower > p_bot:
        in_lower = (p > p_bot) & (p < p_zero_lower)
        alpha[in_lower] = -0.5 * (p_zero_lower - p[in_lower]) / (p_zero_lower - p_bot)

    return alpha


def apply_moisture_perturbation_arrays(
    specific_humidity: np.ndarray,
    mslp: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    levels_hpa: Sequence[int | float] | np.ndarray,
    sigma_km: float = 350.0,
    rel_scale: float = -0.20,
    target_levels_hpa: Sequence[int | float] = (850, 700, 600, 500),
    search_lat_bounds: tuple[float, float] = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] = (114.0, 126.0),
    q_min: float = 1e-8,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """对 NumPy 比湿数组施加径向高斯平滑缩放干预（支持 `(time, level, lat, lon)` 或 `(level, lat, lon)`）。"""
    if sigma_km <= 0.0:
        raise ValueError("sigma_km must be positive.")

    orig_dtype = specific_humidity.dtype
    squeeze_time = specific_humidity.ndim == 3
    q_arr = np.array(specific_humidity, dtype=np.float64, copy=True)
    mslp_arr = np.asarray(mslp, dtype=np.float64)
    if squeeze_time:
        q_arr = q_arr[None, ...]
        mslp_arr = mslp_arr[None, ...]

    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lev_arr = np.asarray(levels_hpa, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lat_arr, lon_arr, indexing="ij")

    target_set = {float(lv) for lv in target_levels_hpa}
    target_indices = [i for i, lv in enumerate(lev_arr) if float(lv) in target_set]
    if not target_indices:
        raise ValueError(f"None of target_levels_hpa={target_levels_hpa} found in levels_hpa.")

    meta: list[dict[str, Any]] = []
    for ti in range(q_arr.shape[0]):
        c_lat, c_lon, min_hpa = locate_storm_center_mslp(
            mslp_arr[ti],
            lat_arr,
            lon_arr,
            lat_bounds=search_lat_bounds,
            lon_bounds=search_lon_bounds,
        )
        dist_km = great_circle_distance_km(lat2d, lon2d, c_lat, c_lon)
        weight = np.exp(-0.5 * (dist_km / float(sigma_km)) ** 2)
        factor = 1.0 + float(rel_scale) * weight

        for li in target_indices:
            if float(rel_scale) == 0.0:
                continue
            q_arr[ti, li] = np.clip(q_arr[ti, li] * factor, q_min, None)

        meta.append(
            {
                "frame": ti,
                "center_lat": c_lat,
                "center_lon": c_lon,
                "min_mslp_hpa": min_hpa,
                "sigma_km": float(sigma_km),
                "rel_scale": float(rel_scale),
            }
        )

    out = q_arr[0] if squeeze_time else q_arr
    return out.astype(orig_dtype, copy=False), meta


def raised_cosine_plateau_window(
    dist_km: np.ndarray,
    taper_radius_km: float = 1200.0,
    plateau_radius_km: float = 800.0,
) -> np.ndarray:
    """构造半幅半径为 `taper_radius_km` 的 C^1 平滑平顶升余弦窗 w(r) in [0, 1]。

    - r <= plateau_radius_km: w(r) = 1.0（内核与 200-800 km 切变环区内梯度恒为 0）
    - plateau_radius_km < r < outer_radius_km: 0.5 * (1 + cos(pi * (r - r_p) / (r_o - r_p)))
    - r >= outer_radius_km (= 2 * taper_radius_km - plateau_radius_km): w(r) = 0.0
    """
    if taper_radius_km <= 0.0:
        raise ValueError("taper_radius_km must be positive.")
    r_p = min(float(plateau_radius_km), 0.9 * float(taper_radius_km))
    r_o = 2.0 * float(taper_radius_km) - r_p
    r = np.asarray(dist_km, dtype=np.float64)

    w = np.zeros_like(r, dtype=np.float64)
    w[r <= r_p] = 1.0
    in_taper = (r > r_p) & (r < r_o)
    w[in_taper] = 0.5 * (1.0 + np.cos(np.pi * (r[in_taper] - r_p) / (r_o - r_p)))
    return w


def apply_vertical_wind_shear_perturbation_arrays(
    u_wind: np.ndarray,
    v_wind: np.ndarray,
    mslp: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    levels_hpa: Sequence[int | float] | np.ndarray,
    shear_increase_ms: float = 5.0,
    taper_radius_km: float = 1200.0,
    annulus_km: tuple[float, float] = (200.0, 800.0),
    normalize_to_annulus: bool = True,
    cos_lat_weighted: bool = True,
    search_lat_bounds: tuple[float, float] = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] = (114.0, 126.0),
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """对 NumPy 三维水平风场施加平滑背景深层垂直风切变增量（支持带/不带 `time` 维）。"""
    if taper_radius_km <= 0.0:
        raise ValueError("taper_radius_km must be positive.")

    orig_dtype = u_wind.dtype
    squeeze_time = u_wind.ndim == 3
    u_arr = np.array(u_wind, dtype=np.float64, copy=True)
    v_arr = np.array(v_wind, dtype=np.float64, copy=True)
    mslp_arr = np.asarray(mslp, dtype=np.float64)
    if squeeze_time:
        u_arr = u_arr[None, ...]
        v_arr = v_arr[None, ...]
        mslp_arr = mslp_arr[None, ...]

    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lev_arr = np.asarray(levels_hpa, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lat_arr, lon_arr, indexing="ij")
    cos_lat2d = np.clip(np.cos(np.deg2rad(lat2d)), 0.0, None)

    idx_200_matches = np.where(np.isclose(lev_arr, 200.0))[0]
    idx_850_matches = np.where(np.isclose(lev_arr, 850.0))[0]
    if idx_200_matches.size == 0 or idx_850_matches.size == 0:
        raise ValueError("levels_hpa must include both 200 hPa and 850 hPa.")
    idx_200 = int(idx_200_matches[0])
    idx_850 = int(idx_850_matches[0])

    alpha_p = shear_vertical_profile(lev_arr)[:, None, None]  # (n_level, 1, 1)
    plateau_km = min(float(annulus_km[1]), 0.9 * float(taper_radius_km))
    meta: list[dict[str, Any]] = []

    for ti in range(u_arr.shape[0]):
        c_lat, c_lon, min_hpa = locate_storm_center_mslp(
            mslp_arr[ti],
            lat_arr,
            lon_arr,
            lat_bounds=search_lat_bounds,
            lon_bounds=search_lon_bounds,
        )
        du0, dv0, vws0 = annular_wind_shear_vector(
            u_arr[ti, idx_200],
            v_arr[ti, idx_200],
            u_arr[ti, idx_850],
            v_arr[ti, idx_850],
            lat_arr,
            lon_arr,
            c_lat,
            c_lon,
            annulus_km=annulus_km,
            cos_lat_weighted=cos_lat_weighted,
        )
        if vws0 > 1e-6:
            es_u = du0 / vws0
            es_v = dv0 / vws0
        else:
            es_u, es_v = 1.0, 0.0

        dist_km = great_circle_distance_km(lat2d, lon2d, c_lat, c_lon)
        w_horiz = raised_cosine_plateau_window(
            dist_km, taper_radius_km=float(taper_radius_km), plateau_radius_km=plateau_km
        )

        ann_mask = (dist_km >= annulus_km[0]) & (dist_km <= annulus_km[1])
        if cos_lat_weighted:
            ann_w = cos_lat2d[ann_mask]
            w_bar = float(np.sum(w_horiz[ann_mask] * ann_w) / np.sum(ann_w))
        else:
            w_bar = float(np.mean(w_horiz[ann_mask]))

        amp = float(shear_increase_ms) / w_bar if normalize_to_annulus else float(shear_increase_ms)
        if float(shear_increase_ms) != 0.0:
            spatial = amp * alpha_p * w_horiz[None, :, :]
            u_arr[ti] = u_arr[ti] + spatial * es_u
            v_arr[ti] = v_arr[ti] + spatial * es_v

        _, _, vws1 = annular_wind_shear_vector(
            u_arr[ti, idx_200],
            v_arr[ti, idx_200],
            u_arr[ti, idx_850],
            v_arr[ti, idx_850],
            lat_arr,
            lon_arr,
            c_lat,
            c_lon,
            annulus_km=annulus_km,
            cos_lat_weighted=cos_lat_weighted,
        )

        meta.append(
            {
                "frame": ti,
                "center_lat": c_lat,
                "center_lon": c_lon,
                "min_mslp_hpa": min_hpa,
                "vws_before_ms": vws0,
                "vws_after_ms": vws1,
                "delta_vws_ms": vws1 - vws0,
                "shear_unit_u": es_u,
                "shear_unit_v": es_v,
                "annulus_mean_taper": w_bar,
                "center_shear_amp_ms": amp,
            }
        )

    u_out = (u_arr[0] if squeeze_time else u_arr).astype(orig_dtype, copy=False)
    v_out = (v_arr[0] if squeeze_time else v_arr).astype(orig_dtype, copy=False)
    return u_out, v_out, meta


def apply_moisture_perturbation_dataset(
    init_ds: Any,
    sigma_km: float = 350.0,
    rel_scale: float = -0.20,
    target_levels_hpa: Sequence[int | float] = (850, 700, 600, 500),
    search_lat_bounds: tuple[float, float] = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] = (114.0, 126.0),
) -> tuple[Any, list[dict[str, Any]]]:
    """对包含 `(time, level, lat, lon)` 坐标的 `xarray.Dataset` 初值施加 `Exp-Dry` 扰动。"""
    pert = init_ds.copy(deep=True)
    q_da = pert["specific_humidity"].transpose("time", "level", "lat", "lon")
    mslp_da = pert["mean_sea_level_pressure"].transpose("time", "lat", "lon")
    q_pert, meta = apply_moisture_perturbation_arrays(
        specific_humidity=q_da.values,
        mslp=mslp_da.values,
        lat_deg=pert["lat"].values,
        lon_deg=pert["lon"].values,
        levels_hpa=pert["level"].values,
        sigma_km=sigma_km,
        rel_scale=rel_scale,
        target_levels_hpa=target_levels_hpa,
        search_lat_bounds=search_lat_bounds,
        search_lon_bounds=search_lon_bounds,
    )
    pert["specific_humidity"] = (
        ("time", "level", "lat", "lon"),
        q_pert,
    )
    pert["specific_humidity"] = pert["specific_humidity"].transpose(*init_ds["specific_humidity"].dims)
    return pert, meta


def apply_vertical_wind_shear_perturbation_dataset(
    init_ds: Any,
    shear_increase_ms: float = 5.0,
    taper_radius_km: float = 1200.0,
    annulus_km: tuple[float, float] = (200.0, 800.0),
    normalize_to_annulus: bool = True,
    search_lat_bounds: tuple[float, float] = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] = (114.0, 126.0),
) -> tuple[Any, list[dict[str, Any]]]:
    """对包含 `(time, level, lat, lon)` 坐标的 `xarray.Dataset` 初值施加 `Exp-Shear` 扰动。"""
    pert = init_ds.copy(deep=True)
    u_da = pert["u_component_of_wind"].transpose("time", "level", "lat", "lon")
    v_da = pert["v_component_of_wind"].transpose("time", "level", "lat", "lon")
    mslp_da = pert["mean_sea_level_pressure"].transpose("time", "lat", "lon")
    u_pert, v_pert, meta = apply_vertical_wind_shear_perturbation_arrays(
        u_wind=u_da.values,
        v_wind=v_da.values,
        mslp=mslp_da.values,
        lat_deg=pert["lat"].values,
        lon_deg=pert["lon"].values,
        levels_hpa=pert["level"].values,
        shear_increase_ms=shear_increase_ms,
        taper_radius_km=taper_radius_km,
        annulus_km=annulus_km,
        normalize_to_annulus=normalize_to_annulus,
        search_lat_bounds=search_lat_bounds,
        search_lon_bounds=search_lon_bounds,
    )
    pert["u_component_of_wind"] = (("time", "level", "lat", "lon"), u_pert)
    pert["v_component_of_wind"] = (("time", "level", "lat", "lon"), v_pert)
    pert["u_component_of_wind"] = pert["u_component_of_wind"].transpose(
        *init_ds["u_component_of_wind"].dims
    )
    pert["v_component_of_wind"] = pert["v_component_of_wind"].transpose(
        *init_ds["v_component_of_wind"].dims
    )
    return pert, meta
