"""球面等压面坐标系下的涡度收支核心项与环境垂直风切变诊断模块。

控制方程参考（球面经纬度坐标 lambda, phi，等压面 p）：
1. 相对垂直涡度：
   zeta = [1 / (a * cos(phi))] * [dv/dlambda - d(u * cos(phi))/dphi]
2. 水平散度：
   D = [1 / (a * cos(phi))] * [du/dlambda + d(v * cos(phi))/dphi]
3. 绝对涡度水平平流项：
   Adv_eta = -[u / (a * cos(phi))] * d(eta)/dlambda - (v / a) * d(eta)/dphi
4. 涡管拉伸（散度）项：
   Stretch = -(zeta + f) * D

极限特例检验：
- 赤道极限 phi -> 0：cos(phi) -> 1，退化为局部笛卡尔平面 dv/dx - du/dy 与 du/dx + dv/dy；
- 刚体旋转极限 u = U0 * cos(phi), v = 0：D = 0，zeta = 2 * (U0 / a) * sin(phi)。
"""

from __future__ import annotations

import numpy as np

from .constants import EARTH_OMEGA, EARTH_RADIUS_M


def coriolis_parameter(lat_deg: np.ndarray) -> np.ndarray:
    """计算科里奥利参数 f = 2 * Omega * sin(phi) (单位: s^-1)。"""
    phi = np.deg2rad(lat_deg)
    return 2.0 * EARTH_OMEGA * np.sin(phi)


def relative_vorticity_spherical(
    u: np.ndarray,
    v: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> np.ndarray:
    """在规则经纬网格上计算球面相对垂直涡度 zeta (单位: s^-1)。

    参数约定：
    - u, v 最后两个维度须为 (..., n_lat, n_lon)
    - lat_deg 长度为 n_lat（单调递增或递减均可），lon_deg 长度为 n_lon
    """
    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    cos_phi = np.cos(phi)[:, None]

    dv_dlam = np.gradient(v, lam, axis=-1)
    du_cosphi_dphi = np.gradient(u * cos_phi, phi, axis=-2)

    return (dv_dlam - du_cosphi_dphi) / (EARTH_RADIUS_M * cos_phi)


def horizontal_divergence_spherical(
    u: np.ndarray,
    v: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> np.ndarray:
    """在规则经纬网格上计算球面水平散度 D = div_h(V_h) (单位: s^-1)。"""
    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    cos_phi = np.cos(phi)[:, None]

    du_dlam = np.gradient(u, lam, axis=-1)
    dv_cosphi_dphi = np.gradient(v * cos_phi, phi, axis=-2)

    return (du_dlam + dv_cosphi_dphi) / (EARTH_RADIUS_M * cos_phi)


def vorticity_stretching_term(
    u: np.ndarray,
    v: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> dict[str, np.ndarray]:
    """计算等压面涡度方程中的相对涡度、水平散度、水平绝对涡度平流项与涡管拉伸项。

    返回字典各项单位：
    - zeta, div, eta: s^-1
    - stretching, horiz_advection: s^-2
    """
    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    cos_phi = np.cos(phi)[:, None]

    zeta = relative_vorticity_spherical(u, v, lat_deg, lon_deg)
    div = horizontal_divergence_spherical(u, v, lat_deg, lon_deg)
    f_cor = coriolis_parameter(np.asarray(lat_deg, dtype=np.float64))[:, None]
    eta = zeta + f_cor

    deta_dlam = np.gradient(eta, lam, axis=-1)
    deta_dphi = np.gradient(eta, phi, axis=-2)
    horiz_advection = -(
        (u / (EARTH_RADIUS_M * cos_phi)) * deta_dlam
        + (v / EARTH_RADIUS_M) * deta_dphi
    )
    stretching = -eta * div

    return {
        "zeta": zeta,
        "div": div,
        "eta": eta,
        "stretching": stretching,
        "horiz_advection": horiz_advection,
    }


def deep_layer_wind_shear(
    u_200: np.ndarray,
    v_200: np.ndarray,
    u_850: np.ndarray,
    v_850: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 200-850 hPa 深层垂直风切变分量及模长 (单位: m s^-1)。"""
    du = u_200 - u_850
    dv = v_200 - v_850
    mag = np.hypot(du, dv)
    return du, dv, mag


def great_circle_distance_km(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    center_lat_deg: float,
    center_lon_deg: float,
) -> np.ndarray:
    """使用 Haversine 公式计算球面各点到给定中心的大圆距离 (单位: km)。"""
    phi1 = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    phi2 = np.deg2rad(float(center_lat_deg))
    dphi = phi1 - phi2
    dlam = np.deg2rad(np.asarray(lon_deg, dtype=np.float64) - float(center_lon_deg))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    radius_km = EARTH_RADIUS_M * 1e-3
    return 2.0 * radius_km * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def annular_wind_shear_vector(
    u_200: np.ndarray,
    v_200: np.ndarray,
    u_850: np.ndarray,
    v_850: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    center_lat_deg: float,
    center_lon_deg: float,
    annulus_km: tuple[float, float] = (200.0, 800.0),
    cos_lat_weighted: bool = True,
) -> tuple[float, float, float]:
    """计算给定环形区域（默认 200-800 km）面积加权平均的 200-850 hPa 环境风切变矢量与模长。

    返回 (du_env, dv_env, vws_mag)，单位均为 m s^-1。
    """
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lat_arr, lon_arr, indexing="ij")
    dist_km = great_circle_distance_km(lat2d, lon2d, center_lat_deg, center_lon_deg)
    mask = (dist_km >= annulus_km[0]) & (dist_km <= annulus_km[1])
    if not np.any(mask):
        raise ValueError(
            f"No grid points found inside annulus {annulus_km} km around ({center_lat_deg}, {center_lon_deg})."
        )

    du = np.asarray(u_200, dtype=np.float64) - np.asarray(u_850, dtype=np.float64)
    dv = np.asarray(v_200, dtype=np.float64) - np.asarray(v_850, dtype=np.float64)

    if cos_lat_weighted:
        weights = np.clip(np.cos(np.deg2rad(lat2d[mask])), 0.0, None)
        w_sum = float(np.sum(weights))
        du_env = float(np.sum(du[mask] * weights) / w_sum)
        dv_env = float(np.sum(dv[mask] * weights) / w_sum)
    else:
        du_env = float(np.mean(du[mask]))
        dv_env = float(np.mean(dv[mask]))

    return du_env, dv_env, float(np.hypot(du_env, dv_env))


def vortex_tilt_distance_km(
    zeta_upper: np.ndarray,
    zeta_lower: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    ref_lat_deg: float,
    ref_lon_deg: float,
    search_radius_km: float = 350.0,
    centroid_radius_km: float = 200.0,
    peak_fraction_threshold: float = 0.25,
) -> dict[str, float]:
    """计算高低层气旋性涡度核质心之间的球面大圆水平偏移距离（Vortex Tilt，单位: km）。

    采用两步局部对称定心法以避免固定参考圆截断偏差及外围季风槽背景涡度干扰：
    1. 在参考中心 `search_radius_km` 圆内定位各层相对涡度极值点；
    2. 以该层极值点为圆心，在 `centroid_radius_km` 对称圆内仅保留 `zeta >= peak_fraction_threshold * zeta_max`
       的正涡度核计算质心经纬度。
    """
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lat_arr, lon_arr, indexing="ij")

    def _core_centroid(zeta_2d: np.ndarray, seed_lat: float, seed_lon: float) -> tuple[float, float]:
        z = np.asarray(zeta_2d, dtype=np.float64)
        d_search = great_circle_distance_km(lat2d, lon2d, seed_lat, seed_lon)
        in_search = d_search <= search_radius_km
        if not np.any(in_search):
            raise ValueError("search_radius_km contains no grid points.")

        masked_z = np.where(in_search, z, -np.inf)
        pk_idx = np.unravel_index(int(np.argmax(masked_z)), z.shape)
        pk_lat, pk_lon = float(lat2d[pk_idx]), float(lon2d[pk_idx])
        pk_val = float(z[pk_idx])
        if pk_val <= 0.0:
            return pk_lat, pk_lon

        d_local = great_circle_distance_km(lat2d, lon2d, pk_lat, pk_lon)
        thresh = max(0.0, peak_fraction_threshold * pk_val)
        w = np.where((d_local <= centroid_radius_km) & (z >= thresh), z, 0.0)
        total = float(np.sum(w))
        if total <= 0.0:
            return pk_lat, pk_lon

        c_lat = float(np.sum(w * lat2d) / total)
        dlon = ((lon2d - pk_lon + 180.0) % 360.0) - 180.0
        c_lon = float((pk_lon + np.sum(w * dlon) / total) % 360.0)
        return c_lat, c_lon

    l_lat, l_lon = _core_centroid(zeta_lower, ref_lat_deg, ref_lon_deg)
    u_lat, u_lon = _core_centroid(zeta_upper, l_lat, l_lon)
    tilt_km = float(great_circle_distance_km(u_lat, u_lon, l_lat, l_lon))
    return {
        "tilt_km": tilt_km,
        "upper_lat": u_lat,
        "upper_lon": u_lon,
        "lower_lat": l_lat,
        "lower_lon": l_lon,
    }


def area_weighted_mean_in_annulus(
    field_2d: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    center_lat_deg: float,
    center_lon_deg: float,
    outer_radius_km: float,
    inner_radius_km: float = 0.0,
) -> float:
    """计算台风中心指定圆形（inner_radius_km=0）或环形区域内的 cos(lat) 面积加权均值。"""
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lat_arr, lon_arr, indexing="ij")
    dist_km = great_circle_distance_km(lat2d, lon2d, center_lat_deg, center_lon_deg)
    arr = np.asarray(field_2d, dtype=np.float64)
    mask = (dist_km >= float(inner_radius_km)) & (dist_km <= float(outer_radius_km)) & np.isfinite(arr)
    if not np.any(mask):
        return float("nan")
    weights = np.clip(np.cos(np.deg2rad(lat2d[mask])), 0.0, None)
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0:
        return float("nan")
    return float(np.sum(arr[mask] * weights) / w_sum)


def azimuthal_wind_components(
    u_2d: np.ndarray,
    v_2d: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    center_lat_deg: float,
    center_lon_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在局部切平面近似下将水平风场 (u, v) 分解为相对台风中心的切向风 v_t（气旋性为正）与径向风 v_r（外流为正）。

    返回 (v_tangential, v_radial, dist_km)。
    """
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lat_arr, lon_arr, indexing="ij")

    dlat_rad = np.deg2rad(lat2d - float(center_lat_deg))
    dlon_deg = ((lon2d - float(center_lon_deg) + 180.0) % 360.0) - 180.0
    dlon_rad = np.deg2rad(dlon_deg)
    cos_ref = np.cos(np.deg2rad(0.5 * (lat2d + float(center_lat_deg))))

    dx = EARTH_RADIUS_M * cos_ref * dlon_rad
    dy = EARTH_RADIUS_M * dlat_rad
    r_m = np.hypot(dx, dy)
    safe_r = np.where(r_m > 1e-6, r_m, 1.0)
    er_x = np.where(r_m > 1e-6, dx / safe_r, 0.0)
    er_y = np.where(r_m > 1e-6, dy / safe_r, 0.0)
    # 北半球气旋性逆时针切向单位矢量 e_theta = (-er_y, er_x)
    et_x = -er_y
    et_y = er_x

    u_arr = np.asarray(u_2d, dtype=np.float64)
    v_arr = np.asarray(v_2d, dtype=np.float64)
    v_radial = u_arr * er_x + v_arr * er_y
    v_tangential = u_arr * et_x + v_arr * et_y
    dist_km = great_circle_distance_km(lat2d, lon2d, center_lat_deg, center_lon_deg)
    return v_tangential, v_radial, dist_km


def bilinear_sample_grid(
    field_2d: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    target_lat: float,
    target_lon: float,
) -> float:
    """在单调递增的规则经纬网格上对任意目标坐标执行双线性插值。"""
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    arr = np.asarray(field_2d, dtype=np.float64)
    if lat_arr[0] > lat_arr[-1]:
        lat_arr = lat_arr[::-1]
        arr = arr[::-1, :]
    if lon_arr[0] > lon_arr[-1]:
        lon_arr = lon_arr[::-1]
        arr = arr[:, ::-1]

    t_lat = float(target_lat)
    t_lon = float(target_lon)
    if t_lat < lat_arr[0] or t_lat > lat_arr[-1] or t_lon < lon_arr[0] or t_lon > lon_arr[-1]:
        return float("nan")

    i1 = int(np.searchsorted(lat_arr, t_lat, side="right"))
    i1 = min(max(i1, 1), lat_arr.size - 1)
    i0 = i1 - 1
    j1 = int(np.searchsorted(lon_arr, t_lon, side="right"))
    j1 = min(max(j1, 1), lon_arr.size - 1)
    j0 = j1 - 1

    wy = (t_lat - lat_arr[i0]) / (lat_arr[i1] - lat_arr[i0])
    wx = (t_lon - lon_arr[j0]) / (lon_arr[j1] - lon_arr[j0])

    v00 = arr[i0, j0]
    v01 = arr[i0, j1]
    v10 = arr[i1, j0]
    v11 = arr[i1, j1]
    val = (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    )
    return float(val)


def site_in_quadrant_wind_radius(
    site_lat: float,
    site_lon: float,
    center_lat: float,
    center_lon: float,
    r_ne_km: float | None,
    r_se_km: float | None,
    r_sw_km: float | None,
    r_nw_km: float | None,
) -> dict[str, float | str | bool]:
    """判定目标站点是否落入台风四象限（NE/SE/SW/NW）指定风圈半径内。

    象限划分遵循 IBTrACS/JTWC 标准：以台风中心为原点，
    dlat >= 0 & dlon >= 0 为 NE；dlat < 0 & dlon >= 0 为 SE；
    dlat < 0 & dlon < 0 为 SW；dlat >= 0 & dlon < 0 为 NW。
    """
    dist_km = float(great_circle_distance_km(site_lat, site_lon, center_lat, center_lon))
    dlat = float(site_lat) - float(center_lat)
    dlon = ((float(site_lon) - float(center_lon) + 180.0) % 360.0) - 180.0

    if dlat >= 0.0 and dlon >= 0.0:
        quad = "ne"
        r_raw = r_ne_km
    elif dlat < 0.0 and dlon >= 0.0:
        quad = "se"
        r_raw = r_se_km
    elif dlat < 0.0 and dlon < 0.0:
        quad = "sw"
        r_raw = r_sw_km
    else:
        quad = "nw"
        r_raw = r_nw_km

    r_val = float(r_raw) if (r_raw is not None and np.isfinite(r_raw)) else 0.0
    covered = bool(r_val > 0.0 and dist_km <= r_val)
    return {
        "covered": covered,
        "distance_km": dist_km,
        "quadrant": quad,
        "quadrant_radius_km": r_val,
    }


def storm_relative_patch(
    field_2d: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    center_lat_deg: float,
    center_lon_deg: float,
    half_width_deg: float = 6.0,
    step_deg: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将二维场双线性重采样至以台风中心为原点的相对经纬网格 (dlat, dlon)，用于台风中心合成图。"""
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    arr = np.asarray(field_2d, dtype=np.float64)
    if lat_arr[0] > lat_arr[-1]:
        lat_arr = lat_arr[::-1]
        arr = arr[::-1, :]
    if lon_arr[0] > lon_arr[-1]:
        lon_arr = lon_arr[::-1]
        arr = arr[:, ::-1]

    n_half = int(round(float(half_width_deg) / float(step_deg)))
    rel_axis = np.linspace(-n_half * step_deg, n_half * step_deg, 2 * n_half + 1, dtype=np.float64)
    q_lat = float(center_lat_deg) + rel_axis
    q_lon = float(center_lon_deg) + rel_axis

    # 向量化双线性插值（越界填 NaN）
    out = np.full((rel_axis.size, rel_axis.size), np.nan, dtype=np.float64)
    valid_y = (q_lat >= lat_arr[0]) & (q_lat <= lat_arr[-1])
    valid_x = (q_lon >= lon_arr[0]) & (q_lon <= lon_arr[-1])
    if not np.any(valid_y) or not np.any(valid_x):
        return out, rel_axis, rel_axis

    yi = np.where(valid_y)[0]
    xi = np.where(valid_x)[0]
    ql_y = q_lat[yi]
    ql_x = q_lon[xi]

    i1 = np.clip(np.searchsorted(lat_arr, ql_y, side="right"), 1, lat_arr.size - 1)
    i0 = i1 - 1
    j1 = np.clip(np.searchsorted(lon_arr, ql_x, side="right"), 1, lon_arr.size - 1)
    j0 = j1 - 1

    wy = ((ql_y - lat_arr[i0]) / (lat_arr[i1] - lat_arr[i0]))[:, None]
    wx = ((ql_x - lon_arr[j0]) / (lon_arr[j1] - lon_arr[j0]))[None, :]

    v00 = arr[np.ix_(i0, j0)]
    v01 = arr[np.ix_(i0, j1)]
    v10 = arr[np.ix_(i1, j0)]
    v11 = arr[np.ix_(i1, j1)]
    patch_valid = (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    )
    out[np.ix_(yi, xi)] = patch_valid
    return out, rel_axis, rel_axis


def paired_causal_summary(
    diffs: np.ndarray,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20240911,
) -> dict[str, float | int]:
    """对固定 FGN 随机种子下的逐成员配对差值 ΔY_m 计算均值、95% Bootstrap 置信区间与双侧显著性检验。"""
    from scipy import stats

    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "t_stat": float("nan"),
            "p_ttest": float("nan"),
            "p_wilcoxon": float("nan"),
            "n_neg": 0,
            "n_pos": 0,
            "frac_neg": float("nan"),
        }

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    med_val = float(np.median(arr))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    if n > 1 and std_val > 0.0:
        t_res = stats.ttest_1samp(arr, popmean=0.0)
        t_stat = float(t_res.statistic)
        p_ttest = float(t_res.pvalue)
    else:
        t_stat = 0.0
        p_ttest = 1.0

    nz = arr[arr != 0.0]
    if nz.size >= 2:
        try:
            w_res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            p_wilcoxon = float(w_res.pvalue)
        except ValueError:
            p_wilcoxon = 1.0
    else:
        p_wilcoxon = 1.0

    n_neg = int(np.sum(arr < 0.0))
    n_pos = int(np.sum(arr > 0.0))
    return {
        "n": n,
        "mean": mean_val,
        "std": std_val,
        "median": med_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "p_wilcoxon": p_wilcoxon,
        "n_neg": n_neg,
        "n_pos": n_pos,
        "frac_neg": float(n_neg / n),
    }
