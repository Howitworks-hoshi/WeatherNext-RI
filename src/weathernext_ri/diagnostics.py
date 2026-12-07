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
