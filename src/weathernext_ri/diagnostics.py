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
