"""球面涡度、散度与垂直倾侧算子的解析极限校验测试。"""

import unittest
import numpy as np

from weathernext_ri.constants import EARTH_RADIUS_M
from weathernext_ri.diagnostics import (
    great_circle_distance_km,
    horizontal_divergence_spherical,
    relative_vorticity_spherical,
    vortex_tilt_distance_km,
)


def test_solid_body_rotation_limit() -> None:
    """刚体超旋转极限 u = U0 * cos(phi), v = 0：
    解析解要求散度严格为 0，内部节点相对涡度趋近 2 * (U0 / a) * sin(phi)。
    """
    lat = np.linspace(5.0, 35.0, 121)  # 0.25° 网格
    lon = np.linspace(105.0, 135.0, 121)
    phi = np.deg2rad(lat)[:, None]

    u0 = 20.0
    u = np.broadcast_to(u0 * np.cos(phi), (lat.size, lon.size)).copy()
    v = np.zeros_like(u)

    div = horizontal_divergence_spherical(u, v, lat, lon)
    zeta = relative_vorticity_spherical(u, v, lat, lon)
    zeta_exact = np.broadcast_to(
        2.0 * (u0 / EARTH_RADIUS_M) * np.sin(phi), (lat.size, lon.size)
    )

    assert np.max(np.abs(div)) < 1e-16
    # 剔除南北两侧单边差分边界行后，内部二阶中心差分相对误差应小于 1e-4
    rel_err = np.abs(zeta[1:-1, :] - zeta_exact[1:-1, :]) / np.abs(zeta_exact[1:-1, :])
    assert np.max(rel_err) < 1e-4


def test_vortex_tilt_zero_and_displaced_limits() -> None:
    """高低层高斯正涡度核完全重合时倾侧距离为 0；平移 1° 纬度时恢复大圆距离。"""
    lat = np.linspace(10.0, 28.0, 73)  # 0.25°
    lon = np.linspace(110.0, 128.0, 73)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")

    d_low = great_circle_distance_km(lat2d, lon2d, 18.5, 119.5)
    zeta_low = 3.0e-4 * np.exp(-0.5 * (d_low / 80.0) ** 2)

    aligned = vortex_tilt_distance_km(zeta_low, zeta_low, lat, lon, 18.5, 119.5)
    assert aligned["tilt_km"] < 1e-9

    d_up = great_circle_distance_km(lat2d, lon2d, 19.5, 119.5)
    zeta_up = 2.5e-4 * np.exp(-0.5 * (d_up / 80.0) ** 2)
    shifted = vortex_tilt_distance_km(zeta_up, zeta_low, lat, lon, 18.5, 119.5)
    expected_km = float(great_circle_distance_km(19.5, 119.5, 18.5, 119.5))
    assert abs(shifted["tilt_km"] - expected_km) < 1.0


class DiagnosticsTestCase(unittest.TestCase):
    def test_solid_body_rotation(self) -> None:
        test_solid_body_rotation_limit()

    def test_vortex_tilt(self) -> None:
        test_vortex_tilt_zero_and_displaced_limits()
