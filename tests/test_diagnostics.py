"""球面涡度与散度算子的解析极限校验测试。"""

import numpy as np

from weathernext_ri.constants import EARTH_RADIUS_M
from weathernext_ri.diagnostics import (
    horizontal_divergence_spherical,
    relative_vorticity_spherical,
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
