"""初值反事实物理干预算子（Exp-Dry 与 Exp-Shear）的解析极限与守恒性测试。"""

import unittest
import numpy as np

from weathernext_ri.diagnostics import (
    great_circle_distance_km,
    horizontal_divergence_spherical,
    relative_vorticity_spherical,
)
from weathernext_ri.perturbations import (
    apply_moisture_perturbation_arrays,
    apply_vertical_wind_shear_perturbation_arrays,
    shear_vertical_profile,
)

LEVELS_13 = np.array(
    [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
    dtype=np.int32,
)


def _synthetic_scs_state():
    """构造 0.25° 南海及周边测试网格（含位于 18.5N, 119.5E 的气旋低压与东风背景切变）。"""
    lat = np.linspace(0.0, 40.0, 161, dtype=np.float32)  # 0.25°
    lon = np.linspace(100.0, 140.0, 161, dtype=np.float32)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    dist_km = great_circle_distance_km(lat2d, lon2d, 18.5, 119.5)

    # 海平面气压 (Pa)：中心 994 hPa，环境 1008 hPa
    mslp = (100800.0 - 1400.0 * np.exp(-0.5 * (dist_km / 180.0) ** 2)).astype(np.float32)
    mslp_2frames = np.stack([mslp, mslp], axis=0)

    # 合成三维风场：叠加南海 9 月典型偏东环境切变 (u200 - u850 = -6.0 m/s, v200 - v850 = -2.5 m/s)
    n_lev = LEVELS_13.size
    u = np.zeros((2, n_lev, lat.size, lon.size), dtype=np.float32)
    v = np.zeros((2, n_lev, lat.size, lon.size), dtype=np.float32)

    alpha_bg = shear_vertical_profile(LEVELS_13)
    for li in range(n_lev):
        u[:, li] = float(alpha_bg[li] * (-6.0) - 4.0)
        v[:, li] = float(alpha_bg[li] * (-2.5) + 1.0)

    q = np.full((2, n_lev, lat.size, lon.size), 0.012, dtype=np.float32)
    return lat, lon, dist_km, mslp_2frames, u, v, q


def test_shear_vertical_profile_mass_neutrality() -> None:
    """验证分段线性切变廓线在 200-850 hPa 深层与 50-1000 hPa 整层的气压梯形积分严格为 0。"""
    alpha = shear_vertical_profile(LEVELS_13)
    idx_200 = int(np.where(LEVELS_13 == 200)[0][0])
    idx_850 = int(np.where(LEVELS_13 == 850)[0][0])

    assert abs(alpha[idx_200] - 0.5) < 1e-15
    assert abs(alpha[idx_850] - (-0.5)) < 1e-15
    assert abs(alpha[0]) < 1e-15  # 50 hPa
    assert abs(alpha[-1]) < 1e-15  # 1000 hPa

    # 200-850 hPa 深层引导层质量加权积分 == 0
    deep_integral = float(
        np.trapezoid(alpha[idx_200 : idx_850 + 1], LEVELS_13[idx_200 : idx_850 + 1])
    )
    assert abs(deep_integral) < 1e-12

    # 50-1000 hPa 整层大气质量加权积分 == 0
    full_integral = float(np.trapezoid(alpha, LEVELS_13))
    assert abs(full_integral) < 1e-12


def test_exp_shear_easterly_alignment_and_invariants() -> None:
    """验证 Exp-Shear 在偏东背景切变下同向增强 +5 m/s，不抵消原切变，且不污染内核涡度与引导流。"""
    lat, lon, dist_km, mslp, u0, v0, _ = _synthetic_scs_state()
    u1, v1, meta = apply_vertical_wind_shear_perturbation_arrays(
        u_wind=u0,
        v_wind=v0,
        mslp=mslp,
        lat_deg=lat,
        lon_deg=lon,
        levels_hpa=LEVELS_13,
        shear_increase_ms=5.0,
        taper_radius_km=1200.0,
        annulus_km=(200.0, 800.0),
    )

    assert u1.dtype == np.float32
    # 初始背景切变模长 sqrt((-6)^2 + (-2.5)^2) = 6.5 m/s，干预后须精确增至 11.5 m/s
    for m in meta:
        assert abs(m["vws_before_ms"] - 6.5) < 1e-4
        assert abs(m["vws_after_ms"] - 11.5) < 1e-4
        assert abs(m["delta_vws_ms"] - 5.0) < 1e-4
        assert m["shear_unit_u"] < 0.0  # 保持偏东切变方向

    # 50 hPa 与 1000 hPa 边界层底风速完全不变
    assert np.max(np.abs(u1[:, 0] - u0[:, 0])) == 0.0
    assert np.max(np.abs(u1[:, -1] - u0[:, -1])) == 0.0
    assert np.max(np.abs(v1[:, -1] - v0[:, -1])) == 0.0

    # 逐格点检验 200-850 hPa 深层引导流增量为 0
    idx_200 = int(np.where(LEVELS_13 == 200)[0][0])
    idx_850 = int(np.where(LEVELS_13 == 850)[0][0])
    du_deep = (u1[0, idx_200 : idx_850 + 1] - u0[0, idx_200 : idx_850 + 1]).astype(np.float64)
    p_deep = LEVELS_13[idx_200 : idx_850 + 1].astype(np.float64)
    steer_bias = np.trapezoid(du_deep, p_deep, axis=0) / (850.0 - 200.0)
    assert np.max(np.abs(steer_bias)) < 1e-6

    # 检验 850 hPa 内核（r <= 200 km）人为附加涡度与散度可忽略 (< 5e-7 s^-1)
    du850 = (u1[0, idx_850] - u0[0, idx_850]).astype(np.float64)
    dv850 = (v1[0, idx_850] - v0[0, idx_850]).astype(np.float64)
    dzeta = relative_vorticity_spherical(du850, dv850, lat, lon)
    ddiv = horizontal_divergence_spherical(du850, dv850, lat, lon)
    core_mask = dist_km <= 200.0
    assert float(np.max(np.abs(dzeta[core_mask]))) < 5e-7
    assert float(np.max(np.abs(ddiv[core_mask]))) < 5e-7


def test_exp_shear_zero_limits() -> None:
    """验证零切变增量恒等退化与零背景切变下的西风退化极限。"""
    lat, lon, _, mslp, u0, v0, _ = _synthetic_scs_state()
    u_same, v_same, _ = apply_vertical_wind_shear_perturbation_arrays(
        u0, v0, mslp, lat, lon, LEVELS_13, shear_increase_ms=0.0
    )
    assert np.array_equal(u_same, u0)
    assert np.array_equal(v_same, v0)

    u_zero = np.zeros_like(u0)
    v_zero = np.zeros_like(v0)
    _, _, meta_zero = apply_vertical_wind_shear_perturbation_arrays(
        u_zero, v_zero, mslp, lat, lon, LEVELS_13, shear_increase_ms=5.0
    )
    assert abs(meta_zero[0]["vws_after_ms"] - 5.0) < 1e-4
    assert abs(meta_zero[0]["shear_unit_u"] - 1.0) < 1e-6


def test_exp_dry_moisture_limits() -> None:
    """验证 Exp-Dry 在中心精确下调 20%，非目标层不变，且比湿严格为正。"""
    lat, lon, dist_km, mslp, _, _, q0 = _synthetic_scs_state()
    q1, meta = apply_moisture_perturbation_arrays(
        specific_humidity=q0,
        mslp=mslp,
        lat_deg=lat,
        lon_deg=lon,
        levels_hpa=LEVELS_13,
        sigma_km=350.0,
        rel_scale=-0.20,
        target_levels_hpa=(850, 700, 600, 500),
    )

    assert q1.dtype == np.float32
    assert meta[0]["center_lat"] == 18.5
    assert meta[0]["center_lon"] == 119.5

    c_i = int(np.where(lat == 18.5)[0][0])
    c_j = int(np.where(lon == 119.5)[0][0])
    idx_850 = int(np.where(LEVELS_13 == 850)[0][0])
    idx_925 = int(np.where(LEVELS_13 == 925)[0][0])
    idx_300 = int(np.where(LEVELS_13 == 300)[0][0])

    # 目标层中心精确下调 20%
    rel_diff_center = (float(q1[0, idx_850, c_i, c_j]) - float(q0[0, idx_850, c_i, c_j])) / float(
        q0[0, idx_850, c_i, c_j]
    )
    assert abs(rel_diff_center - (-0.20)) < 1e-6

    # 非目标层完全不变
    assert np.array_equal(q1[:, idx_925], q0[:, idx_925])
    assert np.array_equal(q1[:, idx_300], q0[:, idx_300])

    # 远场 (r > 1800 km) 扰动近似为 0，全场正定
    far_mask = dist_km > 1800.0
    assert float(np.max(np.abs(q1[0, idx_850][far_mask] - q0[0, idx_850][far_mask]))) < 1e-6
    assert float(np.min(q1)) >= 1e-8


class PerturbationsTestCase(unittest.TestCase):
    def test_profile_neutrality(self) -> None:
        test_shear_vertical_profile_mass_neutrality()

    def test_exp_shear_invariants(self) -> None:
        test_exp_shear_easterly_alignment_and_invariants()

    def test_exp_shear_zero_limits(self) -> None:
        test_exp_shear_zero_limits()

    def test_exp_dry_limits(self) -> None:
        test_exp_dry_moisture_limits()
