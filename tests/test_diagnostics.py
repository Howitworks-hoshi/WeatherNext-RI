"""Analytical limit verification tests for spherical vorticity, divergence, and vortex tilt."""

import unittest
import numpy as np

from wn_runtime.constants import EARTH_RADIUS_M
from wn_runtime.diagnostics import (
    area_weighted_mean_in_annulus,
    azimuthal_wind_components,
    bilinear_sample_grid,
    great_circle_distance_km,
    horizontal_divergence_spherical,
    paired_causal_summary,
    relative_vorticity_spherical,
    site_in_quadrant_wind_radius,
    storm_relative_patch,
    vortex_tilt_distance_km,
)


def test_solid_body_rotation_limit() -> None:
    """Solid-body superrotation u = U0 * cos(phi), v = 0: D == 0, zeta -> 2 * (U0 / a) * sin(phi)."""
    lat = np.linspace(5.0, 35.0, 121)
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
    rel_err = np.abs(zeta[1:-1, :] - zeta_exact[1:-1, :]) / np.abs(zeta_exact[1:-1, :])
    assert np.max(rel_err) < 1e-4


def test_vortex_tilt_zero_and_displaced_limits() -> None:
    lat = np.linspace(10.0, 28.0, 73)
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


def test_azimuthal_and_bilinear_and_quadrant_limits() -> None:
    lat = np.linspace(15.0, 25.0, 41)
    lon = np.linspace(105.0, 115.0, 41)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")

    plane = 2.0 * lat2d - 0.5 * lon2d + 3.0
    val = bilinear_sample_grid(plane, lat, lon, 19.65, 111.15)
    expected = 2.0 * 19.65 - 0.5 * 111.15 + 3.0
    assert abs(val - expected) < 1e-12

    u = np.full_like(lat2d, -10.0)
    v = np.zeros_like(lat2d)
    vt, vr, _ = azimuthal_wind_components(u, v, lat, lon, 20.0, 110.0)
    idx_n = (int(np.where(lat == 21.0)[0][0]), int(np.where(lon == 110.0)[0][0]))
    assert abs(vt[idx_n] - 10.0) < 1e-10
    assert abs(vr[idx_n]) < 1e-10

    d_ne = float(great_circle_distance_km(20.5, 111.0, 20.0, 110.0))
    res_in = site_in_quadrant_wind_radius(20.5, 111.0, 20.0, 110.0, d_ne + 5.0, 0.0, 0.0, 0.0)
    res_out = site_in_quadrant_wind_radius(20.5, 111.0, 20.0, 110.0, d_ne - 5.0, 200.0, 200.0, 200.0)
    res_nw = site_in_quadrant_wind_radius(20.5, 109.0, 20.0, 110.0, 300.0, 300.0, 300.0, None)
    assert res_in["quadrant"] == "ne" and res_in["covered"] is True
    assert res_out["quadrant"] == "ne" and res_out["covered"] is False
    assert res_nw["quadrant"] == "nw" and res_nw["covered"] is False

    const_mean = area_weighted_mean_in_annulus(np.full_like(lat2d, 7.5), lat, lon, 20.0, 110.0, 200.0)
    assert abs(const_mean - 7.5) < 1e-12

    d_c = great_circle_distance_km(lat2d, lon2d, 19.65, 111.15)
    gauss = np.exp(-0.5 * (d_c / 100.0) ** 2)
    patch, dlat_ax, dlon_ax = storm_relative_patch(gauss, lat, lon, 19.65, 111.15, half_width_deg=2.0, step_deg=0.25)
    c_idx = patch.shape[0] // 2
    assert abs(dlat_ax[c_idx]) < 1e-12 and abs(dlon_ax[c_idx]) < 1e-12
    assert patch[c_idx, c_idx] == float(np.nanmax(patch))

    diffs = np.linspace(-5.0, -1.0, 32)
    summary = paired_causal_summary(diffs, n_boot=2000, seed=42)
    assert summary["n"] == 32
    assert summary["mean"] < -2.9 and summary["ci_high"] < 0.0
    assert summary["p_ttest"] < 1e-8 and summary["frac_neg"] == 1.0


class DiagnosticsTestCase(unittest.TestCase):
    def test_solid_body_rotation(self) -> None:
        test_solid_body_rotation_limit()

    def test_vortex_tilt(self) -> None:
        test_vortex_tilt_zero_and_displaced_limits()

    def test_azimuthal_bilinear_quadrant(self) -> None:
        test_azimuthal_and_bilinear_and_quadrant_limits()
