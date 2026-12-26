"""Analytical conservation & invariance tests for initial-condition physical interventions."""

import unittest
import numpy as np

try:
    import xarray as xr
except ImportError:
    xr = None  # type: ignore[assignment]

from wn_runtime.diagnostics import (
    great_circle_distance_km,
    horizontal_divergence_spherical,
    relative_vorticity_spherical,
)
from wn_runtime.interventions import (
    apply_moisture_perturbation_arrays,
    apply_named_intervention_dataset,
    apply_vertical_wind_shear_perturbation_arrays,
    locate_storm_center_mslp,
    shear_vertical_profile,
)

LEVELS_13 = np.array(
    [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
    dtype=np.int32,
)


def _synthetic_state():
    lat = np.linspace(0.0, 40.0, 161, dtype=np.float32)
    lon = np.linspace(100.0, 140.0, 161, dtype=np.float32)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    dist_km = great_circle_distance_km(lat2d, lon2d, 18.5, 119.5)

    mslp = (100800.0 - 1400.0 * np.exp(-0.5 * (dist_km / 180.0) ** 2)).astype(np.float32)
    mslp_2frames = np.stack([mslp, mslp], axis=0)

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
    alpha = shear_vertical_profile(LEVELS_13)
    idx_200 = int(np.where(LEVELS_13 == 200)[0][0])
    idx_850 = int(np.where(LEVELS_13 == 850)[0][0])

    assert abs(alpha[idx_200] - 0.5) < 1e-15
    assert abs(alpha[idx_850] - (-0.5)) < 1e-15
    assert abs(alpha[0]) < 1e-15
    assert abs(alpha[-1]) < 1e-15

    deep_integral = float(
        np.trapezoid(alpha[idx_200 : idx_850 + 1], LEVELS_13[idx_200 : idx_850 + 1])
    )
    assert abs(deep_integral) < 1e-12
    full_integral = float(np.trapezoid(alpha, LEVELS_13))
    assert abs(full_integral) < 1e-12


def test_exp_shear_easterly_alignment_and_invariants() -> None:
    lat, lon, dist_km, mslp, u0, v0, _ = _synthetic_state()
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
    for m in meta:
        assert abs(m["vws_before_ms"] - 6.5) < 1e-4
        assert abs(m["vws_after_ms"] - 11.5) < 1e-4
        assert abs(m["delta_vws_ms"] - 5.0) < 1e-4
        assert m["shear_unit_u"] < 0.0

    assert np.max(np.abs(u1[:, 0] - u0[:, 0])) == 0.0
    assert np.max(np.abs(u1[:, -1] - u0[:, -1])) == 0.0
    assert np.max(np.abs(v1[:, -1] - v0[:, -1])) == 0.0

    idx_200 = int(np.where(LEVELS_13 == 200)[0][0])
    idx_850 = int(np.where(LEVELS_13 == 850)[0][0])
    du_deep = (u1[0, idx_200 : idx_850 + 1] - u0[0, idx_200 : idx_850 + 1]).astype(np.float64)
    p_deep = LEVELS_13[idx_200 : idx_850 + 1].astype(np.float64)
    steer_bias = np.trapezoid(du_deep, p_deep, axis=0) / (850.0 - 200.0)
    assert np.max(np.abs(steer_bias)) < 1e-6

    du850 = (u1[0, idx_850] - u0[0, idx_850]).astype(np.float64)
    dv850 = (v1[0, idx_850] - v0[0, idx_850]).astype(np.float64)
    dzeta = relative_vorticity_spherical(du850, dv850, lat, lon)
    ddiv = horizontal_divergence_spherical(du850, dv850, lat, lon)
    core_mask = dist_km <= 200.0
    assert float(np.max(np.abs(dzeta[core_mask]))) < 5e-7
    assert float(np.max(np.abs(ddiv[core_mask]))) < 5e-7


def test_region_agnostic_center_and_named_dispatcher() -> None:
    """Verify full-domain MSLP center search (bounds=None) and declarative tag dispatch."""
    lat, lon, _, mslp, u0, v0, q0 = _synthetic_state()
    c_lat, c_lon, _ = locate_storm_center_mslp(mslp[0], lat, lon, lat_bounds=None, lon_bounds=None)
    assert c_lat == 18.5 and c_lon == 119.5

    if xr is not None:
        ds = xr.Dataset(
            data_vars={
                "specific_humidity": (("time", "level", "lat", "lon"), q0),
                "u_component_of_wind": (("time", "level", "lat", "lon"), u0),
                "v_component_of_wind": (("time", "level", "lat", "lon"), v0),
                "mean_sea_level_pressure": (("time", "lat", "lon"), mslp),
            },
            coords={"time": [0, 1], "level": LEVELS_13, "lat": lat, "lon": lon},
        )
    else:
        class _MiniVar:
            def __init__(self, dims, values):
                self.dims = dims
                self.values = np.array(values, copy=True)

            def transpose(self, *dims):
                assert dims == self.dims
                return self

            def min(self):
                return float(np.min(self.values))

        class _MiniDS:
            def __init__(self, mapping):
                self._m = mapping

            def copy(self, deep=True):
                return _MiniDS(
                    {
                        k: (_MiniVar(v.dims, v.values) if isinstance(v, _MiniVar) else v)
                        for k, v in self._m.items()
                    }
                )

            def __getitem__(self, key):
                return self._m[key]

            def __setitem__(self, key, val):
                if isinstance(val, tuple):
                    dims, arr = val
                    self._m[key] = _MiniVar(dims, arr)
                else:
                    self._m[key] = val

        ds = _MiniDS(
            {
                "specific_humidity": _MiniVar(("time", "level", "lat", "lon"), q0),
                "u_component_of_wind": _MiniVar(("time", "level", "lat", "lon"), u0),
                "v_component_of_wind": _MiniVar(("time", "level", "lat", "lon"), v0),
                "mean_sea_level_pressure": _MiniVar(("time", "lat", "lon"), mslp),
                "lat": _MiniVar(("lat",), lat),
                "lon": _MiniVar(("lon",), lon),
                "level": _MiniVar(("level",), LEVELS_13),
            }
        )

    ds_ctrl, meta_ctrl = apply_named_intervention_dataset(ds, "ctrl")
    assert meta_ctrl == [] and ds_ctrl is ds

    ds_dry, meta_dry = apply_named_intervention_dataset(ds, "dry20", search_lat_bounds=None, search_lon_bounds=None)
    assert abs(meta_dry[0]["rel_scale"] - (-0.20)) < 1e-9
    assert float(ds_dry["specific_humidity"].min()) < 0.012

    _, meta_sh10 = apply_named_intervention_dataset(ds, "shear10", search_lat_bounds=None, search_lon_bounds=None)
    assert abs(meta_sh10[0]["delta_vws_ms"] - 10.0) < 1e-4


def test_exp_dry_moisture_limits() -> None:
    lat, lon, dist_km, mslp, _, _, q0 = _synthetic_state()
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

    rel_diff = (float(q1[0, idx_850, c_i, c_j]) - float(q0[0, idx_850, c_i, c_j])) / float(q0[0, idx_850, c_i, c_j])
    assert abs(rel_diff - (-0.20)) < 1e-6
    assert np.array_equal(q1[:, idx_925], q0[:, idx_925])

    far_mask = dist_km > 1800.0
    assert float(np.max(np.abs(q1[0, idx_850][far_mask] - q0[0, idx_850][far_mask]))) < 1e-6
    assert float(np.min(q1)) >= 1e-8


class InterventionsTestCase(unittest.TestCase):
    def test_profile_neutrality(self) -> None:
        test_shear_vertical_profile_mass_neutrality()

    def test_exp_shear_invariants(self) -> None:
        test_exp_shear_easterly_alignment_and_invariants()

    def test_dispatcher(self) -> None:
        test_region_agnostic_center_and_named_dispatcher()

    def test_exp_dry_limits(self) -> None:
        test_exp_dry_moisture_limits()
