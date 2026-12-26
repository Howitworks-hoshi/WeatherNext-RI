"""Pluggable initial-condition physical intervention operators for paired ensemble rollouts.

Supports region-agnostic storm/center localization (accepting arbitrary ``search_lat_bounds``
and ``search_lon_bounds``, or searching the full domain when omitted) as well as declarative
tag parsing (``ctrl``, ``dry20``, ``shear5``, ``shear10``, etc.) for CLI/YAML rollout runs:

1. Gaussian mid-to-low-level moisture perturbation (``moisture`` / ``dry20``):
   Scales ``specific_humidity`` on target pressure levels (default 850-500 hPa) by
   ``1 + rel_scale * exp(-0.5 * (r / sigma_km)^2)`` around each frame's MSLP minimum.

2. Mass-neutral, steering-free environmental vertical wind shear perturbation (``shear5``, ``shear10``):
   - Aligns the shear increment vector along the instantaneous 200-800 km annular environmental
     wind shear direction ``e_s = S_0 / ||S_0||`` (falling back to westerly ``(1, 0)`` if ``||S_0|| ~ 0``).
   - Uses a piecewise-linear antisymmetric vertical profile ``alpha(p)`` whose pressure integral
     across both the 200-850 hPa deep steering layer and the full 50-1000 hPa column is identically zero,
     leaving 1000 hPa / 10 m surface wind untouched.
   - Uses a C^1 flat-top raised-cosine window (constant 1.0 for ``r <= 800 km``) so no artificial
     vorticity or divergence gradient is injected into the inner vortex core.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

from .diagnostics import annular_wind_shear_vector, great_circle_distance_km


def locate_storm_center_mslp(
    mslp_2d: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    lat_bounds: tuple[float, float] | None = (12.0, 24.0),
    lon_bounds: tuple[float, float] | None = (114.0, 126.0),
) -> tuple[float, float, float]:
    """Locate the grid minimum of MSLP within ``lat_bounds`` x ``lon_bounds`` (or full grid if None).

    Returns ``(center_lat_deg, center_lon_deg, min_mslp_hpa)`` (auto-converting Pa to hPa).
    """
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    mslp_arr = np.asarray(mslp_2d, dtype=np.float64)

    if lat_bounds is not None:
        lat_mask = (lat_arr >= min(lat_bounds)) & (lat_arr <= max(lat_bounds))
    else:
        lat_mask = np.ones(lat_arr.shape, dtype=bool)

    if lon_bounds is not None:
        lon_mask = (lon_arr >= min(lon_bounds)) & (lon_arr <= max(lon_bounds))
    else:
        lon_mask = np.ones(lon_arr.shape, dtype=bool)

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
    """Construct piecewise-linear mass-neutral vertical wind-shear profile alpha(p)."""
    p = np.asarray(levels_hpa, dtype=np.float64)
    p_mid = 0.5 * (p_top + p_bot)
    dp_main = p_bot - p_top
    if dp_main <= 0.0:
        raise ValueError("p_bot must be strictly greater than p_top.")

    alpha = np.zeros_like(p, dtype=np.float64)
    in_main = (p >= p_top) & (p <= p_bot)
    alpha[in_main] = (p_mid - p[in_main]) / dp_main

    if p_top > p_zero_upper:
        in_upper = (p > p_zero_upper) & (p < p_top)
        alpha[in_upper] = 0.5 * (p[in_upper] - p_zero_upper) / (p_top - p_zero_upper)

    if p_zero_lower > p_bot:
        in_lower = (p > p_bot) & (p < p_zero_lower)
        alpha[in_lower] = -0.5 * (p_zero_lower - p[in_lower]) / (p_zero_lower - p_bot)

    return alpha


def raised_cosine_plateau_window(
    dist_km: np.ndarray,
    taper_radius_km: float = 1200.0,
    plateau_radius_km: float = 800.0,
) -> np.ndarray:
    """Construct a C^1 flat-top raised-cosine window w(r) in [0, 1] with half-amplitude at ``taper_radius_km``."""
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


def apply_moisture_perturbation_arrays(
    specific_humidity: np.ndarray,
    mslp: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    levels_hpa: Sequence[int | float] | np.ndarray,
    sigma_km: float = 350.0,
    rel_scale: float = -0.20,
    target_levels_hpa: Sequence[int | float] = (850, 700, 600, 500),
    search_lat_bounds: tuple[float, float] | None = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] | None = (114.0, 126.0),
    q_min: float = 1e-8,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Apply radial Gaussian moisture scaling to ``(time, level, lat, lon)`` or ``(level, lat, lon)`` arrays."""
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
    search_lat_bounds: tuple[float, float] | None = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] | None = (114.0, 126.0),
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Apply mass-neutral environmental vertical wind shear perturbation to 3D horizontal wind arrays."""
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

    alpha_p = shear_vertical_profile(lev_arr)[:, None, None]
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
    search_lat_bounds: tuple[float, float] | None = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] | None = (114.0, 126.0),
) -> tuple[Any, list[dict[str, Any]]]:
    """Apply radial Gaussian moisture intervention to an ``xarray.Dataset`` with ``(time, level, lat, lon)``."""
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
    pert["specific_humidity"] = (("time", "level", "lat", "lon"), q_pert)
    pert["specific_humidity"] = pert["specific_humidity"].transpose(*init_ds["specific_humidity"].dims)
    return pert, meta


def apply_vertical_wind_shear_perturbation_dataset(
    init_ds: Any,
    shear_increase_ms: float = 5.0,
    taper_radius_km: float = 1200.0,
    annulus_km: tuple[float, float] = (200.0, 800.0),
    normalize_to_annulus: bool = True,
    search_lat_bounds: tuple[float, float] | None = (12.0, 24.0),
    search_lon_bounds: tuple[float, float] | None = (114.0, 126.0),
) -> tuple[Any, list[dict[str, Any]]]:
    """Apply mass-neutral vertical wind shear intervention to an ``xarray.Dataset``."""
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
    pert["u_component_of_wind"] = pert["u_component_of_wind"].transpose(*init_ds["u_component_of_wind"].dims)
    pert["v_component_of_wind"] = pert["v_component_of_wind"].transpose(*init_ds["v_component_of_wind"].dims)
    return pert, meta


def apply_named_intervention_dataset(
    init_ds: Any,
    exp_tag: str,
    *,
    search_lat_bounds: tuple[float, float] | None = None,
    search_lon_bounds: tuple[float, float] | None = None,
    moisture_sigma_km: float = 350.0,
    shear_taper_radius_km: float = 1200.0,
) -> tuple[Any, list[dict[str, Any]]]:
    """Dispatch experiment tags like ``ctrl``, ``dry20``, ``moist15``, ``shear5``, ``shear10``.

    - ``ctrl``: returns unmodified ``init_ds``
    - ``dry<N>``: scales 850-500 hPa specific humidity by ``-N%`` (e.g. ``dry20`` -> ``-0.20``)
    - ``moist<N>``: scales 850-500 hPa specific humidity by ``+N%``
    - ``shear<S>``: adds ``+S m/s`` 200-850 hPa environmental wind shear (e.g. ``shear5``, ``shear10``)
    """
    tag = exp_tag.strip().lower()
    if tag == "ctrl":
        return init_ds, []

    m_dry = re.fullmatch(r"dry(\d+(?:\.\d+)?)", tag)
    if m_dry:
        pct = float(m_dry.group(1)) / 100.0
        return apply_moisture_perturbation_dataset(
            init_ds,
            sigma_km=moisture_sigma_km,
            rel_scale=-pct,
            search_lat_bounds=search_lat_bounds,
            search_lon_bounds=search_lon_bounds,
        )

    m_moist = re.fullmatch(r"moist(\d+(?:\.\d+)?)", tag)
    if m_moist:
        pct = float(m_moist.group(1)) / 100.0
        return apply_moisture_perturbation_dataset(
            init_ds,
            sigma_km=moisture_sigma_km,
            rel_scale=pct,
            search_lat_bounds=search_lat_bounds,
            search_lon_bounds=search_lon_bounds,
        )

    m_shear = re.fullmatch(r"shear([+-]?\d+(?:\.\d+)?)", tag)
    if m_shear:
        delta_ms = float(m_shear.group(1))
        return apply_vertical_wind_shear_perturbation_dataset(
            init_ds,
            shear_increase_ms=delta_ms,
            taper_radius_km=shear_taper_radius_km,
            search_lat_bounds=search_lat_bounds,
            search_lon_bounds=search_lon_bounds,
        )

    raise ValueError(
        f"Unsupported experiment tag {exp_tag!r}. Expected 'ctrl', 'dry<pct>', 'moist<pct>', or 'shear<ms>'."
    )
