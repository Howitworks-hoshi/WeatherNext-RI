"""WeatherNext 台风快速增强（RI）动力诊断与反事实因果分析工具包。"""

from .constants import EARTH_OMEGA, EARTH_RADIUS_M, KT_TO_MS, RI_DVMAX_24H_MS
from .diagnostics import (
    annular_wind_shear_vector,
    coriolis_parameter,
    deep_layer_wind_shear,
    great_circle_distance_km,
    horizontal_divergence_spherical,
    relative_vorticity_spherical,
    vortex_tilt_distance_km,
    vorticity_stretching_term,
)
from .perturbations import (
    apply_moisture_perturbation_arrays,
    apply_moisture_perturbation_dataset,
    apply_vertical_wind_shear_perturbation_arrays,
    apply_vertical_wind_shear_perturbation_dataset,
    locate_storm_center_mslp,
    raised_cosine_plateau_window,
    shear_vertical_profile,
)

__all__ = [
    "EARTH_OMEGA",
    "EARTH_RADIUS_M",
    "KT_TO_MS",
    "RI_DVMAX_24H_MS",
    "annular_wind_shear_vector",
    "apply_moisture_perturbation_arrays",
    "apply_moisture_perturbation_dataset",
    "apply_vertical_wind_shear_perturbation_arrays",
    "apply_vertical_wind_shear_perturbation_dataset",
    "coriolis_parameter",
    "deep_layer_wind_shear",
    "great_circle_distance_km",
    "horizontal_divergence_spherical",
    "locate_storm_center_mslp",
    "relative_vorticity_spherical",
    "shear_vertical_profile",
    "vortex_tilt_distance_km",
    "vorticity_stretching_term",
]
