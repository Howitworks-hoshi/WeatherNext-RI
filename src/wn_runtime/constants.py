"""Physical constants, pressure levels, and WeatherNext model registry."""

from __future__ import annotations

from dataclasses import dataclass

# Mean Earth radius (m)
EARTH_RADIUS_M: float = 6_371_000.0

# Earth angular velocity (rad s^-1)
EARTH_OMEGA: float = 7.292115e-5

# Standard gravity acceleration (m s^-2)
GRAVITY_MS2: float = 9.80665

# Knots to m/s conversion factor (1 kt = 0.514444 m/s)
KT_TO_MS: float = 0.514444

# Standard 24h rapid intensification threshold (30 kt = ~15.43 m/s)
RI_DVMAX_24H_KT: float = 30.0
RI_DVMAX_24H_MS: float = RI_DVMAX_24H_KT * KT_TO_MS

# Typical offshore wind turbine cut-out hub wind speed (m/s, ~100 m)
TURBINE_CUTOUT_WIND_MS: float = 25.0

# Standard 13 pressure levels used by WeatherNext 2 / WeatherNext Cyclones (hPa)
PRESSURE_LEVELS_13: tuple[int, ...] = (
    50,
    100,
    150,
    200,
    250,
    300,
    400,
    500,
    600,
    700,
    850,
    925,
    1000,
)

STATIC_AND_CLOCK_VARS: frozenset[str] = frozenset(
    {
        "geopotential_at_surface",
        "land_sea_mask",
        "seconds_since_epoch",
        "year_progress_sin",
        "year_progress_cos",
        "day_progress_sin",
        "day_progress_cos",
    }
)

ARCO_ERA5_ZARR_URI: str = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
IBTRACS_RECENT_NETCDF_URL: str = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/netcdf/IBTrACS.last3years.v04r01.nc"
)
DM_GRAPHCAST_BUCKET: str = "dm_graphcast"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing an upstream WeatherNext model variant in gs://dm_graphcast."""

    key: str
    fiddle_config_name: str
    resolution_deg: float
    template_filter: str
    ckpt_blob_pattern: str
    default_slots: tuple[int, ...]
    description: str

    def ckpt_blob(self, slot: int = 1) -> str:
        return self.ckpt_blob_pattern.format(slot=slot)


MODEL_SPECS: dict[str, ModelSpec] = {
    "wnc": ModelSpec(
        key="wnc",
        fiddle_config_name="weathernext2/configs/WeatherNextCyclones",
        resolution_deg=0.25,
        template_filter="res-0.25",
        ckpt_blob_pattern="weathernext2/params/WeatherNextCyclones_<2024_model{slot}.npz",
        default_slots=(1, 2, 3, 4),
        description="WeatherNext Cyclones 0.25° (<2024 out-of-sample weights, 4 checkpoints)",
    ),
    "wnc25": ModelSpec(
        key="wnc25",
        fiddle_config_name="weathernext2/configs/WeatherNextCyclones",
        resolution_deg=0.25,
        template_filter="res-0.25",
        ckpt_blob_pattern="weathernext2/params/WeatherNextCyclones_<2025_model{slot}.npz",
        default_slots=(1, 2, 3, 4),
        description="WeatherNext Cyclones 0.25° (<2025 weights, 4 checkpoints)",
    ),
    "wn2": ModelSpec(
        key="wn2",
        fiddle_config_name="weathernext2/configs/WeatherNext2",
        resolution_deg=0.25,
        template_filter="res-0.25",
        ckpt_blob_pattern="weathernext2/params/WeatherNext2_<2025_model{slot}.npz",
        default_slots=(1, 2, 3, 4),
        description="WeatherNext 2 Global 0.25° (<2025 HRES-tuned weights, includes native 100m wind)",
    ),
    "wnc_mini": ModelSpec(
        key="wnc_mini",
        fiddle_config_name="weathernext2/configs/WeatherNextCyclones_Mini",
        resolution_deg=1.0,
        template_filter="res-1.0",
        ckpt_blob_pattern="weathernext2/params/WeatherNextCyclones_Mini_<2024.npz",
        default_slots=(1,),
        description="WeatherNext Cyclones Mini 1.0° (<2024 lightweight smoke-test checkpoint)",
    ),
}
