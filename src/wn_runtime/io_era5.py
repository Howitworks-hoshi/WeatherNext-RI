"""Cloud I/O utilities for WeatherNext templates, checkpoints, ARCO-ERA5, and IBTrACS."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    import xarray as xr

from .constants import (
    ARCO_ERA5_ZARR_URI,
    DM_GRAPHCAST_BUCKET,
    IBTRACS_RECENT_NETCDF_URL,
    MODEL_SPECS,
    ModelSpec,
    PRESSURE_LEVELS_13,
    STATIC_AND_CLOCK_VARS,
)


def get_anonymous_gcs_bucket(bucket_name: str = DM_GRAPHCAST_BUCKET) -> Any:
    """Open an anonymous Google Cloud Storage bucket handle."""
    from google.cloud import storage

    client = storage.Client.create_anonymous_client()
    return client.get_bucket(bucket_name)


def download_template_dataset(
    model_spec: ModelSpec,
    cache_dir: str | Path = "/tmp/wn_cache",
    bucket: Any = None,
) -> xr.Dataset:
    """Download the official sample template NetCDF matching ``model_spec.template_filter``."""
    import xarray as xr
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    local_nc = cache_path / f"sample_{model_spec.template_filter}.nc"

    if not local_nc.exists():
        bkt = bucket or get_anonymous_gcs_bucket()
        dataset_blobs = sorted(b.name for b in bkt.list_blobs(prefix="weathernext2/dataset/"))
        candidates = [
            b for b in dataset_blobs if model_spec.template_filter in b and b.endswith(".nc")
        ]
        if not candidates:
            raise RuntimeError(
                f"No template matching {model_spec.template_filter!r} found in gs://{DM_GRAPHCAST_BUCKET}/weathernext2/dataset/"
            )
        t0 = time.time()
        tmp_part = local_nc.with_suffix(".nc.part")
        bkt.blob(candidates[0]).download_to_filename(str(tmp_part))
        os.replace(tmp_part, local_nc)
        print(
            f"[io] Downloaded template {os.path.basename(candidates[0])} in {time.time() - t0:.1f}s",
            flush=True,
        )

    return xr.load_dataset(local_nc, engine="h5netcdf")


def download_checkpoint_file(
    model_spec: ModelSpec,
    slot: int = 1,
    cache_dir: str | Path = "/tmp/wn_cache",
    bucket: Any = None,
) -> Path:
    """Download a WeatherNext ``.npz`` checkpoint atomically to ``cache_dir``."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    blob_path = model_spec.ckpt_blob(slot)
    safe_name = os.path.basename(blob_path).replace("<", "lt")
    local_ckpt = cache_path / safe_name

    if not local_ckpt.exists():
        bkt = bucket or get_anonymous_gcs_bucket()
        t0 = time.time()
        print(f"[io] Downloading checkpoint {os.path.basename(blob_path)}...", flush=True)
        tmp_part = local_ckpt.with_suffix(".npz.part")
        bkt.blob(blob_path).download_to_filename(str(tmp_part))
        os.replace(tmp_part, local_ckpt)
        mb = local_ckpt.stat().st_size / (1024.0**2)
        print(f"[io] Checkpoint ready ({mb:.1f} MB in {time.time() - t0:.1f}s)", flush=True)

    return local_ckpt


def fetch_arco_era5_initial_frames(
    init_time_utc: str,
    input_variables: Sequence[str],
    template_ds: xr.Dataset | None = None,
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_13,
    dt_hours: int = 6,
    zarr_uri: str = ARCO_ERA5_ZARR_URI,
) -> tuple[xr.Dataset, Any]:
    """Fetch the two consecutive ARCO-ERA5 initial frames ``[t0 - dt, t0]`` aligned to WeatherNext conventions.

    Automatically reverses descending ERA5 latitude to ascending ``-90 -> 90`` (``float32``),
    subsamples to 1.0° if ``template_ds`` uses a 1.0° grid, and preserves land ``NaN``s in SST.
    Returns ``(era5_init_2frames, open_zarr_handle)``.
    """
    import pandas as pd
    import xarray as xr

    t0_ts = pd.Timestamp(init_time_utc).tz_localize(None)
    prev_ts = t0_ts - pd.Timedelta(hours=dt_hours)

    ds_era5 = xr.open_zarr(
        zarr_uri,
        chunks=None,
        storage_options={"token": "anon"},
    )
    needed_vars = sorted(
        v for v in (set(input_variables) - set(STATIC_AND_CLOCK_VARS)) if v in ds_era5.data_vars
    )

    sel_kwargs: dict[str, Any] = {
        "time": [prev_ts.isoformat(), t0_ts.isoformat()],
        "level": list(levels_hpa),
    }
    if template_ds is not None:
        sel_kwargs["latitude"] = template_ds.lat.values
        sel_kwargs["longitude"] = template_ds.lon.values

    t_fetch = time.time()
    era5_init = (
        ds_era5[needed_vars]
        .sel(**sel_kwargs)
        .load()
        .rename({"latitude": "lat", "longitude": "lon"})
        .sortby("lat")
    )
    era5_init = era5_init.assign_coords(
        lat=era5_init.lat.astype(np.float32),
        lon=era5_init.lon.astype(np.float32),
        level=era5_init.level.astype(np.int32),
    )
    print(
        f"[io] Fetched 2-frame ARCO-ERA5 ({len(needed_vars)} dynamic vars) in {time.time() - t_fetch:.1f}s",
        flush=True,
    )
    return era5_init, ds_era5


def save_regional_era5_benchmark(
    ds_era5: Any,
    out_nc_path: str | Path,
    *,
    start_utc: str,
    end_utc: str,
    crop_lat: tuple[float, float],
    crop_lon: tuple[float, float],
    base_vars: Sequence[str],
    levels_hpa: Sequence[int] = PRESSURE_LEVELS_13,
    freq: str = "6h",
) -> Path:
    """Slice and compress a regional verification subset of ARCO-ERA5 (including 100m wind if available)."""
    import pandas as pd

    out_path = Path(out_nc_path)
    if out_path.exists():
        return out_path

    start_ts = pd.Timestamp(start_utc).tz_localize(None)
    end_ts = pd.Timestamp(end_utc).tz_localize(None)
    verif_times = pd.date_range(start_ts, end_ts, freq=freq)

    extra_100m = {"100m_u_component_of_wind", "100m_v_component_of_wind"}
    vars_to_pull = sorted(
        (set(base_vars) - set(STATIC_AND_CLOCK_VARS))
        | {v for v in extra_100m if v in ds_era5.data_vars}
    )
    vars_to_pull = [v for v in vars_to_pull if v in ds_era5.data_vars]

    lat_min, lat_max = min(crop_lat), max(crop_lat)
    lon_min, lon_max = min(crop_lon), max(crop_lon)

    # ARCO-ERA5 latitude is descending (90 -> -90), so slice(lat_max, lat_min) BEFORE .load()
    era5_reg = (
        ds_era5[vars_to_pull]
        .sel(
            time=verif_times,
            level=list(levels_hpa),
            latitude=slice(float(lat_max), float(lat_min)),
            longitude=slice(float(lon_min), float(lon_max)),
        )
        .load()
        .rename({"latitude": "lat", "longitude": "lon"})
        .sortby("lat")
        .astype(np.float32)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 4} for v in era5_reg.data_vars}
    era5_reg.to_netcdf(out_path, engine="netcdf4", encoding=enc)
    print(f"[io] Saved regional ERA5 benchmark -> {out_path} ({len(vars_to_pull)} vars)", flush=True)
    return out_path


def build_rollout_dataset(
    init_2frames: xr.Dataset,
    template_ds: xr.Dataset,
    task_cfg: Any,
    *,
    init_prev_utc: str | pd.Timestamp,
    lead_steps: int,
    dt_hours: int = 6,
) -> xr.Dataset:
    """Pack a 2-frame initial state + static template fields + NaN future buffer for ``extract_inputs_targets_forcings``."""
    import pandas as pd
    import xarray as xr
    from weathernext.utils import data_utils

    total_t = 2 + int(lead_steps)
    prev_ts = pd.Timestamp(init_prev_utc).tz_localize(None)
    all_dt = pd.date_range(prev_ts, periods=total_t, freq=f"{dt_hours}h")
    td_ns = pd.timedelta_range("0h", periods=total_t, freq=f"{dt_hours}h").values.astype(
        "timedelta64[ns]"
    )

    lat = template_ds.lat.values.astype(np.float32)
    lon = template_ds.lon.values.astype(np.float32)
    lev = template_ds.level.values.astype(np.int32)

    data_vars: dict[str, Any] = {}
    for sv in ("geopotential_at_surface", "land_sea_mask"):
        if sv in task_cfg.input_variables:
            data_vars[sv] = (("lat", "lon"), template_ds[sv].values.astype(np.float32))

    all_vars = (set(task_cfg.input_variables) | set(task_cfg.target_variables)) - set(
        STATIC_AND_CLOCK_VARS
    )
    for v in sorted(all_vars):
        is_in = v in task_cfg.input_variables
        if is_in and v in init_2frames.data_vars and "level" in init_2frames[v].dims:
            arr = np.full((1, total_t, len(lev), len(lat), len(lon)), np.nan, dtype=np.float32)
            arr[0, :2] = (
                init_2frames[v].transpose("time", "level", "lat", "lon").values.astype(np.float32)
            )
            data_vars[v] = (("batch", "time", "level", "lat", "lon"), arr)
        elif is_in and v in init_2frames.data_vars:
            arr = np.full((1, total_t, len(lat), len(lon)), np.nan, dtype=np.float32)
            arr[0, :2] = init_2frames[v].transpose("time", "lat", "lon").values.astype(np.float32)
            data_vars[v] = (("batch", "time", "lat", "lon"), arr)
        elif v in template_ds.data_vars and "level" in template_ds[v].dims:
            arr = np.full((1, total_t, len(lev), len(lat), len(lon)), np.nan, dtype=np.float32)
            data_vars[v] = (("batch", "time", "level", "lat", "lon"), arr)
        else:
            arr = np.full((1, total_t, len(lat), len(lon)), np.nan, dtype=np.float32)
            data_vars[v] = (("batch", "time", "lat", "lon"), arr)

    ds_out = xr.Dataset(
        data_vars=data_vars,
        coords={
            "lat": ("lat", lat),
            "lon": ("lon", lon),
            "level": ("level", lev),
            "time": ("time", td_ns),
            "datetime": (
                ("batch", "time"),
                all_dt.values.reshape(1, total_t).astype("datetime64[ns]"),
            ),
        },
    )
    data_utils.add_derived_vars(ds_out)
    return ds_out


def fetch_ibtracs_initial_storms(
    init_time_utc: str | pd.Timestamp,
    cache_dir: str | Path = "/tmp/wn_cache",
    url: str = IBTRACS_RECENT_NETCDF_URL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download lightweight ``IBTrACS.last3years`` (~12 MB) and extract ``(all_storms_df, initial_storms_df)``."""
    import pandas as pd
    import xarray as xr
    from weathernext.cyclones import ibtracs_netcdf_to_csv

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    ib_local = cache_path / "IBTrACS.last3years.v04r01.nc"
    if not ib_local.exists():
        tmp_part = ib_local.with_suffix(".nc.part")
        urllib.request.urlretrieve(url, str(tmp_part))
        os.replace(tmp_part, ib_local)

    ds_ib = xr.open_dataset(ib_local, engine="h5netcdf").load()
    ds_ib["time"] = ds_ib["time"].dt.round("1s")
    t0_ts = pd.Timestamp(init_time_utc).tz_localize(None)
    init_np_dt = np.datetime64(t0_ts.to_pydatetime())
    return ibtracs_netcdf_to_csv.prepare_ibtracs_storms_dfs(
        ibtracs_ds=ds_ib,
        init_time=init_np_dt,
    )


def record_sha256_and_sync(
    src_path: str | Path,
    out_dir: str | Path,
    sync_dir: str | Path | None = None,
) -> str | None:
    """Update ``manifest_sha256.json`` in ``out_dir`` and optionally mirror the artifact to ``sync_dir``."""
    src = Path(src_path)
    if not src.exists():
        return None

    h = hashlib.sha256()
    with src.open("rb") as fh:
        for blk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(blk)
    digest = h.hexdigest()
    sz_bytes = src.stat().st_size

    out_p = Path(out_dir)
    manifest_path = out_p / "manifest_sha256.json"
    manifest: dict[str, Any] = {}

    if sync_dir:
        sync_manifest = Path(sync_dir) / "manifest_sha256.json"
        if sync_manifest.exists():
            try:
                manifest.update(json.loads(sync_manifest.read_text(encoding="utf-8")))
            except Exception:
                pass
    if manifest_path.exists():
        try:
            manifest.update(json.loads(manifest_path.read_text(encoding="utf-8")))
        except Exception:
            pass

    manifest[src.name] = {
        "bytes": sz_bytes,
        "mb": round(sz_bytes / (1024.0**2), 2),
        "sha256": digest,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[sha256] {src.name}: {digest[:16]}... ({sz_bytes / (1024.0**2):.2f} MB)", flush=True)

    if sync_dir:
        sync_p = Path(sync_dir)
        sync_p.mkdir(parents=True, exist_ok=True)
        dst = sync_p / src.name
        shutil.copy2(src, dst)
        shutil.copy2(manifest_path, sync_p / "manifest_sha256.json")
        print(f"[sync] Mirrored {src.name} -> {dst}", flush=True)

    return digest


def resolve_model_spec(model_key: str) -> ModelSpec:
    key = model_key.strip().lower()
    if key not in MODEL_SPECS:
        raise KeyError(
            f"Unknown model {model_key!r}. Available models: {sorted(MODEL_SPECS.keys())}"
        )
    return MODEL_SPECS[key]
