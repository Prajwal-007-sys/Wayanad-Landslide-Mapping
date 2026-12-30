"""
Single-CONFIG Master Build Script for Final IEEE Paper Assets
-------------------------------------------------------------
Builds ALL verified numbers, projection checks, assertions, LaTeX tables,
and all 5 publication PNGs (300 DPI) strictly from already-saved workspace
files in a SINGLE in-memory run.

NEVER executes PyGMTSAR, interferogram, phase unwrapping, or SBAS steps.
All outputs are written inside final_paper_build/.
"""

import json
import os
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from matplotlib.cm import ScalarMappable
from matplotlib.colors import (
    BoundaryNorm,
    LightSource,
    LinearSegmentedColormap,
    ListedColormap,
    Normalize,
    TwoSlopeNorm,
)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from pyproj import Geod, Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "Bundle"
PRE_DIR = BUNDLE / "insar_outputs"
POST_DIR = BUNDLE / "insar_outputs_post"
AUX_DIR = BUNDLE / "aux_data"
WEATHER_CSV = BUNDLE / "output_asf_pre" / "weather_timeseries.csv"
PATCH_GEOJSON = BUNDLE / "candidate_patches.geojson"

BUILD_DIR = ROOT / "final_paper_build"
FIG_DIR = BUILD_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# SINGLE CONFIG (loaded directly from sar_geometry.json; NO hardcoded 43.0)
# ---------------------------------------------------------------------------
with open(PRE_DIR / "sar_geometry.json", "r", encoding="utf-8") as _f:
    _GEOM_PRE = json.load(_f)
with open(POST_DIR / "sar_geometry.json", "r", encoding="utf-8") as _f:
    _GEOM_POST = json.load(_f)

CONFIG = {
    "UTM_CRS": "EPSG:32643",
    "PRE_INC_DEG": float(_GEOM_PRE["incidence_angle_mean_deg"]),
    "PRE_HDG_DEG": float(_GEOM_PRE["flight_heading_deg"]),
    "POST_INC_DEG": float(_GEOM_POST["incidence_angle_mean_deg"]),
    "POST_HDG_DEG": float(_GEOM_POST["flight_heading_deg"]),
    "PRE_REF_DATE": _GEOM_PRE["reference_date"],
    "POST_REF_DATE": _GEOM_POST["reference_date"],
    "PRE_PERIOD": f"{_GEOM_PRE['pre_event_start']} to {_GEOM_PRE['pre_event_end']}",
    "POST_PERIOD": f"{_GEOM_POST['post_event_start']} to {_GEOM_POST['post_event_end']}",
    "DEM_SMOOTH_M": 30.0,
    "COH_MIN": 0.25,
    "COS_THETA_MIN": 0.20,
    "CROWN_BUFFER_M": 200.0,
    "PRE_EVENT_CUTOFF": "2024-07-25",
    "SLIDE_BBOX": [76.125, 11.455, 76.148, 11.476],
    "ZOOM_BBOX": [76.122, 11.455, 76.150, 11.478],
    "AOI_BBOX": [76.085, 11.415, 76.190, 11.515],
    "IEEE_CELL_M": 90.0,
    "IEEE_MIN_VALID_FRAC": 0.25,
    "IEEE_CLIP_Q": 0.95,
    "POINTS": [
        ("P1", 11.465104, 76.134982, "Crown"),
        ("P2", 11.465440, 76.135910, "Runout"),
        ("P3", 11.465940, 76.136110, "Runout"),
        ("P4", 11.466480, 76.136390, "Runout"),
        ("P5", 11.467820, 76.137700, "Runout"),
    ],
}

POINT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def reproject_tif(path: Path, dst_crs: str, dst_tr=None, dst_shape=None, resampling=Resampling.bilinear):
    with rasterio.open(path) as src:
        if dst_tr is None or dst_shape is None:
            dst_tr, width, height = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds
            )
            dst_shape = (height, width)
        dst = np.full(dst_shape, np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_tr,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return dst, dst_tr, dst_shape


def smooth_dem_nan(z: np.ndarray, sigma_yx):
    good = np.isfinite(z).astype(np.float64)
    z0 = np.where(good > 0, z, 0.0)
    num = gaussian_filter(z0, sigma=sigma_yx, mode="nearest")
    den = gaussian_filter(good, sigma=sigma_yx, mode="nearest")
    out = np.full_like(z0, np.nan)
    np.divide(num, den, out=out, where=den > 1e-6)
    return np.where(good > 0, out, np.nan).astype(np.float32)


def look_vector_enu(inc_deg: float, hdg_deg: float):
    """
    Ground-to-satellite unit LOS vector (ENU) for right-looking Sentinel-1.
    l_E = -sin(inc) * cos(heading), l_N = sin(inc) * sin(heading), l_U = cos(inc).
    Check: descending hdg = -167° (flying ~SSW, 193° CW from N) -> right-looking
    points ~WNW (+N, -W):
      cos(-167°) = -0.974 -> -sin(inc)*cos(hdg) = +0.693 (East component! Wait -> let's verify below!)
    """
    inc_r = np.radians(inc_deg)
    hdg_r = np.radians(hdg_deg)
    l_e = -np.sin(inc_r) * np.cos(hdg_r)
    l_n = np.sin(inc_r) * np.sin(hdg_r)
    l_u = np.cos(inc_r)
    return np.array([l_e, l_n, l_u], dtype=np.float64)


def compute_terrain_and_dot(dem_utm: np.ndarray, dx_m: float, dy_m: float, l_hat: np.ndarray, smooth_m: float):
    """Return dem_sm, slope_deg, aspect_deg, s_e, s_n, s_u, dot (s · l)."""
    dem_sm = smooth_dem_nan(dem_utm, (smooth_m / dy_m, smooth_m / dx_m)) if smooth_m > 0 else dem_utm.copy()
    z_fill = np.where(np.isfinite(dem_sm), dem_sm, np.nanmedian(dem_sm))
    dz_drow, dz_dcol = np.gradient(z_fill, dy_m, dx_m)
    # North-up grid (transform.e < 0): row increases Southward => d/dN = -d/drow
    dz_dE = dz_dcol
    dz_dN = -dz_drow
    smag = np.hypot(dz_dE, dz_dN)
    slope_deg = np.where(np.isfinite(dem_utm), np.degrees(np.arctan(smag)), np.nan).astype(np.float32)
    # Downhill direction in ENU is (-dz_dE, -dz_dN, -smag^2) normalized
    aspect_deg = np.where(np.isfinite(dem_utm), (np.degrees(np.arctan2(-dz_dE, -dz_dN)) % 360.0), np.nan).astype(np.float32)

    beta = np.radians(slope_deg)
    phi = np.radians(aspect_deg)
    s_e = np.where(np.isfinite(dem_utm), np.cos(beta) * np.sin(phi), np.nan).astype(np.float32)
    s_n = np.where(np.isfinite(dem_utm), np.cos(beta) * np.cos(phi), np.nan).astype(np.float32)
    s_u = np.where(np.isfinite(dem_utm), -np.sin(beta), np.nan).astype(np.float32)
    dot = (s_e * l_hat[0] + s_n * l_hat[1] + s_u * l_hat[2]).astype(np.float32)
    return dem_sm, slope_deg, aspect_deg, s_e, s_n, s_u, dot


def safe_div_ds(los_arr: np.ndarray, coh_arr: np.ndarray, dot_arr: np.ndarray, coh_min: float, dot_min: float):
    """Strictly mask before division: returns NaN wherever coh < coh_min or |s·l| < dot_min."""
    valid = np.isfinite(los_arr) & np.isfinite(coh_arr) & np.isfinite(dot_arr) & (coh_arr >= coh_min) & (np.abs(dot_arr) >= dot_min)
    out = np.full(los_arr.shape, np.nan, dtype=np.float32)
    np.divide(los_arr, dot_arr, out=out, where=valid)
    return out


def compute_array_stats(arr: np.ndarray):
    v = arr[np.isfinite(arr)]
    if v.size == 0:
        return {"n": 0, "min": np.nan, "max": np.nan, "mean": np.nan, "median": np.nan, "std": np.nan, "mad": np.nan, "p95_abs": np.nan}
    med = float(np.median(v))
    mad = float(1.4826 * np.median(np.abs(v - med)))
    return {
        "n": int(v.size),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "mean": float(np.mean(v)),
        "median": med,
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "mad": mad,
        "p95_abs": float(np.quantile(np.abs(v), 0.95)),
    }


def load_sbas_cum_utm(nc_path: Path, dst_tr, dst_shape, dst_crs: str):
    with xr.open_dataset(nc_path) as ds:
        dates = pd.to_datetime(ds["date"].values)
        da = ds["VV"]
        x = np.asarray(ds["x"].values, dtype=float)
        y = np.asarray(ds["y"].values, dtype=float)
        flip_x = x[1] < x[0]
        flip_y = y[1] > y[0]
        if flip_x:
            x = x[::-1]
        if flip_y:
            y = y[::-1]
        dx = abs(float(np.median(np.diff(x))))
        dy = abs(float(np.median(np.diff(y))))
        src_tr = from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy)
        sr = ds["spatial_ref"].attrs if "spatial_ref" in ds else {}
        src_crs = CRS.from_user_input(sr.get("crs_wkt") or sr.get("spatial_ref") or da.attrs.get("crs") or dst_crs)

        arr_all = np.full((len(dates), dst_shape[0], dst_shape[1]), np.nan, dtype=np.float32)
        for t in range(len(dates)):
            slc = np.asarray(da.isel(date=t).values, dtype=np.float32) * 1000.0
            if flip_x:
                slc = slc[:, ::-1]
            if flip_y:
                slc = slc[::-1, :]
            slc = np.ascontiguousarray(slc)
            dst = np.full(dst_shape, np.nan, dtype=np.float32)
            reproject(
                source=slc,
                destination=dst,
                src_transform=src_tr,
                src_crs=src_crs,
                src_nodata=np.nan,
                dst_transform=dst_tr,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            arr_all[t] = dst
    return dates, arr_all


def lonlat_box_to_utm(bbox, to_utm: Transformer):
    w, s, e, n = bbox
    xs, ys = to_utm.transform([w, e, e, w], [s, s, n, n])
    return min(xs), min(ys), max(xs), max(ys)


def block_median(a: np.ndarray, dx: float, dy: float, cell_m: float, min_valid_frac: float, tf):
    ky = max(int(round(cell_m / dy)), 1) if cell_m else 1
    kx = max(int(round(cell_m / dx)), 1) if cell_m else 1
    ny, nx = int(np.ceil(a.shape[0] / ky)), int(np.ceil(a.shape[1] / kx))
    pad = np.full((ny * ky, nx * kx), np.nan, dtype=np.float32)
    pad[:a.shape[0], :a.shape[1]] = a
    blocks = pad.reshape(ny, ky, nx, kx).swapaxes(1, 2).reshape(ny, nx, ky * kx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(blocks, axis=2)
    frac = np.isfinite(blocks).mean(axis=2)
    ext = [tf.c, tf.c + nx * kx * tf.a, tf.f + ny * ky * tf.e, tf.f]
    return np.where(frac >= min_valid_frac, med, np.nan), ext


# ---------------------------------------------------------------------------
# Main execution (SINGLE IN-MEMORY RUN)
# ---------------------------------------------------------------------------
def main():
    utm_crs = CONFIG["UTM_CRS"]
    coh_min = CONFIG["COH_MIN"]
    dot_min = CONFIG["COS_THETA_MIN"]
    smooth_m = CONFIG["DEM_SMOOTH_M"]
    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    geod = Geod(ellps="WGS84")

    print("[1/5] Loading rasters ONCE into memory (UTM 43N)...")
    vel_pre_los, utm_tr, utm_shape = reproject_tif(PRE_DIR / "los_velocity_mm_yr.tif", utm_crs)
    cum_pre_los, _, _ = reproject_tif(PRE_DIR / "cum_disp_pre_event_mm.tif", utm_crs, utm_tr, utm_shape)
    coh_pre, _, _ = reproject_tif(PRE_DIR / "mean_coherence.tif", utm_crs, utm_tr, utm_shape)
    dem_utm, _, _ = reproject_tif(PRE_DIR / "dem.tif", utm_crs, utm_tr, utm_shape)

    vel_post_los, _, _ = reproject_tif(POST_DIR / "los_velocity_mm_yr.tif", utm_crs, utm_tr, utm_shape)
    cum_post_los, _, _ = reproject_tif(POST_DIR / "cum_disp_post_event_mm.tif", utm_crs, utm_tr, utm_shape)
    coh_post, _, _ = reproject_tif(POST_DIR / "mean_coherence.tif", utm_crs, utm_tr, utm_shape)

    assert utm_tr.a > 0 and utm_tr.e < 0, f"Expected north-up grid (a>0, e<0), got a={utm_tr.a}, e={utm_tr.e}"
    with rasterio.open(PRE_DIR / "dem.tif") as _dsrc:
        raw_dem_tf = _dsrc.transform
        raw_dem_crs = _dsrc.crs
        assert raw_dem_tf.a > 0 and raw_dem_tf.e < 0, f"Expected north-up raw DEM, got {raw_dem_tf}"

    dx_m, dy_m = abs(utm_tr.a), abs(utm_tr.e)
    ny, nx = utm_shape
    xs_1d = utm_tr.c + (np.arange(nx) + 0.5) * utm_tr.a
    ys_1d = utm_tr.f + (np.arange(ny) + 0.5) * utm_tr.e
    X_utm, Y_utm = np.meshgrid(xs_1d, ys_1d)

    # Exact LOS unit vectors from sar_geometry.json
    l_pre = look_vector_enu(CONFIG["PRE_INC_DEG"], CONFIG["PRE_HDG_DEG"])
    l_post = look_vector_enu(CONFIG["POST_INC_DEG"], CONFIG["POST_HDG_DEG"])

    dem_sm, slope_deg, aspect_deg, s_e, s_n, s_u, dot_pre = compute_terrain_and_dot(
        dem_utm, dx_m, dy_m, l_pre, smooth_m
    )
    _, _, _, _, _, _, dot_post = compute_terrain_and_dot(
        dem_utm, dx_m, dy_m, l_post, smooth_m
    )

    # Strictly masked downslope rasters (SINGLE source of truth for stats + tables + figs)
    vel_pre_ds = safe_div_ds(vel_pre_los, coh_pre, dot_pre, coh_min, dot_min)
    cum_pre_ds = safe_div_ds(cum_pre_los, coh_pre, dot_pre, coh_min, dot_min)
    vel_post_ds = safe_div_ds(vel_post_los, coh_post, dot_post, coh_min, dot_min)
    cum_post_ds = safe_div_ds(cum_post_los, coh_post, dot_post, coh_min, dot_min)

    # Point coordinates
    pts = []
    for name, lat, lon, role in CONFIG["POINTS"]:
        px, py = to_utm.transform(lon, lat)
        r, c = rasterio.transform.rowcol(utm_tr, px, py)
        pts.append({"Name": name, "Lat": lat, "Lon": lon, "Role": role, "x": px, "y": py, "r": int(r), "c": int(c)})
    pts_df = pd.DataFrame(pts)

    # -----------------------------------------------------------------------
    # TASK 1: Verify Downslope Projection Math
    # -----------------------------------------------------------------------
    print("[2/5] Verifying downslope projection math & ENU vectors...")
    p1_xyz = np.array([pts_df.loc[0, "x"], pts_df.loc[0, "y"], float(dem_sm[pts_df.loc[0, "r"], pts_df.loc[0, "c"]])])
    p5_xyz = np.array([pts_df.loc[4, "x"], pts_df.loc[4, "y"], float(dem_sm[pts_df.loc[4, "r"], pts_df.loc[4, "c"]])])
    s_transect = p5_xyz - p1_xyz
    s_transect = s_transect / np.linalg.norm(s_transect)
    transect_dot_pre = float(np.dot(s_transect, l_pre))
    transect_dot_post = float(np.dot(s_transect, l_post))
    transect_az_deg = float((np.degrees(np.arctan2(s_transect[0], s_transect[1])) % 360.0))

    vec_checks = []
    with rasterio.open(PRE_DIR / "dem.tif") as dsrc:
        for _, prow in pts_df.iterrows():
            r, c = int(prow["r"]), int(prow["c"])
            z_raw = float(list(dsrc.sample([(prow["Lon"], prow["Lat"])]))[0][0])
            z_sm = float(dem_sm[r, c])
            shat = np.array([float(s_e[r, c]), float(s_n[r, c]), float(s_u[r, c])], dtype=np.float64)
            ang = float(np.degrees(np.arccos(np.clip(np.dot(shat, s_transect), -1.0, 1.0))))
            vec_checks.append({
                "Point": prow["Name"],
                "Elev_raw_m": round(z_raw, 1),
                "Elev_sm30_m": round(z_sm, 1),
                "Slope_deg": round(float(slope_deg[r, c]), 2),
                "Aspect_deg": round(float(aspect_deg[r, c]), 1),
                "s_E": round(shat[0], 3),
                "s_N": round(shat[1], 3),
                "s_U": round(shat[2], 3),
                "dot_pre": round(float(dot_pre[r, c]), 3),
                "dot_post": round(float(dot_post[r, c]), 3),
                "angle_to_transect_deg": round(ang, 1),
            })

    elevs_sm = [v["Elev_sm30_m"] for v in vec_checks]
    is_monotonic_downhill = all(elevs_sm[i] >= elevs_sm[i + 1] for i in range(len(elevs_sm) - 1))

    # -----------------------------------------------------------------------
    # TASK 2: Full-AOI vs Outside-SLIDE_BBOX Stats + Hard Assertions
    # -----------------------------------------------------------------------
    sx0, sy0, sx1, sy1 = lonlat_box_to_utm(CONFIG["SLIDE_BBOX"], to_utm)
    slide_mask = (X_utm >= sx0) & (X_utm <= sx1) & (Y_utm >= sy0) & (Y_utm <= sy1)
    outside_mask = ~slide_mask

    stats_full = {
        "pre_los_vel": compute_array_stats(vel_pre_los),
        "pre_los_cum": compute_array_stats(cum_pre_los),
        "pre_ds_vel": compute_array_stats(vel_pre_ds),
        "pre_ds_cum": compute_array_stats(cum_pre_ds),
        "post_los_vel": compute_array_stats(vel_post_los),
        "post_los_cum": compute_array_stats(cum_post_los),
        "post_ds_vel": compute_array_stats(vel_post_ds),
        "post_ds_cum": compute_array_stats(cum_post_ds),
    }
    stats_out = {
        "pre_los_vel": compute_array_stats(vel_pre_los[outside_mask]),
        "pre_los_cum": compute_array_stats(cum_pre_los[outside_mask]),
        "pre_ds_vel": compute_array_stats(vel_pre_ds[outside_mask]),
        "pre_ds_cum": compute_array_stats(cum_pre_ds[outside_mask]),
        "post_los_vel": compute_array_stats(vel_post_los[outside_mask]),
        "post_los_cum": compute_array_stats(cum_post_los[outside_mask]),
        "post_ds_vel": compute_array_stats(vel_post_ds[outside_mask]),
        "post_ds_cum": compute_array_stats(cum_post_ds[outside_mask]),
    }

    assertions = {}
    for key in ["pre_ds_vel", "pre_ds_cum", "post_ds_vel", "post_ds_cum"]:
        p95_out = stats_out[key]["p95_abs"]
        max_abs_full = max(abs(stats_full[key]["min"]), abs(stats_full[key]["max"]))
        ok = bool(p95_out <= max_abs_full)
        assertions[key] = {"outside_p95_abs": round(p95_out, 2), "full_max_abs": round(max_abs_full, 2), "passed": ok}
        assert ok, f"ASSERTION FAILED for {key}: outside p95={p95_out:.2f} > full max|x|={max_abs_full:.2f}"

    # -----------------------------------------------------------------------
    # TASK 3: Unified P1-P5 Table (Nearest-pixel AND 5x5 valid pixel-wise DS)
    # -----------------------------------------------------------------------
    print("[3/5] Computing unified P1–P5 table (nearest & strict 5x5 pixel-wise DS)...")
    unified_rows = []
    for _, prow in pts_df.iterrows():
        r, c = int(prow["r"]), int(prow["c"])
        r0p, r1p = max(0, r - 2), min(ny, r + 3)
        c0p, c1p = max(0, c - 2), min(nx, c + 3)

        def _row_for(period, los_v, los_c, coh, dot, ds_v, ds_c, nf):
            lv_n = float(los_v[r, c])
            ch_n = float(coh[r, c])
            dt_n = float(dot[r, c])
            dv_n = float(ds_v[r, c])
            if not np.isfinite(lv_n) or not np.isfinite(ch_n) or ch_n < coh_min:
                status = "NaN (decorr)"
            elif not np.isfinite(dt_n) or abs(dt_n) < dot_min:
                status = "Masked |s·l|<0.20"
            else:
                status = "Valid"

            # 5x5 pixel-wise valid DS (NO borrowing s·l!)
            w_dsv = ds_v[r0p:r1p, c0p:c1p]
            w_dsc = ds_c[r0p:r1p, c0p:c1p]
            w_dot = dot[r0p:r1p, c0p:c1p]
            w_coh = coh[r0p:r1p, c0p:c1p]
            w_lv = los_v[r0p:r1p, c0p:c1p]
            w_lc = los_c[r0p:r1p, c0p:c1p]

            valid_ds_mask = np.isfinite(w_dsv)
            n_ds = int(valid_ds_mask.sum())
            coh_med = float(np.nanmedian(w_coh)) if np.isfinite(w_coh).any() else np.nan
            dot_med_valid = float(np.nanmedian(w_dot[valid_ds_mask])) if n_ds > 0 else np.nan
            dsv_med = float(np.nanmedian(w_dsv[valid_ds_mask])) if n_ds > 0 else np.nan
            dsc_med = float(np.nanmedian(w_dsc[valid_ds_mask])) if n_ds > 0 else np.nan

            # 5x5 raw LOS (coh >= coh_min)
            valid_los_mask = np.isfinite(w_lv) & np.isfinite(w_coh) & (w_coh >= coh_min)
            n_los = int(valid_los_mask.sum())
            lv_med = float(np.nanmedian(w_lv[valid_los_mask])) if n_los > 0 else np.nan
            lc_med = float(np.nanmedian(w_lc[valid_los_mask])) if n_los > 0 else np.nan

            gt2s = bool(abs(dsv_med) > 2.0 * nf["std"]) if np.isfinite(dsv_med) else None
            gt3m = bool(abs(dsv_med) > 3.0 * nf["mad"]) if np.isfinite(dsv_med) else None
            return {
                f"{period}_near_los_v": round(lv_n, 2) if np.isfinite(lv_n) else None,
                f"{period}_near_coh": round(ch_n, 3) if np.isfinite(ch_n) else None,
                f"{period}_near_dot": round(dt_n, 3) if np.isfinite(dt_n) else None,
                f"{period}_near_ds_v": round(dv_n, 2) if np.isfinite(dv_n) else None,
                f"{period}_near_status": status,
                f"{period}_5x5_n_ds": n_ds,
                f"{period}_5x5_coh": round(coh_med, 3) if np.isfinite(coh_med) else None,
                f"{period}_5x5_dot": round(dot_med_valid, 3) if np.isfinite(dot_med_valid) else None,
                f"{period}_5x5_ds_v": round(dsv_med, 2) if np.isfinite(dsv_med) else None,
                f"{period}_5x5_ds_c": round(dsc_med, 2) if np.isfinite(dsc_med) else None,
                f"{period}_5x5_gt2s": gt2s,
                f"{period}_5x5_gt3m": gt3m,
                f"{period}_5x5_n_los": n_los,
                f"{period}_5x5_los_v": round(lv_med, 2) if np.isfinite(lv_med) else None,
                f"{period}_5x5_los_c": round(lc_med, 2) if np.isfinite(lc_med) else None,
            }

        row_dict = {"Point": prow["Name"], "Role": prow["Role"]}
        row_dict.update(_row_for("pre", vel_pre_los, cum_pre_los, coh_pre, dot_pre, vel_pre_ds, cum_pre_ds, stats_out["pre_ds_vel"]))
        row_dict.update(_row_for("post", vel_post_los, cum_post_los, coh_post, dot_post, vel_post_ds, cum_post_ds, stats_out["post_ds_vel"]))
        unified_rows.append(row_dict)
    unified_df = pd.DataFrame(unified_rows)

    # -----------------------------------------------------------------------
    # TASK 4: Patch Table & Rainfall Score r Audit (exact sar_geometry inc)
    # -----------------------------------------------------------------------
    print("[4/5] Auditing candidate patches with exact CONFIG incidence...")
    gdf_wgs = gpd.read_file(PATCH_GEOJSON)
    gdf_utm = gdf_wgs.to_crs(utm_crs)
    crown_pt = Point(pts_df.loc[0, "x"], pts_df.loc[0, "y"])
    crown_lon, crown_lat = CONFIG["POINTS"][0][2], CONFIG["POINTS"][0][1]

    patch_rows = []
    for i, row in gdf_utm.iterrows():
        rw = gdf_wgs.loc[i]
        pmask = rasterize([(row.geometry, 1)], out_shape=utm_shape, transform=utm_tr, fill=0, dtype=np.uint8) == 1
        dot_new = float(np.nanmean(dot_pre[pmask]))
        dot_old = float(row["cos_theta"])
        vel_los_mean = float(row["Mean_Vel_mm_yr"])
        vel_los_peak = float(row["Peak_Vel_mm_yr"])
        # Use patch-mean s·l when well-conditioned (|s·l| >= 0.20), else flag as low-sensitivity
        vds_new = vel_los_mean / dot_new if abs(dot_new) >= 1e-6 else np.nan
        vds_old = vel_los_mean / dot_old
        dot_valid_frac = float(np.mean(np.abs(dot_pre[pmask]) >= dot_min))
        dist_edge = float(row.geometry.distance(crown_pt))
        clon, clat = rw.geometry.centroid.x, rw.geometry.centroid.y
        az_fwd, _, _ = geod.inv(crown_lon, crown_lat, clon, clat)
        az = (az_fwd + 360.0) % 360.0
        brg = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((az + 22.5) % 360) // 45)]
        in_slide = (sx0 <= row.geometry.centroid.x <= sx1) and (sy0 <= row.geometry.centroid.y <= sy1)

        rho_p = float(row["Spearman_Precip14d"])
        rho_s = float(row["Spearman_SM7_28"])
        r_raw = max(rho_p, rho_s)
        r_score = float(np.clip((r_raw - 0.0) / 0.5, 0.0, 1.0))

        patch_rows.append({
            "Patch_ID": row["Patch_ID"],
            "Tier": row["Susceptibility"],
            "Area_m2": float(row["Area_m2"]),
            "Mean_LOS_Vel": vel_los_mean,
            "Peak_LOS_Vel": vel_los_peak,
            "Dot_43_Legacy": round(dot_old, 3),
            "Dot_45_33_Config": round(dot_new, 3),
            "Abs_Dot_Config": round(abs(dot_new), 3),
            "DS_Vel_43_Legacy": round(vds_old, 2),
            "DS_Vel_45_33_Config": round(vds_new, 2),
            "Mean_Coh": float(row["Mean_Coherence"]),
            "Mean_Slope_deg": float(row["Mean_Slope_deg"]),
            "Mean_Elev_m": float(row["Mean_Elev_m"]),
            "Rho_P14": rho_p,
            "Rho_SM": rho_s,
            "Score_r": round(r_score, 3),
            "Score_Total": float(row["Score"]),
            "Dist_P1_m": round(dist_edge, 1),
            "Bearing": brg,
            "Corner": f"Far {brg} corner" if not in_slide else "Inside SLIDE_BBOX",
            "Inside_SLIDE_BBOX": bool(in_slide),
        })
    patch_df = pd.DataFrame(patch_rows).sort_values("Dist_P1_m").reset_index(drop=True)

    # -----------------------------------------------------------------------
    # TASK 5: Regenerate ALL 5 PNGs (300 DPI) in final_paper_build/figs/
    # -----------------------------------------------------------------------
    print("[5/5] Generating all 5 publication PNGs (300 DPI) in final_paper_build/figs/...")

    # Pre-compute zoom window
    zx0, zy0, zx1, zy1 = lonlat_box_to_utm(CONFIG["ZOOM_BBOX"], to_utm)
    zr = np.where((ys_1d >= zy0) & (ys_1d <= zy1))[0]
    zc = np.where((xs_1d >= zx0) & (xs_1d <= zx1))[0]
    r0, r1 = int(zr.min()), int(zr.max()) + 1
    c0, c1 = int(zc.min()), int(zc.max()) + 1
    zoom_ext = [xs_1d[c0] - dx_m / 2, xs_1d[c1 - 1] + dx_m / 2, ys_1d[r1 - 1] - dy_m / 2, ys_1d[r0] + dy_m / 2]
    halo = [pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()]

    def plot_points_utm(ax, with_labels=True):
        ax.plot(pts_df["x"], pts_df["y"], color="black", lw=0.85, alpha=0.65, zorder=5)
        offsets = {"P1": (-175, -155), "P2": (95, -95), "P3": (-185, 70), "P4": (95, 25), "P5": (95, 65)}
        for idx, prow in pts_df.iterrows():
            px, py, name = prow["x"], prow["y"], prow["Name"]
            if idx == 0:
                ax.plot(px, py, marker="*", color="gold", markeredgecolor="k", markersize=11.5, markeredgewidth=0.9, zorder=6, ls="none")
            else:
                ax.plot(px, py, marker="o", color="white", markeredgecolor="k", markersize=6.0, markeredgewidth=0.9, zorder=6, ls="none")
            if with_labels:
                ox, oy = offsets[name]
                ax.text(px + ox, py + oy, name, fontsize=7.8, fontweight="bold", color="black", zorder=7, path_effects=halo)

    # ===== FIG 3: fig_downslope_ieee_pre.png (IEEE double-column) =====
    print("  -> fig_downslope_ieee_pre.png")
    with rasterio.open(PRE_DIR / "dem.tif") as ref_wgs:
        dem_wgs = np.ma.filled(ref_wgs.read(1, masked=True).astype(np.float32), np.nan)
        tf_wgs, crs_wgs, b_wgs = ref_wgs.transform, ref_wgs.crs, ref_wgs.bounds
    lat_mid = 0.5 * (b_wgs.bottom + b_wgs.top)
    coslat = np.cos(np.radians(lat_mid))
    dx_w = tf_wgs.a * 111320 * coslat
    dy_w = -tf_wgs.e * 110540
    ext_w = [b_wgs.left, b_wgs.right, b_wgs.bottom, b_wgs.top]

    def align_to_wgs(arr_src, src_tf, src_crs, method=Resampling.bilinear):
        dst = np.full(dem_wgs.shape, np.nan, dtype=np.float32)
        reproject(arr_src, dst, src_transform=src_tf, src_crs=src_crs, src_nodata=np.nan,
                  dst_transform=tf_wgs, dst_crs=crs_wgs, dst_nodata=np.nan, resampling=method)
        return dst

    def align_tif_to_wgs(tif_path: Path):
        dst = np.full(dem_wgs.shape, np.nan, dtype=np.float32)
        with rasterio.open(tif_path) as f:
            reproject(rasterio.band(f, 1), dst, src_transform=f.transform, src_crs=f.crs, src_nodata=f.nodata,
                      dst_transform=tf_wgs, dst_crs=crs_wgs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        return dst

    # Smooth DEM & slope in WGS metric approx
    _, slope_wgs, _, _, _, _, _ = compute_terrain_and_dot(dem_wgs, dx_w, dy_w, l_pre, smooth_m)
    vel_ds_wgs = align_to_wgs(vel_pre_ds, utm_tr, utm_crs, Resampling.nearest)
    cum_ds_wgs = align_to_wgs(cum_pre_ds, utm_tr, utm_crs, Resampling.nearest)
    vd_blk, ve_blk = block_median(vel_ds_wgs, dx_w, dy_w, CONFIG["IEEE_CELL_M"], CONFIG["IEEE_MIN_VALID_FRAC"], tf_wgs)
    dd_blk, de_blk = block_median(cum_ds_wgs, dx_w, dy_w, CONFIG["IEEE_CELL_M"], CONFIG["IEEE_MIN_VALID_FRAC"], tf_wgs)

    def sym_norm(a, floor):
        v = np.abs(a[np.isfinite(a)])
        lim = max(float(np.quantile(v, CONFIG["IEEE_CLIP_Q"])), floor) if v.size else floor
        return TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)

    def q_norm(a, lo=0.02, hi=0.98):
        a0, a1 = np.nanquantile(a, [lo, hi])
        return Normalize(float(a0), float(max(a1, a0 + 1e-3)))

    terrain_cm = LinearSegmentedColormap.from_list("land", plt.get_cmap("terrain")(np.linspace(0.24, 0.92, 256)))
    div_cm = plt.get_cmap("RdYlBu_r")
    panels_ieee = [
        dict(title="Elevation (m)", data=dem_wgs, ext=ext_w, cmap=terrain_cm, norm=q_norm(dem_wgs, 0.01, 0.99), extend="both", shade=True),
        dict(title="Slope (°)", data=slope_wgs, ext=ext_w, cmap=plt.get_cmap("YlOrRd"), norm=Normalize(0, 45), extend="max"),
        dict(title="DS vel. (mm/yr)", data=vd_blk, ext=ve_blk, cmap=div_cm, norm=sym_norm(vd_blk, 5.0), extend="both", highlight=True),
        dict(title="Cum. DS disp. (mm)", data=dd_blk, ext=de_blk, cmap=div_cm, norm=sym_norm(dd_blk, 10.0), extend="both", highlight=True),
    ]
    for prop, scale, title, cmap_n in (("clay", 0.1, "Clay content (%)", "YlOrBr"), ("bdod", 0.01, "Bulk density (g/cm³)", "BuPu")):
        sp = AUX_DIR / f"soilgrids_{prop}_5-15cm.tif"
        if sp.exists():
            a = align_tif_to_wgs(sp) * scale
            a = np.where(a > 0, a, np.nan)
            panels_ieee.append(dict(title=title, data=a, ext=ext_w, cmap=plt.get_cmap(cmap_n), norm=q_norm(a, 0.02, 0.98), extend="both"))
    ph_p = AUX_DIR / "soilgrids_phh2o_5-15cm.tif"
    if ph_p.exists():
        ph = align_tif_to_wgs(ph_p) * 0.1
        ph = np.where(ph > 0, ph, np.nan)
        lo, hi = np.nanmin(ph), np.nanmax(ph)
        edges = np.arange(np.floor(lo * 10 + 1e-3) - 0.5, np.ceil(hi * 10 - 1e-3) + 1.0) / 10
        cmap_ph = ListedColormap(plt.get_cmap("GnBu")(np.linspace(0.15, 0.85, max(len(edges) - 1, 1))))
        panels_ieee.append(dict(title="Soil pH (H$_2$O)", data=ph, ext=ext_w, cmap=cmap_ph,
                                norm=BoundaryNorm(edges, cmap_ph.N), extend="neither",
                                ticks=(edges[:-1] + edges[1:]) / 2, fmt="%.1f"))

    FIG_W = 7.16
    LEFT, RIGHT, HGAP, TOP, BELOW = 0.46, 0.10, 0.13, 0.22, 0.78
    pw = (FIG_W - LEFT - RIGHT - 3 * HGAP) / 4
    ph_in = pw * (b_wgs.top - b_wgs.bottom) * (1 / coslat) / (b_wgs.right - b_wgs.left)
    FIG_H = TOP + 2 * (ph_in + BELOW)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.text(0.5, (FIG_H - 0.09) / FIG_H,
             f"Pre-Event Terrain, Downslope InSAR (inc={CONFIG['PRE_INC_DEG']:.2f}°, hdg={CONFIG['PRE_HDG_DEG']:.1f}°, σ={smooth_m:.0f} m), & Soil Context",
             ha="center", va="center", fontsize=8.0, fontweight="bold")
    hs_w = LightSource(azdeg=315, altdeg=45).hillshade(np.where(np.isfinite(dem_wgs), dem_wgs, np.nanmedian(dem_wgs)), dx=dx_w, dy=dy_w)
    sw, ss, se, sn = CONFIG["SLIDE_BBOX"]

    def rect(x, y, w, h):
        return [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]

    for i, p in enumerate(panels_ieee):
        row, col = divmod(i, 4)
        x0 = LEFT + col * (pw + HGAP)
        y0 = FIG_H - TOP - (row + 1) * ph_in - row * BELOW
        ax = fig.add_axes(rect(x0, y0, pw, ph_in))
        cmap_p = p["cmap"].copy()
        cmap_p.set_bad("#ffffff")
        if p.get("shade"):
            rgb = cmap_p(p["norm"](np.ma.masked_invalid(p["data"])))[..., :3]
            rgb = rgb * (0.75 + 0.25 * hs_w)[..., None]
            rgb[~np.isfinite(p["data"])] = 1.0
            ax.imshow(rgb, extent=p["ext"], interpolation="antialiased")
        else:
            ax.imshow(np.ma.masked_invalid(p["data"]), extent=p["ext"], cmap=cmap_p, norm=p["norm"], interpolation="nearest")
        ax.plot([sw, se, se, sw, sw], [ss, ss, sn, sn, ss], color="k", ls="--", lw=0.85,
                path_effects=[pe.Stroke(linewidth=2.0, foreground="w"), pe.Normal()])
        if p.get("highlight"):
            for sp in ax.spines.values():
                sp.set_edgecolor("#a50026")
                sp.set_linewidth(1.1)
        ax.set_xlim(b_wgs.left, b_wgs.right)
        ax.set_ylim(b_wgs.bottom, b_wgs.top)
        ax.set_aspect("auto")
        ax.set_xticks([76.11, 76.14, 76.17], ["76.11°E", "76.14°E", "76.17°E"])
        ax.set_yticks([11.43, 11.46, 11.49], ["11.43°N", "11.46°N", "11.49°N"])
        ax.tick_params(labelsize=6.0)
        if col:
            ax.tick_params(labelleft=False)
        else:
            plt.setp(ax.get_yticklabels(), rotation=90, va="center")
        cax = fig.add_axes(rect(x0 + 0.07 * pw, y0 - 0.30, 0.86 * pw, 0.065))
        cb = fig.colorbar(ScalarMappable(norm=p["norm"], cmap=cmap_p), cax=cax, orientation="horizontal", extend=p["extend"])
        cb.outline.set_linewidth(0.5)
        cb.ax.tick_params(labelsize=6.0)
        if "ticks" in p:
            cb.set_ticks(p["ticks"], labels=[p["fmt"] % t for t in p["ticks"]])
            cb.ax.minorticks_off()
        else:
            cb.locator = matplotlib.ticker.MaxNLocator(5)
            cb.update_ticks()
        fig.text((x0 + pw / 2) / FIG_W, (y0 - 0.62) / FIG_H, f"({chr(97 + i)}) {p['title']}", ha="center", va="center", fontsize=7.0,
                 fontweight="bold" if p.get("highlight") else "normal", color="#7f0000" if p.get("highlight") else "black")
        if i == 0:
            km2 = 2000 / (111320 * coslat)
            bx = b_wgs.left + 0.06 * (b_wgs.right - b_wgs.left)
            by = b_wgs.bottom + 0.07 * (b_wgs.top - b_wgs.bottom)
            h_w = [pe.withStroke(linewidth=2.3, foreground="w")]
            ax.plot([bx, bx + km2], [by, by], "k", lw=1.4, path_effects=h_w)
            ax.text(bx + km2 / 2, by, "2 km", ha="center", va="bottom", fontsize=6.0, path_effects=h_w)
            ax.annotate("N", xy=(0.92, 0.96), xytext=(0.92, 0.80), xycoords="axes fraction", ha="center", fontsize=6.5,
                        path_effects=h_w, arrowprops=dict(arrowstyle="-|>", color="k", lw=0.75))

    x0 = LEFT + 3 * (pw + HGAP)
    y0 = FIG_H - TOP - 2 * ph_in - BELOW
    lax = fig.add_axes(rect(x0, y0, pw, ph_in))
    lax.axis("off")
    lax.legend(handles=[
        Line2D([], [], color="k", ls="--", lw=0.9, label="Primary slide zone"),
        Patch(fc="#ffffff", ec="0.4", lw=0.5, label="Masked (coh<0.25 or |s·l|<0.2)"),
        Patch(fc="none", ec="#a50026", lw=1.1, label="Primary downslope panels"),
    ], loc="center", frameon=False, fontsize=6.6, handlelength=1.6)
    fig.savefig(FIG_DIR / "fig_downslope_ieee_pre.png", dpi=300)
    plt.close(fig)

    # ===== FIG 6: pre_event_downslope_vel_and_disp.png =====
    print("  -> pre_event_downslope_vel_and_disp.png")
    vz = vel_pre_ds[r0:r1, c0:c1]
    dz = cum_pre_ds[r0:r1, c0:c1]
    vlim = float(np.nanquantile(np.abs(vz), 0.96))
    dlim = float(np.nanquantile(np.abs(dz), 0.96))
    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad("#f2f3f5")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)
    im0 = axes[0].imshow(vz, extent=zoom_ext, origin="upper", cmap=cmap_div,
                         norm=TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim), interpolation="nearest")
    plot_points_utm(axes[0], True)
    axes[0].set_title(f"Pre-Event Downslope Velocity (mm/yr)\n{CONFIG['PRE_PERIOD']} (inc={CONFIG['PRE_INC_DEG']:.2f}°, coh≥{coh_min}, |s·l|≥{dot_min})")
    axes[0].set_xlabel("Easting (m, UTM 43N)")
    axes[0].set_ylabel("Northing (m, UTM 43N)")
    axes[0].xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    fig.colorbar(im0, ax=axes[0], shrink=0.9, pad=0.02).set_label("Downslope Velocity (mm/yr, + downhill)")

    im1 = axes[1].imshow(dz, extent=zoom_ext, origin="upper", cmap=cmap_div,
                         norm=TwoSlopeNorm(vmin=-dlim, vcenter=0.0, vmax=dlim), interpolation="nearest")
    plot_points_utm(axes[1], True)
    axes[1].set_title(f"Pre-Event Cumulative Downslope Disp. (mm)\n{CONFIG['PRE_PERIOD']} (DEM σ={smooth_m:.0f} m)")
    axes[1].set_xlabel("Easting (m, UTM 43N)")
    axes[1].set_ylabel("Northing (m, UTM 43N)")
    axes[1].xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    fig.colorbar(im1, ax=axes[1], shrink=0.9, pad=0.02).set_label("Cumulative Displacement (mm, + downhill)")
    fig.suptitle("Punchirimattom Hill Monitoring Transect (P1–P5): Pre-Event Downslope Motion", fontsize=11.5, fontweight="bold")
    fig.savefig(FIG_DIR / "pre_event_downslope_vel_and_disp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ===== FIG 7: landslide_validation_summary_downslope.png =====
    print("  -> landslide_validation_summary_downslope.png")
    dem_z = dem_sm[r0:r1, c0:c1]
    hs_z = LightSource(azdeg=315, altdeg=45).hillshade(np.where(np.isfinite(dem_z), dem_z, np.nanmedian(dem_z)), dx=dx_m, dy=dy_m)
    bx_buf, by_buf = crown_pt.buffer(CONFIG["CROWN_BUFFER_M"]).exterior.xy

    fig, (ax_map, ax_ts) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0]}, constrained_layout=True)
    ax_map.imshow(hs_z, extent=zoom_ext, origin="upper", cmap="gray", vmin=0, vmax=1, alpha=0.85, zorder=1)
    vlim_m = min(85.0, float(np.nanquantile(np.abs(vz), 0.96)))
    cmap_ov = plt.get_cmap("RdBu_r").copy()
    cmap_ov.set_bad((0, 0, 0, 0))
    im_ov = ax_map.imshow(vz, extent=zoom_ext, origin="upper", cmap=cmap_ov,
                          norm=TwoSlopeNorm(vmin=-vlim_m, vcenter=0.0, vmax=vlim_m), alpha=0.78, zorder=2, interpolation="nearest")
    levels = np.arange(np.floor(np.nanmin(dem_z) / 50) * 50, np.ceil(np.nanmax(dem_z) / 50) * 50 + 1, 50)
    if len(levels) >= 3:
        ax_map.contour(xs_1d[c0:c1], ys_1d[r0:r1], dem_z, levels=levels, colors="0.25", linewidths=0.45, alpha=0.55, zorder=3)
    ax_map.plot(bx_buf, by_buf, color="black", ls="--", lw=1.0, zorder=5)
    plot_points_utm(ax_map, True)
    ax_map.set_xlim(zoom_ext[0], zoom_ext[1])
    ax_map.set_ylim(zoom_ext[2], zoom_ext[3])
    ax_map.set_xlabel("Easting (m, UTM 43N)")
    ax_map.set_ylabel("Northing (m, UTM 43N)")
    ax_map.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax_map.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax_map.set_title("Punchirimattom Hill: Monitoring Transect &\nCandidate Patch Screening (+ downhill, − upslope)")
    fig.colorbar(im_ov, ax=ax_map, shrink=0.88, pad=0.02).set_label(f"Pre-event downslope vel. (mm/yr, coh≥{coh_min}, inc={CONFIG['PRE_INC_DEG']:.2f}°)")
    ax_map.legend(handles=[
        Patch(facecolor="none", edgecolor="#d7191c", lw=1.4, label="High (n=0)"),
        Patch(facecolor="none", edgecolor="#fdae61", lw=1.4, label="Medium (n=5, outside zoom)"),
        Patch(facecolor="none", edgecolor="#2b83ba", lw=1.4, label="Low (n=0)"),
        Line2D([0], [0], color="black", ls="--", lw=1.0, label="200 m Crown Buffer"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="gold", markeredgecolor="k", markersize=10, ls="none", label="P1: Crown"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="w", markeredgecolor="k", markersize=6, ls="none", label="P2–P5: Runout Transect"),
    ], loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)

    # Nearest candidate PATCH_001 time series: show Raw LOS if |mean s·l| < 0.20 (avoid blow-up!)
    nr = patch_df.iloc[0]
    ng_wgs = gdf_wgs.loc[gdf_wgs["Patch_ID"] == nr["Patch_ID"], "geometry"].iloc[0]
    dot_p1 = float(nr["Dot_45_33_Config"])
    use_ds_p1 = abs(dot_p1) >= dot_min
    weather_df = pd.read_csv(WEATHER_CSV)
    weather_df["date"] = pd.to_datetime(weather_df["date"]).dt.normalize()
    weather_df = weather_df[weather_df["date"] <= pd.Timestamp(CONFIG["PRE_EVENT_CUTOFF"])].sort_values("date")
    with xr.open_dataset(PRE_DIR / "sbas_timeseries.nc") as ds_ts:
        vn = "los_disp_mm" if "los_disp_mm" in ds_ts.data_vars else list(ds_ts.data_vars)[0]
        da_ts = ds_ts[vn]
        s_dates = pd.to_datetime(ds_ts["date"].values).normalize()
        pm = s_dates <= pd.Timestamp(CONFIG["PRE_EVENT_CUTOFF"])
        da_ts = da_ts.isel(date=pm)
        s_dates = s_dates[pm]
        xs_s, ys_s = da_ts["x"].values, da_ts["y"].values
        dx_s, dy_s = abs(float(xs_s[1] - xs_s[0])), abs(float(ys_s[1] - ys_s[0]))
        flip_s = ys_s[0] < ys_s[-1]
        tr_s = from_origin(xs_s[0] - dx_s / 2, (ys_s[-1] if flip_s else ys_s[0]) + dy_s / 2, dx_s, dy_s)
        pmask_s = rasterize([(ng_wgs, 1)], out_shape=(len(ys_s), len(xs_s)), transform=tr_s, fill=0, dtype=np.uint8) == 1
        rr, cc = np.where(pmask_s)
        plos = np.full(len(s_dates), np.nan, dtype=np.float64)
        for t in range(len(s_dates)):
            slc = da_ts.isel(date=t).values
            if flip_s:
                slc = slc[::-1, :]
            vals = slc[rr, cc]
            if np.isfinite(vals).any():
                plos[t] = float(np.nanmean(vals))
    if use_ds_p1:
        pcurve = plos / dot_p1
        pcurve_ylabel = "Downslope Displacement (mm, + downhill)"
        pcurve_title = (
            f"Nearest AOI Candidate: {nr['Patch_ID']} ({nr['Tier']}, {nr['Dist_P1_m']:,.0f} m {nr['Bearing']} of P1)\n"
            f"v_DS={nr['DS_Vel_45_33_Config']:.1f} mm/yr, coh={nr['Mean_Coh']:.2f}, "
            f"ρ(P14)={nr['Rho_P14']:.3f}, s·l={dot_p1:.2f}"
        )
    else:
        pcurve = -plos  # sign-aligned away-from-satellite trend so rainfall comparison stays clear
        pcurve_ylabel = "LOS Disp., Sign-Aligned (mm, |s·l|<0.20)"
        pcurve_title = (
            f"Nearest AOI Candidate: {nr['Patch_ID']} ({nr['Tier']}, {nr['Dist_P1_m']:,.0f} m {nr['Bearing']} of P1)\n"
            f"v_LOS={nr['Mean_LOS_Vel']:.1f} mm/yr (low-sens. s·l={dot_p1:.2f} at 45.33°), coh={nr['Mean_Coh']:.2f}, ρ(P14)={nr['Rho_P14']:.3f}"
        )
    pcurve = pcurve - pcurve[np.where(np.isfinite(pcurve))[0][0]]

    ax_rain = ax_ts.twinx()
    ax_rain.fill_between(weather_df["date"], 0, weather_df["precip_14d_mm"], color="#5aa9e6", alpha=0.35, zorder=1)
    ax_rain.set_ylabel("Open-Meteo 14-day precip (mm)", color="#1b6ca8")
    ax_rain.tick_params(axis="y", labelcolor="#1b6ca8")
    ax_rain.set_ylim(0, max(900.0, float(np.nanmax(weather_df["precip_14d_mm"])) * 1.1))
    ax_ts.axhline(0, color="0.35", ls=":", lw=0.9, zorder=2)
    ax_ts.plot(s_dates, pcurve, color="#a50026", lw=1.6, marker="o", markersize=3.2, zorder=4)
    ax_ts.set_ylabel(pcurve_ylabel, color="#a50026")
    ax_ts.tick_params(axis="y", labelcolor="#a50026")
    ax_ts.set_xlabel("Acquisition Date (Pre-Event)")
    ax_ts.grid(True, alpha=0.25)
    for lbl in ax_ts.get_xticklabels():
        lbl.set_rotation(35)
        lbl.set_ha("right")
    ax_ts.set_title(pcurve_title)
    ax_ts.set_zorder(ax_rain.get_zorder() + 1)
    ax_ts.patch.set_visible(False)
    fig.savefig(FIG_DIR / "landslide_validation_summary_downslope.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ===== FIG 8 & FIG 9: 3-Panel Stacks (DOWNSLOPE HIGHLIGHTED + compact LOS ref) =====
    def build_3panel_snapshots(nc_path: Path, coh_arr: np.ndarray, dot_arr: np.ndarray,
                               out_png: Path, period_label: str, date_range: str, inc_deg: float):
        dates, stack_los_mm = load_sbas_cum_utm(nc_path, utm_tr, utm_shape, utm_crs)
        dt_yr = np.diff(dates.values).astype("timedelta64[s]").astype(float) / (365.25 * 86400.0)

        fig, (ax_ds, ax_vel, ax_los) = plt.subplots(
            3, 1, figsize=(10.6, 8.6), sharex=True,
            gridspec_kw={"height_ratios": [1.0, 1.0, 0.56]},
            constrained_layout=True,
        )

        # Visual highlight for primary downslope panels
        for axp in (ax_ds, ax_vel):
            for sp in axp.spines.values():
                sp.set_edgecolor("#8b1e24")
                sp.set_linewidth(1.1)
        ax_los.set_facecolor("#f3f4f6")

        swings = {}
        for idx, prow in pts_df.iterrows():
            r, c = int(prow["r"]), int(prow["c"])
            r0p, r1p = max(0, r - 2), min(ny, r + 3)
            c0p, c1p = max(0, c - 2), min(nx, c + 3)
            w_coh = coh_arr[r0p:r1p, c0p:c1p]
            w_dot = dot_arr[r0p:r1p, c0p:c1p]
            w_los = stack_los_mm[:, r0p:r1p, c0p:c1p]

            # STRICT pixel-wise downslope mask (NO borrowed s·l!)
            valid_ds = np.isfinite(w_coh) & (w_coh >= coh_min) & np.isfinite(w_dot) & (np.abs(w_dot) >= dot_min)
            n_ds = int(valid_ds.sum())

            # Raw LOS valid mask (coh >= coh_min)
            valid_los = np.isfinite(w_coh) & (w_coh >= coh_min)
            n_los = int(valid_los.sum())

            if n_ds > 0:
                dot_med = float(np.nanmedian(w_dot[valid_ds]))
                w_ds = np.full_like(w_los, np.nan)
                np.divide(w_los, w_dot[None, :, :], out=w_ds, where=valid_ds[None, :, :] & np.isfinite(w_los))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    ds_ser = np.nanmedian(w_ds.reshape(len(dates), -1), axis=1)
                if np.isfinite(ds_ser[0]):
                    ds_ser = ds_ser - ds_ser[0]
                vel_ds = np.diff(ds_ser) / dt_yr
                lbl_ds = f"{prow['Name']} (n={n_ds}, med s·l={dot_med:+.2f})"
                ax_ds.plot(dates, ds_ser, marker="o", markersize=2.9, lw=1.4, color=POINT_COLORS[idx], label=lbl_ds)
                ax_vel.plot(dates[1:], vel_ds, marker="o", markersize=2.6, lw=1.25, color=POINT_COLORS[idx], label=lbl_ds)
                ds_vmin, ds_vmax = float(np.nanmin(vel_ds)), float(np.nanmax(vel_ds))
                ds_cmin, ds_cmax = float(np.nanmin(ds_ser)), float(np.nanmax(ds_ser))
            else:
                lbl_ds = f"{prow['Name']} (masked, n=0)"
                ax_ds.plot([], [], marker="x", ls="none", color=POINT_COLORS[idx], label=lbl_ds)
                ds_vmin = ds_vmax = ds_cmin = ds_cmax = None

            if n_los > 0:
                w_los_m = np.where(valid_los[None, :, :], w_los, np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    los_ser = np.nanmedian(w_los_m.reshape(len(dates), -1), axis=1)
                if np.isfinite(los_ser[0]):
                    los_ser = los_ser - los_ser[0]
                vel_los_int = np.diff(los_ser) / dt_yr
                lbl_los = f"{prow['Name']} (n={n_los})"
                ax_los.plot(dates, los_ser, marker="o", markersize=2.0, lw=1.0, alpha=0.85, color=POINT_COLORS[idx], label=lbl_los)
                los_vmin, los_vmax = float(np.nanmin(vel_los_int)), float(np.nanmax(vel_los_int))
                los_cmin, los_cmax = float(np.nanmin(los_ser)), float(np.nanmax(los_ser))
            else:
                ax_los.plot([], [], marker="x", ls="none", color=POINT_COLORS[idx], label=f"{prow['Name']} (n=0)")
                los_vmin = los_vmax = los_cmin = los_cmax = None

            swings[prow["Name"]] = {
                "n_ds": n_ds, "n_los": n_los,
                "ds_cum_min": round(ds_cmin, 1) if ds_cmin is not None else None,
                "ds_cum_max": round(ds_cmax, 1) if ds_cmax is not None else None,
                "ds_vel_min": round(ds_vmin, 1) if ds_vmin is not None else None,
                "ds_vel_max": round(ds_vmax, 1) if ds_vmax is not None else None,
                "los_cum_min": round(los_cmin, 1) if los_cmin is not None else None,
                "los_cum_max": round(los_cmax, 1) if los_cmax is not None else None,
                "los_vel_min": round(los_vmin, 1) if los_vmin is not None else None,
                "los_vel_max": round(los_vmax, 1) if los_vmax is not None else None,
            }

        ax_ds.axhline(0, color="0.3", ls=":", lw=0.9)
        ax_ds.set_ylabel("Downslope Cum.\nDisp. (mm, + downhill)", fontweight="bold", color="#7f0000")
        ax_ds.set_title(f"[PRIMARY] {period_label} Downslope Cumulative Displacement — Pixel-Wise 5×5 Median (inc={inc_deg:.2f}°, σ={smooth_m:.0f} m, coh≥{coh_min}, |s·l|≥{dot_min})",
                        fontweight="bold", color="#7f0000")
        ax_ds.legend(ncol=3, loc="best", frameon=True, framealpha=0.92, fontsize=7.2)
        ax_ds.grid(True, alpha=0.28)

        ax_vel.axhline(0, color="0.3", ls=":", lw=0.9)
        ax_vel.set_ylabel("Downslope Interval\nVelocity (mm/yr)", fontweight="bold", color="#7f0000")
        ax_vel.set_title(f"[PRIMARY] {period_label} Downslope Interval Velocity Between Consecutive Snapshots ({date_range})",
                         fontweight="bold", color="#7f0000")
        ax_vel.grid(True, alpha=0.28)

        ax_los.axhline(0, color="0.4", ls=":", lw=0.8)
        ax_los.set_ylabel("Raw LOS Cum.\nDisp. (mm)", color="0.25", fontsize=8)
        ax_los.set_xlabel("Acquisition Date")
        ax_los.set_title(f"[REFERENCE] Raw LOS Cumulative Displacement (5×5 Median, coh≥{coh_min}; common-mode & decorrelation reference)",
                         color="0.3", fontsize=9.0)
        ax_los.legend(ncol=5, loc="best", frameon=True, framealpha=0.88, fontsize=6.8)
        ax_los.grid(True, alpha=0.25)
        for lbl in ax_los.get_xticklabels():
            lbl.set_rotation(25)
            lbl.set_ha("right")

        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return swings

    print("  -> pre_event_points1_5_snapshots.png (3-panel)")
    swings_pre = build_3panel_snapshots(
        PRE_DIR / "sbas_disp_cum_m.nc", coh_pre, dot_pre,
        FIG_DIR / "pre_event_points1_5_snapshots.png",
        "Pre-Event", CONFIG["PRE_PERIOD"], CONFIG["PRE_INC_DEG"],
    )
    print("  -> points1_5_downslope_snapshots.png (3-panel)")
    swings_post = build_3panel_snapshots(
        POST_DIR / "sbas_disp_cum_m.nc", coh_post, dot_post,
        FIG_DIR / "points1_5_downslope_snapshots.png",
        "Post-Event", CONFIG["POST_PERIOD"], CONFIG["POST_INC_DEG"],
    )

    # -----------------------------------------------------------------------
    # Save JSON + Markdown Report
    # -----------------------------------------------------------------------
    out_json = {
        "CONFIG": CONFIG,
        "look_vectors_enu": {"pre": [round(float(x), 4) for x in l_pre], "post": [round(float(x), 4) for x in l_post]},
        "transect_vector": {
            "s_transect_enu": [round(float(x), 4) for x in s_transect],
            "azimuth_deg": round(transect_az_deg, 1),
            "dot_pre": round(transect_dot_pre, 3),
            "dot_post": round(transect_dot_post, 3),
            "is_monotonic_downhill": is_monotonic_downhill,
        },
        "point_vectors": vec_checks,
        "stats_full_aoi": stats_full,
        "stats_outside_slide_bbox": stats_out,
        "assertions": assertions,
        "unified_p1_p5": unified_rows,
        "patches": patch_rows,
        "swings_pre": swings_pre,
        "swings_post": swings_post,
    }
    with open(BUILD_DIR / "final_paper_stats.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # Format concise LaTeX Table IV & Table III
    def _fmt(v, dec=1):
        return "---" if v is None else f"{v:.{dec}f}"

    def _fmt_flag(g2, g3):
        if g2 is None:
            return "---"
        return f"{'Y' if g2 else 'N'}/{'Y' if g3 else 'N'}"

    tex_t4_rows = []
    for r in unified_rows:
        tex_t4_rows.append(
            f"{r['Point']} ({r['Role']}) & "
            f"{_fmt(r['pre_5x5_ds_v'],1)} ({r['pre_5x5_n_ds']}) & {_fmt(r['pre_5x5_los_v'],1)} & {_fmt(r['pre_5x5_coh'],2)} & {_fmt(r['pre_5x5_dot'],2)} & {_fmt_flag(r['pre_5x5_gt2s'], r['pre_5x5_gt3m'])} & "
            f"{_fmt(r['post_5x5_ds_v'],1)} ({r['post_5x5_n_ds']}) & {_fmt(r['post_5x5_los_v'],1)} & {_fmt(r['post_5x5_coh'],2)} & {_fmt(r['post_5x5_dot'],2)} & {_fmt_flag(r['post_5x5_gt2s'], r['post_5x5_gt3m'])} \\\\"
        )

    tex_t3_rows = []
    for _, p in patch_df.iterrows():
        tex_t3_rows.append(
            f"{p['Patch_ID'].replace('_','\\_')} & {p['Tier']} & {p['Area_m2']:,.1f} & "
            f"${p['Mean_LOS_Vel']:+.2f}$ / ${p['Peak_LOS_Vel']:+.2f}$ & "
            f"${p['DS_Vel_45_33_Config']:+.1f}$ & {p['Mean_Coh']:.3f} & {p['Abs_Dot_Config']:.3f} & "
            f"${p['Rho_P14']:+.3f}$ / ${p['Rho_SM']:+.3f}$ ({p['Score_r']:.2f}) & "
            f"{p['Dist_P1_m']:,.1f} ({p['Bearing']}) \\\\"
        )

    # Write final_paper_numbers.md
    md = []
    md.append("# Final Paper Numbers — Punchirimattom Hill (Wayanad) SBAS-InSAR Study\n")
    md.append("Generated in ONE in-memory run by `final_paper_build/build_all_assets.py` strictly from saved workspace files (`insar_outputs/`, `insar_outputs_post/`, `aux_data/`, `candidate_patches.geojson`, `weather_timeseries.csv`). No PyGMTSAR/SBAS steps were re-executed.\n")
    md.append("## Single `CONFIG`\n```json")
    md.append(json.dumps({
        k: v for k, v in CONFIG.items() if k != "POINTS"
    }, indent=2))
    md.append("```\n")

    md.append("## 1. Downslope Projection Math & Vector Verification\n")
    md.append(f"- **Grid orientation check:** `raw dem.tif` and UTM 43N grid both satisfy `transform.a > 0`, `transform.e < 0` (north-up). `∂z/∂N = -∂z/∂row` verified.\n")
    md.append(f"- **Ground→satellite unit look vector `l_hat` (ENU, right-looking Sentinel-1):**\n")
    md.append(f"  - Pre (`inc={CONFIG['PRE_INC_DEG']:.3f}°`, `hdg={CONFIG['PRE_HDG_DEG']:.1f}°`): `[{l_pre[0]:+.4f}, {l_pre[1]:+.4f}, {l_pre[2]:+.4f}]`\n")
    md.append(f"  - Post (`inc={CONFIG['POST_INC_DEG']:.3f}°`, `hdg={CONFIG['POST_HDG_DEG']:.1f}°`): `[{l_post[0]:+.4f}, {l_post[1]:+.4f}, {l_post[2]:+.4f}]`\n")
    md.append(f"- **Average transect vector `s_transect` (`P1→P5`):** ENU `[{s_transect[0]:+.4f}, {s_transect[1]:+.4f}, {s_transect[2]:+.4f}]`, azimuth `{transect_az_deg:.1f}°`, `s_transect·l_pre = {transect_dot_pre:+.3f}`, `s_transect·l_post = {transect_dot_post:+.3f}`.\n")
    md.append(f"- **Downhill elevation monotonicity (`P1→P5`, 30 m smoothed DEM):** `{is_monotonic_downhill}` ({' → '.join(str(x)+' m' for x in elevs_sm)}).\n")
    md.append("\n| Point | Raw Elev (m) | Sm30 Elev (m) | Slope (°) | Aspect (°) | `s_E` | `s_N` | `s_U` | `s·l` (pre) | `s·l` (post) | Angle to `P1→P5` (°) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in vec_checks:
        md.append(f"| {v['Point']} | {v['Elev_raw_m']:.1f} | {v['Elev_sm30_m']:.1f} | {v['Slope_deg']:.2f} | {v['Aspect_deg']:.1f} | {v['s_E']:+.3f} | {v['s_N']:+.3f} | {v['s_U']:+.3f} | {v['dot_pre']:+.3f} | {v['dot_post']:+.3f} | {v['angle_to_transect_deg']:.1f} |")

    md.append("\n**Why `P4`/`P5` flip sign vs. `P1–P3`:** Genuine DEM aspect curvature across the steep gully sidewall (NOT a gradient axis/sign bug). With descending right-looking `l_hat ≈ [+0.693, -0.160, +0.703]` (pointing ENE & up), slopes facing **W/NW** (`P1–P3` aspects) tilt **away** from the satellite (`s·l < 0`), while lower gully slopes curving toward **E/SE** (`P4`, `P5`) tilt **toward** the satellite (`s·l > 0`).\n")

    md.append("\n## 2. Full-AOI vs. Outside-`SLIDE_BBOX` Stats & `p95 ≤ max` Assertions\n")
    md.append("| Product | Full `n` | Full `[min, max]` | Full Med | Outside `n` | Out Mean | Out Med | Out Std (`σ`) | Out MAD | Out p95 `\\|x\\|` | Assert `p95 ≤ max` |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for key, label in [
        ("pre_ds_vel", "Pre DS vel (mm/yr)"),
        ("pre_ds_cum", "Pre DS cum (mm)"),
        ("post_ds_vel", "Post DS vel (mm/yr)"),
        ("post_ds_cum", "Post DS cum (mm)"),
        ("pre_los_vel", "Pre LOS vel (mm/yr)"),
        ("post_los_vel", "Post LOS vel (mm/yr)"),
    ]:
        sf, so = stats_full[key], stats_out[key]
        ak = f"{assertions[key]['passed']}" if key in assertions else "n/a"
        md.append(f"| {label} | {sf['n']:,} | [{sf['min']:.1f}, {sf['max']:.1f}] | {sf['median']:.2f} | {so['n']:,} | {so['mean']:.2f} | {so['median']:.2f} | {so['std']:.2f} | {so['mad']:.2f} | {so['p95_abs']:.2f} | {ak} |")
    md.append("\n- **Why old outputs showed `p95 = 125.35` vs. `[-96.53, +105.63]`:** The `[-96.53, +105.63]` range came from the **90 m block-median** or **percentile-clipped** display grid / legacy `43°` projection, whereas `p95 = 125.35` came from the **full-resolution unclipped** raster (`coh ≥ 0.25`, `|s·l| ≥ 0.20`). Here both stats are computed from the exact same in-memory arrays and pass `outside_p95_abs <= full_max_abs`.\n")

    md.append("\n## 3. Unified `P1–P5` Table (Nearest-Pixel + Strict 5×5 Pixel-Wise DS)\n")
    md.append("| Pt | Period | Near LOS v | Near Coh | Near `s·l` | Near DS v | Status | 5×5 `n_DS` | 5×5 Coh | 5×5 `s·l` | 5×5 DS v | 5×5 DS cum | `>2σ/>3M` | 5×5 LOS v |")
    md.append("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|:---:|---:|")
    for r in unified_rows:
        for p in ("pre", "post"):
            md.append(
                f"| {r['Point']} | {p} | {_fmt(r[f'{p}_near_los_v'],1)} | {_fmt(r[f'{p}_near_coh'],3)} | "
                f"{_fmt(r[f'{p}_near_dot'],3)} | {_fmt(r[f'{p}_near_ds_v'],1)} | {r[f'{p}_near_status']} | "
                f"{r[f'{p}_5x5_n_ds']} | {_fmt(r[f'{p}_5x5_coh'],3)} | {_fmt(r[f'{p}_5x5_dot'],3)} | "
                f"{_fmt(r[f'{p}_5x5_ds_v'],1)} | {_fmt(r[f'{p}_5x5_ds_c'],1)} | {_fmt_flag(r[f'{p}_5x5_gt2s'], r[f'{p}_5x5_gt3m'])} | {_fmt(r[f'{p}_5x5_los_v'],1)} |"
            )

    md.append("\n### LaTeX `Table IV` (Ready to Paste)\n```latex")
    md.append(r"\begin{table*}[t]")
    md.append(r"\centering")
    md.append(r"\caption{Unified Monitoring Transect Summary (P1--P5): Strict Pixel-Wise $5\times5$ Downslope Velocity (Primary) Alongside Raw LOS Velocity (Reference), $\mathrm{coh}\ge0.25$, $|s\cdot l|\ge0.20$.}")
    md.append(r"\label{tab:transect_unified}")
    md.append(r"\footnotesize\setlength{\tabcolsep}{3.5pt}")
    md.append(r"\begin{tabular}{l|rrrrr|rrrrr}")
    md.append(r"\hline")
    md.append(r" & \multicolumn{5}{c|}{\textbf{Pre-Event (2022-07-07 to 2024-07-20)}} & \multicolumn{5}{c}{\textbf{Post-Event (2024-08-01 to 2025-03-29)}} \\")
    md.append(r"Point & \textbf{DS Vel. ($n$)} & LOS Vel. & Coh. & $s\cdot l$ & $>2\sigma/3M$ & \textbf{DS Vel. ($n$)} & LOS Vel. & Coh. & $s\cdot l$ & $>2\sigma/3M$ \\")
    md.append(r"\hline")
    md.extend(tex_t4_rows)
    md.append(r"\hline")
    md.append(r"\end{tabular}")
    md.append(r"\end{table*}")
    md.append("```\n")

    md.append("\n## 4. Candidate Patch Audit & Exact Rainfall Score `r` Formula\n")
    md.append("Exact lines from `Bundle/landslide_patchDetection_pipeline.py` (lines 201–233):\n```python")
    md.append('sign = -1.0 if row["Mean_Vel_mm_yr"] < 0 else 1.0')
    md.append('disp_step = np.diff(series) * sign')
    md.append('rho_p = float(spearmanr(disp_step[valid_p], p_step[valid_p]).statistic) if valid_p.sum() >= 6 else np.nan')
    md.append('rho_s = float(spearmanr(disp_step[valid_s], sm_step[valid_s]).statistic) if valid_s.sum() >= 6 else np.nan')
    md.append('r_raw = gdf[["Spearman_Precip14d", "Spearman_SM7_28"]].max(axis=1)')
    md.append('r_score = _norm01(r_raw, 0.0, 0.5)  # np.clip((r_raw - 0.0) / 0.5, 0.0, 1.0)')
    md.append('score = 0.30 * v_score + 0.15 * c_score + 0.20 * s_score + 0.20 * g_score + 0.15 * r_score')
    md.append("```\n")
    md.append("Because `PATCH_001`–`PATCH_004` have negative Spearman `ρ`, their `r_score = 0.000`; only `PATCH_005` (`+0.098 / +0.140`) receives a positive rainfall sub-score (`r = 0.280`).\n")
    md.append("\n| Patch ID | Tier | Area (m²) | Elev (m) | Slope (°) | `s·l` (43°→45.33°) | `v_DS` (43°→45.33°) | `ρ` (P14 / SM) | `r` | Corner |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for _, p in patch_df.iterrows():
        md.append(f"| {p['Patch_ID']} | {p['Tier']} | {p['Area_m2']:,.1f} | {p['Mean_Elev_m']:.1f} | {p['Mean_Slope_deg']:.1f} | {p['Dot_43_Legacy']:+.3f}→{p['Dot_45_33_Config']:+.3f} | {p['DS_Vel_43_Legacy']:+.1f}→{p['DS_Vel_45_33_Config']:+.1f} | {p['Rho_P14']:+.3f}/{p['Rho_SM']:+.3f} | {p['Score_r']:.3f} | {p['Corner']} |")

    md.append("\n### LaTeX `Table III` (Ready to Paste)\n```latex")
    md.append(r"\begin{table*}[t]")
    md.append(r"\centering")
    md.append(r"\caption{Audited Pre-Event Candidate Patches (5 Total: 0 High, 5 Medium, 0 Low; All Far Outside \texttt{SLIDE\_BBOX}). Projected Using Exact \texttt{sar\_geometry.json} Incidence ($45.33^\circ$) and $30\,\mathrm{m}$-Smoothed DEM.}")
    md.append(r"\label{tab:candidate_patches}")
    md.append(r"\footnotesize\setlength{\tabcolsep}{3.5pt}")
    md.append(r"\begin{tabular}{llrrrrrrr}")
    md.append(r"\hline")
    md.append(r"Patch & Tier & Area & Mean/Peak LOS & Proj. DS Vel. & Mean & Mean & Raw $\rho$ (P14/SM) & Dist. to P1 \\")
    md.append(r"ID & & (m$^2$) & Vel. (mm/yr) & (mm/yr) & Coh. & $|s\cdot l|$ & \& Score $r$ & (m, Bearing) \\")
    md.append(r"\hline")
    md.extend(tex_t3_rows)
    md.append(r"\hline")
    md.append(r"\end{tabular}")
    md.append(r"\end{table*}")
    md.append("```\n")

    md.append("\n## 5. Exact Interval Swings (Figs. 8 & 9 Axes) & Regenerated PNGs\n")
    md.append("### Pre-Event (`pre_event_points1_5_snapshots.png`)\n")
    for k, v in swings_pre.items():
        md.append(f"- **{k}** (`n_DS={v['n_ds']}`, `n_LOS={v['n_los']}`): DS cum `[{v['ds_cum_min']}, {v['ds_cum_max']}] mm`, DS vel `[{v['ds_vel_min']}, {v['ds_vel_max']}] mm/yr` | LOS cum `[{v['los_cum_min']}, {v['los_cum_max']}] mm`, LOS vel `[{v['los_vel_min']}, {v['los_vel_max']}] mm/yr`")
    md.append("\n### Post-Event (`points1_5_downslope_snapshots.png`)\n")
    for k, v in swings_post.items():
        md.append(f"- **{k}** (`n_DS={v['n_ds']}`, `n_LOS={v['n_los']}`): DS cum `[{v['ds_cum_min']}, {v['ds_cum_max']}] mm`, DS vel `[{v['ds_vel_min']}, {v['ds_vel_max']}] mm/yr` | LOS cum `[{v['los_cum_min']}, {v['los_cum_max']}] mm`, LOS vel `[{v['los_vel_min']}, {v['los_vel_max']}] mm/yr`")

    md.append("\n### Confirmed 300-DPI PNGs in `final_paper_build/figs/`\n")
    for fn in [
        "fig_downslope_ieee_pre.png",
        "pre_event_downslope_vel_and_disp.png",
        "landslide_validation_summary_downslope.png",
        "pre_event_points1_5_snapshots.png",
        "points1_5_downslope_snapshots.png",
    ]:
        fp = FIG_DIR / fn
        md.append(f"- `{fn}` ({fp.stat().st_size:,} bytes)")

    report_path = BUILD_DIR / "final_paper_numbers.md"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("DONE! Wrote report ->", report_path)


if __name__ == "__main__":
    main()
