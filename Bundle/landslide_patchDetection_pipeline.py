"""
Noise-Aware InSAR Landslide Candidate Patch Detection Pipeline
--------------------------------------------------------------
Detects physically valid, coherence- and slope-filtered pre-event landslide
candidate patches from north-up SBAS InSAR products (UTM 43N / EPSG:32643),
checks LOS-to-slope geometry, scores Open-Meteo rainfall/soil-moisture
responsiveness, and validates strictly out-of-sample against frozen field
coordinates (Punchirimattom Points 1-5).
"""

import json
import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import shapes, rasterize
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from shapely.geometry import shape, Point
from scipy.ndimage import binary_opening, binary_closing, label, generate_binary_structure
from scipy.stats import spearmanr
import xarray as xr

# ---------------------------------------------------------------------------
# Top-level physical & statistical constants (NOT tuned on Points 1-5)
# ---------------------------------------------------------------------------
COH_MIN = 0.25
STABLE_COH_MIN = 0.40
STABLE_SLOPE_MAX_DEG = 10.0
MIN_SLOPE_DEG = 15.0
MIN_VEL_MM_YR = 15.0
SIGMA_MULT = 2.5
MIN_AREA_M2 = 2500.0
COS_THETA_MIN = 0.20
UTM_CRS = "EPSG:32643"
CROWN_BUFFER_M = 200.0
PRE_EVENT_CUTOFF = "2024-07-25"

# Frozen out-of-sample validation coordinates (Punchirimattom landslide path)
VALIDATION_POINTS = [
    ("Point 1", 11.465104, 76.134982, "Initiation/Crown"),
    ("Point 2", 11.465440, 76.135910, "Runout Channel"),
    ("Point 3", 11.465940, 76.136110, "Runout Channel"),
    ("Point 4", 11.466480, 76.136390, "Runout Channel"),
    ("Point 5", 11.467820, 76.137700, "Runout Channel"),
]


def _reproject_to_grid(src_path: str, dst_crs: str, dst_transform=None, dst_shape=None, resampling=Resampling.bilinear):
    """Reproject a single-band GeoTIFF to a north-up metric CRS grid."""
    with rasterio.open(src_path) as src:
        if dst_transform is None or dst_shape is None:
            dst_transform, width, height = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds
            )
            dst_shape = (height, width)
        # Ensure north-up orientation (transform.e < 0)
        assert dst_transform.e < 0, f"Expected north-up transform (e < 0), got e={dst_transform.e}"
        dst = np.full(dst_shape, np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return dst, dst_transform, dst_shape


def compute_slope_aspect_deg(dem_utm: np.ndarray, dx_m: float, dy_m: float):
    """Compute terrain slope (deg) and compass aspect (deg clockwise from North)."""
    # Note: north-up grid => row index increases southward, so d(elev)/dy_north = -d(elev)/d(row)
    dz_drow, dz_dcol = np.gradient(dem_utm, dy_m, dx_m)
    dz_dx = dz_dcol
    dz_dy = -dz_drow
    slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
    slope_deg = np.degrees(slope_rad).astype(np.float32)
    # Downslope direction in ENU is (-dz_dx, -dz_dy); azimuth clockwise from North:
    aspect_deg = (np.degrees(np.arctan2(-dz_dx, -dz_dy)) % 360.0).astype(np.float32)
    return slope_deg, aspect_deg


def compute_los_slope_projection(slope_deg: np.ndarray, aspect_deg: np.ndarray, sar_geom: dict) -> np.ndarray:
    """
    Unit ground-to-satellite LOS vector dotted with unit steepest downslope vector (cos_theta).
    Sentinel-1 is right-looking; standard ENU ground-to-satellite vector:
      l_E = -sin(inc) * cos(heading), l_N = sin(inc) * sin(heading), l_U = cos(inc)
    Negative LOS velocity means range lengthening (away from satellite).
    """
    inc_rad = np.radians(float(sar_geom["incidence_angle_mean_deg"]))
    hdg_rad = np.radians(float(sar_geom["flight_heading_deg"]))
    l_e = -np.sin(inc_rad) * np.cos(hdg_rad)
    l_n = np.sin(inc_rad) * np.sin(hdg_rad)
    l_u = np.cos(inc_rad)

    beta = np.radians(slope_deg)
    phi = np.radians(aspect_deg)
    d_e = np.cos(beta) * np.sin(phi)
    d_n = np.cos(beta) * np.cos(phi)
    d_u = -np.sin(beta)

    cos_theta = (d_e * l_e + d_n * l_n + d_u * l_u).astype(np.float32)
    return cos_theta


def _classify_geometry(mean_vel: float, mean_cos_theta: float, cos_min: float = COS_THETA_MIN) -> str:
    if not np.isfinite(mean_cos_theta) or abs(mean_cos_theta) < cos_min:
        return "Low-Sensitivity"
    return "Downslope-Consistent" if (mean_vel * mean_cos_theta > 0) else "Uplift/Opposite-LOS"


def _load_weather(weather_csv: str) -> pd.DataFrame:
    df = pd.read_csv(weather_csv)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["date"] <= pd.Timestamp(PRE_EVENT_CUTOFF)].sort_values("date").reset_index(drop=True)
    return df


def _score_weather_response(
    gdf_wgs84: gpd.GeoDataFrame,
    sbas_nc_path: str,
    weather_df: pd.DataFrame,
):
    """Extract spatially averaged pre-event SBAS LOS series per patch & correlate steps with rainfall/SM."""
    ds = xr.open_dataset(sbas_nc_path)
    var_name = "los_disp_mm" if "los_disp_mm" in ds.data_vars else list(ds.data_vars)[0]
    da = ds[var_name]
    sbas_dates = pd.to_datetime(ds["date"].values).normalize()
    pre_mask = sbas_dates <= pd.Timestamp(PRE_EVENT_CUTOFF)
    da = da.isel(date=pre_mask)
    sbas_dates = sbas_dates[pre_mask]

    # Build WGS84 transform matching sbas grid (x, y)
    xs = da["x"].values
    ys = da["y"].values
    dx = float(abs(xs[1] - xs[0]))
    dy = float(abs(ys[1] - ys[0]))
    if ys[0] > ys[-1]:
        transform = rasterio.transform.from_origin(xs[0] - dx / 2, ys[0] + dy / 2, dx, dy)
        flip_y = False
    else:
        transform = rasterio.transform.from_origin(xs[0] - dx / 2, ys[-1] + dy / 2, dx, dy)
        flip_y = True

    # Rasterize patch indices onto SBAS grid for low-memory epoch-by-epoch extraction
    ny, nx = len(ys), len(xs)
    shapes_gen = [(geom, idx + 1) for idx, geom in enumerate(gdf_wgs84.geometry)]
    patch_raster = rasterize(shapes_gen, out_shape=(ny, nx), transform=transform, fill=0, dtype=np.int32)

    n_patches = len(gdf_wgs84)
    n_dates = len(sbas_dates)
    patch_series = np.full((n_patches, n_dates), np.nan, dtype=np.float64)

    # Precompute pixel indices per patch (fallback to centroid pixel if sub-pixel)
    patch_coords = []
    for idx, row in gdf_wgs84.iterrows():
        rr, cc = np.where(patch_raster == (idx + 1))
        if rr.size == 0:
            cx, cy = row.geometry.centroid.x, row.geometry.centroid.y
            r, c = rasterio.transform.rowcol(transform, cx, cy)
            rr = np.array([int(np.clip(r, 0, ny - 1))])
            cc = np.array([int(np.clip(c, 0, nx - 1))])
        patch_coords.append((rr, cc))

    # Stream one 2D epoch slice at a time (~16 MB RAM instead of >1 GB)
    for t in range(n_dates):
        slc = da.isel(date=t).values
        if flip_y:
            slc = slc[::-1, :]
        for idx, (rr, cc) in enumerate(patch_coords):
            vals = slc[rr, cc]
            valid = np.isfinite(vals)
            if np.any(valid):
                patch_series[idx, t] = float(np.mean(vals[valid]))

    # Align weather series on normalized acquisition dates
    w_idx = weather_df.set_index("date").reindex(sbas_dates)
    precip_14d = w_idx["precip_14d_mm"].to_numpy(dtype=np.float64)
    sm_col = "sm_7_28_mean" if "sm_7_28_mean" in w_idx.columns else "soil_moisture_7_to_28cm"
    sm_7_28 = w_idx[sm_col].to_numpy(dtype=np.float64) if sm_col in w_idx.columns else np.full(len(sbas_dates), np.nan)

    rho_precip_list, rho_sm_list, ts_dict = [], [], {}
    p_step = precip_14d[1:]
    sm_step = sm_7_28[1:]

    for idx, row in gdf_wgs84.iterrows():
        series = patch_series[idx]
        ts_dict[row["Patch_ID"]] = pd.DataFrame({
            "date": sbas_dates,
            "los_disp_mm": series,
            "precip_14d_mm": precip_14d,
            "sm_7_28": sm_7_28,
        })

        # Sign-aligned incremental displacement step so accelerating motion along patch trend is positive
        sign = -1.0 if row["Mean_Vel_mm_yr"] < 0 else 1.0
        disp_step = np.diff(series) * sign

        valid_p = np.isfinite(disp_step) & np.isfinite(p_step)
        valid_s = np.isfinite(disp_step) & np.isfinite(sm_step)
        rho_p = float(spearmanr(disp_step[valid_p], p_step[valid_p]).statistic) if valid_p.sum() >= 6 else np.nan
        rho_s = float(spearmanr(disp_step[valid_s], sm_step[valid_s]).statistic) if valid_s.sum() >= 6 else np.nan
        rho_precip_list.append(round(rho_p, 3) if np.isfinite(rho_p) else np.nan)
        rho_sm_list.append(round(rho_s, 3) if np.isfinite(rho_s) else np.nan)

    ds.close()
    return rho_precip_list, rho_sm_list, ts_dict


def _assign_susceptibility(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Rank patches into High / Medium / Low strictly from physical features."""
    if len(gdf) == 0:
        gdf["Score"] = []
        gdf["Susceptibility"] = []
        return gdf

    def _norm01(s, lo, hi):
        return np.clip((s.fillna(lo) - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    v_score = _norm01(gdf["Mean_Vel_mm_yr"].abs(), MIN_VEL_MM_YR, max(45.0, float(gdf["Mean_Vel_mm_yr"].abs().quantile(0.95))))
    c_score = _norm01(gdf["Mean_Coherence"], COH_MIN, 0.70)
    s_score = _norm01(gdf["Mean_Slope_deg"], MIN_SLOPE_DEG, 45.0)
    g_score = gdf["Geometry_Class"].map({"Downslope-Consistent": 1.0, "Low-Sensitivity": 0.4, "Uplift/Opposite-LOS": 0.1}).fillna(0.1)
    r_raw = gdf[["Spearman_Precip14d", "Spearman_SM7_28"]].max(axis=1)
    r_score = _norm01(r_raw, 0.0, 0.5)

    score = 0.30 * v_score + 0.15 * c_score + 0.20 * s_score + 0.20 * g_score + 0.15 * r_score
    gdf["Score"] = score.round(3)
    gdf["Susceptibility"] = np.where(
        score >= 0.62, "High", np.where(score >= 0.42, "Medium", "Low")
    )
    return gdf.sort_values("Score", ascending=False).reset_index(drop=True)


def run_landslide_pipeline(
    insar_dir: str = "insar_outputs",
    weather_csv: str = "output_asf_pre/weather_timeseries.csv",
    coh_min: float = COH_MIN,
    min_slope_deg: float = MIN_SLOPE_DEG,
    min_vel_mm_yr: float = MIN_VEL_MM_YR,
    sigma_mult: float = SIGMA_MULT,
    min_area_m2: float = MIN_AREA_M2,
    output_gpkg: str = "candidate_patches.gpkg",
    output_geojson: str = "candidate_patches.geojson",
):
    """Run the full physically filtered, noise-aware patch detection & validation pipeline."""
    vel_path = os.path.join(insar_dir, "los_velocity_mm_yr.tif")
    cum_path = os.path.join(insar_dir, "cum_disp_pre_event_mm.tif")
    coh_path = os.path.join(insar_dir, "mean_coherence.tif")
    dem_path = os.path.join(insar_dir, "dem.tif")
    sbas_path = os.path.join(insar_dir, "sbas_timeseries.nc")
    geom_path = os.path.join(insar_dir, "sar_geometry.json")

    with open(geom_path, "r", encoding="utf-8") as f:
        sar_geom = json.load(f)

    # 1. Reproject rasters to north-up UTM Zone 43N (EPSG:32643)
    vel_utm, utm_tr, utm_shape = _reproject_to_grid(vel_path, UTM_CRS, resampling=Resampling.bilinear)
    cum_utm, _, _ = _reproject_to_grid(cum_path, UTM_CRS, utm_tr, utm_shape, resampling=Resampling.bilinear)
    coh_utm, _, _ = _reproject_to_grid(coh_path, UTM_CRS, utm_tr, utm_shape, resampling=Resampling.bilinear)
    dem_utm, _, _ = _reproject_to_grid(dem_path, UTM_CRS, utm_tr, utm_shape, resampling=Resampling.bilinear)

    dx_m = abs(utm_tr.a)
    dy_m = abs(utm_tr.e)
    slope_deg, aspect_deg = compute_slope_aspect_deg(dem_utm, dx_m, dy_m)
    cos_theta = compute_los_slope_projection(slope_deg, aspect_deg, sar_geom)

    # 2. Robust MAD noise floor over high-coherence, low-slope stable terrain
    stable_mask = (
        np.isfinite(vel_utm)
        & np.isfinite(coh_utm)
        & np.isfinite(slope_deg)
        & (coh_utm >= STABLE_COH_MIN)
        & (slope_deg < STABLE_SLOPE_MAX_DEG)
    )
    v_stable = vel_utm[stable_mask]
    med_stable = float(np.median(v_stable)) if v_stable.size else 0.0
    sigma_mad = float(1.4826 * np.median(np.abs(v_stable - med_stable))) if v_stable.size else 0.0
    vel_thresh = max(float(min_vel_mm_yr), float(sigma_mult) * sigma_mad)

    # 3. Physical validity mask BEFORE anomaly detection
    valid_terrain_mask = (
        np.isfinite(vel_utm)
        & np.isfinite(coh_utm)
        & np.isfinite(slope_deg)
        & (coh_utm >= coh_min)
        & (slope_deg >= min_slope_deg)
    )
    raw_anom = valid_terrain_mask & (np.abs(vel_utm) >= vel_thresh)

    # Light morphological opening/closing to suppress single-pixel speckle
    struct_3 = np.ones((3, 3), dtype=bool)
    anom_neg = binary_closing(binary_opening(raw_anom & (vel_utm < 0), structure=struct_3), structure=struct_3)
    anom_pos = binary_closing(binary_opening(raw_anom & (vel_utm > 0), structure=struct_3), structure=struct_3)
    # Re-enforce validity mask after closing
    anom_neg &= valid_terrain_mask
    anom_pos &= valid_terrain_mask

    struct_8 = generate_binary_structure(2, 2)
    records = []
    pid = 1
    for sign_label, mask in [("Negative_LOS", anom_neg), ("Positive_LOS", anom_pos)]:
        labeled, _ = label(mask, structure=struct_8)
        for geom_dict, val in shapes(labeled.astype(np.int32), mask=mask, transform=utm_tr):
            if val == 0:
                continue
            poly = shape(geom_dict)
            area_m2 = float(poly.area)
            if area_m2 < min_area_m2:
                continue

            sub_mask = labeled == val
            mean_vel = float(np.nanmean(vel_utm[sub_mask]))
            max_vel = float(np.nanmin(vel_utm[sub_mask]) if mean_vel < 0 else np.nanmax(vel_utm[sub_mask]))
            mean_cum = float(np.nanmean(cum_utm[sub_mask]))
            mean_coh = float(np.nanmean(coh_utm[sub_mask]))
            mean_slp = float(np.nanmean(slope_deg[sub_mask]))
            mean_asp = float(np.nanmean(aspect_deg[sub_mask]))
            mean_elev = float(np.nanmean(dem_utm[sub_mask]))
            mean_ct = float(np.nanmean(cos_theta[sub_mask]))
            geom_class = _classify_geometry(mean_vel, mean_ct)

            records.append({
                "Patch_ID": f"PATCH_{pid:03d}",
                "LOS_Sign": sign_label,
                "Geometry_Class": geom_class,
                "cos_theta": round(mean_ct, 3),
                "Area_m2": round(area_m2, 1),
                "Pixel_Count": int(sub_mask.sum()),
                "Mean_Vel_mm_yr": round(mean_vel, 2),
                "Peak_Vel_mm_yr": round(max_vel, 2),
                "Mean_CumDisp_mm": round(mean_cum, 2),
                "Mean_Coherence": round(mean_coh, 3),
                "Mean_Slope_deg": round(mean_slp, 1),
                "Mean_Aspect_deg": round(mean_asp, 1),
                "Mean_Elev_m": round(mean_elev, 1),
                "geometry": poly,
            })
            pid += 1

    gdf = gpd.GeoDataFrame(records, crs=UTM_CRS) if records else gpd.GeoDataFrame(
        columns=["Patch_ID", "LOS_Sign", "Geometry_Class", "cos_theta", "Area_m2", "Pixel_Count",
                 "Mean_Vel_mm_yr", "Peak_Vel_mm_yr", "Mean_CumDisp_mm", "Mean_Coherence",
                 "Mean_Slope_deg", "Mean_Aspect_deg", "Mean_Elev_m", "geometry"],
        crs=UTM_CRS,
    )

    # 4. Weather responsiveness scoring & physical susceptibility ranking
    weather_df = _load_weather(weather_csv)
    ts_dict = {}
    if len(gdf) > 0:
        gdf_wgs84 = gdf.to_crs("EPSG:4326")
        rho_p, rho_s, ts_dict = _score_weather_response(gdf_wgs84, sbas_path, weather_df)
        gdf["Spearman_Precip14d"] = rho_p
        gdf["Spearman_SM7_28"] = rho_s
    else:
        gdf["Spearman_Precip14d"] = []
        gdf["Spearman_SM7_28"] = []

    gdf = _assign_susceptibility(gdf)

    # Export vector outputs
    if output_gpkg:
        gdf.to_file(output_gpkg, driver="GPKG", layer="candidate_patches")
    if output_geojson:
        gdf.to_crs("EPSG:4326").to_file(output_geojson, driver="GeoJSON")

    # 5. Strict out-of-sample validation against frozen Points 1-5
    pts_gdf = gpd.GeoDataFrame(
        [{"Name": n, "Lat": lat, "Lon": lon, "Zone": z, "geometry": Point(lon, lat)}
         for n, lat, lon, z in VALIDATION_POINTS],
        crs="EPSG:4326",
    ).to_crs(UTM_CRS)

    crown_pt = pts_gdf.loc[pts_gdf["Name"] == "Point 1", "geometry"].iloc[0]
    crown_buf = crown_pt.buffer(CROWN_BUFFER_M)

    # Crown zone mean coherence (diagnoses C-band canopy decorrelation transparently)
    crown_mask = rasterize([(crown_buf, 1)], out_shape=utm_shape, transform=utm_tr, fill=0, dtype=np.uint8) == 1
    crown_mean_coh = float(np.nanmean(coh_utm[crown_mask])) if np.any(crown_mask) else np.nan
    crown_pct_coh_pass = float(100.0 * np.mean(coh_utm[crown_mask] >= coh_min)) if np.any(crown_mask) else 0.0

    # Percent of AOI (valid finite velocity pixels) flagged
    finite_aoi = int(np.sum(np.isfinite(vel_utm)))
    flagged_px = int(gdf["Pixel_Count"].sum()) if len(gdf) > 0 else 0
    pct_aoi_flagged = 100.0 * flagged_px / finite_aoi if finite_aoi > 0 else 0.0

    if len(gdf) > 0:
        gdf["Dist_to_Crown_m"] = gdf.geometry.distance(crown_pt).round(1)
        hm_gdf = gdf[gdf["Susceptibility"].isin(["High", "Medium"])]
        intersects_crown_hm = bool(hm_gdf.geometry.intersects(crown_buf).any()) if len(hm_gdf) > 0 else False
        min_dist_all = float(gdf["Dist_to_Crown_m"].min())
        min_dist_hm = float(hm_gdf["Dist_to_Crown_m"].min()) if len(hm_gdf) > 0 else np.nan
    else:
        hm_gdf = gdf
        intersects_crown_hm = False
        min_dist_all, min_dist_hm = np.nan, np.nan

    # Flag top candidate nearest crown for time-series display
    top_near_crown_id = None
    if len(hm_gdf) > 0:
        top_near_crown_id = hm_gdf.sort_values("Dist_to_Crown_m").iloc[0]["Patch_ID"]
    elif len(gdf) > 0:
        top_near_crown_id = gdf.sort_values("Dist_to_Crown_m").iloc[0]["Patch_ID"]

    validation_summary = pd.DataFrame([
        {"Metric": "Stable terrain median / MAD sigma (mm/yr)", "Value": f"{med_stable:.2f} / {sigma_mad:.2f} (n={v_stable.size})"},
        {"Metric": "Noise-aware velocity threshold (mm/yr)", "Value": f"±{vel_thresh:.2f} (max({min_vel_mm_yr}, {sigma_mult}*sigma))"},
        {"Metric": "Total candidate patches (High / Med / Low)", "Value": f"{len(gdf)} ({(gdf['Susceptibility']=='High').sum()} / {(gdf['Susceptibility']=='Medium').sum()} / {(gdf['Susceptibility']=='Low').sum()})"},
        {"Metric": "% of AOI flagged", "Value": f"{pct_aoi_flagged:.3f}%"},
        {"Metric": "High/Med candidate intersects 200 m crown buffer", "Value": str(intersects_crown_hm)},
        {"Metric": "Min distance to crown (Top H/M / Any) (m)", "Value": f"{min_dist_hm:.1f} / {min_dist_all:.1f}"},
        {"Metric": "Crown 200 m mean coherence / % >= COH_MIN", "Value": f"{crown_mean_coh:.3f} / {crown_pct_coh_pass:.1f}%"},
    ])

    meta = {
        "utm_crs": UTM_CRS,
        "utm_transform": utm_tr,
        "utm_shape": utm_shape,
        "vel_utm": vel_utm,
        "coh_utm": coh_utm,
        "dem_utm": dem_utm,
        "slope_deg": slope_deg,
        "sar_geom": sar_geom,
        "sigma_mad": sigma_mad,
        "vel_thresh": vel_thresh,
        "pts_gdf": pts_gdf,
        "crown_buf": crown_buf,
        "top_near_crown_id": top_near_crown_id,
        "ts_dict": ts_dict,
        "weather_df": weather_df,
        "validation_summary": validation_summary,
    }
    return gdf, meta


if __name__ == "__main__":
    gdf, meta = run_landslide_pipeline()
    print(meta["validation_summary"].to_string(index=False))
