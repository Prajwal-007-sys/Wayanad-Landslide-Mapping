import os
import json
import requests
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import warnings

def nanmedian_3x3(arr):
    """3x3 NaN-aware median filter for display only (preserves original NaN mask)."""
    pad = np.pad(arr, 1, mode="constant", constant_values=np.nan)
    stack = np.stack(
        [
            pad[dr : dr + arr.shape[0], dc : dc + arr.shape[1]]
            for dr in range(3)
            for dc in range(3)
        ],
        axis=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0).astype(np.float32)
    return np.where(np.isfinite(arr), med, np.nan)

# -----------------------------------------------------------------------------
# 1. AOI & Output Configuration (matches Punchirimottam_Hill_Subsidence.ipynb)
# -----------------------------------------------------------------------------
BBOX = [76.085, 11.415, 76.190, 11.515]        # [W, S, E, N]
SLIDE_BBOX = [76.125, 11.455, 76.148, 11.476]  # Slide zone [W, S, E, N]
OUT_DIR = "aux_data"
os.makedirs(OUT_DIR, exist_ok=True)

# Sentinel-1 Descending IW3 viewing geometry
INCIDENCE_DEG = 43.0
HEADING_DEG = -167.0
MIN_ABS_DOT = 0.2  # mask slopes nearly perpendicular to radar LOS

# Optional API credentials (set as env vars or paste directly here)
GFW_API_KEY = os.getenv("GFW_API_KEY", "").strip()
BHUVAN_TOKEN = os.getenv("BHUVAN_TOKEN", "").strip()


def bbox_to_geojson_polygon(bbox):
    w, s, e, n = bbox
    return {
        "type": "Polygon",
        "coordinates": [[
            [w, s], [e, s], [e, n], [w, n], [w, s]
        ]]
    }


# -----------------------------------------------------------------------------
# 2. ISRIC SoilGrids via OGC WCS (No API key required)
# -----------------------------------------------------------------------------
def fetch_soilgrids_wcs(bbox, properties=None, depth="5-15cm", skip_existing=True):
    """Fetch SoilGrids 2.0 GeoTIFFs via OGC WCS for the exact WGS84 BBOX."""
    if properties is None:
        properties = ["clay", "sand", "silt", "bdod", "soc", "phh2o"]

    w, s, e, n = bbox
    saved = {}
    print("\n[SoilGrids] Fetching via OGC WCS...")

    for prop in properties:
        out_path = os.path.join(OUT_DIR, f"soilgrids_{prop}_{depth}.tif")
        if skip_existing and os.path.exists(out_path):
            saved[prop] = out_path
            print(f"  [CACHE] Reusing -> {out_path}")
            continue

        url = f"https://maps.isric.org/mapserv?map=/map/{prop}.map"
        params = {
            "SERVICE": "WCS",
            "VERSION": "2.0.1",
            "REQUEST": "GetCoverage",
            "COVERAGEID": f"{prop}_{depth}_mean",
            "FORMAT": "image/tiff",
            "SUBSET": [f"long({w},{e})", f"lat({s},{n})"],
            "SUBSETTINGCRS": "http://www.opengis.net/def/crs/EPSG/0/4326",
            "OUTPUTCRS": "http://www.opengis.net/def/crs/EPSG/0/4326",
        }
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            if "tiff" not in r.headers.get("Content-Type", "").lower():
                print(f"  [SKIP] {prop}: unexpected response ({r.headers.get('Content-Type')})")
                continue
            with open(out_path, "wb") as f:
                f.write(r.content)
            saved[prop] = out_path
            print(f"  [OK] Saved -> {out_path}")
        except Exception as exc:
            print(f"  [WARN] {prop} failed: {exc}")

    return saved


# -----------------------------------------------------------------------------
# 3. Global Forest Watch (GFW) Data API (Requires free GFW_API_KEY)
# -----------------------------------------------------------------------------
def fetch_gfw_tree_cover_loss(bbox, label="aoi"):
    """Query annual tree cover loss (ha) inside the given bbox."""
    if not GFW_API_KEY:
        print("\n[GFW] GFW_API_KEY not set — skipping. Export GFW_API_KEY to enable.")
        return None

    print(f"\n[GFW] Querying tree cover loss for {label}...")
    url = "https://data-api.globalforestwatch.org/dataset/umd_tree_cover_loss/latest/query/json"
    headers = {
        "x-api-key": GFW_API_KEY,
        "Content-Type": "application/json",
    }
    sql = (
        "SELECT umd_tree_cover_loss__year AS year, "
        "SUM(area__ha) AS loss_ha "
        "FROM results "
        "GROUP BY umd_tree_cover_loss__year "
        "ORDER BY year"
    )
    payload = {
        "geometry": bbox_to_geojson_polygon(bbox),
        "sql": sql,
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json().get("data", [])
        df = pd.DataFrame(data)
        out_csv = os.path.join(OUT_DIR, f"gfw_tree_cover_loss_{label}.csv")
        df.to_csv(out_csv, index=False)
        print(f"  [OK] Saved {len(df)} rows -> {out_csv}")
        return df
    except Exception as exc:
        print(f"  [WARN] GFW query failed for {label}: {exc}")
        return None


# -----------------------------------------------------------------------------
# 4. ISRO Bhuvan OGC WMS (Requires free BHUVAN_TOKEN)
# -----------------------------------------------------------------------------
def fetch_bhuvan_wms(bbox, layer="lulc:KL_LULC50K_1516", width=512, height=512):
    """Fetch a Bhuvan thematic map PNG (e.g., Kerala 1:50K LULC) for the BBOX."""
    if not BHUVAN_TOKEN:
        print("\n[Bhuvan] BHUVAN_TOKEN not set — skipping. Export BHUVAN_TOKEN to enable.")
        return None

    print(f"\n[Bhuvan] Fetching WMS layer {layer}...")
    w, s, e, n = bbox
    url = "https://bhuvan-vec2.nrsc.gov.in/bhuvan/wms"
    params = {
        "service": "WMS",
        "version": "1.1.1",
        "request": "GetMap",
        "layers": layer,
        "styles": "",
        "bbox": f"{w},{s},{e},{n}",
        "width": width,
        "height": height,
        "srs": "EPSG:4326",
        "format": "image/png",
        "transparent": "true",
        "token": BHUVAN_TOKEN,
    }
    safe_name = layer.replace(":", "_")
    out_path = os.path.join(OUT_DIR, f"bhuvan_{safe_name}.png")
    try:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        if "image" not in r.headers.get("Content-Type", "").lower():
            print(f"  [WARN] Unexpected response: {r.text[:200]}")
            return None
        with open(out_path, "wb") as f:
            f.write(r.content)
        print(f"  [OK] Saved -> {out_path}")
        return out_path
    except Exception as exc:
        print(f"  [WARN] Bhuvan WMS failed: {exc}")
        return None


# -----------------------------------------------------------------------------
# 5. Helper: Load Cumulative LOS Displacement (m -> mm) from NetCDF
# -----------------------------------------------------------------------------
def load_cum_los_disp_mm(disp_nc):
    """Return total cumulative LOS displacement (mm), transform, CRS, and date span."""
    with xr.open_dataset(disp_nc) as ds:
        da = ds["VV"]
        dates = pd.to_datetime(ds["date"].values)
        date_start = str(dates[0].date())
        date_end = str(dates[-1].date())

        arr = (da.isel(date=-1).values - da.isel(date=0).values).astype(np.float32) * 1000.0
        x = np.asarray(ds["x"].values, dtype=np.float64)
        y = np.asarray(ds["y"].values, dtype=np.float64)

        # Normalize to left-to-right, top-to-bottom (north-up)
        if x[1] < x[0]:
            x = x[::-1]
            arr = arr[:, ::-1]
        if y[1] > y[0]:
            y = y[::-1]
            arr = arr[::-1, :]

        dx = abs(float(np.median(np.diff(x))))
        dy = abs(float(np.median(np.diff(y))))
        src_transform = from_origin(float(x[0]) - dx / 2.0, float(y[0]) + dy / 2.0, dx, dy)

        crs_wkt = None
        if "spatial_ref" in ds:
            sr_attrs = ds["spatial_ref"].attrs
            crs_wkt = sr_attrs.get("crs_wkt") or sr_attrs.get("spatial_ref")
        elif "crs" in da.attrs:
            crs_wkt = da.attrs["crs"]
        src_crs = CRS.from_user_input(crs_wkt) if crs_wkt else CRS.from_epsg(32643)

    return np.ascontiguousarray(arr), src_transform, src_crs, date_start, date_end


# -----------------------------------------------------------------------------
# 6. Helper: Multiplicative Hillshade Blend (no grey washout)
# -----------------------------------------------------------------------------
def blend_with_hillshade(
    data,
    hs,
    cmap_name,
    norm,
    shade_strength=0.14,
    bg_shade_strength=0.25,
    bg_rgb=(0.93, 0.93, 0.93),
):
    """Multiply RGB colors by gentle terrain relief so diverging gradients stay vivid."""
    cmap = plt.get_cmap(cmap_name)
    valid = np.isfinite(data)

    hs_lo, hs_hi = np.nanquantile(hs, [0.02, 0.98])
    hs_norm = np.clip((hs - hs_lo) / max(float(hs_hi - hs_lo), 1e-6), 0.0, 1.0)

    fg_shade = (1.0 - shade_strength) + shade_strength * hs_norm
    bg_shade = (1.0 - bg_shade_strength) + bg_shade_strength * hs_norm

    safe_data = np.where(valid, data, norm.vmin)
    normed = np.clip(np.ma.filled(norm(safe_data), 0.0), 0.0, 1.0)
    rgb = cmap(normed)[..., :3] * fg_shade[..., None]

    bg = np.asarray(bg_rgb, dtype=np.float32) * bg_shade[..., None]
    return np.clip(np.where(valid[..., None], rgb, bg), 0.0, 1.0)


# -----------------------------------------------------------------------------
# 7. Side-by-Side Comparison Dashboard (Terrain, Downslope InSAR & Soil)
# -----------------------------------------------------------------------------
def build_readable_maps(
    soil_files,
    vel_tif="insar_outputs/los_velocity_mm_yr.tif",
    disp_nc="insar_outputs/sbas_disp_cum_m.nc",
    dem_tif="insar_outputs/dem.tif",
    out_png=os.path.join(OUT_DIR, "standard_maps_downslope.png"),
    window_label="Pre-Event Window",
    insar_clip_q=0.75,        # tightened from 0.90 to pull real motion out of white center
    display_smooth=True,      # 3x3 median strictly for plotting (stops speckle -> grey mud)
    vel_vmax=None,            # optional manual cap in mm/yr, e.g. 20.0
    disp_vmax=None,           # optional manual cap in mm, e.g. 40.0
):
    if not (dem_tif and os.path.exists(dem_tif)):
        print(f"[Plot] Missing {dem_tif} — need DEM to build hillshaded downslope maps.")
        return

    with rasterio.open(dem_tif) as ref:
        dem = np.ma.filled(ref.read(1, masked=True).astype(np.float32), np.nan)
        extent = [ref.bounds.left, ref.bounds.right, ref.bounds.bottom, ref.bounds.top]
        ref_meta = ref.meta.copy()
        if ref.crs and ref.crs.is_geographic:
            mean_lat = 0.5 * (ref.bounds.bottom + ref.bounds.top)
            dx_m = abs(ref.transform.a) * 111320.0 * np.cos(np.radians(mean_lat))
            dy_m = abs(ref.transform.e) * 110540.0
        else:
            dx_m = abs(ref.transform.a)
            dy_m = abs(ref.transform.e)
        y_descending = ref.transform.e < 0
        x_ascending = ref.transform.a > 0

    # Hillshade + Slope
    dem_fill = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    hs = LightSource(azdeg=315, altdeg=45).hillshade(dem_fill, vert_exag=1.3, dx=dx_m, dy=dy_m)
    gy, gx = np.gradient(dem_fill, dy_m, dx_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Steepest downslope unit vector (s_hat) · Sentinel-1 Descending IW3 LOS vector (l_hat)
    dz_dN = -gy if y_descending else gy
    dz_dE = gx if x_ascending else -gx
    slope_mag = np.hypot(dz_dE, dz_dN)
    norm_vec = np.sqrt(slope_mag**2 + slope_mag**4)

    valid_slope = np.isfinite(dem) & (norm_vec > 1e-8)
    s_E = np.where(valid_slope, -dz_dE / norm_vec, np.nan)
    s_N = np.where(valid_slope, -dz_dN / norm_vec, np.nan)
    s_U = np.where(valid_slope, -(slope_mag**2) / norm_vec, np.nan)

    inc = np.radians(INCIDENCE_DEG)
    hdg = np.radians(HEADING_DEG)
    l_E = -np.sin(inc) * np.cos(hdg)
    l_N = np.sin(inc) * np.sin(hdg)
    l_U = np.cos(inc)

    dot = (s_E * l_E) + (s_N * l_N) + (s_U * l_U)
    dot = np.where(np.isfinite(dot) & (np.abs(dot) >= MIN_ABS_DOT), dot, np.nan)

    def load_aligned(path, scale=1.0, resampling=Resampling.bilinear):
        with rasterio.open(path) as src:
            dst = np.full(dem.shape, np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_meta["transform"],
                dst_crs=ref_meta["crs"],
                resampling=resampling,
                dst_nodata=np.nan,
            )
        return dst * scale

    def align_array(arr, src_transform, src_crs, resampling=Resampling.nearest):
        dst = np.full(dem.shape, np.nan, dtype=np.float32)
        reproject(
            source=arr,
            destination=dst,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=ref_meta["transform"],
            dst_crs=ref_meta["crs"],
            resampling=resampling,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        return dst

    def quantile_norm(arr, q_low=0.02, q_high=0.98, fallback=(0.0, 1.0)):
        vals = arr[np.isfinite(arr)]
        if vals.size == 0:
            lo, hi = fallback
        else:
            lo, hi = np.nanquantile(vals, [q_low, q_high])
            if hi <= lo:
                hi = lo + 1.0
        return Normalize(vmin=float(lo), vmax=float(hi))

    # Each panel dict configures styling, color scaling, and clean publication labels
    panels = [
        {
            "title": "Surface Elevation\nDEM Terrain Relief",
            "data": dem,
            "cmap": "terrain",
            "norm": quantile_norm(dem, 0.01, 0.99, fallback=(200, 2300)),
            "unit": "Elevation (m)",
            "extend": "both",
            "shade": 0.18,
            "interp": "bilinear",
            "fmt": "%.0f",
        },
        {
            "title": "Terrain Slope\nLocal Surface Steepness",
            "data": slope_deg,
            "cmap": "YlOrRd",
            "norm": Normalize(vmin=0.0, vmax=45.0),
            "unit": "Slope (°)",
            "extend": "max",
            "shade": 0.16,
            "interp": "bilinear",
            "fmt": "%.0f",
        },
    ]

    if vel_tif and os.path.exists(vel_tif):
        v_los = load_aligned(vel_tif, 1.0, resampling=Resampling.nearest)
        v_slp = v_los / dot
        v_plot = nanmedian_3x3(v_slp) if display_smooth else v_slp

        valid_v = v_plot[np.isfinite(v_plot)]
        if valid_v.size > 0:
            q50, q75, q90, q98 = np.nanquantile(np.abs(valid_v), [0.50, 0.75, 0.90, 0.98])
            print(
                f"[Vel] valid={100*valid_v.size/v_slp.size:.1f}% | "
                f"|v| p50={q50:.1f}, p75={q75:.1f}, p90={q90:.1f}, p98={q98:.1f} mm/yr"
            )
            vlim = float(vel_vmax) if vel_vmax is not None else max(
                float(np.nanquantile(np.abs(valid_v), insar_clip_q)), 5.0
            )
        else:
            vlim = 20.0

        panels.append({
            "title": "Downslope Velocity\n+ Downhill  |  − Upslope",
            "data": v_plot,
            "cmap": "RdBu_r",
            "norm": TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim),
            "unit": "Velocity (mm/yr)",
            "extend": "both",
            "shade": 0.0,        # no grey hillshade washout on valid blue/red pixels
            "interp": "nearest",
            "fmt": "%.0f",
        })
    else:
        print(f"[Plot] Missing {vel_tif} — skipping Downslope Velocity panel.")

    if disp_nc and os.path.exists(disp_nc):
        d_los_arr, src_tf, src_crs, d0, d1 = load_cum_los_disp_mm(disp_nc)
        d_los = align_array(d_los_arr, src_tf, src_crs, resampling=Resampling.nearest)
        d_slp = d_los / dot
        d_plot = nanmedian_3x3(d_slp) if display_smooth else d_slp

        valid_d = d_plot[np.isfinite(d_plot)]
        if valid_d.size > 0:
            q50, q75, q90, q98 = np.nanquantile(np.abs(valid_d), [0.50, 0.75, 0.90, 0.98])
            print(
                f"[Disp] valid={100*valid_d.size/d_slp.size:.1f}% | "
                f"|d| p50={q50:.1f}, p75={q75:.1f}, p90={q90:.1f}, p98={q98:.1f} mm"
            )
            dlim = float(disp_vmax) if disp_vmax is not None else max(
                float(np.nanquantile(np.abs(valid_d), insar_clip_q)), 10.0
            )
        else:
            dlim = 40.0

        panels.append({
            "title": f"Cumulative Downslope Disp.\n{d0} to {d1}",
            "data": d_plot,
            "cmap": "RdBu_r",
            "norm": TwoSlopeNorm(vmin=-dlim, vcenter=0.0, vmax=dlim),
            "unit": "Displacement (mm)",
            "extend": "both",
            "shade": 0.0,        # no grey hillshade washout on valid blue/red pixels
            "interp": "nearest",
            "fmt": "%.0f",
        })
    else:
        print(f"[Plot] Missing {disp_nc} — skipping Downslope Displacement panel.")
        

    if "clay" in soil_files and os.path.exists(soil_files["clay"]):
        clay_pct = load_aligned(soil_files["clay"], 0.1)  # g/kg -> %
        panels.append({
            "title": "Soil Clay Content\n5–15 cm Depth (Water Retention)",
            "data": clay_pct,
            "cmap": "YlOrBr",
            "norm": quantile_norm(clay_pct, 0.02, 0.98, fallback=(20, 40)),
            "unit": "Clay (%)",
            "extend": "both",
            "shade": 0.10,
            "interp": "bilinear",
            "fmt": "%.1f",
        })

    if "bdod" in soil_files and os.path.exists(soil_files["bdod"]):
        bd_gcm3 = load_aligned(soil_files["bdod"], 0.01)  # cg/cm³ -> g/cm³
        panels.append({
            "title": "Soil Bulk Density\n5–15 cm Depth (Lower = More Porous)",
            "data": bd_gcm3,
            "cmap": "magma_r",
            "norm": quantile_norm(bd_gcm3, 0.02, 0.98, fallback=(0.85, 1.30)),
            "unit": "Bulk Density (g/cm³)",
            "extend": "both",
            "shade": 0.10,
            "interp": "bilinear",
            "fmt": "%.2f",
        })

    if "phh2o" in soil_files and os.path.exists(soil_files["phh2o"]):
        ph = load_aligned(soil_files["phh2o"], 0.1)  # pH×10 -> pH
        ph_vals = ph[np.isfinite(ph)]
        if ph_vals.size > 0:
            ph_lo, ph_hi = np.nanquantile(ph_vals, [0.02, 0.98])
            if ph_hi - ph_lo < 0.2:
                mid = 0.5 * (ph_lo + ph_hi)
                ph_lo, ph_hi = mid - 0.2, mid + 0.2
        else:
            ph_lo, ph_hi = 4.8, 6.2
        ph_mid = 0.5 * (ph_lo + ph_hi)

        panels.append({
            "title": "Soil pH (H₂O)\nBlue: More Acidic  |  Red: Less Acidic",
            "data": ph,
            "cmap": "RdBu_r",
            "norm": TwoSlopeNorm(vmin=float(ph_lo), vcenter=float(ph_mid), vmax=float(ph_hi)),
            "unit": "pH (5–15 cm)",
            "extend": "both",
            "shade": 0.08,
            "interp": "bilinear",
            "fmt": "%.2f",
        })

    fig, axes = plt.subplots(2, 4, figsize=(20.0, 9.8), dpi=150, facecolor="white")
    sw, ss, se, sn = SLIDE_BBOX

    for idx, (ax, p) in enumerate(zip(axes.ravel(), panels)):
        rgb_img = blend_with_hillshade(
            p["data"], hs, p["cmap"], p["norm"],
            shade_strength=p["shade"],
            bg_shade_strength=0.18,
            bg_rgb=(0.82, 0.84, 0.86),
        )
        ax.imshow(rgb_img, extent=extent, origin="upper", interpolation=p["interp"])
        ax.plot([sw, se, se, sw, sw], [ss, ss, sn, sn, ss], color="black", ls="--", lw=1.6)

        letter = chr(97 + idx)
        ax.set_title(f"({letter}) {p['title']}", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Longitude (°E)", fontsize=8.5)
        ax.set_ylabel("Latitude (°N)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)

        sm = ScalarMappable(norm=p["norm"], cmap=plt.get_cmap(p["cmap"]))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.80, pad=0.03, extend=p["extend"])
        cbar.set_label(p["unit"], fontsize=8.5, labelpad=4)
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter(p["fmt"]))
        cbar.ax.tick_params(labelsize=7.5)

    # Use remaining empty subplot as a crisp map legend & methodology note
    extra_axes = axes.ravel()[len(panels):]
    if len(extra_axes) > 0:
        leg_ax = extra_axes[0]
        leg_ax.axis("off")
        leg_ax.set_xlim(0, 1)
        leg_ax.set_ylim(0, 1)
        leg_ax.text(0.06, 0.90, "Map Notes & Legend", fontsize=11, fontweight="bold", va="top")

        line_handle = Line2D([0], [0], color="black", ls="--", lw=1.8, label="Primary Slide Zone")
        leg_ax.legend(
            handles=[line_handle], loc="upper left", bbox_to_anchor=(0.04, 0.80),
            frameon=False, fontsize=9,
        )
        notes = (
            f"• Acquisition: {window_label}\n"
            f"• Radar geometry: Sentinel-1 Desc. IW3\n"
            f"  (θ = {INCIDENCE_DEG:.0f}°, α = {HEADING_DEG:.0f}°)\n"
            f"• Light slate (c–d): masked slopes\n"
            f"  (|ŝ · l̂| < {MIN_ABS_DOT:.1f}) or low coherence\n"
            f"• InSAR colorbars: symmetric clip at\n"
            f"  {int(insar_clip_q * 100)}th pct. (arrows = clipped tails)\n"
            "• Soil context: ISRIC SoilGrids 2.0\n"
            "  mean predictions (5–15 cm depth)\n"
            "• Soil & DEM colorbars: 2nd–98th pct.\n"
            "  display stretch (1st–99th for DEM)"
            "• (c–d) display: 3×3 nan-median filter\n"
        )
        leg_ax.text(
            0.06, 0.67, notes, fontsize=8.8, va="top", linespacing=1.48,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#F6F7F9", edgecolor="#D0D4DC"),
        )
        for ax in extra_axes[1:]:
            ax.axis("off")

    fig.suptitle(
        "Punchirimattom Hill–Chooralmala: Terrain, Downslope InSAR & Soil Characteristics",
        fontsize=14.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.935,
        f"{window_label}  |  Dashed Box: Primary Slide Zone  |  Relief-Weighted Color Shading",
        ha="center", fontsize=10, color="#444444",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.915])
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Plot] Saved publication downslope maps -> {out_png}")

# -----------------------------------------------------------------------------
# 7. Entry Point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Switch to "insar_outputs_post" for post-event downslope velocity & displacement
    INSAR_DIR = "insar_outputs"
    tag = "post" if "post" in INSAR_DIR else "pre"

    soil_files = fetch_soilgrids_wcs(BBOX, depth="5-15cm")
    fetch_gfw_tree_cover_loss(BBOX, label="aoi")
    fetch_gfw_tree_cover_loss(SLIDE_BBOX, label="slide_zone")
    fetch_bhuvan_wms(BBOX)
    label = "Post-Event Window" if tag == "post" else "Pre-Event Window"
    build_readable_maps(
        soil_files,
        vel_tif=os.path.join(INSAR_DIR, "los_velocity_mm_yr.tif"),
        disp_nc=os.path.join(INSAR_DIR, "sbas_disp_cum_m.nc"),
        dem_tif="insar_outputs/dem.tif",
        out_png=os.path.join(OUT_DIR, f"standard_maps_downslope_{tag}.png"),
        window_label=label,
        insar_clip_q=0.90,  # lower to 0.85 if you want even stronger red/blue contrast
    )