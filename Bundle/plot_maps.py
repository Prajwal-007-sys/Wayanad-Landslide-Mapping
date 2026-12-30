import os
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import rasterio
import matplotlib.pyplot as plt
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --- Config (switch INSAR_DIR to "insar_outputs_post" for post-event) ---
INSAR_DIR = "insar_outputs"
DEM_TIF = "insar_outputs/dem.tif"
AUX_DIR = "aux_data"
SLIDE_BBOX = [76.125, 11.455, 76.148, 11.476]  # [W, S, E, N]
INC_DEG, HDG_DEG, MIN_DOT = 43.0, -167.0, 0.2
CLIP_Q = 0.75  # lower (e.g. 0.70) for stronger red/blue contrast
TAG = "post" if "post" in INSAR_DIR else "pre"
WINDOW = "Post-Event Window" if TAG == "post" else "Pre-Event Window"

# --- Load reference DEM & compute slope + radar downslope factor ---
with rasterio.open(DEM_TIF) as ref:
    dem = np.ma.filled(ref.read(1, masked=True).astype(np.float32), np.nan)
    extent = [ref.bounds.left, ref.bounds.right, ref.bounds.bottom, ref.bounds.top]
    tf, crs = ref.transform, ref.crs
    lat_mid = 0.5 * (ref.bounds.bottom + ref.bounds.top)
    is_geo = bool(crs and crs.is_geographic)
    dx = abs(tf.a) * (111320 * np.cos(np.radians(lat_mid)) if is_geo else 1.0)
    dy = abs(tf.e) * (110540 if is_geo else 1.0)
    y_desc, x_asc = tf.e < 0, tf.a > 0

gy, gx = np.gradient(np.where(np.isfinite(dem), dem, np.nanmedian(dem)), dy, dx)
slope = np.degrees(np.arctan(np.hypot(gx, gy)))
dz_dN, dz_dE = (-gy if y_desc else gy), (gx if x_asc else -gx)
smag = np.hypot(dz_dE, dz_dN)
vec_len = np.sqrt(smag**2 + smag**4)
ok = np.isfinite(dem) & (vec_len > 1e-8)

inc, hdg = np.radians(INC_DEG), np.radians(HDG_DEG)
safe_len = np.where(ok, vec_len, 1.0)
dot = (
    np.where(ok, -dz_dE / safe_len, np.nan) * (-np.sin(inc) * np.cos(hdg))
    + np.where(ok, -dz_dN / safe_len, np.nan) * (np.sin(inc) * np.sin(hdg))
    + np.where(ok, -(smag**2) / safe_len, np.nan) * np.cos(inc)
)
dot = np.where(np.abs(dot) >= MIN_DOT, dot, np.nan)

# --- Helpers ---
def align(src, src_tf=None, src_crs=None, scale=1.0, method=Resampling.bilinear):
    dst = np.full(dem.shape, np.nan, dtype=np.float32)
    if isinstance(src, str):
        with rasterio.open(src) as f:
            reproject(rasterio.band(f, 1), dst, src_transform=f.transform, src_crs=f.crs,
                      dst_transform=tf, dst_crs=crs, resampling=method, dst_nodata=np.nan)
    else:
        reproject(src, dst, src_transform=src_tf, src_crs=src_crs,
                  dst_transform=tf, dst_crs=crs, resampling=method,
                  src_nodata=np.nan, dst_nodata=np.nan)
    return dst * scale

def load_disp_mm(path):
    with xr.open_dataset(path) as ds:
        dates = pd.to_datetime(ds["date"].values)
        arr = (ds["VV"].isel(date=-1).values - ds["VV"].isel(date=0).values).astype(np.float32) * 1000.0
        x, y = np.asarray(ds["x"].values, float), np.asarray(ds["y"].values, float)
        if x[1] < x[0]: x, arr = x[::-1], arr[:, ::-1]
        if y[1] > y[0]: y, arr = y[::-1], arr[::-1, :]
        dx_, dy_ = abs(float(np.median(np.diff(x)))), abs(float(np.median(np.diff(y))))
        stf = from_origin(x[0] - dx_ / 2, y[0] + dy_ / 2, dx_, dy_)
        sr = ds["spatial_ref"].attrs if "spatial_ref" in ds else {}
        scrs = CRS.from_user_input(sr.get("crs_wkt") or sr.get("spatial_ref") or ds["VV"].attrs.get("crs") or "EPSG:32643")
    return np.ascontiguousarray(arr), stf, scrs, str(dates[0].date()), str(dates[-1].date())

def smooth3(a):
    p = np.pad(a, 1, constant_values=np.nan)
    s = np.stack([p[r:r + a.shape[0], c:c + a.shape[1]] for r in range(3) for c in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.where(np.isfinite(a), np.nanmedian(s, axis=0), np.nan)

def qnorm(a, qlo=0.02, qhi=0.98):
    lo, hi = np.nanquantile(a, [qlo, qhi])
    return Normalize(float(lo), float(hi if hi > lo else lo + 1.0))

def sym_norm(a, floor):
    lim = max(float(np.nanquantile(np.abs(a), CLIP_Q)), floor) if np.isfinite(a).any() else floor
    return TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

# --- Build panels: (title, data, cmap, norm, unit, extend) ---
panels = [
    ("Surface Elevation\nCopernicus DEM Terrain", dem, "terrain", qnorm(dem, 0.01, 0.99), "Elevation (m)", "both"),
    ("Terrain Slope\nLocal Surface Steepness", slope, "YlOrRd", Normalize(0, 45), "Slope (°)", "max"),
]

vel_path = os.path.join(INSAR_DIR, "los_velocity_mm_yr.tif")
if os.path.exists(vel_path):
    v = smooth3(align(vel_path, method=Resampling.nearest) / dot)
    panels.append(("Downslope Velocity\n+ Downhill  |  − Upslope", v, "RdBu_r", sym_norm(v, 5.0), "Velocity (mm/yr)", "both"))

disp_path = os.path.join(INSAR_DIR, "sbas_disp_cum_m.nc")
if os.path.exists(disp_path):
    d_arr, stf, scrs, d0, d1 = load_disp_mm(disp_path)
    d = smooth3(align(d_arr, stf, scrs, method=Resampling.nearest) / dot)
    panels.append((f"Cumulative Downslope Disp.\n{d0} to {d1}", d, "RdBu_r", sym_norm(d, 10.0), "Displacement (mm)", "both"))

soil_cfg = [
    ("clay", 0.1, "Soil Clay Content (5–15 cm)\nHigher = More Water Retention", "YlOrBr", "Clay (%)"),
    ("bdod", 0.01, "Soil Bulk Density (5–15 cm)\nLower = Looser / More Porous", "magma_r", "Density (g/cm³)"),
]
for key, scale, title, cmap, unit in soil_cfg:
    path = os.path.join(AUX_DIR, f"soilgrids_{key}_5-15cm.tif")
    if os.path.exists(path):
        arr = align(path, scale=scale)
        panels.append((title, arr, cmap, qnorm(arr), unit, "both"))

ph_path = os.path.join(AUX_DIR, "soilgrids_phh2o_5-15cm.tif")
if os.path.exists(ph_path):
    ph = align(ph_path, scale=0.1)
    lo, hi = np.nanquantile(ph, [0.02, 0.98])
    if hi - lo < 0.1: lo, hi = lo - 0.1, hi + 0.1
    panels.append(("Soil pH (H₂O, 5–15 cm)\nBlue: More Acidic  |  Red: Less Acidic",
                   ph, "RdBu_r", TwoSlopeNorm(vmin=float(lo), vcenter=0.5 * float(lo + hi), vmax=float(hi)), "pH", "both"))

# --- Plot ---
fig, axes = plt.subplots(2, 4, figsize=(19, 9.6), dpi=150, facecolor="white")
sw, ss, se, sn = SLIDE_BBOX

for i, (ax, (title, data, cmap_name, norm, unit, ext)) in enumerate(zip(axes.ravel(), panels)):
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("#dde1e6")  # clear light-grey ONLY for masked/missing pixels
    im = ax.imshow(data, extent=extent, origin="upper", cmap=cmap, norm=norm, interpolation="nearest")
    ax.plot([sw, se, se, sw, sw], [ss, ss, sn, sn, ss], "k--", lw=1.6)
    ax.set_title(f"({chr(97 + i)}) {title}", fontsize=10.5, fontweight="bold", pad=7)
    ax.set_xlabel("Longitude (°E)", fontsize=8)
    ax.set_ylabel("Latitude (°N)", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, shrink=0.78, pad=0.03, extend=ext).set_label(unit, fontsize=8)

# 8th slot: minimal symbol key
for ax in axes.ravel()[len(panels):]:
    ax.axis("off")
axes.ravel()[-1].legend(
    handles=[
        Line2D([0], [0], color="k", ls="--", lw=1.6, label="Primary Slide Zone"),
        Patch(facecolor="#dde1e6", edgecolor="#999999", label="Masked / No Radar Data"),
    ],
    loc="center", frameon=True, facecolor="#f7f8fa", edgecolor="#d0d4dc", fontsize=9.5, title="Map Key",
)

# Title + required context below the graphs
fig.suptitle(f"Punchirimattom Hill–Chooralmala: Terrain, Downslope InSAR & Soil Context ({WINDOW})",
             fontsize=13.5, fontweight="bold", y=0.97)
context = (
    f"How to read these maps  •  InSAR panels (c–d): Sentinel-1 descending IW3 (θ={INC_DEG:.0f}°, α={HDG_DEG:.0f}°) projected downslope; "
    f"positive (red) = downhill motion, negative (blue) = upslope, white = near-zero/stable ground.\n"
    f"Light grey = masked slopes (|s·l| < {MIN_DOT}) or low-coherence/NoData pixels. "
    f"Display stretch: InSAR clipped at ±{int(CLIP_Q*100)}th pct. with 3×3 median (display only); "
    "arrows mark clipped extremes. Soil panels (e–g): ISRIC SoilGrids 2.0 (5–15 cm mean, 2nd–98th pct.)."
)
fig.text(0.5, 0.015, context, ha="center", va="bottom", fontsize=8.8, color="#333333",
         linespacing=1.45, bbox=dict(boxstyle="round,pad=0.5", facecolor="#f7f8fa", edgecolor="#d0d4dc"))

plt.tight_layout(rect=[0, 0.08, 1, 0.94])
out_png = os.path.join(AUX_DIR, f"standard_maps_downslope_{TAG}.png")
plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved -> {out_png}")