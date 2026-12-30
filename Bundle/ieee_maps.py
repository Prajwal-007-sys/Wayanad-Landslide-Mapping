"""IEEE double-column figure: terrain, downslope InSAR and soil context."""
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr
from matplotlib.cm import ScalarMappable
from matplotlib.colors import (BoundaryNorm, LightSource, LinearSegmentedColormap,
                               ListedColormap, Normalize, TwoSlopeNorm)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------- configuration
INSAR_DIR = "insar_outputs"            # "insar_outputs_post" for post-event
DEM_TIF = "insar_outputs/dem.tif"
AUX_DIR = "aux_data"
BBOX = [76.085, 11.415, 76.190, 11.515]          # [W, S, E, N]
SLIDE_BBOX = [76.125, 11.455, 76.148, 11.476]

INC_DEG, HDG_DEG = 43.0, -167.0        # Sentinel-1 descending IW3
MIN_DOT = 0.2                          # mask |s.l| below this
LOS_SIGN = 1.0                         # +1 if positive LOS = toward satellite, else -1
CLIP_Q = 0.95                          # symmetric InSAR colour limit (quantile of |value|)
DEM_SMOOTH_M = 30.0                    # Gaussian sigma for slope/aspect; 0 = off
CELL_M = 90.0                          # InSAR display cell (block median); 0 = full res
MIN_VALID_FRAC = 0.25                  # cell left blank below this valid fraction

TAG = "post" if "post" in INSAR_DIR else "pre"
MASK_COLOR = "#ffffff"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "pdf.fonttype": 42,                # embed TrueType fonts
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------- data helpers
def fetch_soil(prop):
    """Return the SoilGrids 5-15 cm GeoTIFF path, downloading it if absent."""
    path = os.path.join(AUX_DIR, f"soilgrids_{prop}_5-15cm.tif")
    if os.path.exists(path):
        return path
    w, s, e, n = BBOX
    crs_url = "http://www.opengis.net/def/crs/EPSG/0/4326"
    try:
        r = requests.get(
            f"https://maps.isric.org/mapserv?map=/map/{prop}.map",
            params={"SERVICE": "WCS", "VERSION": "2.0.1", "REQUEST": "GetCoverage",
                    "COVERAGEID": f"{prop}_5-15cm_mean", "FORMAT": "image/tiff",
                    "SUBSET": [f"long({w},{e})", f"lat({s},{n})"],
                    "SUBSETTINGCRS": crs_url, "OUTPUTCRS": crs_url},
            timeout=60)
        r.raise_for_status()
        if "tiff" not in r.headers.get("Content-Type", "").lower():
            raise ValueError("response is not a GeoTIFF")
        with open(path, "wb") as f:
            f.write(r.content)
        return path
    except Exception as exc:
        print(f"[SoilGrids] {prop} unavailable: {exc}")
        return None


def load_disp_mm(path):
    """Last-minus-first LOS displacement (mm), north-up, with georeferencing."""
    with xr.open_dataset(path) as ds:
        dates = pd.to_datetime(ds["date"].values)
        da = ds["VV"]
        arr = (da.isel(date=-1) - da.isel(date=0)).transpose("y", "x").values
        arr = arr.astype(np.float32) * 1000.0
        x, y = ds["x"].values.astype(float), ds["y"].values.astype(float)
        sr = ds["spatial_ref"].attrs if "spatial_ref" in ds else {}
        crs = CRS.from_user_input(sr.get("crs_wkt") or sr.get("spatial_ref")
                                  or da.attrs.get("crs") or "EPSG:32643")
    if x[1] < x[0]:
        x, arr = x[::-1], arr[:, ::-1]
    if y[1] > y[0]:
        y, arr = y[::-1], arr[::-1, :]
    dx, dy = abs(np.median(np.diff(x))), abs(np.median(np.diff(y)))
    tf = from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy)
    return (np.ascontiguousarray(arr), tf, crs,
            str(dates[0].date()), str(dates[-1].date()))


def smooth_dem(z, sigma_px):
    """NaN-aware Gaussian smoothing."""
    good = np.isfinite(z)
    num = gaussian_filter(np.where(good, z, 0.0), sigma_px)
    den = gaussian_filter(good.astype(float), sigma_px)
    return np.where(good, num / np.maximum(den, 1e-9), np.nan)


with rasterio.open(DEM_TIF) as ref:
    dem = np.ma.filled(ref.read(1, masked=True).astype(np.float32), np.nan)
    tf, crs = ref.transform, ref.crs
    bounds = ref.bounds

if not (tf.a > 0 and tf.e < 0 and tf.b == 0 and tf.d == 0):
    raise ValueError("DEM must be a north-up, unrotated grid")

is_geo = bool(crs and crs.is_geographic)
lat_mid = 0.5 * (bounds.bottom + bounds.top)
coslat = np.cos(np.radians(lat_mid))
dx = tf.a * (111320 * coslat if is_geo else 1.0)
dy = -tf.e * (110540 if is_geo else 1.0)
extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]


def align(src, src_tf=None, src_crs=None, method=Resampling.nearest):
    dst = np.full(dem.shape, np.nan, dtype=np.float32)
    if isinstance(src, str):
        with rasterio.open(src) as f:
            reproject(rasterio.band(f, 1), dst, src_transform=f.transform,
                      src_crs=f.crs, src_nodata=f.nodata, dst_transform=tf,
                      dst_crs=crs, resampling=method, dst_nodata=np.nan)
    else:
        reproject(src, dst, src_transform=src_tf, src_crs=src_crs,
                  src_nodata=np.nan, dst_transform=tf, dst_crs=crs,
                  resampling=method, dst_nodata=np.nan)
    return dst


# ---------------------------------------------------------- terrain and LOS
# A high share of identical neighbours means the DEM was upsampled blockily.
flat = np.mean(np.diff(dem, axis=1)[np.isfinite(np.diff(dem, axis=1))] == 0)
print(f"[DEM] pixel = {dx:.1f} x {dy:.1f} m | identical E-W neighbours = {100 * flat:.1f}%")

z = smooth_dem(dem, (DEM_SMOOTH_M / dy, DEM_SMOOTH_M / dx)) if DEM_SMOOTH_M else dem
z_fill = np.where(np.isfinite(z), z, np.nanmedian(z))
g_row, g_col = np.gradient(z_fill, dy, dx)
dz_dN, dz_dE = -g_row, g_col
smag = np.hypot(dz_dE, dz_dN)
slope = np.where(np.isfinite(dem), np.degrees(np.arctan(smag)), np.nan)

vec_len = np.sqrt(smag**2 + smag**4)
ok = np.isfinite(dem) & (vec_len > 1e-8)
safe = np.where(ok, vec_len, 1.0)
inc, hdg = np.radians(INC_DEG), np.radians(HDG_DEG)
l_e, l_n, l_u = -np.sin(inc) * np.cos(hdg), np.sin(inc) * np.sin(hdg), np.cos(inc)
dot = (-dz_dE * l_e - dz_dN * l_n - smag**2 * l_u) / safe
dot = np.where(ok & (np.abs(dot) >= MIN_DOT), dot, np.nan)


# ---------------------------------------------------------------- display grid
def block_median(a):
    """Median of valid pixels per display cell. No gap filling or interpolation."""
    ky = max(int(round(CELL_M / dy)), 1) if CELL_M else 1
    kx = max(int(round(CELL_M / dx)), 1) if CELL_M else 1
    ny, nx = int(np.ceil(a.shape[0] / ky)), int(np.ceil(a.shape[1] / kx))
    pad = np.full((ny * ky, nx * kx), np.nan, dtype=np.float32)
    pad[:a.shape[0], :a.shape[1]] = a
    blocks = pad.reshape(ny, ky, nx, kx).swapaxes(1, 2).reshape(ny, nx, ky * kx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(blocks, axis=2)
    frac = np.isfinite(blocks).mean(axis=2)
    ext = [tf.c, tf.c + nx * kx * tf.a, tf.f + ny * ky * tf.e, tf.f]
    return np.where(frac >= MIN_VALID_FRAC, med, np.nan), ext


def stats(a, name):
    """Full-resolution statistics for the AOI and the slide box."""
    rows, cols = np.indices(a.shape)
    lon, lat = tf.c + (cols + 0.5) * tf.a, tf.f + (rows + 0.5) * tf.e
    if not is_geo:
        from rasterio.warp import transform
        lon, lat = transform(crs, "EPSG:4326", lon.ravel(), lat.ravel())
        lon, lat = np.reshape(lon, a.shape), np.reshape(lat, a.shape)
    w, s, e, n = SLIDE_BBOX
    box = (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
    out = []
    for region, sel in (("AOI", np.ones(a.shape, bool)), ("Slide box", box)):
        v = a[sel & np.isfinite(a)]
        q = np.percentile(v, [25, 50, 75]) if v.size else [np.nan] * 3
        out.append({"variable": name, "region": region,
                    "valid_pct": 100 * v.size / max(sel.sum(), 1),
                    "p25": q[0], "median": q[1], "p75": q[2]})
    return out


def sym_norm(a, floor):
    v = np.abs(a[np.isfinite(a)])
    lim = max(float(np.quantile(v, CLIP_Q)), floor) if v.size else floor
    return TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)


def q_norm(a, lo=0.02, hi=0.98):
    a0, a1 = np.nanquantile(a, [lo, hi])
    return Normalize(float(a0), float(max(a1, a0 + 1e-3)))


# ---------------------------------------------------------------- panels
terrain = LinearSegmentedColormap.from_list(
    "land", plt.get_cmap("terrain")(np.linspace(0.24, 0.92, 256)))
# Pale-yellow zero stays distinct from white (no data).
diverging = plt.get_cmap("RdYlBu_r")

panels, table = [], []
panels.append(dict(title="Elevation (m)", data=dem, ext=extent, cmap=terrain,
                   norm=q_norm(dem, 0.01, 0.99), extend="both", shade=True))
panels.append(dict(title="Slope (°)", data=slope, ext=extent,
                   cmap=plt.get_cmap("YlOrRd"), norm=Normalize(0, 45), extend="max"))

vel_path = os.path.join(INSAR_DIR, "los_velocity_mm_yr.tif")
if os.path.exists(vel_path):
    v = LOS_SIGN * align(vel_path) / dot
    table += stats(v, "velocity_mm_yr")
    vd, ve = block_median(v)
    panels.append(dict(title="Downslope vel. (mm/yr)", data=vd, ext=ve,
                       cmap=diverging, norm=sym_norm(vd, 5.0), extend="both"))

period = "n/a"
disp_path = os.path.join(INSAR_DIR, "sbas_disp_cum_m.nc")
if os.path.exists(disp_path):
    arr, stf, scrs, d0, d1 = load_disp_mm(disp_path)
    period = f"{d0} to {d1}"
    d = LOS_SIGN * align(arr, stf, scrs) / dot
    table += stats(d, "cum_disp_mm")
    dd, de = block_median(d)
    panels.append(dict(title="Cum. displacement (mm)", data=dd, ext=de,
                       cmap=diverging, norm=sym_norm(dd, 10.0), extend="both"))

os.makedirs(AUX_DIR, exist_ok=True)
for prop, scale, title, cmap in (("clay", 0.1, "Clay content (%)", "YlOrBr"),
                                 ("bdod", 0.01, "Bulk density (g/cm³)", "BuPu")):
    path = fetch_soil(prop)
    if path:
        a = align(path) * scale
        a = np.where(a > 0, a, np.nan)
        panels.append(dict(title=title, data=a, ext=extent, cmap=plt.get_cmap(cmap),
                           norm=q_norm(a), extend="both"))

path = fetch_soil("phh2o")
if path:
    ph = align(path) * 0.1
    ph = np.where(ph > 0, ph, np.nan)
    # SoilGrids pH comes in 0.1 steps: show discrete classes, one hue.
    lo, hi = np.nanmin(ph), np.nanmax(ph)
    edges = np.arange(np.floor(lo * 10 + 1e-3) - 0.5,
                      np.ceil(hi * 10 - 1e-3) + 1.0) / 10
    cmap = ListedColormap(plt.get_cmap("GnBu")(np.linspace(0.15, 0.85, len(edges) - 1)))
    panels.append(dict(title="Soil pH (H$_2$O)", data=ph, ext=extent, cmap=cmap,
                       norm=BoundaryNorm(edges, cmap.N), extend="neither",
                       ticks=(edges[:-1] + edges[1:]) / 2, fmt="%.1f"))

# ---------------------------------------------------------------- figure layout
FIG_W = 7.16                                    # IEEE double column (in)
LEFT, RIGHT, HGAP, TOP, BELOW = 0.46, 0.10, 0.13, 0.07, 0.80
pw = (FIG_W - LEFT - RIGHT - 3 * HGAP) / 4
aspect = 1 / coslat if is_geo else 1.0
ph_in = pw * (bounds.top - bounds.bottom) * aspect / (bounds.right - bounds.left)
FIG_H = TOP + 2 * (ph_in + BELOW)
fig = plt.figure(figsize=(FIG_W, FIG_H))


def rect(x, y, w, h):
    return [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]


light = LightSource(azdeg=315, altdeg=45)
hs = light.hillshade(np.where(np.isfinite(dem), dem, np.nanmedian(dem)), dx=dx, dy=dy)
sw, ss, se, sn = SLIDE_BBOX
box_x, box_y = [sw, se, se, sw, sw], [ss, ss, sn, sn, ss]
if not is_geo:
    from rasterio.warp import transform
    box_x, box_y = transform("EPSG:4326", crs, box_x, box_y)

for i, p in enumerate(panels):
    row, col = divmod(i, 4)
    x0 = LEFT + col * (pw + HGAP)
    y0 = FIG_H - TOP - (row + 1) * ph_in - row * BELOW
    ax = fig.add_axes(rect(x0, y0, pw, ph_in))
    cmap = p["cmap"].copy()
    cmap.set_bad(MASK_COLOR)
    if p.get("shade"):
        rgb = cmap(p["norm"](np.ma.masked_invalid(p["data"])))[..., :3]
        rgb = rgb * (0.75 + 0.25 * hs)[..., None]
        rgb[~np.isfinite(p["data"])] = 1.0
        ax.imshow(rgb, extent=p["ext"], interpolation="antialiased")
    else:
        ax.imshow(np.ma.masked_invalid(p["data"]), extent=p["ext"], cmap=cmap,
                  norm=p["norm"], interpolation="antialiased",
                  interpolation_stage="rgba")
    ax.plot(box_x, box_y, color="k", ls="--", lw=0.9,
            path_effects=[pe.Stroke(linewidth=2.2, foreground="w"), pe.Normal()])
    ax.set_xlim(bounds.left, bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)
    ax.set_aspect("auto")
    if is_geo:
        ax.set_xticks([76.11, 76.14, 76.17], ["76.11°E", "76.14°E", "76.17°E"])
        ax.set_yticks([11.43, 11.46, 11.49], ["11.43°N", "11.46°N", "11.49°N"])
    else:
        ax.locator_params(nbins=3)
        ax.ticklabel_format(style="plain", useOffset=False)
    if col:
        ax.tick_params(labelleft=False)
    else:
        plt.setp(ax.get_yticklabels(), rotation=90, va="center")

    cax = fig.add_axes(rect(x0 + 0.07 * pw, y0 - 0.31, 0.86 * pw, 0.065))
    cb = fig.colorbar(ScalarMappable(norm=p["norm"], cmap=cmap), cax=cax,
                      orientation="horizontal", extend=p["extend"])
    cb.outline.set_linewidth(0.5)
    if "ticks" in p:
        cb.set_ticks(p["ticks"], labels=[p["fmt"] % t for t in p["ticks"]])
        cb.ax.minorticks_off()
    else:
        cb.locator = matplotlib.ticker.MaxNLocator(5)
        cb.update_ticks()
    fig.text((x0 + pw / 2) / FIG_W, (y0 - 0.66) / FIG_H,
             f"({chr(97 + i)}) {p['title']}", ha="center", va="center", fontsize=8)

    if i == 0:                                  # 2 km scale bar and north arrow
        km2 = 2000 / (111320 * coslat) if is_geo else 2000.0
        bx = bounds.left + 0.06 * (bounds.right - bounds.left)
        by = bounds.bottom + 0.07 * (bounds.top - bounds.bottom)
        halo = [pe.withStroke(linewidth=2.5, foreground="w")]
        ax.plot([bx, bx + km2], [by, by], "k", lw=1.5, path_effects=halo)
        ax.text(bx + km2 / 2, by, "2 km", ha="center", va="bottom",
                fontsize=6.5, path_effects=halo)
        ax.annotate("N", xy=(0.92, 0.96), xytext=(0.92, 0.80),
                    xycoords="axes fraction", ha="center", fontsize=7,
                    path_effects=halo, arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))

# Legend in the eighth slot
x0 = LEFT + 3 * (pw + HGAP)
y0 = FIG_H - TOP - 2 * ph_in - BELOW
lax = fig.add_axes(rect(x0, y0, pw, ph_in))
lax.axis("off")
lax.legend(handles=[
    Line2D([], [], color="k", ls="--", lw=0.9, label="Primary slide zone"),
    Patch(fc=MASK_COLOR, ec="0.4", lw=0.5, label="Masked / no data (c, d)"),
], loc="center", frameon=False, fontsize=7.5, handlelength=1.8)

stem = os.path.join(AUX_DIR, f"fig_downslope_ieee_{TAG}")
fig.savefig(stem + ".pdf", dpi=600)
fig.savefig(stem + ".png", dpi=600)
plt.close(fig)

# ---------------------------------------------------------------- report
if table:
    df = pd.DataFrame(table)
    df.to_csv(stem + "_stats.csv", index=False)
    print(df.round(2).to_string(index=False))

cell = f"block median over {CELL_M:.0f} m cells (blank below {MIN_VALID_FRAC:.0%} valid pixels)" \
    if CELL_M else "full resolution"
caption = (
    f"Terrain, InSAR-derived downslope motion, and soil properties of the Punchirimattom "
    f"Hill-Chooralmala area ({TAG}-event window). (a) Copernicus DEM elevation. (b) Slope. "
    f"(c) Downslope velocity and (d) cumulative downslope displacement ({period}) from "
    f"Sentinel-1 descending IW3 data (incidence {INC_DEG:.0f} deg, heading {HDG_DEG:.0f} deg). "
    f"Positive values are downslope. Pixels with |s.l| < {MIN_DOT} are masked. Display: {cell}; "
    f"colour limits at the {CLIP_Q * 100:.0f}th percentile of absolute value. "
    + (f"Slope and aspect use a DEM smoothed with a {DEM_SMOOTH_M:.0f} m Gaussian. "
       if DEM_SMOOTH_M else "")
    + "(e)-(g) SoilGrids 2.0 mean clay content, bulk density, and pH at 5-15 cm."
)
with open(stem + "_caption.txt", "w", encoding="utf-8") as f:
    f.write(caption + "\n")
print(f"Saved -> {stem}.pdf / .png / _caption.txt")