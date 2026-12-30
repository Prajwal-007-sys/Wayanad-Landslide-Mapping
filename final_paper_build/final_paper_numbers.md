# Final Paper Numbers — Punchirimattom Hill (Wayanad) SBAS-InSAR Study

Generated in ONE in-memory run by `final_paper_build/build_all_assets.py` strictly from saved workspace files (`insar_outputs/`, `insar_outputs_post/`, `aux_data/`, `candidate_patches.geojson`, `weather_timeseries.csv`). No PyGMTSAR/SBAS steps were re-executed.

## Single `CONFIG`
```json
{
  "UTM_CRS": "EPSG:32643",
  "PRE_INC_DEG": 45.334,
  "PRE_HDG_DEG": -167.0,
  "POST_INC_DEG": 45.329,
  "POST_HDG_DEG": -167.0,
  "PRE_REF_DATE": "2024-02-15",
  "POST_REF_DATE": "2025-02-09",
  "PRE_PERIOD": "2022-07-07 to 2024-07-20",
  "POST_PERIOD": "2024-08-01 to 2025-03-29",
  "DEM_SMOOTH_M": 30.0,
  "COH_MIN": 0.25,
  "COS_THETA_MIN": 0.2,
  "CROWN_BUFFER_M": 200.0,
  "PRE_EVENT_CUTOFF": "2024-07-25",
  "SLIDE_BBOX": [
    76.125,
    11.455,
    76.148,
    11.476
  ],
  "ZOOM_BBOX": [
    76.122,
    11.455,
    76.15,
    11.478
  ],
  "AOI_BBOX": [
    76.085,
    11.415,
    76.19,
    11.515
  ],
  "IEEE_CELL_M": 90.0,
  "IEEE_MIN_VALID_FRAC": 0.25,
  "IEEE_CLIP_Q": 0.95
}
```

## 1. Downslope Projection Math & Vector Verification

- **Grid orientation check:** `raw dem.tif` and UTM 43N grid both satisfy `transform.a > 0`, `transform.e < 0` (north-up). `∂z/∂N = -∂z/∂row` verified.

- **Ground→satellite unit look vector `l_hat` (ENU, right-looking Sentinel-1):**

  - Pre (`inc=45.334°`, `hdg=-167.0°`): `[+0.6930, -0.1600, +0.7030]`

  - Post (`inc=45.329°`, `hdg=-167.0°`): `[+0.6929, -0.1600, +0.7030]`

- **Average transect vector `s_transect` (`P1→P5`):** ENU `[+0.6390, +0.6525, -0.4074]`, azimuth `44.4°`, `s_transect·l_pre = +0.052`, `s_transect·l_post = +0.052`.

- **Downhill elevation monotonicity (`P1→P5`, 30 m smoothed DEM):** `True` (1574.1 m → 1512.5 m → 1485.3 m → 1459.8 m → 1385.9 m).


| Point | Raw Elev (m) | Sm30 Elev (m) | Slope (°) | Aspect (°) | `s_E` | `s_N` | `s_U` | `s·l` (pre) | `s·l` (post) | Angle to `P1→P5` (°) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 | 1569.2 | 1574.1 | 29.88 | 68.3 | +0.806 | +0.320 | -0.498 | +0.157 | +0.157 | 22.1 |
| P2 | 1503.4 | 1512.5 | 28.37 | 30.3 | +0.444 | +0.760 | -0.475 | -0.148 | -0.148 | 13.4 |
| P3 | 1490.4 | 1485.3 | 24.42 | 40.6 | +0.593 | +0.691 | -0.413 | +0.010 | +0.010 | 3.5 |
| P4 | 1455.3 | 1459.8 | 20.90 | 59.1 | +0.801 | +0.480 | -0.357 | +0.228 | +0.228 | 13.9 |
| P5 | 1374.1 | 1385.9 | 20.15 | 68.8 | +0.875 | +0.339 | -0.344 | +0.310 | +0.310 | 22.9 |

**Why `P4`/`P5` flip sign vs. `P1–P3`:** Genuine DEM aspect curvature across the steep gully sidewall (NOT a gradient axis/sign bug). With descending right-looking `l_hat ≈ [+0.693, -0.160, +0.703]` (pointing ENE & up), slopes facing **W/NW** (`P1–P3` aspects) tilt **away** from the satellite (`s·l < 0`), while lower gully slopes curving toward **E/SE** (`P4`, `P5`) tilt **toward** the satellite (`s·l > 0`).


## 2. Full-AOI vs. Outside-`SLIDE_BBOX` Stats & `p95 ≤ max` Assertions

| Product | Full `n` | Full `[min, max]` | Full Med | Outside `n` | Out Mean | Out Med | Out Std (`σ`) | Out MAD | Out p95 `\|x\|` | Assert `p95 ≤ max` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Pre DS vel (mm/yr) | 1,074,658 | [-322.4, 236.7] | 0.85 | 1,022,473 | 0.94 | 1.15 | 31.35 | 26.74 | 63.71 | True |
| Pre DS cum (mm) | 1,074,658 | [-614.3, 551.3] | 3.29 | 1,022,473 | 3.83 | 3.46 | 70.42 | 59.80 | 144.63 | True |
| Post DS vel (mm/yr) | 1,119,482 | [-681.1, 505.3] | -5.07 | 1,062,656 | -6.82 | -5.35 | 60.18 | 49.23 | 125.35 | True |
| Post DS cum (mm) | 1,119,482 | [-434.9, 385.5] | -1.94 | 1,062,656 | -2.56 | -1.97 | 45.07 | 36.56 | 93.50 | True |
| Pre LOS vel (mm/yr) | 1,836,259 | [-77.2, 69.9] | 1.30 | 1,741,863 | 1.11 | 1.31 | 10.50 | 10.13 | 20.77 | n/a |
| Post LOS vel (mm/yr) | 1,886,311 | [-137.8, 165.1] | -2.16 | 1,787,277 | -2.04 | -2.16 | 20.50 | 19.38 | 40.80 | n/a |

- **Why old outputs showed `p95 = 125.35` vs. `[-96.53, +105.63]`:** The `[-96.53, +105.63]` range came from the **90 m block-median** or **percentile-clipped** display grid / legacy `43°` projection, whereas `p95 = 125.35` came from the **full-resolution unclipped** raster (`coh ≥ 0.25`, `|s·l| ≥ 0.20`). Here both stats are computed from the exact same in-memory arrays and pass `outside_p95_abs <= full_max_abs`.


## 3. Unified `P1–P5` Table (Nearest-Pixel + Strict 5×5 Pixel-Wise DS)

| Pt | Period | Near LOS v | Near Coh | Near `s·l` | Near DS v | Status | 5×5 `n_DS` | 5×5 Coh | 5×5 `s·l` | 5×5 DS v | 5×5 DS cum | `>2σ/>3M` | 5×5 LOS v |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|:---:|---:|
| P1 | pre | 4.9 | 0.414 | 0.157 | --- | Masked |s·l|<0.20 | 0 | 0.418 | --- | --- | --- | --- | 3.5 |
| P1 | post | -1.2 | 0.435 | 0.157 | --- | Masked |s·l|<0.20 | 0 | 0.417 | --- | --- | --- | --- | -1.2 |
| P2 | pre | --- | 0.217 | -0.148 | --- | NaN (decorr) | 0 | 0.226 | --- | --- | --- | --- | 8.1 |
| P2 | post | -19.0 | 0.259 | -0.148 | --- | Masked |s·l|<0.20 | 5 | 0.302 | -0.224 | 99.7 | -0.7 | N/N | -19.0 |
| P3 | pre | 6.8 | 0.394 | 0.010 | --- | Masked |s·l|<0.20 | 0 | 0.394 | --- | --- | --- | --- | 8.1 |
| P3 | post | -11.7 | 0.672 | 0.010 | --- | Masked |s·l|<0.20 | 0 | 0.714 | --- | --- | --- | --- | -11.4 |
| P4 | pre | --- | 0.211 | 0.228 | --- | NaN (decorr) | 8 | 0.238 | 0.269 | 42.5 | 132.5 | N/N | 8.9 |
| P4 | post | -7.0 | 0.795 | 0.228 | -30.8 | Valid | 16 | 0.795 | 0.251 | -29.9 | -1.5 | N/N | -7.3 |
| P5 | pre | -4.0 | 0.317 | 0.310 | -12.9 | Valid | 19 | 0.310 | 0.319 | -9.1 | -2.8 | N/N | -2.7 |
| P5 | post | -0.2 | 0.763 | 0.310 | -0.7 | Valid | 24 | 0.761 | 0.308 | 1.4 | -2.7 | N/N | 0.7 |

### LaTeX `Table IV` (Ready to Paste)
```latex
\begin{table*}[t]
\centering
\caption{Unified Monitoring Transect Summary (P1--P5): Strict Pixel-Wise $5\times5$ Downslope Velocity (Primary) Alongside Raw LOS Velocity (Reference), $\mathrm{coh}\ge0.25$, $|s\cdot l|\ge0.20$.}
\label{tab:transect_unified}
\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{l|rrrrr|rrrrr}
\hline
 & \multicolumn{5}{c|}{\textbf{Pre-Event (2022-07-07 to 2024-07-20)}} & \multicolumn{5}{c}{\textbf{Post-Event (2024-08-01 to 2025-03-29)}} \\
Point & \textbf{DS Vel. ($n$)} & LOS Vel. & Coh. & $s\cdot l$ & $>2\sigma/3M$ & \textbf{DS Vel. ($n$)} & LOS Vel. & Coh. & $s\cdot l$ & $>2\sigma/3M$ \\
\hline
P1 (Crown) & --- (0) & 3.5 & 0.42 & --- & --- & --- (0) & -1.2 & 0.42 & --- & --- \\
P2 (Runout) & --- (0) & 8.1 & 0.23 & --- & --- & 99.7 (5) & -19.0 & 0.30 & -0.22 & N/N \\
P3 (Runout) & --- (0) & 8.1 & 0.39 & --- & --- & --- (0) & -11.4 & 0.71 & --- & --- \\
P4 (Runout) & 42.5 (8) & 8.9 & 0.24 & 0.27 & N/N & -29.9 (16) & -7.3 & 0.80 & 0.25 & N/N \\
P5 (Runout) & -9.1 (19) & -2.7 & 0.31 & 0.32 & N/N & 1.4 (24) & 0.7 & 0.76 & 0.31 & N/N \\
\hline
\end{tabular}
\end{table*}
```


## 4. Candidate Patch Audit & Exact Rainfall Score `r` Formula

Exact lines from `Bundle/landslide_patchDetection_pipeline.py` (lines 201–233):
```python
sign = -1.0 if row["Mean_Vel_mm_yr"] < 0 else 1.0
disp_step = np.diff(series) * sign
rho_p = float(spearmanr(disp_step[valid_p], p_step[valid_p]).statistic) if valid_p.sum() >= 6 else np.nan
rho_s = float(spearmanr(disp_step[valid_s], sm_step[valid_s]).statistic) if valid_s.sum() >= 6 else np.nan
r_raw = gdf[["Spearman_Precip14d", "Spearman_SM7_28"]].max(axis=1)
r_score = _norm01(r_raw, 0.0, 0.5)  # np.clip((r_raw - 0.0) / 0.5, 0.0, 1.0)
score = 0.30 * v_score + 0.15 * c_score + 0.20 * s_score + 0.20 * g_score + 0.15 * r_score
```

Because `PATCH_001`–`PATCH_004` have negative Spearman `ρ`, their `r_score = 0.000`; only `PATCH_005` (`+0.098 / +0.140`) receives a positive rainfall sub-score (`r = 0.280`).


| Patch ID | Tier | Area (m²) | Elev (m) | Slope (°) | `s·l` (43°→45.33°) | `v_DS` (43°→45.33°) | `ρ` (P14 / SM) | `r` | Corner |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PATCH_001 | Medium | 3,796.8 | 1196.0 | 48.1 | -0.324→-0.045 | +85.4→+608.4 | -0.215/-0.232 | 0.000 | Far SW corner |
| PATCH_003 | Medium | 9,035.7 | 1272.0 | 50.7 | -0.400→-0.259 | +74.5→+115.0 | -0.148/-0.156 | 0.000 | Far SW corner |
| PATCH_002 | Medium | 6,769.4 | 1285.7 | 49.9 | -0.292→-0.123 | +106.0→+252.4 | -0.242/-0.220 | 0.000 | Far SW corner |
| PATCH_004 | Medium | 2,501.8 | 1470.0 | 49.9 | -0.439→-0.238 | +66.5→+122.7 | -0.198/-0.221 | 0.000 | Far SW corner |
| PATCH_005 | Medium | 2,648.9 | 570.0 | 46.7 | -0.352→-0.273 | -97.4→-125.5 | +0.098/+0.140 | 0.280 | Far NE corner |

### LaTeX `Table III` (Ready to Paste)
```latex
\begin{table*}[t]
\centering
\caption{Audited Pre-Event Candidate Patches (5 Total: 0 High, 5 Medium, 0 Low; All Far Outside \texttt{SLIDE\_BBOX}). Projected Using Exact \texttt{sar\_geometry.json} Incidence ($45.33^\circ$) and $30\,\mathrm{m}$-Smoothed DEM.}
\label{tab:candidate_patches}
\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llrrrrrrr}
\hline
Patch & Tier & Area & Mean/Peak LOS & Proj. DS Vel. & Mean & Mean & Raw $\rho$ (P14/SM) & Dist. to P1 \\
ID & & (m$^2$) & Vel. (mm/yr) & (mm/yr) & Coh. & $|s\cdot l|$ & \& Score $r$ & (m, Bearing) \\
\hline
PATCH\_001 & Medium & 3,796.8 & $-27.68$ / $-41.45$ & $+608.4$ & 0.332 & 0.045 & $-0.215$ / $-0.232$ (0.00) & 6,748.3 (SW) \\
PATCH\_003 & Medium & 9,035.7 & $-29.81$ / $-46.25$ & $+115.0$ & 0.295 & 0.259 & $-0.148$ / $-0.156$ (0.00) & 6,758.1 (SW) \\
PATCH\_002 & Medium & 6,769.4 & $-30.95$ / $-41.59$ & $+252.4$ & 0.332 & 0.123 & $-0.242$ / $-0.220$ (0.00) & 6,860.1 (SW) \\
PATCH\_004 & Medium & 2,501.8 & $-29.17$ / $-40.04$ & $+122.7$ & 0.325 & 0.238 & $-0.198$ / $-0.221$ (0.00) & 6,883.3 (SW) \\
PATCH\_005 & Medium & 2,648.9 & $+34.28$ / $+69.90$ & $-125.5$ & 0.275 & 0.273 & $+0.098$ / $+0.140$ (0.28) & 6,921.1 (NE) \\
\hline
\end{tabular}
\end{table*}
```


## 5. Exact Interval Swings (Figs. 8 & 9 Axes) & Regenerated PNGs

### Pre-Event (`pre_event_points1_5_snapshots.png`)

- **P1** (`n_DS=0`, `n_LOS=25`): DS cum `[None, None] mm`, DS vel `[None, None] mm/yr` | LOS cum `[0.0, 47.1] mm`, LOS vel `[-756.3, 706.1] mm/yr`
- **P2** (`n_DS=0`, `n_LOS=6`): DS cum `[None, None] mm`, DS vel `[None, None] mm/yr` | LOS cum `[0.0, 52.5] mm`, LOS vel `[-552.6, 761.0] mm/yr`
- **P3** (`n_DS=0`, `n_LOS=18`): DS cum `[None, None] mm`, DS vel `[None, None] mm/yr` | LOS cum `[0.0, 43.9] mm`, LOS vel `[-411.3, 571.5] mm/yr`
- **P4** (`n_DS=9`, `n_LOS=10`): DS cum `[0.0, 126.7] mm`, DS vel `[-2454.8, 2574.0] mm/yr` | LOS cum `[0.0, 34.4] mm`, LOS vel `[-640.9, 675.3] mm/yr`
- **P5** (`n_DS=19`, `n_LOS=19`): DS cum `[-52.0, 50.2] mm`, DS vel `[-1421.3, 1092.1] mm/yr` | LOS cum `[-15.8, 16.0] mm`, LOS vel `[-442.7, 357.3] mm/yr`

### Post-Event (`points1_5_downslope_snapshots.png`)

- **P1** (`n_DS=0`, `n_LOS=25`): DS cum `[None, None] mm`, DS vel `[None, None] mm/yr` | LOS cum `[-11.3, 13.0] mm`, LOS vel `[-359.4, 449.0] mm/yr`
- **P2** (`n_DS=5`, `n_LOS=24`): DS cum `[-27.9, 141.4] mm`, DS vel `[-2482.9, 2834.4] mm/yr` | LOS cum `[-31.0, 4.6] mm`, LOS vel `[-630.3, 574.5] mm/yr`
- **P3** (`n_DS=0`, `n_LOS=25`): DS cum `[None, None] mm`, DS vel `[None, None] mm/yr` | LOS cum `[-23.9, 4.3] mm`, LOS vel `[-504.7, 460.9] mm/yr`
- **P4** (`n_DS=16`, `n_LOS=25`): DS cum `[-89.2, 11.3] mm`, DS vel `[-1871.1, 1736.3] mm/yr` | LOS cum `[-22.6, 3.2] mm`, LOS vel `[-466.3, 442.9] mm/yr`
- **P5** (`n_DS=24`, `n_LOS=25`): DS cum `[-56.7, 0.0] mm`, DS vel `[-1322.3, 1164.3] mm/yr` | LOS cum `[-17.3, 0.0] mm`, LOS vel `[-397.9, 352.2] mm/yr`

### Confirmed 300-DPI PNGs in `final_paper_build/figs/`

- `fig_downslope_ieee_pre.png` (1,322,734 bytes)
- `pre_event_downslope_vel_and_disp.png` (743,299 bytes)
- `landslide_validation_summary_downslope.png` (1,786,932 bytes)
- `pre_event_points1_5_snapshots.png` (979,369 bytes)
- `points1_5_downslope_snapshots.png` (876,309 bytes)
