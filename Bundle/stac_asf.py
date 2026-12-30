import getpass
import os
import sys
import glob
import shutil
import asf_search as asf
import pandas as pd
import requests

# Query Parameters (Punchirimattom Hill / Chooralmala, Wayanad — strictly pre-event)
BBOX = [76.085, 11.415, 76.190, 11.515]  # [West, South, East, North] ~11 km x 11 km
DATE_RANGE = "2022-07-01T00:00:00Z/2024-07-25T23:59:59Z"
HARD_EXCLUDE_DATE = pd.Timestamp("2024-07-29", tz="UTC")
OUT_DIR = "output_asf_pre"
POLARIZATIONS = ["VV"]
TARGET_BURST_ID = "165_353270_IW3"
WEATHER_LAT = 11.4651
WEATHER_LON = 76.1350
WEATHER_START = "2022-06-15"
WEATHER_END = "2024-07-25"

# Helper to convert W,S,E,N BBOX to WKT Polygon for ASF Search API
def bbox_to_wkt(bbox):
    w, s, e, n = bbox
    return f"POLYGON(({w} {s}, {e} {s}, {e} {n}, {w} {n}, {w} {s}))"

def fetch_open_meteo_weather(
    out_dir=OUT_DIR,
    lat=WEATHER_LAT,
    lon=WEATHER_LON,
    start_date=WEATHER_START,
    end_date=WEATHER_END,
    overpass_hour_utc=None,
):
    """Fetch Open-Meteo archive weather, rolling rainfall, and storm flags."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": "precipitation_sum,rain_sum",
        "hourly": "precipitation,relative_humidity_2m,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm",
        "timezone": "UTC",
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    daily = pd.DataFrame(payload["daily"]).rename(columns={"time": "date"})
    daily["date"] = pd.to_datetime(daily["date"])

    hourly = pd.DataFrame(payload["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    hourly["date"] = hourly["time"].dt.normalize()
    hourly["hour"] = hourly["time"].dt.hour

    agg = hourly.groupby("date", as_index=False).agg(
        precip_hourly_max_mm=("precipitation", "max"),
        rh_mean_pct=("relative_humidity_2m", "mean"),
        rh_max_pct=("relative_humidity_2m", "max"),
        sm_0_7_mean=("soil_moisture_0_to_7cm", "mean"),
        sm_7_28_mean=("soil_moisture_7_to_28cm", "mean"),
    )
    df = daily.merge(agg, on="date", how="left").sort_values("date").reset_index(drop=True)

    if overpass_hour_utc is not None:
        oh = (
            hourly[hourly["hour"] == int(overpass_hour_utc)][
                ["date", "precipitation", "relative_humidity_2m", "soil_moisture_0_to_7cm"]
            ]
            .rename(
                columns={
                    "precipitation": "precip_overpass_mm",
                    "relative_humidity_2m": "rh_overpass_pct",
                    "soil_moisture_0_to_7cm": "sm_0_7_overpass",
                }
            )
            .drop_duplicates("date")
        )
        df = df.merge(oh, on="date", how="left")

    df["precip_7d_mm"] = df["precipitation_sum"].rolling(7, min_periods=1).sum()
    df["precip_14d_mm"] = df["precipitation_sum"].rolling(14, min_periods=1).sum()
    df["storm_flag"] = (df["precipitation_sum"] >= 30.0) | (df["precip_7d_mm"] >= 120.0)

    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "weather_timeseries.csv")
    df.to_csv(out_csv, index=False)
    print(
        f"[SUCCESS] Saved weather time series ({len(df)} days, "
        f"{int(df['storm_flag'].sum())} storm days) to '{out_csv}'."
    )
    return df

# Helper to prompt for NASA Earthdata credentials safely in the terminal
def get_earthdata_credentials():
    """Prompt the user for NASA Earthdata username and password without echoing the password."""
    print("\n" + "="*80)
    print("  CREDENTIALS REQUIRED TO DOWNLOAD IMAGERY")
    print("="*80)
    try:
        username = input("  NASA Earthdata Username: ").strip()
        password = getpass.getpass("  NASA Earthdata Password: ")
    except (KeyboardInterrupt, EOFError):
        print("\n[INFO] Credential input cancelled.")
        sys.exit(1)

    if not username or not password:
        print("[ERROR] Both username and password are required.")
        sys.exit(1)

    return username, password

def main():
    print("--------------------------------------------------")
    print("      ASF Sentinel-1 SLC Burst Extractor          ")
    print("--------------------------------------------------")
    
    os.makedirs(OUT_DIR, exist_ok=True)
    
    wkt_polygon = bbox_to_wkt(BBOX)
    start_date, end_date = DATE_RANGE.split("/")
    
    print(f"Area of Interest (WKT): {wkt_polygon}")
    print(f"Temporal Window: {start_date} to {end_date}")
    print("Querying ASF catalog...")
    
    # 1. Perform Search (Public search, does not require authentication)
    try:
        results = asf.search(
            dataset=asf.DATASET.SLC_BURST,
            intersectsWith=wkt_polygon,
            start=start_date,
            end=end_date,
            polarization=POLARIZATIONS,
            fullBurstID=TARGET_BURST_ID
        )
    except Exception as e:
        print(f"[ERROR] Failed to query ASF API: {e}")
        sys.exit(1)
        
    # Hard-exclude any post-event or buffer leakage (>= 2024-07-29, incl. 2024-08-01)
    kept = []
    excluded = 0
    overpass_hours = []
    for r in results:
        ts = pd.to_datetime(r.properties.get("startTime"), utc=True)
        if pd.isna(ts) or ts >= HARD_EXCLUDE_DATE:
            excluded += 1
            continue
        kept.append(r)
        overpass_hours.append(int(ts.round("h").hour % 24))
    results = asf.ASFSearchResults(kept)
    if excluded:
        print(f"[INFO] Hard-excluded {excluded} acquisition(s) >= {HARD_EXCLUDE_DATE.date()}.")

    overpass_hour_utc = int(pd.Series(overpass_hours).mode().iloc[0]) if overpass_hours else None
    try:
        fetch_open_meteo_weather(out_dir=OUT_DIR, overpass_hour_utc=overpass_hour_utc)
    except Exception as e:
        print(f"[WARNING] Open-Meteo weather fetch failed: {e}")

    total_found = len(results)
    print(f"\n[SUCCESS] Found {total_found} strictly pre-event SLC burst files ({TARGET_BURST_ID}, VV).")
    
    if total_found == 0:
        print("No matching bursts found for the given criteria. Exiting.")
        sys.exit(0)
        
    # Group bursts by fullBurstID to show geographic coverage frames
    unique_burst_frames = set()
    for r in results:
        burst_meta = r.properties.get("burst")
        if burst_meta:
            unique_burst_frames.add(burst_meta.get("fullBurstID"))
            
    print(f"These products cover {len(unique_burst_frames)} unique burst frames:")
    for frame_id in sorted(unique_burst_frames):
        print(f"  - {frame_id}")
        
    # 2. Prompt for credentials and authenticate for downloading
    username, password = get_earthdata_credentials()

    print("\nAuthenticating with NASA Earthdata Login...")
    try:
        session = asf.ASFSession().auth_with_creds(username, password)
    except Exception as e:
        print(f"[ERROR] Authentication failed. Please verify credentials. Details: {e}")
        sys.exit(1)
        
    print(f"Authentication successful! Starting download of {total_found} assets to '{OUT_DIR}'...")
    print("Note: Downloading both TIFF imagery and XML metadata for each burst.")
    
    # 3. Download both image and metadata files
    try:
        results.download(
            path=OUT_DIR,
            session=session,
            fileType=asf.FileDownloadType.ALL_FILES
        )
        print(f"\n[SUCCESS] Finished downloading. Files saved to '{OUT_DIR}'.")
        
        # Organize intact Sentinel-1 bursts into standard PyGMTSAR/insardev layout (no cropping)
        print("\nOrganizing intact burst files (no premature SLC cropping)...")
        annotation_dir = os.path.join(OUT_DIR, TARGET_BURST_ID, "annotation")
        measurement_dir = os.path.join(OUT_DIR, TARGET_BURST_ID, "measurement")
        os.makedirs(annotation_dir, exist_ok=True)
        os.makedirs(measurement_dir, exist_ok=True)

        for f in glob.glob(os.path.join(OUT_DIR, "*.xml")):
            shutil.move(f, os.path.join(annotation_dir, os.path.basename(f)))
        for f in glob.glob(os.path.join(OUT_DIR, "*.tiff")) + glob.glob(os.path.join(OUT_DIR, "*.tif")):
            shutil.move(f, os.path.join(measurement_dir, os.path.basename(f)))

        print("[SUCCESS] All intact burst files organized into subfolders.")
    except Exception as e:
        print(f"\n[ERROR] An error occurred during download: {e}")
        print("Please ensure your Earthdata account has authorized the 'Alaska Satellite Facility' application.")

if __name__ == "__main__":
    main()
