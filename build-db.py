# build-db.py - part of the similarity-block project
# by Gil Rezin
# Built for MUSA 6950 - AI for Urban Sustainability
# at the University of Pennsylvania
#
#
# This script builds the DuckDB spatial database used to then train the tiles for embedding neural networks across a latent space.
#
# ---------------------------------------------------------------------------------------------------
# REVIEW NOTES on the original comment skeleton (kept inline below, marked "ORIGINAL:"), and the
# additional steps that the proposal implies but the skeleton did not spell out (marked "ADDED:").
#
#   1. Projection. A "2x2 km cell with 1 km stride" only means something in a projected, equal-area
#      CRS. Everything OSM gives us is WGS84 lat/lon, so each state is re-projected to an Albers
#      equal-area CRS (EPSG:5070 for CONUS, EPSG:3338 Alaska, ESRI:102007 Hawaii, EPSG:32161 PR)
#      before the grid is laid out. The grid is anchored at the CRS origin, so tiles from different
#      states line up and a tile has one stable id nationwide ("<crs>_<ix>_<iy>").
#
#   2. Scale. us-latest.osm.pbf is 12.3 GB and the 1 km stride over the lower 48 produces ~8 million
#      candidate tile positions, almost all rural. Looping "for each tile: query nodes in bbox" over
#      the raw PBF does not finish. Instead this script:
#        - uses the per-state Geofabrik extracts (same data, resumable, bounded memory per run);
#        - reads each extract once with DuckDB Spatial's ST_ReadOSM, assembles way geometries, and
#          keeps only roads, building footprints and POIs;
#        - aggregates building / intersection / POI / road-length stats per 1 km base cell in bulk
#          SQL, derives every 2 km tile as the sum of its 2x2 base cells, and drops rural tiles
#          BEFORE any per-tile work happens;
#        - rasterizes only the surviving tiles (R-tree index on the feature table).
#      Tiles that straddle a state line appear in two extracts with truncated data on one side; the
#      copy with more buildings wins when the second state is processed.
#
#   3. ACS variables. The skeleton's list had a typo (B15003_25E -> B15003_025E), a duplicate
#      (B17001_002E twice), and no denominators, so shares could not be computed. B01001_001E was
#      swapped for the identical B01003_001E (single-column table). Denominators were added.
#      Medians (B19013 income, B25105 housing cost) cannot be area-summed like counts; they are
#      area-weighted averages across the intersecting tracts. The ACS API caps a request at 50
#      variables and now REQUIRES a key (CENSUS_API_KEY in .env); tract queries must be made one
#      state at a time (for=tract:* needs in=state:XX). Responses are cached under data/acs/.
#
#   4. Census tract geometries were never downloaded in the skeleton. The 2023 cartographic boundary
#      file (cb_2023_us_tract_500k, one national zip, 58 MB) is used; its vintage matches ACS 2023
#      5-year. The areal-interpolation assumption in the skeleton (population spread evenly over the
#      tract) is kept and the tract-coverage fraction is stored per tile so it can be inspected.
#
#   5. Output layout. One DuckDB file with: tiles (grid + geometry), tile_stats (the precomputed
#      "urban stats" MLP input), tile_raster (RGBA PNG blob, 4 channels = buildings / roads / POIs /
#      parks, the ResNet input), tile_acs (areal-weighted raw ACS values), tile_demographics (shares + medians,
#      the demographics MLP input), and runs (provenance: OSM snapshot md5, date, thresholds).
#      Raw OSM features are NOT retained in the output DB (the per-state scratch DB is deleted).
#
#   Things deliberately left for the training / app stage: feature standardisation, train/val
#   splitting (NB: the 1 km stride means neighbouring tiles overlap 75%; split by geographic block,
#   not at random, or validation leaks), and computing encodings for arbitrary user-drawn areas.
#
# Usage (from the geoai conda env):
#   python build-db.py --states district-of-columbia            # quick test
#   python build-db.py                                          # all states + DC + PR
#   python build-db.py --states texas --memory 24GB --threads 8
# ---------------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import requests
import shapely
from PIL import Image, ImageDraw

DATA = Path("data")
OSM_DIR = DATA / "osm"
ACS_DIR = DATA / "acs"
TIGER_DIR = DATA / "tiger"
WORK_DIR = DATA / "work"
PREVIEW_DIR = DATA / "previews"
DB_PATH = DATA / "similarity-block.duckdb"

# ADDED: per-state extracts instead of the single 12.3 GB national file (see review note 2).
# The national file is still here if you really want one download:
OSM_DOWNLOAD_URL = "https://download.geofabrik.de/north-america/us-latest.osm.pbf"
GEOFABRIK_STATE_URL = "https://download.geofabrik.de/north-america/us/{slug}-latest.osm.pbf"

# ADDED: Geofabrik slug -> (state FIPS, USPS). The FIPS code keys the ACS API and tract GEOIDs.
STATES = {
    "alabama": ("01", "AL"), "alaska": ("02", "AK"), "arizona": ("04", "AZ"), "arkansas": ("05", "AR"),
    "california": ("06", "CA"), "colorado": ("08", "CO"), "connecticut": ("09", "CT"), "delaware": ("10", "DE"),
    "district-of-columbia": ("11", "DC"), "florida": ("12", "FL"), "georgia": ("13", "GA"), "hawaii": ("15", "HI"),
    "idaho": ("16", "ID"), "illinois": ("17", "IL"), "indiana": ("18", "IN"), "iowa": ("19", "IA"),
    "kansas": ("20", "KS"), "kentucky": ("21", "KY"), "louisiana": ("22", "LA"), "maine": ("23", "ME"),
    "maryland": ("24", "MD"), "massachusetts": ("25", "MA"), "michigan": ("26", "MI"), "minnesota": ("27", "MN"),
    "mississippi": ("28", "MS"), "missouri": ("29", "MO"), "montana": ("30", "MT"), "nebraska": ("31", "NE"),
    "nevada": ("32", "NV"), "new-hampshire": ("33", "NH"), "new-jersey": ("34", "NJ"), "new-mexico": ("35", "NM"),
    "new-york": ("36", "NY"), "north-carolina": ("37", "NC"), "north-dakota": ("38", "ND"), "ohio": ("39", "OH"),
    "oklahoma": ("40", "OK"), "oregon": ("41", "OR"), "pennsylvania": ("42", "PA"), "rhode-island": ("44", "RI"),
    "south-carolina": ("45", "SC"), "south-dakota": ("46", "SD"), "tennessee": ("47", "TN"), "texas": ("48", "TX"),
    "utah": ("49", "UT"), "vermont": ("50", "VT"), "virginia": ("51", "VA"), "washington": ("53", "WA"),
    "west-virginia": ("54", "WV"), "wisconsin": ("55", "WI"), "wyoming": ("56", "WY"), "puerto-rico": ("72", "PR"),
}

# ADDED: equal-area CRS per region (review note 1). Tiles are square in these units (metres).
DEFAULT_CRS = "EPSG:5070"  # NAD83 / Conus Albers
REGION_CRS = {"alaska": "EPSG:3338", "hawaii": "ESRI:102007", "puerto-rico": "EPSG:32161"}

TILE_M = 2000          # tile edge (2 km)
STRIDE_M = 1000        # grid stride (1 km) -> a tile is K x K base cells
K = TILE_M // STRIDE_M
assert TILE_M % STRIDE_M == 0 and K >= 1
RASTER_PX = 256        # 2000 m / 256 px = 7.8 m per pixel

# ADDED: the "rural" cut. A tile (4 km^2) is kept when it has at least MIN_BUILDINGS footprints, OR a
# street network of at least MIN_INTERSECTIONS intersections and MIN_ROAD_KM of streets (OSM building
# coverage is patchy in some regions, so the road rule is a fallback). Tune and re-run with --force.
MIN_BUILDINGS = 250
MIN_INTERSECTIONS = 60
MIN_ROAD_KM = 8.0

ACS_YEAR = 2023
ACS_API = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
ACS_CONCURRENCY = 5     # states fetched from the API at the same time
TRACT_CB_URL = f"https://www2.census.gov/geo/tiger/GENZ{ACS_YEAR}/shp/cb_{ACS_YEAR}_us_tract_500k.zip"

# ORIGINAL list, corrected (review note 3). Denominator rows are marked (denom).
ACS_VARIABLES = {
    "B01003_001E": "total population",                                        # was B01001_001E (same value)
    "B19013_001E": "median household income (median)",                        # income
    "B17001_001E": "poverty universe (denom)",
    "B17001_002E": "income below poverty level",                              # poverty level
    "B11001_001E": "households (denom)",                                      # household type
    "B11001_002E": "family households",
    "B11001_003E": "married-couple family",
    "B11001_004E": "other family",
    "B11001_005E": "other family, male householder",
    "B11001_006E": "other family, female householder",
    "B11001_007E": "nonfamily households",
    "B11001_008E": "householder living alone",
    "B11001_009E": "householder not living alone",
    "B15003_001E": "population 25+ (denom)",                                  # education
    "B15003_022E": "bachelor's degree",
    "B15003_023E": "master's degree",
    "B15003_024E": "professional degree",
    "B15003_025E": "doctorate degree",                                        # was B15003_25E (typo)
    "B25003_001E": "occupied housing units (denom)",                          # housing type / tenure
    "B25003_002E": "owner occupied",
    "B25003_003E": "renter occupied",
    "B25024_001E": "housing units (denom)",
    "B25024_002E": "1 unit, detached",
    "B25024_003E": "1 unit, attached",
    "B25024_004E": "2 units",
    "B25024_005E": "3 or 4 units",
    "B25024_006E": "5 to 9 units",
    "B25024_007E": "10 to 19 units",
    "B25024_008E": "20 to 49 units",
    "B25024_009E": "50 or more units",
    "B25024_010E": "mobile home",
    "B25024_011E": "boat, RV, van",
    "B25105_001E": "median monthly housing costs (median)",                   # housing expenses
    "C24060_001E": "civilian employed 16+ (denom)",                           # employment type
    "C24060_002E": "management, business, science, arts",
    "C24060_003E": "service",
    "C24060_004E": "sales and office",
    "C24060_005E": "natural resources, construction, maintenance",
    "C24060_006E": "production, transportation, material moving",
    "B08301_001E": "workers 16+ (denom)",                                     # commute mode
    "B08301_002E": "car, truck, van",
    "B08301_010E": "public transportation",
    "B08301_018E": "bicycle",
    "B08301_019E": "walked",
    "B08301_021E": "worked from home",
}
ACS_MEDIANS = {"B19013_001E", "B25105_001E"}   # area-weighted mean, not area-split sum
ACS_VARS = list(ACS_VARIABLES)
assert len(ACS_VARS) == len(set(ACS_VARS)) <= 50

# Road rendering: channel intensity and line width in pixels, by class.
ROAD_STYLE = {
    "motorway": (255, 3), "trunk": (240, 3), "primary": (220, 2), "secondary": (200, 2),
    "tertiary": (170, 2), "residential": (140, 1), "service": (90, 1), "path": (50, 1),
}
STREET_CLASSES = ("motorway", "trunk", "primary", "secondary", "tertiary", "residential", "service")
POI_KEYS = ("amenity", "shop", "leisure", "tourism", "office", "healthcare", "craft")


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------
# ADDED: .env loader (CENSUS_API_KEY). No python-dotenv dependency; existing env vars win.
# ---------------------------------------------------------------------------------------------------
def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: if our osm.pbf file does not exist in the data folder, download it there
# ORIGINAL:   3. Stream the download and write in chunks
# ADDED: resumable (HTTP Range) download into a .part file, md5 check against Geofabrik's .md5 file.
# ---------------------------------------------------------------------------------------------------
def download(url: str, dest: Path, expected_md5: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        return
    part = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": "similarity-block-build-db"}
    pos = part.stat().st_size if part.exists() else 0
    if pos:
        headers["Range"] = f"bytes={pos}-"
    with requests.get(url, stream=True, headers=headers, timeout=120) as r:
        if r.status_code == 416:            # server says the .part is already complete
            mode = None
        elif r.status_code == 206:
            mode = "ab"
        elif r.status_code == 200:
            mode, pos = "wb", 0
        else:
            raise RuntimeError(f"download failed ({r.status_code}): {url}")
        if mode:
            total = int(r.headers.get("Content-Length", 0)) + pos
            done, last = pos, time.time()
            with open(part, mode) as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 15:
                        pct = f"{100 * done / total:.1f}%" if total else ""
                        log(f"  ... {done / 1e6:,.0f} MB {pct} {dest.name}")
                        last = time.time()
    if expected_md5:
        h = hashlib.md5()
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != expected_md5:
            part.unlink()
            raise RuntimeError(f"md5 mismatch for {dest.name}; partial file removed, re-run to retry")
    part.replace(dest)


def download_osm_state(slug: str) -> tuple[Path, str]:
    url = GEOFABRIK_STATE_URL.format(slug=slug)
    dest = OSM_DIR / url.rsplit("/", 1)[-1]
    md5 = requests.get(url + ".md5", timeout=60).text.split()[0]
    if not dest.is_file():
        log(f"Downloading {dest.name} ...")
        download(url, dest, expected_md5=md5)
    return dest, md5


def download_tracts() -> Path:
    zpath = TIGER_DIR / TRACT_CB_URL.rsplit("/", 1)[-1]
    shp = zpath.with_suffix(".shp")
    if shp.is_file():
        return shp
    log(f"Downloading {zpath.name} ...")
    download(TRACT_CB_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(TIGER_DIR)
    return shp


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: grab the ACS tabular data for those census tracts as specified in ACS_VARIABLES
# ADDED: fetched one state at a time (API requirement), lazily for the processed state plus any
# neighbouring state whose tracts touch its tiles. Sentinel values (-666666666 etc.) become NULL.
# Cached as JSON under data/acs/.
# ---------------------------------------------------------------------------------------------------
def fetch_acs_state(fips: str, key: str) -> dict[str, dict[str, float | None]]:
    cache = ACS_DIR / f"acs5_{ACS_YEAR}_tract_{fips}.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    rows: dict[str, dict] = {}
    for i in range(0, len(ACS_VARS), 48):
        chunk = ACS_VARS[i:i + 48]
        params = {"get": ",".join(chunk), "for": "tract:*", "in": f"state:{fips}", "key": key}
        r = requests.get(ACS_API, params=params, timeout=180)
        if not r.ok or not r.text.lstrip().startswith("["):
            # never echo r.url here: it carries the key
            raise RuntimeError(f"ACS API error for state {fips} (HTTP {r.status_code}): {r.text[:160]!r}")
        data = r.json()
        header = data[0]
        for row in data[1:]:
            d = dict(zip(header, row))
            geoid = d["state"] + d["county"] + d["tract"]
            out = rows.setdefault(geoid, {})
            for v in chunk:
                raw = d.get(v)
                try:
                    val = float(raw) if raw not in (None, "", "null") else None
                except ValueError:
                    val = None
                if val is not None and val <= -222222222:     # Census "not available" sentinels
                    val = None
                out[v] = val
    ACS_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows))
    return rows


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: if the DuckDB Spatial database does not exist, create an empty one
# ---------------------------------------------------------------------------------------------------
def open_db(path: Path, threads: int | None, memory: str | None) -> duckdb.DuckDBPyConnection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute("INSTALL spatial; LOAD spatial;")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    if memory:
        con.execute(f"SET memory_limit = '{memory}'")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{(WORK_DIR / 'tmp').as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")

    # DuckDB changed what map_extract returns across versions (list vs value); pick the right macro.
    t = con.execute("SELECT typeof(map_extract(MAP {'a': 'b'}, 'a'))").fetchone()[0]
    if t.upper().endswith("[]"):
        con.execute("CREATE OR REPLACE MACRO tag(m, k) AS map_extract(m, k)[1]")
    else:
        con.execute("CREATE OR REPLACE MACRO tag(m, k) AS map_extract(m, k)")
    con.execute("CREATE OR REPLACE MACRO pct(n, d) AS CASE WHEN d > 0 THEN n / d END")

    acs_cols = ",\n".join(f'    "{v}" DOUBLE' for v in ACS_VARS)
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS tracts (geoid VARCHAR PRIMARY KEY, statefp VARCHAR, aland BIGINT, awater BIGINT, geom GEOMETRY);
        CREATE TABLE IF NOT EXISTS acs_tract (geoid VARCHAR PRIMARY KEY, statefp VARCHAR,
{acs_cols});
        CREATE TABLE IF NOT EXISTS tiles (
            tile_id VARCHAR PRIMARY KEY, state VARCHAR, crs VARCHAR, ix INTEGER, iy INTEGER,
            xmin DOUBLE, ymin DOUBLE, xmax DOUBLE, ymax DOUBLE, lon DOUBLE, lat DOUBLE,
            geom GEOMETRY, geom_wgs84 GEOMETRY);
        CREATE TABLE IF NOT EXISTS tile_stats (
            tile_id VARCHAR PRIMARY KEY,
            n_buildings BIGINT, building_area_m2 DOUBLE, building_coverage DOUBLE, mean_building_area_m2 DOUBLE,
            n_intersections BIGINT, intersections_per_km2 DOUBLE,
            road_km DOUBLE, road_km_per_km2 DOUBLE,
            n_pois BIGINT, pois_per_km2 DOUBLE,
            park_area_m2 DOUBLE, park_coverage DOUBLE);
        CREATE TABLE IF NOT EXISTS tile_raster (
            tile_id VARCHAR PRIMARY KEY, png BLOB, width INTEGER, height INTEGER, m_per_px DOUBLE,
            channels VARCHAR);
        CREATE TABLE IF NOT EXISTS tile_acs (tile_id VARCHAR PRIMARY KEY, tract_coverage DOUBLE, n_tracts INTEGER,
{acs_cols});
        CREATE TABLE IF NOT EXISTS tile_demographics (
            tile_id VARCHAR PRIMARY KEY, population DOUBLE, pop_per_km2 DOUBLE,
            median_hh_income DOUBLE, pct_poverty DOUBLE,
            pct_family_hh DOUBLE, pct_married_couple DOUBLE, pct_other_family DOUBLE,
            pct_nonfamily DOUBLE, pct_living_alone DOUBLE,
            pct_bachelor_plus DOUBLE,
            pct_owner DOUBLE, pct_renter DOUBLE,
            pct_single_family DOUBLE, pct_2to4_units DOUBLE, pct_5plus_units DOUBLE, pct_mobile_other DOUBLE,
            median_housing_cost DOUBLE,
            pct_mgmt_prof DOUBLE, pct_service DOUBLE, pct_sales_office DOUBLE, pct_construction DOUBLE,
            pct_production DOUBLE,
            pct_commute_car DOUBLE, pct_commute_transit DOUBLE, pct_commute_bike DOUBLE,
            pct_commute_walk DOUBLE, pct_wfh DOUBLE);
        CREATE TABLE IF NOT EXISTS runs (
            state VARCHAR PRIMARY KEY, osm_file VARCHAR, osm_md5 VARCHAR, finished_at TIMESTAMP,
            n_tiles INTEGER, tile_m INTEGER, stride_m INTEGER, raster_px INTEGER,
            min_buildings INTEGER, min_intersections INTEGER, min_road_km DOUBLE);
    """)
    return con


def load_tracts(con: duckdb.DuckDBPyConnection) -> None:
    if con.execute("SELECT count(*) FROM tracts").fetchone()[0] > 0:
        return
    shp = download_tracts()
    log("Loading census tract boundaries ...")
    # ADDED: the cartographic boundary file is NAD83 (EPSG:4269); kept as-is here and re-projected
    # per state. 500k generalisation is far below the 2 km tile scale.
    con.execute(f"""
        INSERT INTO tracts
        SELECT GEOID, STATEFP, ALAND::BIGINT, AWATER::BIGINT, geom
        FROM ST_Read('{shp.as_posix()}')
    """)
    log(f"  {con.execute('SELECT count(*) FROM tracts').fetchone()[0]:,} tracts loaded")


def load_acs(con: duckdb.DuckDBPyConnection, key: str, fips_needed: set[str]) -> None:
    """Fetch + load ACS tract rows for the given state FIPS codes, skipping states already in the DB.
    Called lazily per processed state with the states whose tracts touch its tiles (border tiles
    need the neighbouring state), so a single-state test run does not pull the whole country."""
    have = {r[0] for r in con.execute("SELECT DISTINCT statefp FROM acs_tract").fetchall()}
    missing = [(slug, fips) for slug, (fips, _) in STATES.items() if fips in fips_needed and fips not in have]
    if not missing:
        return
    log(f"  fetching ACS {ACS_YEAR} 5-year tract tables for: {', '.join(s for s, _ in missing)}")
    cols = ", ".join(f'"{v}"' for v in ACS_VARS)
    placeholders = ", ".join("?" for _ in range(len(ACS_VARS) + 2))
    # The API only serves tracts one state per request and takes 5-75 s per state, so several
    # states are fetched at once; DuckDB inserts stay on this thread as results come in.
    with ThreadPoolExecutor(max_workers=ACS_CONCURRENCY) as pool:
        futures = {pool.submit(fetch_acs_state, fips, key): (slug, fips) for slug, fips in missing}
        for fut in futures:
            slug, fips = futures[fut]
            rows = fut.result()
            con.executemany(
                f"INSERT OR REPLACE INTO acs_tract (geoid, statefp, {cols}) VALUES ({placeholders})",
                [(geoid, fips, *[vals.get(v) for v in ACS_VARS]) for geoid, vals in rows.items()],
            )
            log(f"  {slug}: {len(rows):,} tracts")


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: NEXT STEP: split the downloaded osm.pbf file into 2kmx2km chunks with 1km stride
# ORIGINAL: using DuckDB Spatial, load the OSM PBF file
# ADDED: one state at a time into a scratch DB attached as schema "w". ST_ReadOSM yields raw nodes
# and ways; way geometries are rebuilt by joining node refs to node coordinates. Multipolygon
# relations (a minority of large buildings) are not assembled.
# ---------------------------------------------------------------------------------------------------
def extract_osm_features(con: duckdb.DuckDBPyConnection, pbf: Path, crs: str) -> None:
    f = pbf.as_posix()
    poi_any = " OR ".join(f"tag(tags, '{k}') IS NOT NULL" for k in POI_KEYS)
    poi_cls = "COALESCE(" + ", ".join(f"CASE WHEN tag(tags, '{k}') IS NOT NULL THEN '{k}' END" for k in POI_KEYS) + ")"
    road_cls = """
        CASE
            WHEN hw IN ('motorway', 'motorway_link') THEN 'motorway'
            WHEN hw IN ('trunk', 'trunk_link') THEN 'trunk'
            WHEN hw IN ('primary', 'primary_link') THEN 'primary'
            WHEN hw IN ('secondary', 'secondary_link') THEN 'secondary'
            WHEN hw IN ('tertiary', 'tertiary_link') THEN 'tertiary'
            WHEN hw IN ('residential', 'unclassified', 'living_street', 'road') THEN 'residential'
            WHEN hw = 'service' THEN 'service'
            WHEN hw IN ('pedestrian', 'footway', 'path', 'cycleway', 'steps', 'bridleway', 'track') THEN 'path'
        END"""

    log("  reading nodes ...")
    con.execute(f"CREATE TABLE w.nodes AS SELECT id, lon, lat FROM ST_ReadOSM('{f}') WHERE kind = 'node'")
    log("  reading tagged ways (roads, buildings, parks, POIs) ...")
    con.execute(f"""
        CREATE TABLE w.ways AS
        SELECT id, refs,
               {road_cls} AS road_cls,
               (bld IS NOT NULL AND bld <> 'no') AS is_building,
               (tag(tags, 'leisure') = 'park') AS is_park,
               {poi_cls} AS poi_cls
        FROM (SELECT id, refs, tag(tags, 'highway') AS hw, tag(tags, 'building') AS bld, tags
              FROM ST_ReadOSM('{f}') WHERE kind = 'way' AND len(refs) >= 2)
        WHERE {road_cls} IS NOT NULL OR (bld IS NOT NULL AND bld <> 'no') OR ({poi_any})
    """)
    log("  assembling way geometries ...")
    con.execute(f"""
        CREATE TABLE w.way_geom AS
        SELECT r.id,
               ST_Transform(ST_MakeLine(list(ST_Point(n.lon, n.lat) ORDER BY r.idx)),
                            'EPSG:4326', '{crs}', always_xy := true) AS geom,
               count(*) AS npts,
               -- closed ring test on the coordinates actually found (a way may reference nodes
               -- outside the extract), so ST_MakePolygon never sees an open line
               (first(n.lon ORDER BY r.idx) = last(n.lon ORDER BY r.idx)
                AND first(n.lat ORDER BY r.idx) = last(n.lat ORDER BY r.idx)) AS closed
        FROM (SELECT id, UNNEST(refs) AS ref, generate_subscripts(refs, 1) AS idx FROM w.ways) r
        JOIN w.nodes n ON n.id = r.ref
        GROUP BY r.id
        HAVING count(*) >= 2
    """)
    # Unified feature table: kind in ('building', 'road', 'park', 'poi'), cls = road class or POI key.
    # leisure=park areas become park polygons (own raster channel), not POI dots.
    con.execute(f"""
        CREATE TABLE w.feats AS
        WITH bld AS (
            SELECT wy.id, wy.poi_cls, ST_MakeValid(ST_MakePolygon(g.geom)) AS geom
            FROM w.ways wy JOIN w.way_geom g ON g.id = wy.id
            WHERE wy.is_building AND g.closed AND g.npts >= 4
        )
        SELECT 'road' AS kind, wy.road_cls AS cls, g.geom
            FROM w.ways wy JOIN w.way_geom g ON g.id = wy.id WHERE wy.road_cls IS NOT NULL
        UNION ALL
        SELECT 'building', NULL, geom FROM bld
        UNION ALL
        SELECT 'park', NULL, ST_MakeValid(ST_MakePolygon(g.geom))
            FROM w.ways wy JOIN w.way_geom g ON g.id = wy.id
            WHERE wy.is_park AND g.closed AND g.npts >= 4
        UNION ALL
        SELECT 'poi', poi_cls, ST_Centroid(geom) FROM bld WHERE poi_cls IS NOT NULL
        UNION ALL
        SELECT 'poi', wy.poi_cls, ST_Centroid(ST_MakeValid(ST_MakePolygon(g.geom)))
            FROM w.ways wy JOIN w.way_geom g ON g.id = wy.id
            WHERE NOT wy.is_building AND NOT wy.is_park AND wy.road_cls IS NULL
              AND wy.poi_cls IS NOT NULL AND g.closed AND g.npts >= 4
        UNION ALL
        SELECT 'poi', {poi_cls},
               ST_Transform(ST_Point(lon, lat), 'EPSG:4326', '{crs}', always_xy := true)
            FROM ST_ReadOSM('{f}') WHERE kind = 'node' AND ({poi_any}) AND tag(tags, 'leisure') IS DISTINCT FROM 'park'
    """)
    con.execute("DELETE FROM w.feats WHERE geom IS NULL OR ST_IsEmpty(geom)")

    # ADDED: street intersections = nodes where >= 3 street segments meet (endpoint counts 1,
    # pass-through counts 2), computed from way node lists so split ways are not miscounted.
    con.execute(f"""
        CREATE TABLE w.intersections AS
        SELECT ST_Transform(ST_Point(n.lon, n.lat), 'EPSG:4326', '{crs}', always_xy := true) AS geom
        FROM (
            SELECT ref, SUM(CASE WHEN idx = 1 OR idx = n THEN 1 ELSE 2 END) AS deg
            FROM (SELECT UNNEST(refs) AS ref, generate_subscripts(refs, 1) AS idx, len(refs) AS n
                  FROM w.ways WHERE road_cls IN {STREET_CLASSES})
            GROUP BY ref HAVING deg >= 3
        ) s JOIN w.nodes n ON n.id = s.ref
    """)
    counts = con.execute("SELECT kind, count(*) FROM w.feats GROUP BY kind ORDER BY kind").fetchall()
    n_int = con.execute("SELECT count(*) FROM w.intersections").fetchone()[0]
    log("  features: " + ", ".join(f"{k}={n:,}" for k, n in counts) + f", intersections={n_int:,}")


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: for each 2x2 km cell (1km stride)
# ORIGINAL:     query all nodes inside the 2x2 km bounding box
# ORIGINAL:     if the returned response is below a given length, it is likely rural land -- DISCARD.
# ADDED: done in bulk, not per tile: stats per 1 km base cell, tile = sum of K x K cells, then the
# rural threshold. Road length is clipped to each cell it crosses; buildings/POIs/intersections are
# assigned by centroid. Also produces the precomputed "urban stats" the proposal feeds to the MLP.
# ---------------------------------------------------------------------------------------------------
def build_tiles(con: duckdb.DuckDBPyConnection, slug: str, crs: str) -> int:
    S, T = STRIDE_M, TILE_M
    tag = crs.split(":")[-1]
    con.execute(f"""
        CREATE TABLE w.cells AS
        SELECT x, y, SUM(nb) AS nb, SUM(ba) AS ba, SUM(ni) AS ni, SUM(np) AS np, SUM(rm) AS rm, SUM(pa) AS pa FROM (
            SELECT floor(ST_X(c) / {S})::INT AS x, floor(ST_Y(c) / {S})::INT AS y,
                   1 AS nb, a AS ba, 0 AS ni, 0 AS np, 0.0 AS rm, 0.0 AS pa
            FROM (SELECT ST_Centroid(geom) AS c, ST_Area(geom) AS a FROM w.feats WHERE kind = 'building')
            UNION ALL
            SELECT floor(ST_X(geom) / {S})::INT, floor(ST_Y(geom) / {S})::INT, 0, 0, 1, 0, 0.0, 0.0 FROM w.intersections
            UNION ALL
            SELECT floor(ST_X(geom) / {S})::INT, floor(ST_Y(geom) / {S})::INT, 0, 0, 0, 1, 0.0, 0.0 FROM w.feats WHERE kind = 'poi'
            UNION ALL
            -- roads (length) and parks (area) are clipped to every 1 km cell they cross
            SELECT x, y, 0, 0, 0, 0,
                   CASE WHEN kind = 'road' THEN
                        CASE WHEN single THEN ST_Length(geom)
                             ELSE ST_Length(ST_Intersection(geom, ST_MakeEnvelope(x * {S}, y * {S}, (x + 1) * {S}, (y + 1) * {S}))) END
                        ELSE 0.0 END,
                   CASE WHEN kind = 'park' THEN
                        CASE WHEN single THEN ST_Area(geom)
                             ELSE ST_Area(ST_Intersection(geom, ST_MakeEnvelope(x * {S}, y * {S}, (x + 1) * {S}, (y + 1) * {S}))) END
                        ELSE 0.0 END
            FROM (
                SELECT kind, geom, x, UNNEST(generate_series(y0, y1)) AS y, single FROM (
                    SELECT kind, geom, UNNEST(generate_series(x0, x1)) AS x, y0, y1, (x0 = x1 AND y0 = y1) AS single FROM (
                        SELECT kind, geom,
                               floor(ST_XMin(geom) / {S})::INT AS x0, floor(ST_XMax(geom) / {S})::INT AS x1,
                               floor(ST_YMin(geom) / {S})::INT AS y0, floor(ST_YMax(geom) / {S})::INT AS y1
                        FROM w.feats WHERE (kind = 'road' AND cls IN {STREET_CLASSES}) OR kind = 'park'
                    )
                )
            )
        ) GROUP BY x, y
    """)
    con.execute(f"""
        CREATE TABLE w.tiles_new AS
        WITH cand AS (
            SELECT DISTINCT c.x - d1.dx AS ix, c.y - d2.dy AS iy
            FROM w.cells c, range(0, {K}) d1(dx), range(0, {K}) d2(dy)
        ),
        agg AS (
            SELECT t.ix, t.iy,
                   SUM(c.nb)::BIGINT AS n_buildings, SUM(c.ba) AS building_area_m2,
                   SUM(c.ni)::BIGINT AS n_intersections, SUM(c.np)::BIGINT AS n_pois, SUM(c.rm) / 1000.0 AS road_km,
                   SUM(c.pa) AS park_area_m2
            FROM cand t JOIN w.cells c
              ON c.x BETWEEN t.ix AND t.ix + {K - 1} AND c.y BETWEEN t.iy AND t.iy + {K - 1}
            GROUP BY t.ix, t.iy
        ),
        kept AS (
            SELECT * FROM agg
            WHERE n_buildings >= {MIN_BUILDINGS}
               OR (n_intersections >= {MIN_INTERSECTIONS} AND road_km >= {MIN_ROAD_KM})
        )
        SELECT concat('{tag}_', ix, '_', iy) AS tile_id, '{slug}' AS state, '{crs}' AS crs,
               ix::INTEGER AS ix, iy::INTEGER AS iy,
               (ix * {S})::DOUBLE AS xmin, (iy * {S})::DOUBLE AS ymin,
               (ix * {S} + {T})::DOUBLE AS xmax, (iy * {S} + {T})::DOUBLE AS ymax,
               ST_MakeEnvelope(ix * {S}, iy * {S}, ix * {S} + {T}, iy * {S} + {T}) AS geom,
               ST_Transform(ST_MakeEnvelope(ix * {S}, iy * {S}, ix * {S} + {T}, iy * {S} + {T}),
                            '{crs}', 'EPSG:4326', always_xy := true) AS geom_wgs84,
               n_buildings, building_area_m2, n_intersections, n_pois, road_km, park_area_m2
        FROM kept
    """)
    n_cand = con.execute("SELECT count(*) FROM w.cells").fetchone()[0]
    n = con.execute("SELECT count(*) FROM w.tiles_new").fetchone()[0]
    log(f"  {n_cand:,} populated 1 km cells -> {n:,} tiles kept after the rural cut")
    return n


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: grab all census tracts within this bbox
# ORIGINAL: census tracts that intersect with the bbox should be included,
# ORIGINAL: but use their population data as a percentage of the census tract that is within the boundary
# ORIGINAL: (assumes even distribution of population across the census tract)
# ORIGINAL: combine housing type variables; those living in units more than 5 units get placed into one variable
# ADDED: counts are split by area share; medians are area-weighted means; shares are derived here.
# ---------------------------------------------------------------------------------------------------
def build_tile_acs(con: duckdb.DuckDBPyConnection, crs: str, key: str) -> None:
    con.execute(f"""
        CREATE TABLE w.tracts AS
        SELECT geoid, statefp, ST_Transform(geom, 'EPSG:4269', '{crs}', always_xy := true) AS geom
        FROM tracts
        WHERE ST_Intersects(geom, (SELECT ST_Extent_Agg(geom_wgs84) FROM w.tiles_new))
    """)
    # only the states whose tracts can touch these tiles (the state itself + neighbours at the border)
    needed = {r[0] for r in con.execute("SELECT DISTINCT statefp FROM w.tracts").fetchall()}
    load_acs(con, key, needed)
    con.execute("""
        CREATE TABLE w.tile_tract AS
        SELECT t.tile_id, c.geoid,
               ST_Area(ST_Intersection(t.geom, c.geom)) AS a_int,
               ST_Area(c.geom) AS a_tract
        FROM w.tiles_new t JOIN w.tracts c ON ST_Intersects(t.geom, c.geom)
    """)
    con.execute("DELETE FROM w.tile_tract WHERE a_int <= 0 OR a_tract <= 0")
    agg = []
    for v in ACS_VARS:
        if v in ACS_MEDIANS:
            agg.append(f'SUM(CASE WHEN a."{v}" IS NOT NULL THEN tt.a_int * a."{v}" END) '
                       f'/ SUM(CASE WHEN a."{v}" IS NOT NULL THEN tt.a_int END) AS "{v}"')
        else:
            agg.append(f'SUM(tt.a_int / tt.a_tract * a."{v}") AS "{v}"')
    con.execute(f"""
        CREATE TABLE w.tile_acs_new AS
        SELECT tt.tile_id,
               SUM(tt.a_int) / {TILE_M * TILE_M} AS tract_coverage,
               COUNT(*)::INTEGER AS n_tracts,
               {", ".join(agg)}
        FROM w.tile_tract tt LEFT JOIN acs_tract a USING (geoid)
        GROUP BY tt.tile_id
    """)
    con.execute(f"""
        CREATE TABLE w.tile_demo_new AS
        SELECT tile_id,
               B01003_001E AS population,
               pct(B01003_001E, tract_coverage * {TILE_M * TILE_M / 1e6}) AS pop_per_km2,
               B19013_001E AS median_hh_income,
               pct(B17001_002E, B17001_001E) AS pct_poverty,
               pct(B11001_002E, B11001_001E) AS pct_family_hh,
               pct(B11001_003E, B11001_001E) AS pct_married_couple,
               pct(B11001_004E, B11001_001E) AS pct_other_family,
               pct(B11001_007E, B11001_001E) AS pct_nonfamily,
               pct(B11001_008E, B11001_001E) AS pct_living_alone,
               pct(B15003_022E + B15003_023E + B15003_024E + B15003_025E, B15003_001E) AS pct_bachelor_plus,
               pct(B25003_002E, B25003_001E) AS pct_owner,
               pct(B25003_003E, B25003_001E) AS pct_renter,
               pct(B25024_002E + B25024_003E, B25024_001E) AS pct_single_family,
               pct(B25024_004E + B25024_005E, B25024_001E) AS pct_2to4_units,
               pct(B25024_006E + B25024_007E + B25024_008E + B25024_009E, B25024_001E) AS pct_5plus_units,
               pct(B25024_010E + B25024_011E, B25024_001E) AS pct_mobile_other,
               B25105_001E AS median_housing_cost,
               pct(C24060_002E, C24060_001E) AS pct_mgmt_prof,
               pct(C24060_003E, C24060_001E) AS pct_service,
               pct(C24060_004E, C24060_001E) AS pct_sales_office,
               pct(C24060_005E, C24060_001E) AS pct_construction,
               pct(C24060_006E, C24060_001E) AS pct_production,
               pct(B08301_002E, B08301_001E) AS pct_commute_car,
               pct(B08301_010E, B08301_001E) AS pct_commute_transit,
               pct(B08301_018E, B08301_001E) AS pct_commute_bike,
               pct(B08301_019E, B08301_001E) AS pct_commute_walk,
               pct(B08301_021E, B08301_001E) AS pct_wfh
        FROM w.tile_acs_new
    """)
    n = con.execute("SELECT count(*) FROM w.tile_acs_new").fetchone()[0]
    cov = con.execute("SELECT avg(tract_coverage) FROM w.tile_acs_new").fetchone()[0] or 0
    log(f"  ACS joined for {n:,} tiles (mean tract coverage {cov:.2f})")


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: rasterize this data - include road data; color all amenity nodes separately
# ADDED: 4-channel PNG (RGBA) per tile: R = building footprints, G = roads (brighter/wider for
# higher class), B = POIs (3 px dots), A = parks (leisure=park polygons). North up, tile bounds =
# image bounds. Load with Image.open(...).convert("RGBA"); a ResNet needs its first conv layer
# changed to 4 input channels (torchvision: resnet.conv1 = nn.Conv2d(4, 64, 7, 2, 3, bias=False)).
# ---------------------------------------------------------------------------------------------------
RASTER_CHANNELS = "buildings,roads,pois,parks"


def rasterize_tile(feats, xmin: float, ymin: float, xmax: float, ymax: float, px: int = RASTER_PX) -> bytes:
    scale = px / (xmax - xmin)

    def to_px(coords):
        arr = np.asarray(coords)[:, :2]
        return list(zip(((arr[:, 0] - xmin) * scale).tolist(), ((ymax - arr[:, 1]) * scale).tolist()))

    def fill_polygons(draw, g):
        polys = g.geoms if g.geom_type == "MultiPolygon" else [g] if g.geom_type == "Polygon" else []
        for p in polys:
            if len(p.exterior.coords) >= 3:
                draw.polygon(to_px(p.exterior.coords), fill=255)
            for ring in p.interiors:
                if len(ring.coords) >= 3:
                    draw.polygon(to_px(ring.coords), fill=0)

    bands = [Image.new("L", (px, px), 0) for _ in range(4)]
    d_bld, d_road, d_poi, d_park = (ImageDraw.Draw(b) for b in bands)
    for kind, cls, wkb in feats:
        g = shapely.from_wkb(bytes(wkb))
        if kind == "building":
            fill_polygons(d_bld, g)
        elif kind == "park":
            fill_polygons(d_park, g)
        elif kind == "road":
            val, width = ROAD_STYLE.get(cls, (100, 1))
            lines = g.geoms if g.geom_type == "MultiLineString" else [g] if g.geom_type == "LineString" else []
            for ln in lines:
                if len(ln.coords) >= 2:
                    d_road.line(to_px(ln.coords), fill=val, width=width)
        elif kind == "poi":
            pts = g.geoms if g.geom_type == "MultiPoint" else [g] if g.geom_type == "Point" else []
            for pt in pts:
                x, y = to_px([pt.coords[0]])[0]
                d_poi.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=255)
    buf = io.BytesIO()
    Image.merge("RGBA", bands).save(buf, "PNG", compress_level=6)
    return buf.getvalue()


def _raster_job(job):
    """Worker for the process pool: (tile_id, feats, xmin, ymin, xmax, ymax) -> (tile_id, png)."""
    tile_id, feats, xmin, ymin, xmax, ymax = job
    return tile_id, rasterize_tile(feats, xmin, ymin, xmax, ymax)


def build_rasters(con: duckdb.DuckDBPyConnection, max_tiles: int | None, workers: int) -> None:
    log("  building R-tree index on features ...")
    con.execute("CREATE INDEX feats_rtree ON w.feats USING RTREE (geom)")
    con.execute("CREATE TABLE w.tile_raster_new (tile_id VARCHAR, png BLOB, width INTEGER, height INTEGER, m_per_px DOUBLE, channels VARCHAR)")
    tiles = con.execute("SELECT tile_id, xmin, ymin, xmax, ymax FROM w.tiles_new ORDER BY ix, iy").fetchall()
    if max_tiles:
        tiles = tiles[:max_tiles]

    def jobs():
        for tile_id, xmin, ymin, xmax, ymax in tiles:
            # constant envelope in the predicate -> the R-tree index is used
            feats = con.execute(f"""
                SELECT kind, cls, ST_AsWKB(geom) FROM w.feats
                WHERE ST_Intersects(geom, ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}))
            """).fetchall()
            yield tile_id, [(k, c, bytes(g)) for k, c, g in feats], xmin, ymin, xmax, ymax

    # the feature query runs here (DuckDB is already multithreaded); drawing + PNG encoding, which
    # dominate, run in a process pool
    batch, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (tile_id, png) in enumerate(pool.map(_raster_job, jobs(), chunksize=4), 1):
            batch.append((tile_id, png, RASTER_PX, RASTER_PX, TILE_M / RASTER_PX, RASTER_CHANNELS))
            if len(batch) >= 500 or i == len(tiles):
                con.executemany("INSERT INTO w.tile_raster_new VALUES (?, ?, ?, ?, ?, ?)", batch)
                batch = []
                log(f"  rasterized {i:,}/{len(tiles):,} tiles ({i / (time.time() - t0):.1f}/s)")


# ---------------------------------------------------------------------------------------------------
# ORIGINAL: add a row to the output DB containing both the rasterized data and the tabular data
# ADDED: border tiles seen from two states: keep the copy with more buildings.
# ---------------------------------------------------------------------------------------------------
def commit_state(con: duckdb.DuckDBPyConnection, slug: str, pbf: Path, md5: str, with_raster: bool,
                 force: bool) -> int:
    # A DuckDB transaction may write to only ONE attached database, so inside the transaction the
    # scratch schema "w" is read-only; the set of tiles to write is held in a TEMP table instead.
    con.execute("BEGIN")
    try:
        if force:   # re-processing this state: drop everything it wrote before
            for t in ("tile_stats", "tile_raster", "tile_acs", "tile_demographics"):
                con.execute(f"DELETE FROM {t} WHERE tile_id IN (SELECT tile_id FROM tiles WHERE state = ?)", [slug])
            con.execute("DELETE FROM tiles WHERE state = ?", [slug])
        con.execute("""
            CREATE TEMP TABLE replace_ids AS
            SELECT n.tile_id FROM w.tiles_new n JOIN tile_stats s USING (tile_id) WHERE n.n_buildings > s.n_buildings
        """)
        for t in ("tiles", "tile_stats", "tile_raster", "tile_acs", "tile_demographics"):
            con.execute(f"DELETE FROM {t} WHERE tile_id IN (SELECT tile_id FROM replace_ids)")
        con.execute("""
            CREATE TEMP TABLE keep AS
            SELECT * FROM w.tiles_new WHERE tile_id NOT IN (SELECT tile_id FROM tiles)
        """)
        con.execute("""
            INSERT INTO tiles
            SELECT tile_id, state, crs, ix, iy, xmin, ymin, xmax, ymax,
                   ST_X(ST_Centroid(geom_wgs84)), ST_Y(ST_Centroid(geom_wgs84)), geom, geom_wgs84
            FROM keep
        """)
        km2 = TILE_M * TILE_M / 1e6
        con.execute(f"""
            INSERT INTO tile_stats
            SELECT tile_id, n_buildings, building_area_m2, building_area_m2 / {TILE_M * TILE_M},
                   pct(building_area_m2, n_buildings),
                   n_intersections, n_intersections / {km2}, road_km, road_km / {km2}, n_pois, n_pois / {km2},
                   park_area_m2, park_area_m2 / {TILE_M * TILE_M}
            FROM keep
        """)
        if with_raster:
            con.execute("INSERT INTO tile_raster SELECT r.* FROM w.tile_raster_new r JOIN keep t ON t.tile_id = r.tile_id")
        con.execute("INSERT INTO tile_acs SELECT a.* FROM w.tile_acs_new a JOIN keep t ON t.tile_id = a.tile_id")
        con.execute("INSERT INTO tile_demographics SELECT d.* FROM w.tile_demo_new d JOIN keep t ON t.tile_id = d.tile_id")
        n = con.execute("SELECT count(*) FROM keep").fetchone()[0]
        con.execute(
            "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [slug, pbf.name, md5, datetime.now(timezone.utc).replace(tzinfo=None), n, TILE_M, STRIDE_M, RASTER_PX,
             MIN_BUILDINGS, MIN_INTERSECTIONS, MIN_ROAD_KM],
        )
        con.execute("DROP TABLE replace_ids")
        con.execute("DROP TABLE keep")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return n


def process_state(con: duckdb.DuckDBPyConnection, slug: str, args) -> None:
    crs = REGION_CRS.get(slug, DEFAULT_CRS)
    pbf, md5 = download_osm_state(slug)
    work = WORK_DIR / f"{slug}.duckdb"
    for p in (work, work.with_name(work.name + ".wal")):
        if p.exists():
            p.unlink()
    con.execute(f"ATTACH '{work.as_posix()}' AS w")
    try:
        t0 = time.time()
        log(f"{slug}: extracting OSM features ({pbf.stat().st_size / 1e6:,.0f} MB, {crs})")
        extract_osm_features(con, pbf, crs)
        if build_tiles(con, slug, crs) == 0:
            log(f"{slug}: no urban tiles, nothing to write")
            return
        build_tile_acs(con, crs, args.key)
        if not args.no_raster:
            build_rasters(con, args.max_tiles, args.workers)
        n = commit_state(con, slug, pbf, md5, not args.no_raster, args.force)
        log(f"{slug}: committed {n:,} tiles in {(time.time() - t0) / 60:.1f} min")
    finally:
        con.execute("DETACH w")
        if not args.keep_work:
            for p in (work, work.with_name(work.name + ".wal")):
                if p.exists():
                    p.unlink()


def export_previews(con: duckdb.DuckDBPyConnection, n: int) -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rows = con.execute(f"""
        SELECT r.tile_id, r.png FROM tile_raster r JOIN tile_stats s USING (tile_id)
        ORDER BY s.n_buildings DESC LIMIT {int(n)}
    """).fetchall()
    for tile_id, png in rows:
        # the stored PNG is RGBA with parks in alpha; flatten to a viewable RGB composite
        r, g, b, a = Image.open(io.BytesIO(bytes(png))).convert("RGBA").split()
        parks = a.point(lambda v: v * 90 // 255)
        comp = Image.merge("RGB", (r, Image.fromarray(np.maximum(np.asarray(g), np.asarray(parks))), b))
        comp.save(PREVIEW_DIR / f"{tile_id}.png")
    log(f"wrote {len(rows)} preview PNGs to {PREVIEW_DIR}/ (parks shown as dim green)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the similarity-block DuckDB spatial database.")
    ap.add_argument("--states", default="all", help="comma-separated Geofabrik slugs (default: all)")
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--memory", default=None, help="DuckDB memory_limit, e.g. 16GB")
    ap.add_argument("--force", action="store_true", help="re-process states already in the runs table")
    ap.add_argument("--no-raster", action="store_true", help="skip rasterization (stats + ACS only)")
    ap.add_argument("--max-tiles", type=int, default=None, help="rasterize at most N tiles per state (testing)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="processes for rasterization (default: CPU count - 1)")
    ap.add_argument("--keep-work", action="store_true", help="keep the per-state scratch DuckDB with raw features")
    ap.add_argument("--previews", type=int, default=0, help="export the N densest tile rasters as PNGs at the end")
    args = ap.parse_args()

    load_dotenv()
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        sys.exit("CENSUS_API_KEY is not set (put it in .env). Get one at https://api.census.gov/data/key_signup.html")
    args.key = key

    slugs = list(STATES) if args.states == "all" else [s.strip() for s in args.states.split(",") if s.strip()]
    unknown = [s for s in slugs if s not in STATES]
    if unknown:
        sys.exit(f"unknown state slug(s): {unknown}; valid: {', '.join(STATES)}")

    for d in (DATA, OSM_DIR, ACS_DIR, TIGER_DIR, WORK_DIR):
        d.mkdir(parents=True, exist_ok=True)
    con = open_db(Path(args.db), args.threads, args.memory)
    load_tracts(con)

    done = {r[0] for r in con.execute("SELECT state FROM runs").fetchall()}
    for slug in slugs:
        if slug in done and not args.force:
            log(f"{slug}: already built, skipping (use --force to redo)")
            continue
        process_state(con, slug, args)

    if args.previews:
        export_previews(con, args.previews)
    total = con.execute("SELECT count(*) FROM tiles").fetchone()[0]
    log(f"done: {total:,} tiles in {args.db}")
    con.close()


if __name__ == "__main__":
    main()
