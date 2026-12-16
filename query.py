# query.py - part of the similarity-block project
# by Gil Rezin
# Built for MUSA 6950 - AI for Urban Sustainability
# at the University of Pennsylvania
#
#
# This script builds the demo site for the trained ResNet NNs.
# The demo site displays a map of the United States, where zooming in on a section
# embeds the user's current location on the map and returns the most similar area to
# that in the database that is not geographically close.
#
# ---------------------------------------------------------------------------------------------------
# HOW A QUERY WORKS (same methodology as build-db.py, applied to one tile under the map crosshair)
#   1. The map centre is projected into the dataset's equal-area CRS for that region and a 2 x 2 km
#      square is laid around it. The page does the same projection client-side (proj4js with the
#      exact definitions pyproj uses) so the dashed preview square IS the square that will be used.
#   2. OSM features for that square are read from the SAME Geofabrik state extracts the dataset was
#      built from (data/osm/*.osm.pbf). A PBF cannot be windowed, so the first query that touches a
#      state runs build-db's extract_osm_features() over that state once and keeps only the
#      resulting roads / buildings / parks / POIs / intersections, R-tree indexed, in
#      data/osm-features/<state>.duckdb (seconds for small states, a few minutes for CA or TX;
#      `python query.py --build-features all` does them all up front). Once the state caches exist,
#      `python query.py --merge-features` copies them into one nationwide file,
#      data/osm-features/us.duckdb (same tables plus state + crs columns, fresh R-tree indexes).
#      A query looks there first, falls back to the per-state caches (building one if needed),
#      and only then to the live Overpass API with the same tag filters; --source overpass skips
#      the local caches altogether.
#   3. The tile is rasterised with build-db's own rasterize_tile() (same 4 channels, same styling),
#      the urban stats are computed with the same definitions (centroid-in-tile buildings, degree>=3
#      street intersections, clipped street length, clipped park area), and demographics are
#      areal-weighted from the census tracts + ACS rows already stored in the database.
#   4. train.embed_tiles() turns raster + stats + demographics into the five unit vectors, and a
#      DuckDB cosine scan over tile_embeddings returns the nearest tiles, skipping anything within
#      EXCLUDE_KM of the query and spacing results MIN_SPACING_KM apart so the list shows distinct
#      places rather than one neighborhood's overlapping tiles.
#   5. Place names come from OSM too: on first start a one-time pass over every state PBF collects
#      administrative boundary relations (admin_level 8 = cities/towns, 6 = counties) and
#      place=city/town/village/hamlet nodes into data/osm-places.duckdb (~10-15 min nationwide,
#      `python query.py --build-places` does it explicitly). A tile is named by the city polygon
#      that contains it, else the nearest place node, else its county.
#
# Run (geoai env):  python query.py            then open http://localhost:8000
# ---------------------------------------------------------------------------------------------------
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import math
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import duckdb
import numpy as np
import requests
import shapely
from PIL import Image
from pyproj import CRS, Transformer
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train  # noqa: E402  (load_model, embed_tiles, feature specs)

_spec = importlib.util.spec_from_file_location("build_db", HERE / "build-db.py")
build_db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_db)

DB_PATH = HERE / "data" / "similarity-block.duckdb"
MODEL_PATH = HERE / "models" / "similarity-block.pt"
PBF_DIR = HERE / build_db.OSM_DIR                    # data/osm/<state>-latest.osm.pbf (from build-db.py)
FEATURES_DIR = HERE / "data" / "osm-features"        # per-state feature cache built from those PBFs
NATIONAL_DB = FEATURES_DIR / "us.duckdb"             # all state caches merged (python query.py --merge-features)
PLACES_DB = HERE / "data" / "osm-places.duckdb"      # nationwide admin boundaries + place nodes
OVERPASS_URLS = (                       # tried in order; the public instances are often at capacity
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
OVERPASS_TIMEOUT = 45      # per mirror; one pass over the mirrors (~2 min worst case) before the fallback below
OVERPASS_ATTEMPTS = 1
FALLBACK_SNAP_KM = 1.5     # if Overpass is down, use the stored tile whose centre is within this distance
TILE_M = build_db.TILE_M
EXCLUDE_KM = 50.0          # neighbours closer than this to the query are not returned
MIN_SPACING_KM = 5.0       # neighbours closer than this to a better-ranked neighbour are skipped
CANDIDATES = 3000          # top-N pulled from DuckDB before the spacing filter
CLOSE_Z = 0.25             # |difference| in standardised units below which a statistic is "matching"
EMBEDDING_KINDS = ("joint", "built", "raster", "stats", "demo")
ALL_CRS = sorted({build_db.DEFAULT_CRS, *build_db.REGION_CRS.values()})
STATS_COLS = [c for c, _ in train.STATS_FEATURES]
DEMO_COLS = [c for c, _ in train.DEMO_FEATURES]

# (column, label, format, group) for every input the encoders see, in display order
FEATURE_LABELS = [
    ("n_buildings", "Buildings", "int", "Urban form"),
    ("building_area_m2", "Building footprint area", "ha", "Urban form"),
    ("building_coverage", "Building coverage", "pct", "Urban form"),
    ("mean_building_area_m2", "Mean building footprint", "m2", "Urban form"),
    ("n_intersections", "Street intersections", "int", "Urban form"),
    ("road_km", "Street length", "km", "Urban form"),
    ("n_pois", "Points of interest", "int", "Urban form"),
    ("park_coverage", "Park coverage", "pct", "Urban form"),
    ("pop_per_km2", "Population per km²", "int", "Demographics"),
    ("median_hh_income", "Median household income", "usd", "Demographics"),
    ("median_housing_cost", "Median monthly housing cost", "usd", "Demographics"),
    ("pct_poverty", "Below poverty line", "pct", "Demographics"),
    ("pct_family_hh", "Family households", "pct", "Demographics"),
    ("pct_married_couple", "Married-couple households", "pct", "Demographics"),
    ("pct_other_family", "Other family households", "pct", "Demographics"),
    ("pct_living_alone", "Living alone", "pct", "Demographics"),
    ("pct_bachelor_plus", "Bachelor's degree or higher", "pct", "Demographics"),
    ("pct_owner", "Owner-occupied", "pct", "Demographics"),
    ("pct_single_family", "Single-family units", "pct", "Demographics"),
    ("pct_2to4_units", "2 to 4 unit buildings", "pct", "Demographics"),
    ("pct_5plus_units", "5+ unit buildings", "pct", "Demographics"),
    ("pct_mobile_other", "Mobile homes / other", "pct", "Demographics"),
    ("pct_mgmt_prof", "Management / professional jobs", "pct", "Demographics"),
    ("pct_service", "Service jobs", "pct", "Demographics"),
    ("pct_sales_office", "Sales / office jobs", "pct", "Demographics"),
    ("pct_construction", "Construction / maintenance jobs", "pct", "Demographics"),
    ("pct_production", "Production / transport jobs", "pct", "Demographics"),
    ("pct_commute_car", "Commute by car", "pct", "Demographics"),
    ("pct_commute_transit", "Commute by transit", "pct", "Demographics"),
    ("pct_commute_bike", "Commute by bike", "pct", "Demographics"),
    ("pct_commute_walk", "Commute on foot", "pct", "Demographics"),
    ("pct_wfh", "Work from home", "pct", "Demographics"),
]
assert {c for c, *_ in FEATURE_LABELS} == set(STATS_COLS) | set(DEMO_COLS)

ROAD_CLASS = {
    **{k: "motorway" for k in ("motorway", "motorway_link")},
    **{k: "trunk" for k in ("trunk", "trunk_link")},
    **{k: "primary" for k in ("primary", "primary_link")},
    **{k: "secondary" for k in ("secondary", "secondary_link")},
    **{k: "tertiary" for k in ("tertiary", "tertiary_link")},
    **{k: "residential" for k in ("residential", "unclassified", "living_street", "road")},
    "service": "service",
    **{k: "path" for k in ("pedestrian", "footway", "path", "cycleway", "steps", "bridleway", "track")},
}


# ---------------------------------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------------------------------
def pick_crs(lon: float, lat: float) -> str:
    if lat > 50 and lon < -129:
        return build_db.REGION_CRS["alaska"]
    if lat < 23 and lon < -150:
        return build_db.REGION_CRS["hawaii"]
    if lat < 19.5 and lon > -68.5:
        return build_db.REGION_CRS["puerto-rico"]
    return build_db.DEFAULT_CRS


def haversine_km(lon1, lat1, lon2, lat2) -> float:
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def preview_rgb(png: bytes) -> bytes:
    """Stored tiles are RGBA with parks in alpha; flatten to a viewable RGB (parks dim green)."""
    r, g, b, a = Image.open(io.BytesIO(png)).convert("RGBA").split()
    parks = np.asarray(a).astype(np.uint16) * 90 // 255
    g2 = Image.fromarray(np.maximum(np.asarray(g), parks).astype(np.uint8))
    buf = io.BytesIO()
    Image.merge("RGB", (r, g2, b)).save(buf, "PNG")
    return buf.getvalue()


def state_label(slug: str) -> str:
    return slug.replace("-", " ").title().replace(" Of ", " of ")


def _tag_macro(con) -> None:            # same version-proof map_extract macro build-db.open_db installs
    t = con.execute("SELECT typeof(map_extract(MAP {'a': 'b'}, 'a'))").fetchone()[0]
    con.execute("CREATE OR REPLACE MACRO tag(m, k) AS map_extract(m, k)" + ("[1]" if t.upper().endswith("[]") else ""))


# ---------------------------------------------------------------------------------------------------
# Step 2 (optional): OSM features for one tile from the Overpass API
# ---------------------------------------------------------------------------------------------------
def fetch_osm(south: float, west: float, north: float, east: float) -> list[dict]:
    bbox = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    poi_re = "^(" + "|".join(build_db.POI_KEYS) + ")$"
    q = f"""[out:json][timeout:90];
(
  way["highway"]({bbox});
  way["building"]({bbox});
  way["leisure"="park"]({bbox});
  way[~"{poi_re}"~"."]({bbox});
  node[~"{poi_re}"~"."]({bbox});
);
out body; >; out skel qt;"""
    errors = []
    for attempt in range(OVERPASS_ATTEMPTS):
        for url in OVERPASS_URLS:
            try:
                r = requests.post(url, data={"data": q}, timeout=OVERPASS_TIMEOUT,
                                  headers={"User-Agent": "similarity-block-demo"})
                if r.ok:
                    return r.json()["elements"]
                errors.append(f"{url.split('/')[2]}: HTTP {r.status_code}")
            except (requests.RequestException, ValueError) as e:
                errors.append(f"{url.split('/')[2]}: {e.__class__.__name__}")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("Overpass unavailable (" + "; ".join(errors) + ")")


def features_from_overpass(elements: list[dict], fwd: Transformer):
    """Overpass JSON -> (feats for rasterize_tile, intersection points). Mirrors the SQL in
    build-db.extract_osm_features: closed ways -> polygons, degree>=3 street nodes -> intersections."""
    nodes = {e["id"]: e for e in elements if e["type"] == "node"}
    ways = [e for e in elements if e["type"] == "way" and len(e.get("nodes", [])) >= 2]
    xy = {nid: fwd.transform(n["lon"], n["lat"]) for nid, n in nodes.items()}

    def poi_key(tags):
        return next((k for k in build_db.POI_KEYS if k in tags), None)

    feats = []
    degree: dict[int, int] = {}
    for w in ways:
        tags = w.get("tags", {})
        coords = [xy[n] for n in w["nodes"] if n in xy]
        if len(coords) < 2:
            continue
        road_cls = ROAD_CLASS.get(tags.get("highway"))
        is_building = tags.get("building") not in (None, "no")
        is_park = tags.get("leisure") == "park"
        pk = poi_key(tags)
        closed = coords[0] == coords[-1] and len(coords) >= 4
        if road_cls:
            feats.append(("road", road_cls, shapely.to_wkb(LineString(coords))))
            if road_cls in build_db.STREET_CLASSES:
                ns = w["nodes"]
                for i, n in enumerate(ns):
                    degree[n] = degree.get(n, 0) + (1 if i in (0, len(ns) - 1) else 2)
        poly = shapely.make_valid(Polygon(coords)) if closed else None
        if is_building and poly is not None and not poly.is_empty:
            feats.append(("building", None, shapely.to_wkb(poly)))
            if pk:
                feats.append(("poi", pk, shapely.to_wkb(poly.centroid)))
        elif is_park and poly is not None and not poly.is_empty:
            feats.append(("park", None, shapely.to_wkb(poly)))
        elif pk and road_cls is None and poly is not None and not poly.is_empty:
            feats.append(("poi", pk, shapely.to_wkb(poly.centroid)))
    for nid, n in nodes.items():
        tags = n.get("tags", {})
        pk = poi_key(tags)
        if pk and tags.get("leisure") != "park":
            feats.append(("poi", pk, shapely.to_wkb(Point(xy[nid]))))
    intersections = [xy[n] for n, d in degree.items() if d >= 3 and n in xy]
    return feats, intersections


def stats_from_features(feats, intersections, bounds) -> dict:
    """The tile_stats columns, with build-db's definitions: buildings counted by centroid, street
    length and park area clipped to the tile, intersections and POIs inside the tile."""
    tile = box(*bounds)
    T2 = TILE_M * TILE_M
    buildings, roads, parks, pois = [], [], [], []
    for kind, cls, wkb in feats:
        g = shapely.from_wkb(bytes(wkb))
        if kind == "building":
            buildings.append(g)
        elif kind == "road" and cls in build_db.STREET_CLASSES:
            roads.append(g)
        elif kind == "park":
            parks.append(g)
        elif kind == "poi":
            pois.append(g)
    in_tile = [b for b in buildings if tile.contains(b.centroid)]
    b_area = float(sum(b.area for b in in_tile))
    road_m = float(sum(r.intersection(tile).length for r in roads))
    park_m2 = float(sum(p.intersection(tile).area for p in parks))
    return {
        "n_buildings": len(in_tile), "building_area_m2": b_area, "building_coverage": b_area / T2,
        "mean_building_area_m2": (b_area / len(in_tile)) if in_tile else None,
        "n_intersections": sum(tile.contains(Point(x, y)) for x, y in intersections),
        "road_km": road_m / 1000.0, "n_pois": sum(tile.contains(p) for p in pois),
        "park_area_m2": park_m2, "park_coverage": park_m2 / T2,
    }


# ---------------------------------------------------------------------------------------------------
# Step 2 (default): the same features out of the local Geofabrik extracts, via a per-state cache
# ---------------------------------------------------------------------------------------------------
_features_lock = threading.Lock()


def ensure_features(slug: str) -> Path:
    """Build data/osm-features/<state>.duckdb (feats + intersections, R-tree indexed) from the state's
    PBF with build-db's own extraction code, unless it already exists."""
    out = FEATURES_DIR / f"{slug}.duckdb"
    if out.is_file():
        return out
    pbf = PBF_DIR / f"{slug}-latest.osm.pbf"
    if not pbf.is_file():
        raise RuntimeError(f"{pbf.name} not found in {PBF_DIR}; run build-db.py for {slug} first")
    with _features_lock:
        if out.is_file():
            return out
        FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        crs = build_db.REGION_CRS.get(slug, build_db.DEFAULT_CRS)
        scratch, tmp = FEATURES_DIR / f"{slug}.work.duckdb", FEATURES_DIR / f"{slug}.partial.duckdb"
        for p in (scratch, tmp):
            if p.exists():
                p.unlink()
        print(f"building feature cache for {slug} from {pbf.name} ({pbf.stat().st_size / 1e6:,.0f} MB) ...", flush=True)
        t0 = time.time()
        con = duckdb.connect()
        try:
            con.execute("LOAD spatial")
            con.execute(f"SET temp_directory = '{(FEATURES_DIR / 'tmp').as_posix()}'")
            con.execute("SET preserve_insertion_order = false; SET enable_progress_bar = false")
            _tag_macro(con)
            con.execute(f"ATTACH '{scratch.as_posix()}' AS w")
            build_db.extract_osm_features(con, pbf, crs)
            con.execute(f"ATTACH '{tmp.as_posix()}' AS f")
            con.execute("CREATE TABLE f.feats AS SELECT kind, cls, geom FROM w.feats")
            con.execute("CREATE TABLE f.intersections AS SELECT geom FROM w.intersections")
            con.execute("CREATE INDEX feats_rtree ON f.feats USING RTREE (geom)")
            con.execute("CREATE INDEX int_rtree ON f.intersections USING RTREE (geom)")
            con.execute("DETACH f; DETACH w")
        finally:
            con.close()
            if scratch.exists():
                scratch.unlink()
        tmp.replace(out)
        print(f"  {slug}: feature cache ready in {(time.time() - t0) / 60:.1f} min ({out.stat().st_size / 1e6:,.0f} MB)", flush=True)
    return out


def states_for_tile(con, tile_wgs84_wkt: str) -> list[str]:
    """Geofabrik slugs of every state whose tracts the tile touches (border tiles need two extracts)."""
    fips = [r[0] for r in con.execute(
        "SELECT DISTINCT statefp FROM tracts WHERE ST_Intersects(geom, ST_GeomFromText(?))", [tile_wgs84_wkt]).fetchall()]
    by_fips = {f: slug for slug, (f, _) in build_db.STATES.items()}
    return [by_fips[f] for f in fips if f in by_fips]


def local_features(slugs: list[str], bounds) -> tuple[list, list]:
    """feats + intersection points intersecting the tile, from each state's cache, de-duplicated
    (ways crossing a state line are present in both extracts)."""
    xmin, ymin, xmax, ymax = bounds
    env = f"ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax})"
    feats, seen, pts = [], set(), set()
    for slug in slugs:
        path = ensure_features(slug)
        con = duckdb.connect(str(path), read_only=True)
        try:
            con.execute("LOAD spatial")
            for kind, cls, wkb in con.execute(f"SELECT kind, cls, ST_AsWKB(geom) FROM feats WHERE ST_Intersects(geom, {env})").fetchall():
                key = (kind, cls, bytes(wkb))
                if key not in seen:
                    seen.add(key); feats.append(key)
            pts.update(con.execute(f"SELECT ST_X(geom), ST_Y(geom) FROM intersections WHERE ST_Intersects(geom, {env})").fetchall())
        finally:
            con.close()
    return feats, sorted(pts)


# ---------------------------------------------------------------------------------------------------
# Step 2 (preferred): the state caches merged into one nationwide file
# ---------------------------------------------------------------------------------------------------
def merge_features(slugs: list[str] | None = None) -> Path:
    """Copy every per-state cache into data/osm-features/us.duckdb: the same feats / intersections
    tables with `state` and `crs` columns, fresh R-tree indexes (indexes cannot be copied between
    files), and a `built` table recording which state file went in. The per-state files are left
    in place. Every lookup in the merged file must filter on crs as well as the envelope: Alaska,
    Hawaii and Puerto Rico are projected separately and their coordinates overlap CONUS numbers.
    A state whose cache is missing is built first; a state with no PBF either is skipped."""
    slugs = slugs or list(build_db.STATES)
    have = [s for s in slugs if (FEATURES_DIR / f"{s}.duckdb").is_file() or (PBF_DIR / f"{s}-latest.osm.pbf").is_file()]
    skipped = [s for s in slugs if s not in have]
    if skipped:
        print(f"skipping {len(skipped)} state(s) with neither a feature cache nor a PBF: {', '.join(skipped)}", flush=True)
    if not have:
        raise RuntimeError(f"nothing to merge: no feature caches in {FEATURES_DIR} and no PBFs in {PBF_DIR}")
    for slug in have:
        ensure_features(slug)
    tmp = FEATURES_DIR / "us.partial.duckdb"
    for p in (tmp, tmp.with_name(tmp.name + ".wal")):
        if p.exists():
            p.unlink()
    print(f"merging {len(have)} state feature caches into {NATIONAL_DB.name} ...", flush=True)
    t0 = time.time()
    con = duckdb.connect()
    try:
        con.execute("LOAD spatial")
        con.execute(f"SET temp_directory = '{(FEATURES_DIR / 'tmp').as_posix()}'")
        con.execute("SET preserve_insertion_order = false; SET enable_progress_bar = false")
        con.execute(f"ATTACH '{tmp.as_posix()}' AS n")
        con.execute("CREATE TABLE n.feats (state VARCHAR, crs VARCHAR, kind VARCHAR, cls VARCHAR, geom GEOMETRY)")
        con.execute("CREATE TABLE n.intersections (state VARCHAR, crs VARCHAR, geom GEOMETRY)")
        con.execute("""CREATE TABLE n.built (state VARCHAR PRIMARY KEY, crs VARCHAR, source VARCHAR, source_bytes BIGINT,
                       source_mtime TIMESTAMP, n_feats BIGINT, n_intersections BIGINT, merged_at TIMESTAMP)""")
        for slug in have:
            t1 = time.time()
            path = FEATURES_DIR / f"{slug}.duckdb"
            crs = build_db.REGION_CRS.get(slug, build_db.DEFAULT_CRS)
            con.execute(f"ATTACH '{path.as_posix()}' AS s (READ_ONLY)")
            try:
                con.execute("INSERT INTO n.feats SELECT ?, ?, kind, cls, geom FROM s.feats", [slug, crs])
                con.execute("INSERT INTO n.intersections SELECT ?, ?, geom FROM s.intersections", [slug, crs])
                n_f = con.execute("SELECT count(*) FROM s.feats").fetchone()[0]
                n_i = con.execute("SELECT count(*) FROM s.intersections").fetchone()[0]
            finally:
                con.execute("DETACH s")
            st = path.stat()
            con.execute("INSERT INTO n.built VALUES (?, ?, ?, ?, to_timestamp(?), ?, ?, now()::TIMESTAMP)",
                        [slug, crs, path.name, st.st_size, st.st_mtime, n_f, n_i])
            print(f"  {slug}: {n_f:,} features, {n_i:,} intersections ({time.time() - t1:.0f} s)", flush=True)
        print("  building R-tree indexes ...", flush=True)
        con.execute("CREATE INDEX feats_rtree ON n.feats USING RTREE (geom)")
        con.execute("CREATE INDEX int_rtree ON n.intersections USING RTREE (geom)")
        con.execute("DETACH n")
    finally:
        con.close()
    if NATIONAL_DB.exists():
        NATIONAL_DB.unlink()
    tmp.replace(NATIONAL_DB)
    print(f"  {NATIONAL_DB.name} ready in {(time.time() - t0) / 60:.1f} min ({NATIONAL_DB.stat().st_size / 1e6:,.0f} MB)", flush=True)
    return NATIONAL_DB


def national_features(ncon, crs: str, bounds) -> tuple[list, list]:
    """feats + intersection points intersecting the tile, from the merged nationwide cache. The crs
    filter keeps the three non-CONUS projections apart; the R-tree index is still used (verified
    with EXPLAIN). Ways crossing a state line are present once per state, hence the de-duplication."""
    xmin, ymin, xmax, ymax = bounds
    env = f"ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax})"
    feats, seen = [], set()
    for kind, cls, wkb in ncon.execute(
            f"SELECT kind, cls, ST_AsWKB(geom) FROM feats WHERE crs = ? AND ST_Intersects(geom, {env})", [crs]).fetchall():
        key = (kind, cls, bytes(wkb))
        if key not in seen:
            seen.add(key); feats.append(key)
    pts = set(ncon.execute(
        f"SELECT ST_X(geom), ST_Y(geom) FROM intersections WHERE crs = ? AND ST_Intersects(geom, {env})", [crs]).fetchall())
    return feats, sorted(pts)


# ---------------------------------------------------------------------------------------------------
# Step 5: place names from OSM (admin boundary relations + place nodes), nationwide, built once
# ---------------------------------------------------------------------------------------------------
def _state_places(con, pbf: Path, slug: str) -> tuple[int, int]:
    f = pbf.as_posix()
    con.execute(f"""
        CREATE OR REPLACE TABLE rel AS
        SELECT id, tag(tags, 'name') AS name, tag(tags, 'admin_level') AS level, refs, ref_types, ref_roles
        FROM ST_ReadOSM('{f}')
        WHERE kind = 'relation' AND tag(tags, 'boundary') = 'administrative'
          AND tag(tags, 'admin_level') IN ('6', '8') AND tag(tags, 'name') IS NOT NULL
    """)
    con.execute("""
        CREATE OR REPLACE TABLE members AS
        SELECT DISTINCT id AS rel_id, ref AS way_id
        FROM (SELECT id, UNNEST(refs) AS ref, UNNEST(ref_types) AS rtype, UNNEST(ref_roles) AS role FROM rel)
        WHERE rtype = 'way' AND role IN ('outer', '')
    """)
    con.execute(f"CREATE OR REPLACE TABLE mways AS SELECT id, refs FROM ST_ReadOSM('{f}') WHERE kind = 'way' AND id IN (SELECT way_id FROM members)")
    con.execute(f"CREATE OR REPLACE TABLE mnodes AS SELECT id, lon, lat FROM ST_ReadOSM('{f}') WHERE kind = 'node' AND id IN (SELECT UNNEST(refs) FROM mways)")
    con.execute("""
        CREATE OR REPLACE TABLE mlines AS
        SELECT r.id, ST_AsWKB(ST_MakeLine(list(ST_Point(n.lon, n.lat) ORDER BY r.idx))) AS wkb
        FROM (SELECT id, UNNEST(refs) AS ref, generate_subscripts(refs, 1) AS idx FROM mways) r
        JOIN mnodes n ON n.id = r.ref
        GROUP BY r.id HAVING count(*) >= 2
    """)
    rows = con.execute("""
        SELECT r.name, r.level, list(l.wkb) FROM rel r
        JOIN members m ON m.rel_id = r.id JOIN mlines l ON l.id = m.way_id
        GROUP BY r.id, r.name, r.level
    """).fetchall()
    admin = []
    for name, level, wkbs in rows:         # member ways -> rings -> (multi)polygon; clipped relations drop out
        try:
            polys = list(polygonize(unary_union([shapely.from_wkb(bytes(w)) for w in wkbs])))
        except Exception:
            polys = []
        if polys:
            admin.append((slug, name, level, shapely.to_wkb(unary_union(polys))))
    if admin:                              # DC, for instance, has no admin_level 8 relations
        con.executemany("INSERT INTO p.admin SELECT ?, ?, ?, ST_GeomFromWKB(?)", admin)
    con.execute(f"""
        INSERT INTO p.place_nodes
        SELECT '{slug}', tag(tags, 'name'), tag(tags, 'place'), TRY_CAST(tag(tags, 'population') AS BIGINT), ST_Point(lon, lat)
        FROM ST_ReadOSM('{f}')
        WHERE kind = 'node' AND tag(tags, 'place') IN ('city', 'town', 'village', 'hamlet') AND tag(tags, 'name') IS NOT NULL
    """)
    n_nodes = con.execute(f"SELECT count(*) FROM p.place_nodes WHERE state = '{slug}'").fetchone()[0]
    return len(admin), n_nodes


def ensure_places(force: bool = False) -> Path:
    if PLACES_DB.is_file() and not force:
        return PLACES_DB
    pbfs = [(slug, PBF_DIR / f"{slug}-latest.osm.pbf") for slug in build_db.STATES]
    pbfs = [(s, p) for s, p in pbfs if p.is_file()]
    if not pbfs:
        raise RuntimeError(f"no state PBFs in {PBF_DIR}; run build-db.py first")
    tmp = PLACES_DB.with_suffix(".partial.duckdb")
    if tmp.exists():
        tmp.unlink()
    print(f"building OSM place index from {len(pbfs)} state extracts (one-time) ...", flush=True)
    t0 = time.time()
    con = duckdb.connect()
    try:
        con.execute("LOAD spatial")
        con.execute(f"SET temp_directory = '{(PLACES_DB.parent / 'work' / 'tmp').as_posix()}'")
        con.execute("SET preserve_insertion_order = false; SET enable_progress_bar = false")
        _tag_macro(con)
        con.execute(f"ATTACH '{tmp.as_posix()}' AS p")
        con.execute("CREATE TABLE p.admin (state VARCHAR, name VARCHAR, level VARCHAR, geom GEOMETRY)")
        con.execute("CREATE TABLE p.place_nodes (state VARCHAR, name VARCHAR, ptype VARCHAR, population BIGINT, geom GEOMETRY)")
        for slug, pbf in pbfs:
            t1 = time.time()
            n_admin, n_nodes = _state_places(con, pbf, slug)
            print(f"  {slug}: {n_admin:,} boundaries, {n_nodes:,} place nodes ({time.time() - t1:.0f} s)", flush=True)
        con.execute("CREATE INDEX admin_rtree ON p.admin USING RTREE (geom)")
        con.execute("CREATE INDEX place_rtree ON p.place_nodes USING RTREE (geom)")
        con.execute("DETACH p")
    finally:
        con.close()
    if PLACES_DB.exists():
        PLACES_DB.unlink()
    tmp.replace(PLACES_DB)
    print(f"  place index ready in {(time.time() - t0) / 60:.1f} min ({PLACES_DB.stat().st_size / 1e6:,.0f} MB)", flush=True)
    return PLACES_DB


def place_name(pcon, lon: float, lat: float, state: str | None) -> str:
    """'City, State' from the containing admin_level-8 polygon, else the nearest place node (bigger
    places preferred), else the county."""
    pt = f"ST_Point({lon:.6f}, {lat:.6f})"
    name = pcon.execute(f"""
        SELECT name FROM admin WHERE level = '8' AND ST_Intersects(geom, {pt}) AND ST_Contains(geom, {pt})
        ORDER BY ST_Area(geom) LIMIT 1""").fetchone()
    if name is None:
        name = pcon.execute(f"""
            SELECT name FROM place_nodes
            WHERE ST_Intersects(geom, ST_MakeEnvelope({lon - 0.25:.6f}, {lat - 0.2:.6f}, {lon + 0.25:.6f}, {lat + 0.2:.6f}))
            ORDER BY ST_Distance(geom, {pt}) * CASE ptype WHEN 'city' THEN 0.4 WHEN 'town' THEN 0.7 WHEN 'village' THEN 0.9 ELSE 1.0 END
            LIMIT 1""").fetchone()
    if name is None:
        name = pcon.execute(f"""
            SELECT name FROM admin WHERE level = '6' AND ST_Intersects(geom, {pt}) AND ST_Contains(geom, {pt})
            ORDER BY ST_Area(geom) LIMIT 1""").fetchone()
    parts = [name[0] if name else None, state_label(state) if state else None]
    return ", ".join(p for p in parts if p) or "Unknown location"


# ---------------------------------------------------------------------------------------------------
# Step 3b: demographics by areal weighting over the stored tracts + ACS rows (as build_tile_acs)
# ---------------------------------------------------------------------------------------------------
def demographics(con, crs: str, bounds, tile_wgs84_wkt: str) -> tuple[dict, dict]:
    xmin, ymin, xmax, ymax = bounds
    parts = con.execute(f"""
        SELECT geoid,
               ST_Area(ST_Intersection(ST_Transform(geom, 'EPSG:4269', '{crs}', always_xy := true),
                                       ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}))) AS a_int,
               ST_Area(ST_Transform(geom, 'EPSG:4269', '{crs}', always_xy := true)) AS a_tract
        FROM tracts WHERE ST_Intersects(geom, ST_GeomFromText(?))
    """, [tile_wgs84_wkt]).fetchall()
    parts = [p for p in parts if p[1] > 0 and p[2] > 0]
    acs_vars = build_db.ACS_VARS
    V = {v: 0.0 for v in acs_vars}
    med_num = {v: 0.0 for v in build_db.ACS_MEDIANS}
    med_den = {v: 0.0 for v in build_db.ACS_MEDIANS}
    coverage = sum(p[1] for p in parts) / (TILE_M * TILE_M)
    if parts:
        rows = con.execute(
            f"SELECT geoid, {', '.join(acs_vars)} FROM acs_tract WHERE geoid IN ({', '.join('?' * len(parts))})",
            [p[0] for p in parts]).fetchall()
        acs = {r[0]: dict(zip(acs_vars, r[1:])) for r in rows}
        for geoid, a_int, a_tract in parts:
            row = acs.get(geoid)
            if not row:
                continue
            for v in acs_vars:
                val = row[v]
                if val is None:
                    continue
                if v in build_db.ACS_MEDIANS:
                    med_num[v] += a_int * val; med_den[v] += a_int
                else:
                    V[v] += a_int / a_tract * val
    for v in build_db.ACS_MEDIANS:
        V[v] = med_num[v] / med_den[v] if med_den[v] > 0 else None

    def pct(n, d):
        return n / d if (d or 0) > 0 else None

    demo = {
        "population": V["B01003_001E"],
        "pop_per_km2": pct(V["B01003_001E"], coverage * TILE_M * TILE_M / 1e6),
        "median_hh_income": V["B19013_001E"],
        "pct_poverty": pct(V["B17001_002E"], V["B17001_001E"]),
        "pct_family_hh": pct(V["B11001_002E"], V["B11001_001E"]),
        "pct_married_couple": pct(V["B11001_003E"], V["B11001_001E"]),
        "pct_other_family": pct(V["B11001_004E"], V["B11001_001E"]),
        "pct_nonfamily": pct(V["B11001_007E"], V["B11001_001E"]),
        "pct_living_alone": pct(V["B11001_008E"], V["B11001_001E"]),
        "pct_bachelor_plus": pct(V["B15003_022E"] + V["B15003_023E"] + V["B15003_024E"] + V["B15003_025E"], V["B15003_001E"]),
        "pct_owner": pct(V["B25003_002E"], V["B25003_001E"]),
        "pct_renter": pct(V["B25003_003E"], V["B25003_001E"]),
        "pct_single_family": pct(V["B25024_002E"] + V["B25024_003E"], V["B25024_001E"]),
        "pct_2to4_units": pct(V["B25024_004E"] + V["B25024_005E"], V["B25024_001E"]),
        "pct_5plus_units": pct(V["B25024_006E"] + V["B25024_007E"] + V["B25024_008E"] + V["B25024_009E"], V["B25024_001E"]),
        "pct_mobile_other": pct(V["B25024_010E"] + V["B25024_011E"], V["B25024_001E"]),
        "median_housing_cost": V["B25105_001E"],
        "pct_mgmt_prof": pct(V["C24060_002E"], V["C24060_001E"]),
        "pct_service": pct(V["C24060_003E"], V["C24060_001E"]),
        "pct_sales_office": pct(V["C24060_004E"], V["C24060_001E"]),
        "pct_construction": pct(V["C24060_005E"], V["C24060_001E"]),
        "pct_production": pct(V["C24060_006E"], V["C24060_001E"]),
        "pct_commute_car": pct(V["B08301_002E"], V["B08301_001E"]),
        "pct_commute_transit": pct(V["B08301_010E"], V["B08301_001E"]),
        "pct_commute_bike": pct(V["B08301_018E"], V["B08301_001E"]),
        "pct_commute_walk": pct(V["B08301_019E"], V["B08301_001E"]),
        "pct_wfh": pct(V["B08301_021E"], V["B08301_001E"]),
    }
    return demo, {"n_tracts": len(parts), "tract_coverage": coverage}


# ---------------------------------------------------------------------------------------------------
# The query service
# ---------------------------------------------------------------------------------------------------
class Service:
    def __init__(self, db: Path, model_path: Path, source: str = "pbf"):
        self.source = source
        self.con = duckdb.connect(str(db), read_only=True)
        self.con.execute("LOAD spatial")
        try:
            self.con.execute("SET geometry_always_xy = true")
        except duckdb.Error:
            pass
        self.dim = int(self.con.execute("SELECT dim FROM embedding_runs ORDER BY trained_at DESC LIMIT 1").fetchone()[0])
        self.n_tiles = self.con.execute("SELECT count(*) FROM tile_embeddings").fetchone()[0]
        self.places = duckdb.connect(str(ensure_places()), read_only=True)
        self.places.execute("LOAD spatial")
        # the merged nationwide feature cache, if --merge-features has been run; a state that was not
        # in the merge (no PBF at the time) still goes through its per-state cache
        self.national, self.merged_states = None, set()
        if source != "overpass" and NATIONAL_DB.is_file():
            self.national = duckdb.connect(str(NATIONAL_DB), read_only=True)
            self.national.execute("LOAD spatial")
            self.merged_states = {r[0] for r in self.national.execute("SELECT state FROM built").fetchall()}
        self.model, self.stats_sc, self.demo_sc, self.device = train.load_model(model_path)
        self.lock = threading.Lock()

    def cursor(self):
        return self.con.cursor()          # per-request connection: DuckDB connections are not thread-safe

    # -- OSM features for one tile: nationwide cache -> per-state caches -> (caller) Overpass --------
    def cached_features(self, slugs: list[str], crs: str, bounds) -> tuple[list, list, str]:
        """Raises RuntimeError when no local cache can cover the tile."""
        merged_crs = {build_db.REGION_CRS.get(s, build_db.DEFAULT_CRS) for s in self.merged_states}
        # the merged file covers the tile when every state it touches went into the merge; a tile
        # outside every tract (coast, large water) can only be served from the merged file
        if self.national is not None and crs in merged_crs and set(slugs) <= self.merged_states:
            feats, pts = national_features(self.national.cursor(), crs, bounds)
            return feats, pts, f"local OSM extract ({NATIONAL_DB.name}), embedded now"
        if not slugs:
            raise RuntimeError("the crosshair is outside every census tract and the merged cache does not cover it")
        feats, pts = local_features(slugs, bounds)
        return feats, pts, f"local OSM extract ({', '.join(slugs)}), embedded now"

    # -- feature comparison -----------------------------------------------------------------------
    def standardized(self, feats: dict) -> np.ndarray:
        """All model inputs of one tile in the encoders' standardised units (same scalers as training)."""
        zs = self.stats_sc.transform({c: np.array([feats.get(c)], dtype=float) for c in STATS_COLS})[0]
        zd = self.demo_sc.transform({c: np.array([feats.get(c)], dtype=float) for c in DEMO_COLS})[0]
        return np.concatenate([zs, zd])

    @staticmethod
    def model_features(stats: dict, demo: dict) -> dict:
        return {c: stats.get(c) for c in STATS_COLS} | {c: demo.get(c) for c in DEMO_COLS}

    def compare(self, query: dict, other: dict) -> dict:
        zq, zo = self.standardized(query), self.standardized(other)
        out = {}
        for i, c in enumerate(STATS_COLS + DEMO_COLS):
            dz = None if query.get(c) is None or other.get(c) is None else round(float(abs(zq[i] - zo[i])), 3)
            out[c] = {"value": other.get(c), "query": query.get(c), "dz": dz, "close": dz is not None and dz < CLOSE_Z}
        return out

    # -- embedding the tile under the crosshair ----------------------------------------------------
    def embed_location(self, lon: float, lat: float) -> dict:
        crs = pick_crs(lon, lat)
        fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        cx, cy = fwd.transform(lon, lat)
        h = TILE_M / 2
        bounds = (cx - h, cy - h, cx + h, cy + h)
        corners = [inv.transform(x, y) for x, y in ((cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h))]
        lons, lats = [c[0] for c in corners], [c[1] for c in corners]
        wkt = Polygon(corners + [corners[0]]).wkt

        con = self.cursor()
        try:
            slugs = states_for_tile(con, wkt)
            feats = None
            if self.source != "overpass":       # merged nationwide cache, then the per-state caches
                try:
                    feats, intersections, source = self.cached_features(slugs, crs, bounds)
                except RuntimeError as e:
                    print(f"local OSM caches cannot serve this tile ({e}); trying Overpass", flush=True)
            if feats is None:                   # last resort: live Overpass, then the nearest stored tile
                try:
                    elements = fetch_osm(min(lats), min(lons), max(lats), max(lons))
                except RuntimeError as e:
                    stored = self.nearest_stored(lon, lat)
                    if stored is None:
                        raise RuntimeError(f"{e}; and no precomputed tile within {FALLBACK_SNAP_KM} km to fall back on")
                    stored["source"] = f"Overpass unavailable: used stored tile {stored['tile_id']} " \
                                       f"({stored['snap_km']:.1f} km from the crosshair)"
                    return stored
                feats, intersections = features_from_overpass(elements, fwd)
                source = "live Overpass data, embedded now"
            stats = stats_from_features(feats, intersections, bounds)
            png = build_db.rasterize_tile(feats, *bounds)
            demo, demo_meta = demographics(con, crs, bounds, wkt)
        finally:
            con.close()
        with self.lock:
            emb = train.embed_tiles(self.model, self.stats_sc, self.demo_sc, self.device, [png], [stats], [demo])
            place = place_name(self.places.cursor(), lon, lat, slugs[0] if slugs else None)
        return {
            "crs": crs, "polygon": [[lo, la] for lo, la in corners], "png": png, "place": place,
            "features": self.model_features(stats, demo), "demo_meta": demo_meta, "n_osm_features": len(feats),
            "embeddings": {k: v[0] for k, v in emb.items()}, "source": source,
        }

    def nearest_stored(self, lon: float, lat: float) -> dict | None:
        """Fallback (Overpass mode): the precomputed tile nearest the crosshair, with everything stored."""
        con = self.cursor()
        try:
            cur = con.execute(f"""
                SELECT t.tile_id, t.state, t.crs, t.lon, t.lat, ST_AsGeoJSON(t.geom_wgs84) AS geojson, r.png,
                       {', '.join(f'e.emb_{k}' for k in EMBEDDING_KINDS)},
                       {', '.join(f's.{c}' for c in STATS_COLS)}, {', '.join(f'd.{c}' for c in DEMO_COLS)},
                       a.n_tracts, a.tract_coverage
                FROM tiles t
                JOIN tile_raster r ON r.tile_id = t.tile_id
                JOIN tile_embeddings e ON e.tile_id = t.tile_id
                JOIN tile_stats s ON s.tile_id = t.tile_id
                JOIN tile_demographics d ON d.tile_id = t.tile_id
                JOIN tile_acs a ON a.tile_id = t.tile_id
                WHERE abs(t.lat - ?) < 0.05 AND abs(t.lon - ?) < 0.07
                ORDER BY (t.lat - ?) * (t.lat - ?) + (t.lon - ?) * (t.lon - ?) * cos(radians(?)) * cos(radians(?))
                LIMIT 1
            """, [lat, lon, lat, lat, lon, lon, lat, lat])
            row = cur.fetchone()
            if row is None:
                return None
            d = dict(zip([c[0] for c in cur.description], row))
        finally:
            con.close()
        snap = haversine_km(lon, lat, d["lon"], d["lat"])
        if snap > FALLBACK_SNAP_KM:
            return None
        ring = json.loads(d["geojson"])["coordinates"][0]
        with self.lock:
            place = place_name(self.places.cursor(), d["lon"], d["lat"], d["state"])
        return {
            "tile_id": d["tile_id"], "snap_km": snap, "crs": d["crs"], "polygon": [[lo, la] for lo, la in ring],
            "png": bytes(d["png"]), "n_osm_features": None, "place": place,
            "features": {c: d[c] for c in STATS_COLS + DEMO_COLS},
            "demo_meta": {"n_tracts": d["n_tracts"], "tract_coverage": d["tract_coverage"]},
            "embeddings": {k: np.asarray(d[f"emb_{k}"], dtype=np.float32) for k in EMBEDDING_KINDS},
        }

    # -- nearest neighbours ------------------------------------------------------------------------
    def knn(self, query: dict, kind: str, lon: float, lat: float, k: int) -> list[dict]:
        if kind not in EMBEDDING_KINDS:
            raise ValueError(f"unknown embedding kind {kind!r}")
        vec = query["embeddings"][kind]
        con = self.cursor()
        try:
            cur = con.execute(f"""
                SELECT e.tile_id, t.state, t.lon, t.lat,
                       array_cosine_similarity(e.emb_{kind}, ?::FLOAT[{self.dim}]) AS sim,
                       ST_AsGeoJSON(t.geom_wgs84) AS geojson,
                       {', '.join(f's.{c}' for c in STATS_COLS)}, {', '.join(f'd.{c}' for c in DEMO_COLS)}
                FROM tile_embeddings e
                JOIN tiles t ON t.tile_id = e.tile_id
                JOIN tile_stats s ON s.tile_id = e.tile_id
                JOIN tile_demographics d ON d.tile_id = e.tile_id
                WHERE 2 * 6371 * asin(sqrt(pow(sin(radians(t.lat - ?) / 2), 2)
                      + cos(radians(?)) * cos(radians(t.lat)) * pow(sin(radians(t.lon - ?) / 2), 2))) > ?
                ORDER BY sim DESC LIMIT {CANDIDATES}
            """, [vec.astype(np.float32).tolist(), lat, lat, lon, EXCLUDE_KM])
            cols = [c[0] for c in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            con.close()
        out = []
        pcur = self.places.cursor()
        for r in rows:
            if any(haversine_km(r["lon"], r["lat"], o["lon"], o["lat"]) < MIN_SPACING_KM for o in out):
                continue
            feats = {c: r[c] for c in STATS_COLS + DEMO_COLS}
            out.append({"rank": len(out) + 1, "tile_id": r["tile_id"], "state": state_label(r["state"]),
                        "place": place_name(pcur, r["lon"], r["lat"], r["state"]),
                        "lon": r["lon"], "lat": r["lat"], "similarity": round(float(r["sim"]), 4),
                        "distance_km": round(haversine_km(r["lon"], r["lat"], lon, lat)),
                        "features": self.compare(query["features"], feats),
                        "geometry": json.loads(r["geojson"])})
            if len(out) >= k:
                break
        return out

    def tile_png(self, tile_id: str) -> bytes | None:
        con = self.cursor()
        try:
            row = con.execute("SELECT png FROM tile_raster WHERE tile_id = ?", [tile_id]).fetchone()
        finally:
            con.close()
        return preview_rgb(bytes(row[0])) if row else None


# ---------------------------------------------------------------------------------------------------
# Web front end
# ---------------------------------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SimilarityBlock</title>
<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css">
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/proj4js/2.11.0/proj4.js"></script>
<style>
  :root { --panel: 420px; --ink: #1b1b1b; --muted: #6b6b6b; --line: #e6e6e6; --accent: #1f6feb; --bg: #fafafa;
          --close: #e3f5e8; --close-ink: #136c2e; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink); }
  #app { display: grid; grid-template-columns: var(--panel) 1fr; height: 100vh; }
  #panel { border-right: 1px solid var(--line); display: flex; flex-direction: column; min-height: 0; background: #fff; }
  #map { position: relative; }
  #crosshair { position: absolute; left: 50%; top: 50%; width: 34px; height: 34px; margin: -17px 0 0 -17px;
    pointer-events: none; z-index: 5; }
  #crosshair:before, #crosshair:after { content: ""; position: absolute; background: #d00; box-shadow: 0 0 0 1px #fff; }
  #crosshair:before { left: 16px; top: 0; width: 2px; height: 34px; }
  #crosshair:after { top: 16px; left: 0; height: 2px; width: 34px; }
  #controls { padding: 16px 18px 12px; border-bottom: 1px solid var(--line); }
  h1 { font-size: 20px; margin: 0 0 2px; letter-spacing: -0.01em; }
  .sub { color: var(--muted); font-size: 12px; margin-bottom: 12px; }
  .row { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
  label { font-size: 12px; color: var(--muted); }
  select, input { font: inherit; padding: 5px 7px; border: 1px solid var(--line); border-radius: 6px; background: #fff; }
  select { flex: 1; }
  button.primary { font: inherit; font-weight: 600; width: 100%; padding: 10px; border: 0; border-radius: 8px;
    background: var(--accent); color: #fff; cursor: pointer; }
  button.primary:disabled { background: #9ab7e6; cursor: wait; }
  #status { font-size: 12px; color: var(--muted); min-height: 16px; margin-top: 8px; }
  #results { overflow-y: auto; flex: 1; background: var(--bg); }
  .card { background: #fff; border-bottom: 1px solid var(--line); padding: 12px 18px; }
  .card.query { border-left: 4px solid #d00; }
  .card .head { display: flex; gap: 12px; cursor: pointer; }
  .card .head:hover .title { color: var(--accent); }
  .thumb { width: 96px; height: 96px; image-rendering: pixelated; border-radius: 6px; background: #000; flex: none;
    cursor: zoom-in; transition: width .15s, height .15s; }
  .thumb.big { width: 100%; height: auto; aspect-ratio: 1; cursor: zoom-out; }
  .card.expanded .head { flex-direction: column; }
  .title { font-weight: 600; font-size: 15px; }
  .title .sim { float: right; color: var(--accent); font-variant-numeric: tabular-nums; font-size: 13px; }
  .kv { font-size: 12px; color: var(--muted); line-height: 1.5; }
  .kv b { color: var(--ink); font-weight: 600; }
  .more { font: inherit; font-size: 12px; color: var(--accent); background: none; border: 0; padding: 6px 0 0; cursor: pointer; }
  .details { display: none; margin-top: 8px; }
  .card.open .details { display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { text-align: left; color: var(--muted); font-weight: 500; padding: 6px 4px 2px; border-bottom: 1px solid var(--line); }
  th.grp { padding-top: 10px; color: var(--ink); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
  td { padding: 3px 4px; border-bottom: 1px solid #f1f1f1; font-variant-numeric: tabular-nums; }
  td.num { text-align: right; white-space: nowrap; }
  tr.close td { background: var(--close); color: var(--close-ink); }
  tr.close td:first-child::after { content: " ✓"; }
  .legend { font-size: 11px; color: var(--muted); margin-top: 6px; }
  .legend span { background: var(--close); color: var(--close-ink); padding: 1px 5px; border-radius: 3px; }
  .empty { padding: 24px 18px; color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<div id="app">
  <div id="panel">
    <div id="controls">
      <h1>SimilarityBlock</h1>
      <div class="sub">Pan the map so the dashed square covers a neighborhood, then find the most similar
        2 &times; 2 km tiles elsewhere in the United States (anything within __EXCLUDE__ km is excluded).</div>
      <div class="row">
        <label for="kind">Embedding</label>
        <select id="kind">
          <option value="joint">Joint (raster + stats + demographics)</option>
          <option value="built">Built environment (raster + stats)</option>
          <option value="raster">Raster only</option>
          <option value="stats">Urban stats only</option>
          <option value="demo">Demographics only</option>
        </select>
        <label for="k">k</label>
        <input id="k" type="number" min="1" max="50" value="10" style="width:58px">
      </div>
      <button class="primary" id="search">Search this tile</button>
      <div id="status"></div>
    </div>
    <div id="results"><div class="empty">No search yet.</div></div>
  </div>
  <div id="map"><div id="crosshair"></div></div>
</div>
<script>
const PROJ = __PROJ__;                 // exact CRS definitions pyproj uses on the server
const TILE_M = __TILE_M__;
const FEATURES = __FEATURES__;         // [column, label, format, group]
const $ = id => document.getElementById(id);

function pickCrs(lon, lat) {           // same rule as the server
  if (lat > 50 && lon < -129) return '__CRS_AK__';
  if (lat < 23 && lon < -150) return '__CRS_HI__';
  if (lat < 19.5 && lon > -68.5) return '__CRS_PR__';
  return '__CRS_DEFAULT__';
}
function tilePolygon(lon, lat) {       // the 2 km square in the equal-area CRS, back in lon/lat
  const def = PROJ[pickCrs(lon, lat)], h = TILE_M / 2;
  const [x, y] = proj4(def, [lon, lat]);
  const ring = [[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]].map(p => proj4(def, 'WGS84', p));
  ring.push(ring[0]);
  return { type: 'Feature', geometry: { type: 'Polygon', coordinates: [ring] } };
}
const EMPTY = { type: 'FeatureCollection', features: [] };
const map = new maplibregl.Map({ container: 'map', style: 'https://tiles.openfreemap.org/styles/liberty',
  center: [-98.35, 39.5], zoom: 3.4 });
map.addControl(new maplibregl.NavigationControl(), 'top-right');
map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-right');
map.on('load', () => {
  for (const [id, color, dash] of [['preview', '#d00', [2, 2]], ['query', '#d00', null], ['result', '#1f6feb', null]]) {
    map.addSource(id, { type: 'geojson', data: EMPTY });
    const paint = { 'line-color': color, 'line-width': 2 };
    if (dash) paint['line-dasharray'] = dash;
    map.addLayer({ id, type: 'line', source: id, paint });
  }
  updatePreview();
});
function updatePreview() {
  if (!map.getSource('preview')) return;
  const c = map.getCenter();
  map.getSource('preview').setData(tilePolygon(c.lng, c.lat));
}
map.on('move', updatePreview);

const fmt = (v, kind) => {
  if (v == null) return '–';
  switch (kind) {
    case 'pct': return (100 * v).toFixed(v < 0.1 ? 1 : 0) + '%';
    case 'usd': return '$' + Math.round(v).toLocaleString();
    case 'km':  return v.toFixed(1) + ' km';
    case 'm2':  return Math.round(v).toLocaleString() + ' m²';
    case 'ha':  return (v / 1e4).toFixed(1) + ' ha';
    default:    return Math.round(v).toLocaleString();
  }
};
const get = (f, c) => f[c] && typeof f[c] === 'object' ? f[c].value : f[c];

function detailsTable(features, withQuery) {
  let html = '<table>';
  let group = null;
  for (const [col, label, kind, grp] of FEATURES) {
    if (grp !== group) {
      group = grp;
      html += `<tr><th class="grp">${grp}</th><th class="grp"></th>${withQuery ? '<th class="grp"></th>' : ''}</tr>` +
              `<tr><th>Statistic</th><th style="text-align:right">${withQuery ? 'This tile' : 'Value'}</th>${withQuery ? '<th style="text-align:right">Query</th>' : ''}</tr>`;
    }
    const f = features[col];
    const close = withQuery && f && f.close;
    html += `<tr class="${close ? 'close' : ''}"><td>${label}</td><td class="num">${fmt(get(features, col), kind)}</td>` +
            (withQuery ? `<td class="num">${fmt(f ? f.query : null, kind)}</td>` : '') + '</tr>';
  }
  return html + '</table>' + (withQuery ? '<div class="legend"><span>highlighted</span> = within 0.25 standard deviations of the query tile</div>' : '');
}

function card({ cls, img, title, sim, lines, features, withQuery, onGo }) {
  const div = document.createElement('div'); div.className = 'card ' + cls;
  div.innerHTML = `<div class="head"><img class="thumb" src="${img}" loading="lazy" alt="">
      <div style="flex:1;min-width:0"><div class="title">${title}${sim != null ? `<span class="sim">${sim.toFixed(3)}</span>` : ''}</div>
      <div class="kv">${lines}</div></div></div>
    <button class="more">Show all statistics ▾</button><div class="details">${detailsTable(features, withQuery)}</div>`;
  const thumb = div.querySelector('.thumb');
  thumb.onclick = e => { e.stopPropagation(); thumb.classList.toggle('big'); div.classList.toggle('expanded'); };
  div.querySelector('.head').onclick = onGo;
  const more = div.querySelector('.more');
  more.onclick = () => { div.classList.toggle('open'); more.textContent = div.classList.contains('open') ? 'Hide statistics ▴' : 'Show all statistics ▾'; };
  return div;
}

function summary(f) {
  const g = c => get(f, c);
  return `buildings <b>${fmt(g('n_buildings'))}</b> · intersections <b>${fmt(g('n_intersections'))}</b> · streets <b>${fmt(g('road_km'), 'km')}</b><br>` +
         `pop/km² <b>${fmt(g('pop_per_km2'))}</b> · income <b>${fmt(g('median_hh_income'), 'usd')}</b> · transit <b>${fmt(g('pct_commute_transit'), 'pct')}</b>`;
}

async function search() {
  const c = map.getCenter();
  const btn = $('search'); btn.disabled = true;
  $('status').textContent = 'Reading OSM features, rasterising and embedding the tile…';
  try {
    const r = await fetch('/api/search', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lon: c.lng, lat: c.lat, kind: $('kind').value, k: +$('k').value }) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    render(data);
    $('status').textContent = `${data.results.length} results in ${data.seconds}s · ` +
      (data.query.n_osm_features == null ? data.query.source : `${data.query.n_osm_features.toLocaleString()} OSM features in the tile`);
  } catch (e) {
    $('status').textContent = 'Error: ' + e.message;
  } finally { btn.disabled = false; }
}

function render(data) {
  const q = data.query, el = $('results'); el.innerHTML = '';
  const ring = q.polygon.slice(); ring.push(ring[0]);
  map.getSource('query').setData({ type: 'Feature', geometry: { type: 'Polygon', coordinates: [ring] } });
  map.getSource('result').setData(EMPTY);
  const warn = q.demo_meta.n_tracts ? '' : '<br><span style="color:#b00">no census tract here: demographics imputed</span>';
  el.appendChild(card({ cls: 'query', img: 'data:image/png;base64,' + q.png, title: 'Query · ' + q.place, sim: null,
    lines: `${q.lat.toFixed(4)}, ${q.lon.toFixed(4)}<br>` + summary(q.features) + warn, features: q.features, withQuery: false,
    onGo: () => map.flyTo({ center: [q.lon, q.lat], zoom: 14 }) }));
  if (!data.results.length) { el.insertAdjacentHTML('beforeend', '<div class="empty">No neighbours found.</div>'); return; }
  for (const r of data.results) {
    el.appendChild(card({ cls: 'result', img: `/api/tile/${r.tile_id}.png`, title: `#${r.rank} ${r.place}`, sim: r.similarity,
      lines: `${r.lat.toFixed(4)}, ${r.lon.toFixed(4)} · ${r.distance_km.toLocaleString()} km away<br>` + summary(r.features),
      features: r.features, withQuery: true,
      onGo: () => { map.flyTo({ center: [r.lon, r.lat], zoom: 14 }); map.getSource('result').setData({ type: 'Feature', geometry: r.geometry }); } }));
  }
}
$('search').onclick = search;
</script>
</body>
</html>
"""


def make_handler(svc: Service):
    import warnings
    with warnings.catch_warnings():         # pyproj warns about lossy PROJ strings; these Albers/LCC ones round-trip exactly
        warnings.simplefilter("ignore")
        proj = {code: CRS(code).to_proj4().replace(" +type=crs", "") for code in ALL_CRS}
    page = (PAGE.replace("__EXCLUDE__", str(int(EXCLUDE_KM))).replace("__TILE_M__", str(TILE_M))
            .replace("__PROJ__", json.dumps(proj)).replace("__FEATURES__", json.dumps(FEATURE_LABELS))
            .replace("__CRS_AK__", build_db.REGION_CRS["alaska"]).replace("__CRS_HI__", build_db.REGION_CRS["hawaii"])
            .replace("__CRS_PR__", build_db.REGION_CRS["puerto-rico"]).replace("__CRS_DEFAULT__", build_db.DEFAULT_CRS)
            ).encode()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=3600" if ctype.startswith("image") else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if path.startswith("/api/tile/") and path.endswith(".png"):
                png = svc.tile_png(path[len("/api/tile/"):-4])
                return self._send(200, png, "image/png") if png else self._json(404, {"error": "no such tile"})
            if path == "/api/info":
                return self._json(200, {"tiles": svc.n_tiles, "dim": svc.dim, "kinds": EMBEDDING_KINDS,
                                        "exclude_km": EXCLUDE_KM, "min_spacing_km": MIN_SPACING_KM, "source": svc.source})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/search":
                return self._json(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or b"{}"))
                lon, lat = float(body["lon"]), float(body["lat"])
                kind = body.get("kind", "joint")
                k = max(1, min(50, int(body.get("k", 10))))
                t0 = time.time()
                q = svc.embed_location(lon, lat)
                results = svc.knn(q, kind, lon, lat, k)
                self._json(200, {
                    "query": {"lon": lon, "lat": lat, "crs": q["crs"], "polygon": q["polygon"], "place": q["place"],
                              "png": base64.b64encode(preview_rgb(q["png"])).decode(), "features": q["features"],
                              "demo_meta": q["demo_meta"], "n_osm_features": q["n_osm_features"], "source": q["source"]},
                    "kind": kind, "results": results, "seconds": round(time.time() - t0, 1),
                })
            except Exception as e:                                   # surfaced in the panel's status line
                traceback.print_exc()
                self._json(500, {"error": f"{e.__class__.__name__}: {e}"})

        def log_message(self, fmt, *args):
            if "/api/tile/" not in (args[0] if args else ""):
                super().log_message(fmt, *args)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="SimilarityBlock demo site")
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--source", choices=["pbf", "overpass"], default="pbf",
                    help="pbf = local caches built from the Geofabrik extracts in data/osm, merged file first, "
                         "per-state files second, Overpass last (default); overpass = live Overpass API only")
    ap.add_argument("--build-features", default=None, metavar="STATES",
                    help="pre-build the per-state feature caches ('all' or comma-separated slugs) and exit")
    ap.add_argument("--merge-features", action="store_true",
                    help="combine the per-state feature caches into data/osm-features/us.duckdb (building any "
                         "that are missing) and exit; combine with --build-features to limit the states")
    ap.add_argument("--build-places", action="store_true", help="(re)build the OSM place-name index and exit")
    args = ap.parse_args()
    if args.build_features or args.merge_features:
        slugs = None
        if args.build_features:
            slugs = list(build_db.STATES) if args.build_features == "all" else [s.strip() for s in args.build_features.split(",")]
            for slug in slugs:
                ensure_features(slug)
        if args.merge_features:
            merge_features(slugs)
        return
    if args.build_places:
        ensure_places(force=True)
        return
    print("loading model and database ...", flush=True)
    svc = Service(args.db, args.model, args.source)
    cache = (f"{NATIONAL_DB.name} ({len(svc.merged_states)} states merged) + per-state caches" if svc.national is not None
             else "per-state caches only (run --merge-features for a nationwide file)") if svc.source != "overpass" else "Overpass only"
    print(f"{svc.n_tiles:,} tiles, {svc.dim}-d embeddings, device {svc.device}, OSM source: {cache}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(svc))
    print(f"SimilarityBlock demo at http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
