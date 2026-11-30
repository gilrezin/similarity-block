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
#      square is laid around it.
#   2. Current OSM data for that square is fetched from the Overpass API (roads, buildings, parks,
#      POIs: the same tag filters as build-db.py) and way geometries are assembled from node lists.
#   3. The tile is rasterised with build-db's own rasterize_tile() (same 4 channels, same styling),
#      the urban stats are computed with the same definitions (centroid-in-tile buildings, degree>=3
#      street intersections, clipped street length, clipped park area), and demographics are
#      areal-weighted from the census tracts + ACS rows already stored in the database.
#   4. train.embed_tiles() turns raster + stats + demographics into the five unit vectors, and a
#      DuckDB cosine scan over tile_embeddings returns the nearest tiles, skipping anything within
#      EXCLUDE_KM of the query and spacing results MIN_SPACING_KM apart so the list shows distinct
#      places rather than one neighbourhood's overlapping tiles.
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
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon, box

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train  # noqa: E402  (load_model, embed_tiles, feature specs)

_spec = importlib.util.spec_from_file_location("build_db", HERE / "build-db.py")
build_db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_db)

DB_PATH = HERE / "data" / "similarity-block.duckdb"
MODEL_PATH = HERE / "models" / "similarity-block.pt"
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
EMBEDDING_KINDS = ("joint", "built", "raster", "stats", "demo")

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


# ---------------------------------------------------------------------------------------------------
# Step 2: OSM features for one tile, assembled the way build-db.py assembles them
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


def build_features(elements: list[dict], fwd: Transformer, bounds: tuple[float, float, float, float]):
    """Returns (feats for rasterize_tile, stats dict). Mirrors the SQL in build-db.extract_osm_features
    and build_tiles: closed ways -> polygons, degree>=3 street nodes -> intersections, etc."""
    nodes = {e["id"]: e for e in elements if e["type"] == "node"}
    ways = [e for e in elements if e["type"] == "way" and len(e.get("nodes", [])) >= 2]
    xy = {nid: fwd.transform(n["lon"], n["lat"]) for nid, n in nodes.items()}
    tile = box(*bounds)
    T2 = TILE_M * TILE_M

    def poi_key(tags):
        return next((k for k in build_db.POI_KEYS if k in tags), None)

    feats, buildings, parks, roads, pois = [], [], [], [], []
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
            line = LineString(coords)
            feats.append(("road", road_cls, shapely.to_wkb(line)))
            if road_cls in build_db.STREET_CLASSES:
                roads.append(line)
                ns = w["nodes"]
                for i, n in enumerate(ns):
                    degree[n] = degree.get(n, 0) + (1 if i in (0, len(ns) - 1) else 2)
        poly = shapely.make_valid(Polygon(coords)) if closed else None
        if is_building and poly is not None and not poly.is_empty:
            feats.append(("building", None, shapely.to_wkb(poly)))
            buildings.append(poly)
            if pk:
                pois.append(poly.centroid); feats.append(("poi", pk, shapely.to_wkb(poly.centroid)))
        elif is_park and poly is not None and not poly.is_empty:
            feats.append(("park", None, shapely.to_wkb(poly)))
            parks.append(poly)
        elif pk and road_cls is None and poly is not None and not poly.is_empty:
            pois.append(poly.centroid); feats.append(("poi", pk, shapely.to_wkb(poly.centroid)))
    for nid, n in nodes.items():
        tags = n.get("tags", {})
        pk = poi_key(tags)
        if pk and tags.get("leisure") != "park":
            p = Point(xy[nid]); pois.append(p); feats.append(("poi", pk, shapely.to_wkb(p)))
    intersections = [Point(xy[n]) for n, d in degree.items() if d >= 3 and n in xy]

    in_tile = [b for b in buildings if tile.contains(b.centroid)]
    b_area = float(sum(b.area for b in in_tile))
    road_m = float(sum(r.intersection(tile).length for r in roads))
    park_m2 = float(sum(p.intersection(tile).area for p in parks))
    stats = {
        "n_buildings": len(in_tile), "building_area_m2": b_area, "building_coverage": b_area / T2,
        "mean_building_area_m2": (b_area / len(in_tile)) if in_tile else None,
        "n_intersections": sum(tile.contains(p) for p in intersections),
        "road_km": road_m / 1000.0, "n_pois": sum(tile.contains(p) for p in pois),
        "park_area_m2": park_m2, "park_coverage": park_m2 / T2,
    }
    return feats, stats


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
    def __init__(self, db: Path, model_path: Path):
        self.con = duckdb.connect(str(db), read_only=True)
        self.con.execute("LOAD spatial")
        try:
            self.con.execute("SET geometry_always_xy = true")
        except duckdb.Error:
            pass
        self.dim = int(self.con.execute("SELECT dim FROM embedding_runs ORDER BY trained_at DESC LIMIT 1").fetchone()[0])
        self.n_tiles = self.con.execute("SELECT count(*) FROM tile_embeddings").fetchone()[0]
        self.model, self.stats_sc, self.demo_sc, self.device = train.load_model(model_path)
        self.lock = threading.Lock()

    def cursor(self):
        return self.con.cursor()          # per-request connection: DuckDB connections are not thread-safe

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

        try:
            elements = fetch_osm(min(lats), min(lons), max(lats), max(lons))
        except RuntimeError as e:
            stored = self.nearest_stored(lon, lat)
            if stored is None:
                raise RuntimeError(f"{e}; and no precomputed tile within {FALLBACK_SNAP_KM} km to fall back on")
            stored["source"] = f"Overpass unavailable: used stored tile {stored['tile_id']} " \
                               f"({stored['snap_km']:.1f} km from the crosshair)"
            return stored
        feats, stats = build_features(elements, fwd, bounds)
        png = build_db.rasterize_tile(feats, *bounds)
        con = self.cursor()
        try:
            demo, demo_meta = demographics(con, crs, bounds, wkt)
        finally:
            con.close()
        with self.lock:
            emb = train.embed_tiles(self.model, self.stats_sc, self.demo_sc, self.device, [png], [stats], [demo])
        return {
            "crs": crs, "polygon": [[la, lo] for lo, la in corners], "png": png, "stats": stats,
            "demo": demo, "demo_meta": demo_meta, "n_osm_features": len(feats),
            "embeddings": {k: v[0] for k, v in emb.items()}, "source": "live OSM data, embedded now",
        }

    def nearest_stored(self, lon: float, lat: float) -> dict | None:
        """Fallback: the precomputed tile (raster, stats, demographics, embeddings) nearest the crosshair."""
        con = self.cursor()
        try:
            cur = con.execute(f"""
                SELECT t.tile_id, t.crs, t.lon, t.lat, ST_AsGeoJSON(t.geom_wgs84) AS geojson, r.png,
                       {', '.join(f'e.emb_{k}' for k in EMBEDDING_KINDS)},
                       s.n_buildings, s.building_area_m2, s.building_coverage, s.mean_building_area_m2,
                       s.n_intersections, s.road_km, s.n_pois, s.park_area_m2, s.park_coverage,
                       d.pop_per_km2, d.median_hh_income, d.pct_commute_transit, a.n_tracts, a.tract_coverage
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
        return {
            "tile_id": d["tile_id"], "snap_km": snap, "crs": d["crs"], "polygon": [[la, lo] for lo, la in ring],
            "png": bytes(d["png"]), "n_osm_features": None,
            "stats": {k: d[k] for k in ("n_buildings", "building_area_m2", "building_coverage", "mean_building_area_m2",
                                         "n_intersections", "road_km", "n_pois", "park_area_m2", "park_coverage")},
            "demo": {k: d[k] for k in ("pop_per_km2", "median_hh_income", "pct_commute_transit")},
            "demo_meta": {"n_tracts": d["n_tracts"], "tract_coverage": d["tract_coverage"]},
            "embeddings": {k: np.asarray(d[f"emb_{k}"], dtype=np.float32) for k in EMBEDDING_KINDS},
        }

    def knn(self, vec: np.ndarray, kind: str, lon: float, lat: float, k: int) -> list[dict]:
        if kind not in EMBEDDING_KINDS:
            raise ValueError(f"unknown embedding kind {kind!r}")
        con = self.cursor()
        try:
            rows = con.execute(f"""
                SELECT e.tile_id, t.state, t.lon, t.lat,
                       array_cosine_similarity(e.emb_{kind}, ?::FLOAT[{self.dim}]) AS sim,
                       s.n_buildings, s.intersections_per_km2, d.pop_per_km2, d.median_hh_income,
                       ST_AsGeoJSON(t.geom_wgs84) AS geojson
                FROM tile_embeddings e
                JOIN tiles t ON t.tile_id = e.tile_id
                JOIN tile_stats s ON s.tile_id = e.tile_id
                JOIN tile_demographics d ON d.tile_id = e.tile_id
                WHERE 2 * 6371 * asin(sqrt(pow(sin(radians(t.lat - ?) / 2), 2)
                      + cos(radians(?)) * cos(radians(t.lat)) * pow(sin(radians(t.lon - ?) / 2), 2))) > ?
                ORDER BY sim DESC LIMIT {CANDIDATES}
            """, [vec.astype(np.float32).tolist(), lat, lat, lon, EXCLUDE_KM]).fetchall()
        finally:
            con.close()
        out = []
        for tile_id, state, tlon, tlat, sim, nb, ipk, pop, inc, gj in rows:
            if any(haversine_km(tlon, tlat, o["lon"], o["lat"]) < MIN_SPACING_KM for o in out):
                continue
            out.append({"rank": len(out) + 1, "tile_id": tile_id, "state": state.replace("-", " ").title(),
                        "lon": tlon, "lat": tlat, "similarity": round(float(sim), 4),
                        "n_buildings": int(nb), "intersections_per_km2": round(float(ipk), 1),
                        "pop_per_km2": None if pop is None else round(float(pop)),
                        "median_hh_income": None if inc is None else round(float(inc)),
                        "distance_km": round(haversine_km(tlon, tlat, lon, lat)),
                        "geometry": json.loads(gj)})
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
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root { --panel: 380px; --ink: #1b1b1b; --muted: #6b6b6b; --line: #e3e3e3; --accent: #1f6feb; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.4 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color: var(--ink); }
  #app { display: grid; grid-template-columns: 1fr var(--panel); height: 100vh; }
  #map { position: relative; }
  #crosshair { position: absolute; left: 50%; top: 50%; width: 34px; height: 34px; margin: -17px 0 0 -17px;
    pointer-events: none; z-index: 800; }
  #crosshair:before, #crosshair:after { content: ""; position: absolute; background: #d00; }
  #crosshair:before { left: 16px; top: 0; width: 2px; height: 34px; }
  #crosshair:after { top: 16px; left: 0; height: 2px; width: 34px; }
  #tilebox { position: absolute; left: 50%; top: 50%; border: 1.5px dashed rgba(200,0,0,.7); pointer-events: none;
    z-index: 799; transform: translate(-50%, -50%); }
  #panel { border-left: 1px solid var(--line); display: flex; flex-direction: column; min-height: 0; }
  #controls { padding: 14px 16px; border-bottom: 1px solid var(--line); }
  h1 { font-size: 18px; margin: 0 0 2px; }
  .sub { color: var(--muted); font-size: 12px; margin-bottom: 10px; }
  .row { display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }
  label { font-size: 12px; color: var(--muted); }
  select, input { font: inherit; padding: 4px 6px; border: 1px solid var(--line); border-radius: 4px; }
  button { font: inherit; font-weight: 600; width: 100%; padding: 9px; border: 0; border-radius: 6px;
    background: var(--accent); color: #fff; cursor: pointer; }
  button:disabled { background: #9ab7e6; cursor: wait; }
  #status { font-size: 12px; color: var(--muted); min-height: 16px; margin-top: 8px; }
  #query { display: none; gap: 10px; padding: 12px 16px; border-bottom: 1px solid var(--line); }
  #query img, .result img { width: 96px; height: 96px; image-rendering: pixelated; border: 1px solid var(--line);
    background: #000; flex: none; }
  .kv { font-size: 12px; color: var(--muted); }
  .kv b { color: var(--ink); font-weight: 600; }
  #results { overflow-y: auto; flex: 1; }
  .result { display: flex; gap: 10px; padding: 10px 16px; border-bottom: 1px solid var(--line); cursor: pointer; }
  .result:hover { background: #f4f7fb; }
  .result .t { font-weight: 600; }
  .result .sim { float: right; color: var(--accent); font-variant-numeric: tabular-nums; }
  .empty { padding: 24px 16px; color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<div id="app">
  <div id="map"><div id="tilebox"></div><div id="crosshair"></div></div>
  <div id="panel">
    <div id="controls">
      <h1>SimilarityBlock</h1>
      <div class="sub">Pan the map so the crosshair sits on a neighbourhood, then search for the most similar
        2 &times; 2 km tiles elsewhere in the United States (within __EXCLUDE__ km is excluded).</div>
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
        <input id="k" type="number" min="1" max="50" value="10" style="width:56px">
      </div>
      <button id="search">Search this tile</button>
      <div id="status"></div>
    </div>
    <div id="query">
      <img id="qimg" alt="query tile raster">
      <div class="kv" id="qinfo"></div>
    </div>
    <div id="results"><div class="empty">No search yet.</div></div>
  </div>
</div>
<script>
const map = L.map('map', { zoomControl: true }).setView([39.5, -98.35], 4);
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19,
  attribution: '&copy; OpenStreetMap contributors' }).addTo(map);
let queryLayer = null, resultLayer = null;
const $ = id => document.getElementById(id);

function drawTilebox() {                              // 2 km square around the crosshair, in screen pixels
  const c = map.getCenter();
  const metersPerPx = 40075016.686 * Math.abs(Math.cos(c.lat * Math.PI / 180)) / Math.pow(2, map.getZoom() + 8);
  const px = __TILE_M__ / metersPerPx;
  const box = $('tilebox');
  box.style.width = box.style.height = px + 'px';
  box.style.display = px > 12 ? 'block' : 'none';
}
map.on('move zoom', drawTilebox); drawTilebox();

const fmt = (v, d = 0) => v == null ? '–' : Number(v).toLocaleString(undefined, { maximumFractionDigits: d });
const pct = v => v == null ? '–' : (100 * v).toFixed(0) + '%';

async function search() {
  const c = map.getCenter();
  const btn = $('search'); btn.disabled = true;
  $('status').textContent = 'Fetching OSM data, rasterising and embedding the tile…';
  try {
    const r = await fetch('/api/search', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lon: c.lng, lat: c.lat, kind: $('kind').value, k: +$('k').value }) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || r.statusText);
    showQuery(data); showResults(data);
    $('status').textContent = `${data.results.length} results in ${data.seconds}s · ` +
      (data.query.n_osm_features == null ? data.query.source : `${data.query.n_osm_features} OSM features in the tile`);
  } catch (e) {
    $('status').textContent = 'Error: ' + e.message;
  } finally { btn.disabled = false; }
}

function showQuery(data) {
  const q = data.query, s = q.stats, d = q.demo;
  $('qimg').src = 'data:image/png;base64,' + q.png;
  $('qinfo').innerHTML =
    `<b>Query tile</b> (${q.lat.toFixed(4)}, ${q.lon.toFixed(4)})<br>` +
    `buildings <b>${fmt(s.n_buildings)}</b> · intersections <b>${fmt(s.n_intersections)}</b> · streets <b>${fmt(s.road_km, 1)} km</b><br>` +
    `POIs <b>${fmt(s.n_pois)}</b> · parks <b>${pct(s.park_coverage)}</b> of tile<br>` +
    `pop/km² <b>${fmt(d.pop_per_km2)}</b> · income <b>$${fmt(d.median_hh_income)}</b> · transit <b>${pct(d.pct_commute_transit)}</b>` +
    (q.demo_meta.n_tracts ? '' : '<br><span style="color:#b00">no census tract here: demographics imputed</span>');
  $('query').style.display = 'flex';
  if (queryLayer) map.removeLayer(queryLayer);
  queryLayer = L.polygon(q.polygon, { color: '#d00', weight: 2, fill: false }).addTo(map);
}

function showResults(data) {
  const el = $('results'); el.innerHTML = '';
  if (resultLayer) map.removeLayer(resultLayer);
  resultLayer = L.layerGroup().addTo(map);
  if (!data.results.length) { el.innerHTML = '<div class="empty">No neighbours found.</div>'; return; }
  for (const r of data.results) {
    const div = document.createElement('div'); div.className = 'result';
    div.innerHTML = `<img src="/api/tile/${r.tile_id}.png" loading="lazy" alt="">
      <div style="flex:1"><div class="t">#${r.rank} ${r.state}<span class="sim">${r.similarity.toFixed(3)}</span></div>
      <div class="kv">${r.lat.toFixed(4)}, ${r.lon.toFixed(4)} · ${fmt(r.distance_km)} km away<br>
      buildings <b>${fmt(r.n_buildings)}</b> · intersections/km² <b>${fmt(r.intersections_per_km2)}</b><br>
      pop/km² <b>${fmt(r.pop_per_km2)}</b> · income <b>$${fmt(r.median_hh_income)}</b></div></div>`;
    div.onclick = () => {
      map.setView([r.lat, r.lon], 14);
      resultLayer.clearLayers();
      L.geoJSON(r.geometry, { style: { color: '#1f6feb', weight: 2, fill: false } }).addTo(resultLayer);
    };
    el.appendChild(div);
  }
}
$('search').onclick = search;
</script>
</body>
</html>
"""


def make_handler(svc: Service):
    page = PAGE.replace("__EXCLUDE__", str(int(EXCLUDE_KM))).replace("__TILE_M__", str(TILE_M)).encode()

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
                                        "exclude_km": EXCLUDE_KM, "min_spacing_km": MIN_SPACING_KM})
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
                results = svc.knn(q["embeddings"][kind], kind, lon, lat, k)
                self._json(200, {
                    "query": {"lon": lon, "lat": lat, "crs": q["crs"], "polygon": q["polygon"],
                              "png": base64.b64encode(preview_rgb(q["png"])).decode(), "stats": q["stats"],
                              "demo": q["demo"], "demo_meta": q["demo_meta"], "n_osm_features": q["n_osm_features"],
                              "source": q["source"]},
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
    args = ap.parse_args()
    print("loading model and database ...", flush=True)
    svc = Service(args.db, args.model)
    print(f"{svc.n_tiles:,} tiles, {svc.dim}-d embeddings, device {svc.device}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(svc))
    print(f"SimilarityBlock demo at http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
