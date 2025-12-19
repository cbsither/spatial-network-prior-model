import geopandas as gpd
import networkx as nx

def build_border_graph(world: gpd.GeoDataFrame,
                       id_col: str = "iso_a3",
                       min_shared_border_len: float = 0.0):
    """
    min_shared_border_len: threshold in the units of the GeoDataFrame CRS.
    If your CRS is degrees (EPSG:4326), length is not meaningful; reproject first.
    """
    # Spatial index for efficiency
    sindex = world.sindex

    G = nx.Graph()
    for i, row in world.iterrows():
        a_id = row[id_col]
        geom_a = row.geometry
        G.add_node(a_id)

        # Candidate neighbors from bounding-box intersection
        candidate_idx = list(sindex.intersection(geom_a.bounds))
        for j in candidate_idx:
            if j <= i:
                continue
            b_id = world.iloc[j][id_col]
            geom_b = world.iloc[j].geometry

            # Compute shared boundary length (robust against “point-touch”)
            shared = geom_a.boundary.intersection(geom_b.boundary)
            shared_len = shared.length

            if shared_len > min_shared_border_len:
                G.add_edge(a_id, b_id, shared_border_len=shared_len)

    return G

# 1) Load a country polygon dataset into GeoPandas (Natural Earth / GADM / OSM export, etc.)
# world = gpd.read_file("path/to/countries.shp")

# 2) Reproject before using length thresholds (important)
# world = world.to_crs("EPSG:3857")  # quick-and-dirty meters; better: a local/equal-area CRS

# 3) Build graph
# G = build_border_graph(world, id_col="ISO_A3", min_shared_border_len=10_000)  # e.g., >10 km

from __future__ import annotations

from typing import Literal, Tuple, Optional
import geopandas as gpd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry


CenterMethod = Literal["representative_point", "centroid", "bbox_center"]


def country_center_lonlat(
    countries: gpd.GeoDataFrame,
    country_value: str,
    *,
    match_col: str = "NAME",
    method: CenterMethod = "representative_point",
    largest_part: bool = True,
    out_crs: str = "EPSG:4326",
) -> Tuple[float, float]:
    """
    Return (lon, lat) for a country's 'center' point.

    Parameters
    ----------
    countries:
        GeoDataFrame with country geometries.
    country_value:
        The value to match in `match_col` (e.g., "France" or "FRA").
    match_col:
        Column used to select the country row(s).
    method:
        - "representative_point": point guaranteed inside geometry (recommended for labels)
        - "centroid": geometric centroid (may be outside)
        - "bbox_center": center of bounding box (fast, crude)
    largest_part:
        If True and the geometry is MultiPolygon/GeometryCollection, uses the largest polygon
        by area (often avoids overseas territories dominating the result).
    out_crs:
        Output CRS for the returned coordinates; EPSG:4326 yields lon/lat.

    Returns
    -------
    (lon, lat)
    """
    if countries.crs is None:
        raise ValueError("Input GeoDataFrame must have a CRS set (countries.crs is None).")

    subset = countries[countries[match_col] == country_value]
    if subset.empty:
        raise KeyError(f"No rows found where {match_col} == {country_value!r}.")

    # Merge multiple rows (some datasets split countries into multiple polygons)
    geom: BaseGeometry = subset.geometry.unary_union

    # Put geometry into a GeoSeries so we can reproject cleanly
    g = gpd.GeoSeries([geom], crs=countries.crs)

    # Compute in a projected CRS if currently geographic (degrees)
    if g.crs.is_geographic:
        proj_crs = g.estimate_utm_crs()  # chooses a reasonable local CRS
        g_proj = g.to_crs(proj_crs)
    else:
        g_proj = g

    geom_proj = g_proj.iloc[0]

    # Optionally select largest polygon piece
    if largest_part and geom_proj.geom_type in ("MultiPolygon", "GeometryCollection"):
        polys = [p for p in getattr(geom_proj, "geoms", []) if p.geom_type == "Polygon"]
        if polys:
            geom_proj = max(polys, key=lambda p: p.area)

    # Compute the requested "center"
    if method == "representative_point":
        center_proj = geom_proj.representative_point()
    elif method == "centroid":
        center_proj = geom_proj.centroid
    elif method == "bbox_center":
        minx, miny, maxx, maxy = geom_proj.bounds
        center_proj = Point((minx + maxx) / 2.0, (miny + maxy) / 2.0)
    else:
        raise ValueError(f"Unknown method: {method!r}")

    # Convert the point back to lon/lat (or requested CRS)
    center_out = gpd.GeoSeries([center_proj], crs=g_proj.crs).to_crs(out_crs).iloc[0]
    return (float(center_out.x), float(center_out.y))



## Example usage
# countries = gpd.read_file("ne_110m_admin_0_countries.shp").to_crs("EPSG:4326")

lon, lat = country_center_lonlat(countries, "France", match_col="NAME", method="representative_point")
print(lon, lat)

lon, lat = country_center_lonlat(countries, "FRA", match_col="ISO_A3", method="centroid", largest_part=True)
print(lon, lat)
