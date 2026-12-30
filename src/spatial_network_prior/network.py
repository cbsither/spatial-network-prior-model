"""Geographic units and spatial networks.

* :func:`load_geographic_units` reads the Natural Earth admin-0 layer and
  splits France's overseas departments into units of their own.
* :func:`representative_points` gives each unit one location that is
  guaranteed to fall inside its polygon.
* :func:`geodesic_distance_matrix` computes great-circle (haversine) distances.
* :func:`build_adjacency_network` and :func:`build_network_distance_matrix`
  build the shared-border graph and the border-crossing distances.

Antimeridian note: Natural Earth splits polygons at ±180°, so a representative
point always lies inside one of a unit's polygon parts.  The haversine formula
is periodic in longitude, so a pair straddling ±180° gets its true distance.
The previous pipeline averaged longitudes (planar centroids).  That placed
Kiribati at 51.5°W, in the Atlantic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

EARTH_RADIUS_KM = 6371.0

#: French overseas departments that Natural Earth's countries layer stores
#: inside the France multipolygon.  Format: name -> (ISO_A3, CONTINENT,
#: REGION_UN, SUBREGION, (min_lon, min_lat, max_lon, max_lat)).  A polygon part
#: belongs to a department when the part's representative point is inside its box.
OVERSEAS_DEPARTMENTS: dict[str, tuple[str, str, str, str, tuple[float, float, float, float]]] = {
    "French Guiana": ("GUF", "South America", "Americas", "South America", (-55.0, 1.5, -51.0, 6.5)),
    "Guadeloupe": ("GLP", "North America", "Americas", "Caribbean", (-62.0, 15.7, -60.9, 16.6)),
    "Martinique": ("MTQ", "North America", "Americas", "Caribbean", (-61.5, 14.3, -60.7, 15.0)),
    "Réunion": ("REU", "Seven seas (open ocean)", "Africa", "Eastern Africa", (55.0, -21.6, 56.0, -20.7)),
    "Mayotte": ("MYT", "Africa", "Africa", "Eastern Africa", (44.9, -13.1, 45.4, -12.5)),
}
#: Every remaining France part must fall inside this box (metropole + Corsica).
METROPOLITAN_FRANCE_BBOX = (-6.0, 41.0, 10.0, 51.5)


def _in_bbox(x: float, y: float, bbox: tuple[float, float, float, float]) -> bool:
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


def split_overseas_departments(gdf, name_col: str = "NAME", parent: str = "France"):
    """Split France's overseas departments out of its multipolygon.

    Returns a new GeoDataFrame.  The *parent* row keeps metropolitan France
    (with Corsica), and one row is appended per department in
    :data:`OVERSEAS_DEPARTMENTS`.  The appended rows copy the parent's
    attributes, except for name, ISO code and region fields.  A
    ``UNIT_SOURCE`` column records which rows were split.
    """
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import MultiPolygon
    from shapely.ops import unary_union

    gdf = gdf.copy()
    if "UNIT_SOURCE" not in gdf.columns:
        gdf["UNIT_SOURCE"] = "natural_earth"
    rows = gdf.index[gdf[name_col] == parent]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one {parent!r} row, found {len(rows)}")
    idx = rows[0]
    geom = gdf.at[idx, "geometry"]
    parts = list(getattr(geom, "geoms", [geom]))

    assigned: dict[str, list] = {name: [] for name in OVERSEAS_DEPARTMENTS}
    remaining = []
    for part in parts:
        pt = part.representative_point()
        for name, (*_, bbox) in OVERSEAS_DEPARTMENTS.items():
            if _in_bbox(pt.x, pt.y, bbox):
                assigned[name].append(part)
                break
        else:
            if not _in_bbox(pt.x, pt.y, METROPOLITAN_FRANCE_BBOX):
                raise ValueError(f"Unassigned {parent} part at ({pt.y:.2f}, {pt.x:.2f})")
            remaining.append(part)

    empty = [name for name, ps in assigned.items() if not ps]
    if empty:
        raise ValueError(f"No polygon parts found for {empty}")

    gdf.at[idx, "geometry"] = MultiPolygon(remaining) if len(remaining) > 1 else remaining[0]
    new_rows = []
    for name, (iso, continent, region, subregion, _) in OVERSEAS_DEPARTMENTS.items():
        row = gdf.loc[idx].copy()
        row[name_col] = name
        for col, value in (
            ("NAME_LONG", name), ("NAME_EN", name), ("ISO_A3", iso), ("ADM0_A3", iso),
            ("CONTINENT", continent), ("REGION_UN", region), ("SUBREGION", subregion),
            ("UNIT_SOURCE", f"split_from:{parent}"),
        ):
            if col in row.index:
                row[col] = value
        row["geometry"] = unary_union(assigned[name])
        new_rows.append(row)
    out = pd.concat([gdf, gpd.GeoDataFrame(new_rows, crs=gdf.crs)], ignore_index=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=gdf.crs)


def load_geographic_units(
    shapefile: str | Path,
    name_col: str = "NAME",
    *,
    split_overseas: bool = True,
):
    """Read the Natural Earth admin-0 shapefile as geographic units.

    Parameters
    ----------
    shapefile : path-like
        ``ne_10m_admin_0_countries.shp``.
    name_col : str
        Column holding unit names; it must be unique.
    split_overseas : bool
        Split France's overseas departments into their own units
        (see :func:`split_overseas_departments`).

    Returns
    -------
    geopandas.GeoDataFrame
        One row per unit, in shapefile order, with split units appended.
    """
    import geopandas as gpd

    gdf = gpd.read_file(shapefile)
    if gdf[name_col].duplicated().any():
        raise ValueError(f"Duplicate names in {name_col!r}")
    gdf["UNIT_SOURCE"] = "natural_earth"
    if split_overseas:
        gdf = split_overseas_departments(gdf, name_col=name_col)
    return gdf.reset_index(drop=True)


EQUAL_AREA_CRS = "ESRI:54009"  # Mollweide, used only to rank polygon parts by area


def representative_points(gdf) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude of one interior point per unit.

    The point is the GEOS representative point (``InteriorPointArea``) of the
    unit's largest polygon part, ranked by area in an equal-area projection.
    It always lies inside the unit, unlike the planar centroid.  Applied to a
    whole multipolygon, ``InteriorPointArea`` picks the part with the widest
    horizontal interior section.  That can be a peripheral island group: for
    example Svalbard for Norway, Aldabra for the Seychelles, or Hokkaido for
    Japan.  Restricting it to the largest part places the point on the main
    landmass.
    """
    lat = np.empty(len(gdf))
    lon = np.empty(len(gdf))
    projected = gdf.geometry.to_crs(EQUAL_AREA_CRS)
    for k, (geom, geom_ea) in enumerate(zip(gdf.geometry, projected)):
        parts = list(getattr(geom, "geoms", [geom]))
        if len(parts) > 1:
            areas = [p.area for p in getattr(geom_ea, "geoms", [geom_ea])]
            geom = parts[int(np.argmax(areas))]
        pt = geom.representative_point()
        lat[k], lon[k] = pt.y, pt.x
    return lat, lon


def haversine_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between points given in decimal degrees.

    Accepts scalars or broadcastable arrays.  Longitude differences wrap
    correctly across the antimeridian.
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def geodesic_distance_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Symmetric matrix of haversine distances (km) with a zero diagonal."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    d = haversine_distance(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    upper = np.triu(d, k=1)
    return upper + upper.T


def build_adjacency_network(gdf, name_col: str = "NAME"):
    """Shared-border network between units.

    Two units are adjacent when their polygons touch: they share boundary
    points but their interiors do not overlap.  For the Natural Earth 10m
    layer no pair of polygons intersects without touching, so ``touches``
    finds every shared border.

    Returns
    -------
    G : networkx.Graph
        Nodes are unit names with ``latitude``, ``longitude`` (representative
        point), ``continent``, ``region`` and ``iso_a3`` attributes.
    adj_matrix : numpy.ndarray
        Binary adjacency matrix in *gdf* row order.
    """
    import networkx as nx

    names = gdf[name_col].tolist()
    geoms = gdf.geometry.to_numpy()
    n = len(names)
    adj = np.zeros((n, n), dtype=int)
    sindex = gdf.sindex
    for i in range(n):
        for j in sindex.query(geoms[i], predicate="touches"):
            if j != i:
                adj[i, j] = adj[j, i] = 1

    lat, lon = representative_points(gdf)
    G = nx.Graph()
    for i, name in enumerate(names):
        row = gdf.iloc[i]
        G.add_node(
            name,
            latitude=float(lat[i]),
            longitude=float(lon[i]),
            continent=str(row.get("CONTINENT", "Unknown")),
            region=str(row.get("REGION_UN", "Unknown")),
            iso_a3=str(row.get("ISO_A3", "N/A")),
        )
    ii, jj = np.nonzero(np.triu(adj, k=1))
    G.add_edges_from((names[i], names[j]) for i, j in zip(ii, jj))
    return G, adj


def build_network_distance_matrix(G, node_list: list[str]) -> np.ndarray:
    """Shortest-path length (number of borders crossed); ``inf`` if disconnected."""
    import networkx as nx

    n = len(node_list)
    dist = np.full((n, n), np.inf)
    np.fill_diagonal(dist, 0)
    pos = {name: k for k, name in enumerate(node_list)}
    for i, source in enumerate(node_list):
        if source in G:
            for target, length in nx.single_source_shortest_path_length(G, source).items():
                j = pos.get(target)
                if j is not None:
                    dist[i, j] = length
    return dist


def build_geographic_matrices(gdf, name_col: str = "NAME") -> dict:
    """All geographic inputs for the model, in *gdf* row order.

    Returns a dict with ``names``, ``latitude``, ``longitude``, ``adjacency``,
    ``geo_dist`` (km), ``network_dist`` (borders) and ``graph``.
    """
    names = gdf[name_col].tolist()
    lat, lon = representative_points(gdf)
    G, adj = build_adjacency_network(gdf, name_col=name_col)
    return {
        "names": names,
        "latitude": lat,
        "longitude": lon,
        "adjacency": adj,
        "geo_dist": geodesic_distance_matrix(lat, lon),
        "network_dist": build_network_distance_matrix(G, names),
        "graph": G,
    }
