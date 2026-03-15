"""Geographic network construction: adjacency, haversine distance, shortest paths."""

from __future__ import annotations

import numpy as np


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points on Earth (km).

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float
        Latitude and longitude in decimal degrees.

    Returns
    -------
    float
        Distance in kilometres.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return c * 6371  # Earth radius in km


def build_adjacency_network(gdf, name_col: str = "NAME"):
    """Build a border-sharing network from a country GeoDataFrame.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Country polygons with a *name_col* column.
    name_col : str
        Column used for country labels.

    Returns
    -------
    G : networkx.Graph
        Undirected graph; edges = shared land borders.
    adj_matrix : numpy.ndarray
        Binary adjacency matrix aligned to *gdf* row order.
    """
    import networkx as nx

    gdf = gdf.copy()
    gdf["idx"] = range(len(gdf))

    edges, adjacency_list = [], []
    for idx, country in gdf.iterrows():
        neighbors = gdf[gdf.geometry.touches(country.geometry)]
        for nidx, neighbor in neighbors.iterrows():
            if idx < nidx:
                edges.append((country[name_col], neighbor[name_col]))
                adjacency_list.append((country["idx"], neighbor["idx"]))

    G = nx.Graph()
    G.add_nodes_from(gdf[name_col].tolist())
    G.add_edges_from(edges)

    # Compute centroids for node attributes
    centroids = gdf.geometry.representative_point()
    for i, row in gdf.iterrows():
        pt = centroids.loc[i]
        G.nodes[row[name_col]]["longitude"] = pt.x
        G.nodes[row[name_col]]["latitude"] = pt.y
        G.nodes[row[name_col]]["continent"] = row.get("CONTINENT", "Unknown")
        G.nodes[row[name_col]]["region"] = row.get("REGION_UN", "Unknown")
        G.nodes[row[name_col]]["iso_a3"] = row.get("ISO_A3", "N/A")

    n = len(gdf)
    adj_matrix = np.zeros((n, n), dtype=int)
    for i, j in adjacency_list:
        adj_matrix[i, j] = 1
        adj_matrix[j, i] = 1

    return G, adj_matrix


def build_network_distance_matrix(G, node_list: list[str]) -> np.ndarray:
    """Shortest-path-length matrix from a NetworkX graph.

    Parameters
    ----------
    G : networkx.Graph
        The border-sharing network.
    node_list : list[str]
        Ordered country names (defines row/col order).

    Returns
    -------
    numpy.ndarray
        Matrix of shortest path lengths (``inf`` if disconnected).
    """
    import networkx as nx

    n = len(node_list)
    dist = np.full((n, n), np.inf)
    np.fill_diagonal(dist, 0)

    for i, source in enumerate(node_list):
        if source in G:
            lengths = nx.single_source_shortest_path_length(G, source)
            for j, target in enumerate(node_list):
                if target in lengths:
                    dist[i, j] = lengths[target]

    return dist
