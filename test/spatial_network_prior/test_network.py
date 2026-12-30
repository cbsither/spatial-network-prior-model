import numpy as np
import pytest

from spatial_network_prior.network import (
    METROPOLITAN_FRANCE_BBOX,
    OVERSEAS_DEPARTMENTS,
    build_adjacency_network,
    build_network_distance_matrix,
    geodesic_distance_matrix,
    haversine_distance,
    representative_points,
)


def test_haversine_wraps_across_antimeridian():
    d = haversine_distance(0.0, 179.5, 0.0, -179.5)
    assert d == pytest.approx(2 * np.pi * 6371.0 / 360.0, rel=1e-9)  # 1 degree of arc


def test_geodesic_matrix_is_symmetric_with_zero_diagonal():
    lat = np.array([0.0, 10.0, -45.0])
    lon = np.array([179.0, -179.0, 20.0])
    d = geodesic_distance_matrix(lat, lon)
    assert np.array_equal(d, d.T)
    assert np.all(np.diag(d) == 0)
    assert d[0, 1] == pytest.approx(haversine_distance(0.0, 179.0, 10.0, -179.0))


def test_overseas_departments_are_split_from_france(units):
    names = units["NAME"].tolist()
    for dept in OVERSEAS_DEPARTMENTS:
        assert dept in names
    minx, miny, maxx, maxy = units.loc[units["NAME"] == "France"].total_bounds
    bx = METROPOLITAN_FRANCE_BBOX
    assert bx[0] <= minx and maxx <= bx[2] and bx[1] <= miny and maxy <= bx[3]


def test_borders_follow_the_split(units):
    G, adj = build_adjacency_network(units)
    assert set(G["French Guiana"]) == {"Brazil", "Suriname"}
    assert "Brazil" not in G["France"]
    assert np.array_equal(adj, adj.T)


def test_representative_points_lie_inside_units(units):
    from shapely.geometry import Point

    lat, lon = representative_points(units)
    assert all(geom.covers(Point(x, y)) for geom, x, y in zip(units.geometry, lon, lat))
    k = units.index[units["NAME"] == "Kiribati"][0]
    assert lon[k] < -150 or lon[k] > 170, "Kiribati must be placed in the central Pacific"


@pytest.mark.parametrize(
    "unit, lat_range, lon_range",
    [
        ("Norway", (57, 72), (4, 32)),          # mainland, not Svalbard
        ("Japan", (33, 41.6), (130, 142)),      # Honshu, not Hokkaido
        ("Seychelles", (-5, -4), (55, 56)),     # Mahé, not Aldabra
        ("France", (42, 51.5), (-5, 8.5)),      # metropolitan France
    ],
)
def test_points_fall_on_the_main_landmass(units, unit, lat_range, lon_range):
    lat, lon = representative_points(units)
    k = units.index[units["NAME"] == unit][0]
    assert lat_range[0] <= lat[k] <= lat_range[1] and lon_range[0] <= lon[k] <= lon_range[1]


def test_network_distance_is_infinite_for_islands(units):
    G, _ = build_adjacency_network(units)
    nodes = ["Madagascar", "Kenya", "Tanzania"]
    d = build_network_distance_matrix(G, nodes)
    assert np.isinf(d[0, 1]) and d[1, 2] == 1
