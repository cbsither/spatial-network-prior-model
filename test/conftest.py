"""Shared fixtures.  Tests that need the repository's data skip if it is absent."""

import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPECIES_CSV = ROOT / "data/raw/mosq-spp/species_list.csv"
SHAPEFILE = ROOT / "data/raw/geographic-data/ne_10m_admin_0_countries/ne_10m_admin_0_countries.shp"
CACHE_DIR = ROOT / "cache/v2"


@pytest.fixture(scope="session")
def units():
    if not SHAPEFILE.exists():
        pytest.skip("Natural Earth shapefile not available")
    pytest.importorskip("geopandas")
    from spatial_network_prior.network import load_geographic_units

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_geographic_units(SHAPEFILE)


@pytest.fixture(scope="session")
def raw_species():
    if not SPECIES_CSV.exists():
        pytest.skip("Raw species CSV not available")
    from spatial_network_prior.harmonize import load_raw_species_table

    return load_raw_species_table(SPECIES_CSV)
