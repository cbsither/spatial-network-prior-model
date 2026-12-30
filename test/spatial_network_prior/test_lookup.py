import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "cache/v2"


@pytest.fixture(scope="module")
def lookup():
    if not (CACHE_DIR / "index.json").exists():
        pytest.skip("cache/v2 has not been generated")
    from spatial_network_prior import SpatialPriorLookup

    return SpatialPriorLookup.from_cache(CACHE_DIR)


def test_priors_are_valid_distributions(lookup):
    eps = lookup.index.epsilon
    for country in ("Kenya", "Brazil", "United States of America", "Madagascar", "Kiribati"):
        p = lookup.get_prior(country)
        assert p["probabilities"].sum() == pytest.approx(1.0)
        assert p["probabilities"][p["in_checklist"]].sum() == pytest.approx(1 - eps)
        assert p["n_species_present"] == int(p["in_checklist"].sum())
        assert (p["probabilities"] > 0).all()
        assert np.allclose(p["alpha"], lookup.index.concentration * p["probabilities"])


def test_documented_example_counts(lookup):
    assert lookup.get_prior("Kenya")["n_species_present"] == 224


def test_epsilon_override(lookup):
    p = lookup.get_prior("Kenya", epsilon=0.2)
    assert p["probabilities"][p["in_checklist"]].sum() == pytest.approx(0.8)


def test_top_species_are_checklist_species_first(lookup):
    top = lookup.get_top_species("Brazil", n=10)
    assert top["In_Checklist"].all()


def test_lookup_path_imports_no_heavy_dependencies():
    if not (CACHE_DIR / "index.json").exists():
        pytest.skip("cache/v2 has not been generated")
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from spatial_network_prior import SpatialPriorLookup\n"
        "SpatialPriorLookup.from_cache(%r).get_prior('Kenya')\n"
        "heavy = [m for m in ('scipy', 'pygam', 'geopandas', 'networkx', 'shapely') if m in sys.modules]\n"
        "print(heavy)"
    ) % (str(ROOT / "src"), str(CACHE_DIR))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_index_records_validation(lookup):
    v = lookup.index.validation
    assert {"auc", "mean_log_score", "gain_vs_uniform"} <= set(v)
    json.dumps(v)
