## Spatial Network Model

### Overview

The primary goal of this analysis is to develop a spatial network model that leverages country-level biogeographic patterns to generate geographically-informed Bayesian priors for mosquito species identification. Using country-level distribution data for 3,604 mosquito species across 213 countries and territories, I construct three types of spatial networks (binary adjacency, geographic distance, and network distance) to quantify relationships between countries. Quadratic assignment procedure (QAP) analysis and generalized additive models show that species similarity follows a strongly non-linear distance-decay pattern. They also show that border-network connectivity and network distance explain variation in species composition beyond geographic distance alone. The resulting prior combines each country's species checklist with a geographically weighted distribution over species not yet recorded there. In held-out validation it makes unrecorded but present species about nine times more likely than a uniform guess. The prior can be integrated into Bayesian identification keys to improve species identification when collection location is known.

Detailed information about the analyses conducted here can be found in `writing/sections/METHODS.md` and results in `writing/sections/RESULTS.md` along with an introduction section. Changes made in the December 2026 revision, and their justifications, are documented in `CHANGELOG.md`.

### Data Acquisition

Mosquito species distribution data was compiled from the country distribution information part of the mosquito catalog hosted by the former Walter Reed Biosystematics Unit in August 2016. Raw data can be found in `data/raw/mosq-spp/species_list.csv`. Geographic boundary data were obtained from Natural Earth (1:10 million scale) (https://www.naturalearthdata.com/downloads/10m-cultural-vectors/) on December 14th, 2025.

### Repository Structure

- `data/raw/`: species catalogue export and Natural Earth shapefile.
- `data/clean/`: harmonised species table, mapping audit, and geographic matrices.
- `notebooks/`: the analysis, run in this order:
  1. `species-data-adjustment.ipynb`
  2. `network-construction.ipynb`
  3. `country-species-analysis.ipynb`
  4. `species-prediction.ipynb`
- `src/spatial_network_prior/`: the package. The notebooks call it, and it can retrain the model end to end.
- `test/`: unit and regression tests (`python -m pytest test`).
- `models/`: fitted model state (pickle).
- `cache/v2/`: production prior cache (Parquet + JSON).
- `writing/`: manuscript sections, figures and tables.

### Using the Package

Install with `pip install -e .`, or with `pip install -e ".[train]"` to retrain. The lookup needs only numpy, pandas, pydantic and pyarrow:

```python
from spatial_network_prior import SpatialPriorLookup

lookup = SpatialPriorLookup.from_cache("cache/v2")
prior = lookup.get_prior("Kenya")                   # Dirichlet alpha and probabilities over 3,604 species
lookup.get_prior("Kenya", epsilon=0.2)              # more mass on species not yet recorded there
lookup.get_top_species("Kenya", n=20)
```

`epsilon` is the prior probability that a specimen belongs to a species not on the country's checklist (default 0.05). The cache can be rebuilt from the raw data with `SpatialPriorTrainer().run()` followed by `export_cache("cache/v2")`.

### AI Disclosure

Claude Opus 4.5 and Claude Sonnet 4.5 were used within this repo for the following purposes:

1. Code generation from project design files.
2. Code debugging and troubleshooting.
3. Proof-reading and editing all written documents.

In December 2026, at the author's request, Claude Opus 5.5 audited the repository. It corrected data-processing errors in the country-name harmonisation and in the geographic coordinates. It also implemented the revised prior formulation, the held-out validation, the MRQAP analysis and the test suite, and updated the methods and results accordingly. These changes are documented in `CHANGELOG.md`.

All ideas, initial writings, project design, and implementation were conducted solely by the author.
