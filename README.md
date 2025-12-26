## Spatial Network Model

### Overview

The primary goal of this analysis is to develop a spatial network model that leverages country-level biogeographic patterns to generate geographically-informed Bayesian priors for mosquito species identification. Using country-level distribution data for 3,604 mosquito species across 173+ countries, I construct three types of spatial networks (binary adjacency, geographic distance, and network distance) to quantify relationships between countries. Through quadratic assignment procedure analysis and generalized additive models, this analysis demonstrates that species similarity exhibits distance-decay patterns and that network connectivity predicts species composition beyond simple geographic distance. The resulting geographically-informed species composition model that integrated into Bayesian identification keys to improve species identification when collection location is known.

Detailed information about the analyses conducted here can be found in `writing/sections/METHODS.md` and results in `writing/sections/RESULTS.md` along with an introduction and discussion section.

### Data Acquisition

Mosquito species distribution data was compiled from the country distribution information part of the mosquito catalog hosted by the former Walter Reed Biosystematics Unit in August 2016. Raw data can be found in `data/raw/mosq-spp/species_list.csv`. Geographic boundary data were obtained from Natural Earth (1:10 million scale) (https://www.naturalearthdata.com/downloads/10m-cultural-vectors/) on December 14th, 2025.

### AI Disclosure

Claude Opus 4.5 and Claude Sonnet 4.5 were used within this repo for the following purposes:

1. Code generation from project design files.
2. Code debugging and troubleshotting.
3. Proof-reading and editing all written documents.

All ideas, initial writings, project design, and implementation were conducted solely by the author.