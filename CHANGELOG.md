# Changelog

## 0.2.0 (2026-12-05): data-pipeline corrections and a validated prior

An audit of the full pipeline found errors that affected every reported result: silent data loss during country-name harmonisation, misplaced country coordinates, and a prior formulation that was close to uniform. This release fixes them, adds the joint test of H3 and a held-out validation of the prior, and regenerates every notebook, figure, table, the model pickle and the production cache. All numbers in `writing/sections/RESULTS.md` were regenerated. The pre-revision working tree is preserved in `git stash list` as "pre-fix snapshot of uncommitted work before data-pipeline corrections (2026-12-05)".

### 1. Country-name harmonisation (`src/spatial_network_prior/harmonize.py`, `notebooks/species-data-adjustment.ipynb`)

**Problem.** 25 of the 221 catalogue columns (1,155 of 15,805 species-region records, 7.3%) were silently dropped. There were four causes:

- Ten mapping keys contained literal double quotes (e.g. `'"Korea, South"'`). pandas strips CSV quoting, so these keys never matched a column.
- Natural Earth abbreviates many names ("Central African Rep.", "Solomon Is.", "Bosnia and Herz."), and the mapping had no entries for them.
- The Brunei column header contains byte `0xFB`, which latin-1 reads as `'û'`, but the key used `'\x96'`.
- Some targets were not Natural Earth names. `'Congo' → 'Republic of the Congo'` broke a column that would otherwise have matched exactly, and `'Marshall Islands'` was mapped to itself rather than to `'Marshall Is.'`.

Unmatched columns were skipped without a warning. The notebook printed a hardcoded "NO countries skipped - all data preserved!", then listed Madagascar and South Korea among the "countries with zero species".

**Consequences in v0.1.0:**

- Madagascar, South Korea, the Central African Republic, the Republic of the Congo, the Solomon Islands and 13 other countries were absent.
- The model's "United States of America" contained only Puerto Rico, Guam and the U.S. Virgin Islands (54 species). Its coordinates were in the contiguous United States.
- The model's "United Kingdom" contained only its Caribbean territories (38 species), and only one of those is on the UK list.
- 238 species had no records at all.

| Previously dropped column | Records | Now mapped to |
|---|---:|---|
| Madagascar (includes Glorioso, Juan De Nova Is. and Mayotte) | 248 | Madagascar |
| United States, contiguous lower 48 | 174 | United States of America |
| Congo | 124 | Congo |
| Central African Republic | 122 | Central African Rep. |
| Solomon Islands | 111 | Solomon Is. |
| Dominican Republic | 56 | Dominican Rep. |
| Korea, South | 54 | South Korea |
| United Kingdom (includes Guernsey, Jersey, Isle of Man) | 36 | United Kingdom |
| United States, Alaska (under construction) | 32 | United States of America |
| Equatorial Guinea | 24 | Eq. Guinea |
| Mariana Islands | 23 | N. Mariana Is. |
| Micronesia, Federated States of | 23 | Micronesia |
| Antigua and Barbuda | 21 | Antigua and Barb. |
| Bosnia and Herzegovina | 21 | Bosnia and Herz. |
| Samoa (Ind. State of Samoa, American Samoa, Western Samoa) | 14 | Samoa |
| Guinea Bissau | 13 | Guinea-Bissau |
| Antilles, Lesser (see also St. Kitts, ...) | 12 | Antigua and Barb., Dominica, Grenada, Saint Lucia, St. Vin. and Gren., St. Kitts and Nevis |
| Borneo – Brunei | 11 | Brunei |
| Swaziland | 10 | eSwatini |
| Saint Kitts and Nevis | 9 | St. Kitts and Nevis |
| Saint Vincent and the Grenadines | 5 | St. Vin. and Gren. |
| Marshall Islands | 4 | Marshall Is. |
| Polynesian Islands (Howland, Jarvis, Johnston Atol, Pitcairn, Wallis & Futuna) | 4 | U.S. Minor Outlying Is., Pitcairn Is., Wallis and Futuna Is. |
| Cape Verde | 3 | Cabo Verde |
| South China Sea Islands (Paracel, Spratly, Tokelau) | 1 | explicitly excluded (see below) |

**Changes and justifications.**

- **Fail loudly.** Harmonisation now raises an error in three cases: a column with records matches no rule, a mapping key is not a column of the table, or a target is not a geographic unit. Each catalogue column has exactly one documented rule (`exact`, `rename`, `territory`, `overseas_department`, `contained`, `primary`, `split`, `exclude`). Each mapping entry carries a note. A per-column audit is written to `data/clean/mosq-spp/country_mapping_audit.csv`.
- **Dependent territories keep their own polygon** (16 columns, 211 records). Puerto Rico, Guam and the U.S. Virgin Islands are no longer merged into the United States. Anguilla, Bermuda, the Cayman Islands, Montserrat and the Turks and Caicos Islands are no longer merged into the United Kingdom. Likewise French Polynesia and New Caledonia (from France), Hong Kong (from China), the Cook Islands and Niue (from New Zealand), and Cocos (Keeling) (Natural Earth's "Indian Ocean Ter.", from Australia). The British Indian Ocean Territory, previously assigned to Mauritius about 2,000 km away, also keeps its own polygon. *Justification:* Natural Earth provides polygons for all of these. Merging them did not prevent data loss. It relocated island faunas to the sovereign's mainland point (Bermuda's species to Britain, New Caledonia's to France), which distorts the distance-similarity relationship. It is also wrong for the intended use: a specimen collected in Puerto Rico should receive a Puerto Rican prior.
- **French overseas departments are split from France** (`network.split_overseas_departments`). Natural Earth stores French Guiana, Guadeloupe, Martinique, Réunion and Mayotte inside the France multipolygon. In v0.1.0, "France" had 343 species. Only 68 were from metropolitan France; 235 came from French Guiana alone. All of them were located at a point in Europe. France also "bordered" Brazil and Suriname, which joined the Afro-Eurasian and American border networks. *Justification:* each species list must be located, and bordered, where it was collected.
- **Rules kept from the original protocol.** Historical states and shared islands are still duplicated to every constituent unit (`split`; e.g. Yugoslavia → Serbia and Montenegro). Columns of the form "X (includes Y)" still go to X (`primary`). The original interpretations of "Timor" (Timor-Leste) and "Virgin Islands" (U.S.) are kept. Mapping targets were corrected to Natural Earth names.
- **One explicit exclusion.** The "South China Sea Islands (Paracel, Spratly, Tokelau)" column holds a single record, *Aedes polynesiensis*. This is a Polynesian species, so the record is attributable to Tokelau. Tokelau has no polygon of its own; it lies inside New Zealand's multipolygon, whose point is on South Island. The original assignment to China, Vietnam and the Philippines was biologically implausible. The species keeps 8 other records.
- **Presence/absence is binarised.** 166 cells hold values above 1 with no documented meaning. All analyses use presence/absence, so cells are binarised (>0 → 1). Merges use logical OR. Previously, merges used a bitwise OR on raw codes (e.g. 1 | 2 = 3), and the weighted-sum predictor multiplied by these codes.
- **Duplicate names merged.** Ten *Anopheles* species that the catalogue lists twice, once under the subgenus name *Cellia*, are merged. The dataset now has 3,594 species and 15,857 unit-level records.
- **Result.** 3,594 species in 213 units (previously 173). 15,804 of 15,805 records are used (15,857 unit-level records after splits and the merge of duplicate names). No species is left without a record.

### 2. Geographic points and distances (`src/spatial_network_prior/network.py`, `notebooks/network-construction.ipynb`)

- **Planar-centroid bug.** The notebook stored representative points in a `centroid` column but then read `countries.centroid`. That is GeoPandas' planar-centroid property, not the column, so the saved distance matrix used centroids of longitude/latitude, contradicting METHODS. Kiribati, whose islands straddle the antimeridian, was placed at 51.5°W in the Atlantic; its five nearest neighbours were Suriname, Guyana, Brazil, Trinidad and Tobago, and Barbados. France's point was in Spain, and 24 of 173 countries had points outside their own borders. `SpatialPriorTrainer.run()` used representative points, so the library could not reproduce its own cache (distances differed by up to 12,618 km).
- **Fix.** Each unit is located at the GEOS representative point of its largest polygon part, ranked by area in an equal-area (Mollweide) projection. Applied to the whole multipolygon, the representative point uses the part with the widest horizontal interior section, which put 16 modeled units on peripheral islands: Norway on Svalbard (1,728 km away), French Polynesia on the Marquesas, the Seychelles on Aldabra, Japan on Hokkaido. All 263 points now lie inside their units, and Kiribati's nearest neighbours are U.S. Minor Outlying Is., American Samoa and French Polynesia.
- **Antimeridian.** Natural Earth splits polygons at ±180°, so points always fall on land. The haversine formula is periodic in longitude. Unit tests cover both.
- **Border network.** Splitting France's departments removed the false France–Brazil/Suriname borders. Previously these bridged Afro-Eurasia and the Americas: Germany and Brazil were "connected", four borders apart. Connected unit pairs fell from 39.4% to 28.3%. Borders are still found with `touches`; no pair of Natural Earth polygons intersects without touching.

### 3. Statistical analysis (`src/spatial_network_prior/qap.py`, `notebooks/country-species-analysis.ipynb`)

- **QAP functions moved to the library**, with unit tests. Every test takes an explicit seed; Models 1 and 2 were previously unseeded, so their null intervals could not be reproduced.
- **Permutation p-values** are now (b + 1)/(n + 1) (Phipson & Smyth 2010). Previously a p-value could be exactly 0.
- **Model 3, part 2** now permutes unit labels within connected components, so the set of connected pairs is the same in every permutation. Previously, permuted distances that became infinite were dropped, which tested a different subset of pairs each time.
- **GAM basis size** is selected by minimum GCV over 5–29 splines (8 is selected). v0.1.0 used 10, which was the AIC minimum, although RESULTS attributed the choice to GCV and METHODS stated 20 knots. `SpatialPriorTrainer` now runs the same selection.
- **Information criteria for GAMs are computed directly.** pyGAM 0.11.0 stores the variance in `scale` but passes it to `scipy.stats.norm` as a standard deviation. Its reported log-likelihood (about −2.0 million here, versus the correct +27,251) and AIC are therefore invalid. AIC values treat country pairs as independent and are now reported as descriptive only.
- **New: QAP test for non-linearity.** A Freedman–Lane partial-F test of a natural spline against a linear distance term.
- **New: joint test of H3 (Model 4).** MRQAP with double semi-partialling (Dekker et al. 2007) and Freedman–Lane block tests of border-network terms beyond a flexible distance term, and of distance beyond adjacency. v0.1.0 tested network structure only on its own, so its claim that network connectivity "predicts species composition beyond simple geographic distance" was untested.
- **New: GAM with border-network terms**, used descriptively and as a candidate similarity model for the prior.
- **New: robustness analysis.** The main tests are repeated after removing every record duplicated from aggregate regions; Serbia and Montenegro, for example, had identical lists (Jaccard = 1).
- Figure titles were removed per the project's figure conventions. The GAM band, a prediction interval, is now labelled as such rather than "95% CI".

### 4. Species prior (`prediction.py`, `validation.py`, `cache.py`, `lookup.py`, `notebooks/species-prediction.ipynb`)

- **Problem.** The prior was α_i = 1 + max-similarity_i. Every α lay in [1, 2], so no species was ever more than twice as probable as any other. In the v1 cache, 77% to 99.9% of each country's prior mass fell on species never recorded there. Entropy was at least 99.6% of the maximum. RESULTS reported it as "8.15 to 8.19 bits"; the values were nats, and ln(3604) = 8.19. The only "validation" checked that recorded species receive similarity 1, which holds by construction. `get_prior()["n_species_present"]` returned 3,366 for every country instead of the number of recorded species.
- **New formulation.** p_c(s) = (1 − ε) · u_c(s) + ε · v_c(s). Here u_c is uniform over the country's checklist and v_c(s) ∝ λ + score_c(s)^γ covers the other species. α = A · p, with total concentration A equal to the number of species. A plain rescaling of the old formula would still put roughly half the mass off the checklist, because hundreds of nearby species each receive a sizeable share. The split is therefore made explicit.
- **Held-out validation.** 10-fold cross-validation over the 15,857 presence records. The GAMs are refit in every fold, so no held-out record informs the model that scores it. λ and γ are estimated by maximising the held-out log score. AUC and recall@k measure ranking. Eight scoring methods are compared, including the original ARGMAX and weighted-sum approaches. The production method is chosen by the one-standard-error rule among the GAM-based methods; `SpatialPriorTrainer.fit_prior` applies the same rule. The selected method, the distance GAM with a weighted sum (λ = 2.0 × 10⁻⁴, γ = 2.10), makes held-out species 9.1 times more likely than a uniform guess (AUC 0.87). The original formulation achieved 1.18 times.
- **ε is an explicit assumption.** It defaults to 0.05 and can be set per query, because presence-only data cannot identify it.
- **Cache v2** (`cache/v2`, replacing `cache/v1`). It is a long-format Parquet table (country, species, checklist flag, score, source country) plus `index.json` with the fitted parameters and the validation summary. `SpatialPriorLookup.get_prior()` assembles the prior at query time and accepts `epsilon` and `concentration`. `n_species_present` now counts the species recorded in the country.

### 5. Library, reproducibility and tests

- The notebooks call the library, so notebook results and `SpatialPriorTrainer().run()` cannot diverge again. `run()` reproduces the notebook pickle's matrices and GAM, and the notebook-exported `cache/v2`, exactly.
- New test suite in `test/spatial_network_prior/`, mirroring `src/`, with regression tests for each bug above. Run it with `python -m pytest test`.
- `spatial-network-env.yaml` now pins the versions used and adds `pyarrow` and `pytest`. `pyproject.toml` requires `setuptools>=77` (needed for the SPDX `license` string), drops the unused `setuptools-scm`, and adds a `test` extra.
- Package version 0.2.0. Removed the stray `src/spatial_network_prior/cache.py.tmp.*` file, an identical copy of `cache.py`.
- Removed the empty `writing/proposal/PROPOSAL.md`, and stopped tracking `model_fitting.ipynb`, a scratch notebook that `.gitignore` already listed.

### 6. Writing

- METHODS, RESULTS and README were updated to the corrected data and methods. Several statements were corrected:
  - entropy units;
  - "USA (261 species)", a figure that appears in no output (the model had 54 species; it now has 175);
  - the spline-selection criterion;
  - a reference to a nonexistent Fig. 4;
  - the untested claim about H3;
  - the date of the species data in the README (August 2016; the data are from May 2014, as METHODS states);
  - the size of the connectivity effect and the range of prior entropies in Results, the description of the AUC comparison species in Methods, and the x-axis labels of Supplementary Fig. S2.
- Replaced the distance figures: Fig. 2 shows both fits with the observed spread, Fig. 3 compares pairs with and without a land connection, and Fig. 5 shows the prior for Kenya. The residuals and the number-of-borders plot are now Supplementary Figs. S3 and S4.

### Key results before and after

| Quantity | v0.1.0 | v0.2.0 |
|---|---:|---:|
| Units / country pairs | 173 / 14,878 | 213 / 22,578 |
| Species without any record | 238 | 0 |
| H1: QAP r (adjacency) | 0.335 | 0.324 |
| H2: linear R² / GAM R² | 0.252 / 0.528 | 0.232 / 0.509 |
| GAM basis (selection) | 10 (AIC) | 8 (GCV) |
| Model 3: connectivity r | 0.202 | 0.335 |
| H3: ΔR² of network terms beyond distance | not tested | 0.037 (QAP p < 0.001) |
| Prior: max / min probability ratio | 2.0 | 1,231 (Kenya); median 13,150 across countries |
| Prior: held-out likelihood ratio vs uniform | 1.18 | 9.1 |
