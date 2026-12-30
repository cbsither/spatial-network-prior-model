# Methods

## Study System and Data Sources

We developed a spatial network prior model to incorporate geographic information into species distribution predictions for mosquitoes (Culicidae). The model uses country-level occurrence data and spatial network relationships to estimate species occurrence probabilities given a known geographic origin. Geographic boundary data were obtained from Natural Earth (1:10 million scale), which provides standardized polygons for 258 countries and territories worldwide. Species occurrence data consisted of presence records for 3,594 mosquito species (3,604 catalogue names before duplicates were merged) across 220 catalogue regions, compiled from the 15 May 2014 mosquito distributions previously listed on the former Walter Reed Biosystematics Unit website. This list was derived from published taxonomic literature and museum records.

## Geographic Units and Network Construction

Natural Earth stores the French overseas departments (French Guiana, Guadeloupe, Martinique, Réunion and Mayotte) inside the polygon of France. We split them into separate geographic units, giving 263 units, so that each department is located and bordered where it lies. Without this step, metropolitan France would share borders with Brazil and Suriname, and French Guiana's fauna would be attributed to Europe.

We constructed three matrices representing different aspects of spatial proximity between units. First, we located each unit at the representative point of its largest polygon part, ranked by area in an equal-area (Mollweide) projection. We used geopandas v1.1.1 and shapely v2.1.2 in Python 3.13.5. The representative point method (GEOS `InteriorPointArea` [[GEOS]](#ref1)) identifies a point guaranteed to fall within the polygon. We restricted it to the largest part because, applied to a whole multipart unit, it can select a peripheral island group (e.g., Svalbard for Norway). Geographic distances between all pairs of units were then computed as great-circle distances in kilometers using the haversine formula. Natural Earth splits polygons at ±180° longitude, so units that straddle the antimeridian (e.g., Kiribati, Fiji) still receive a point on land, and the haversine formula handles longitude wrap-around. Second, we built a binary adjacency matrix by identifying units whose polygons share a land border (polygons that touch; no pair of Natural Earth polygons overlaps without touching). Third, we calculated network distances as the minimum number of borders that must be crossed to travel between any two units, using shortest-path algorithms on the border-sharing network in NetworkX v3.5. For disconnected network components (e.g., islands), network distances were represented as infinite, allowing us to separately model connectivity and distance effects.

## Species Data Harmonisation

The catalogue regions had to be aligned with the geographic units. We assigned every catalogue column to exactly one documented rule, and the harmonisation procedure halts with an error if any column containing records has no rule. Simple name variants (e.g., "Czech Republic" to "Czechia") were renamed. Dependent territories with their own Natural Earth polygon (e.g., "Puerto Rico," "Bermuda," "Hong Kong") were kept as separate units rather than merged into the sovereign country. Merging would relocate an island fauna to the sovereign's mainland location. Places without a polygon of their own (e.g., the Andaman Islands, Alaska) were assigned to the polygon that contains them. Columns naming a principal country together with minor dependencies (e.g., "United Kingdom (includes Guernsey, Jersey, Isle of Man)") were assigned to the principal country. Historical political entities (e.g., "Yugoslavia") and islands shared by several countries (e.g., Borneo) were split into their constituent units, with species occurrences duplicated to every unit to avoid underestimating ranges. One single-record column whose only species is Polynesian, but whose name refers to the South China Sea, was excluded; the species retains eight other records. Cell values were converted to presence/absence. The catalogue lists ten *Anopheles* species twice, once under the subgenus name *Cellia* used as a genus (e.g., "Cellia sergentii" and "Anopheles sergentii"). We merged each pair under *Anopheles*, recording the species as present wherever either name was recorded, after confirming that each pair corresponds to a single valid species [[Harbach, 2026]](#ref8). All 3,594 species retained at least one record, yielding 15,857 presence records in 213 units. A per-column audit of the mapping is provided in `data/clean/mosq-spp/country_mapping_audit.csv`.

## Similarity Metric and Network Analysis

We quantified species composition similarity between all pairs of units using the Jaccard similarity coefficient, defined as the size of the intersection divided by the size of the union of species sets. This metric is appropriate for presence/absence data and is bounded between 0 (no shared species) and 1 (identical species composition). We then tested whether spatial proximity predicts species composition similarity using Quadratic Assignment Procedure (QAP) methods [[Krackhardt, 1988]](#ref2), which account for the dyadic non-independence inherent in pairwise network data. Standard regression approaches assume independence among observations, an assumption violated when each unit appears in many pairs. QAP addresses this by permuting rows and columns of matrices simultaneously, preserving the dyadic structure while generating null distributions under the hypothesis of no spatial association.

We implemented three QAP models corresponding to our three spatial proximity measures, each with 10,000 permutations and a fixed random seed. Model 1 tested whether adjacent units (sharing borders) have more similar species compositions than non-adjacent units using QAP correlation. Model 2 tested whether geographic distance predicts species similarity using QAP regression. Model 3 employed a two-part approach for network distance, necessitated by the presence of disconnected graph components. Part 1 tested whether connected units have greater similarity than disconnected units using QAP correlation on a binary connectivity indicator. Part 2 tested whether network distance predicts similarity among connected pairs only. For Part 2 we permuted unit labels within connected components, so that every permutation contains the same set of connected pairs. For all QAP tests, we calculated two-tailed p-values as (b + 1)/(n + 1), where b is the number of permuted statistics at least as extreme as the observed statistic and n the number of permutations [[Phipson and Smyth, 2010]](#ref3).

## Joint Test of Network Structure and Distance

Models 1–3 assess each proximity measure separately, whereas H3 concerns network structure in conjunction with geographic distance. We therefore fit a multiple regression of Jaccard similarity on four sets of terms:

- a flexible function of geographic distance, a natural cubic spline with knots at 10 quantiles of the pairwise distances (9 degrees of freedom including the linear term);
- adjacency;
- connectivity, an indicator that a land path exists;
- network distance among connected pairs, set to 0 for disconnected pairs.

We tested individual coefficients with multiple-regression QAP using double semi-partialling [[Dekker et al., 2007]](#ref4). This method permutes the residuals of each predictor regressed on the others and remains valid when predictors are collinear, as distance and network measures are. We tested blocks of predictors with partial F-statistics. Their null distributions were generated by permuting the residual matrix of the reduced model and adding it back to the reduced model's fitted values [[Freedman and Lane, 1983]](#ref5). We tested whether network terms improve on distance alone, and whether distance and connectivity improve on adjacency alone. Each test used 10,000 permutations. We also fit a GAM version of the joint model, with a smooth of distance, a connectivity term and a smooth of network distance for connected pairs, for descriptive comparison.

## Non-linear Distance Modeling

Visual inspection of the geographic distance-similarity relationship revealed potential non-linearity that a simple linear model might not capture. We therefore fit a Generalized Additive Model (GAM) [[Hastie and Tibshirani, 1986]](#ref6) to allow the relationship between geographic distance and species similarity to vary smoothly rather than assuming a linear form. GAMs extend generalized linear models by replacing linear terms with smooth functions estimated from the data. We used penalized cubic B-splines in pyGAM v0.11.0. We selected the number of basis functions by generalized cross-validation (GCV) from 5 to 29, choosing the smoothing parameter (λ) for each basis size by GCV. The smoothing parameter controls the trade-off between fitting the data closely and maintaining smoothness, with larger values producing smoother fits. Predictions were constrained to [0, 1] by clipping where necessary. The effective degrees of freedom (EDF) of the smooth term provided a measure of model complexity, with values near 1 indicating near-linear relationships and higher values indicating non-linearity. We compared the GAM with the linear model using R² and Gaussian information criteria. We computed log-likelihoods directly from the residuals because pyGAM v0.11.0 reports invalid Gaussian log-likelihoods: it stores the variance as its scale parameter but evaluates the density with it as a standard deviation. Because these criteria treat pairs as independent, we based inference on non-linearity on a QAP test instead: a partial F-test of the spline terms beyond the linear term, with residual permutation as above.

## Robustness to Duplicated Records

Duplicating records from historical and aggregate regions to their constituent units makes those units' species lists partly identical (e.g., Serbia and Montenegro), which could inflate similarity among neighbors. We therefore repeated Models 1 and 2, the GAM and the block test of network terms after removing every duplicated record. Units whose only records came from aggregate regions dropped out of this analysis.

## Species Distribution Prior

We framed the prediction for a query unit *c* as a Dirichlet distribution over all species, whose mean is the two-part mixture

p_c(s) = (1 − ε) · u_c(s) + ε · v_c(s).

The first component, u_c, is uniform over the species recorded in *c* (its checklist). The second component, v_c, covers the species not recorded in *c*, reflecting the possibility of incomplete surveys, range expansions or introductions. Its weights are v_c(s) ∝ λ + m_c(s)^γ, where m_c(s) ∈ [0, 1] scores how close the species' known range is to *c*. The floor λ > 0 keeps every species possible, and γ controls how quickly probability declines with decreasing similarity. The mixing weight ε is the prior probability that a specimen belongs to a species not on the checklist. The Dirichlet concentration parameters are α_s = A · p_c(s), with total concentration A equal to the number of species, the same total as a uniform Dirichlet(1, …, 1) prior.

We considered two scores for m_c(s), corresponding to two ways of aggregating evidence across units. The ARGMAX score is the maximum predicted similarity between *c* and any unit where species *s* is recorded. It reflects the single closest known occurrence. The weighted-sum score is the share of units where *s* is recorded, weighted by their predicted similarity to *c*. Units with similarity below 0.01 and *c* itself are excluded, and the weights are normalized to sum to 1. A species recorded across many similar units therefore scores higher than one recorded in a single distant unit. Similarities were predicted either by the distance GAM or by the GAM with network terms.

The previous formulation set α_s = 1 + m_s, with m_s = 1 for recorded species. This confined α to [1, 2], so no species could be more than twice as probable as any other, and most of the prior mass fell on species never recorded in the query unit. The mixture above separates the checklist and non-checklist components explicitly.

## Model Validation and Comparison

We evaluated the non-checklist component on held-out records using 10-fold cross-validation over the 15,857 presence records. In each fold we hid the fold's records, recomputed Jaccard similarities and refit the GAMs on the remaining records, and scored each hidden record. A hidden record is a species truly present in a unit but absent from that unit's training checklist. We measured performance in three ways:

- the held-out log score, log v_c(s), compared with a uniform distribution over the unit's non-checklist species;
- the AUC, the probability that a hidden species scores higher than a species not recorded in the unit (ties counted as 0.5). Because absence from a checklist is not evidence of absence, some of these comparison species may be present but unrecorded;
- recall@k, the probability that a hidden species ranks among the top k non-checklist species, with ties broken at random.

We compared eight scoring methods:

- the distance GAM with ARGMAX and with the weighted sum;
- the GAM with network terms, with each aggregation;
- observed Jaccard similarity with ARGMAX;
- adjacency and inverse network distance with ARGMAX;
- a uniform baseline.

For each method we estimated λ and γ by maximizing the mean held-out log score over a grid. For the production prior we applied the one-standard-error rule to the four GAM-based methods, ordered from simplest (distance only) to most complex (distance and network) [[Hastie et al., 2009]](#ref7). The rule selects the simplest method whose mean held-out log score is within one standard error of the best, with the standard error computed across folds. Because every held-out record lies off the checklist by construction, these data cannot identify ε. We therefore set ε = 0.05 as an explicit assumption, adjustable per query, and report how the prior changes with ε. All analyses were implemented in Python 3.13.5 using NumPy v2.2.6, pandas v3.0.1, GeoPandas v1.1.1, Shapely v2.1.2, NetworkX v3.5, pyGAM v0.11.0, SciPy v1.16.1 and Matplotlib v3.10.5. The analysis code is shared between the notebooks and the `spatial_network_prior` package, so the production cache can be regenerated from the raw data.


## References

<a name="ref1"></a>1. GEOS contributors. geos::algorithm::InteriorPointArea. GEOS API documentation. Accessed 2025-12-18.

<a name="ref2"></a>2. Krackhardt, D. (1988). Predicting with networks: Nonparametric multiple regression analysis of dyadic data. Social Networks, 10(4), 359-381.

<a name="ref3"></a>3. Phipson, B., & Smyth, G. K. (2010). Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. Statistical Applications in Genetics and Molecular Biology, 9(1), Article 39.

<a name="ref4"></a>4. Dekker, D., Krackhardt, D., & Snijders, T. A. B. (2007). Sensitivity of MRQAP tests to collinearity and autocorrelation conditions. Psychometrika, 72(4), 563-581.

<a name="ref5"></a>5. Freedman, D., & Lane, D. (1983). A nonstochastic interpretation of reported significance levels. Journal of Business & Economic Statistics, 1(4), 292-298.

<a name="ref6"></a>6. Hastie, T., & Tibshirani, R. (1986). Generalized additive models. Statistical Science, 1(3), 297-310.

<a name="ref7"></a>7. Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning: Data Mining, Inference, and Prediction (2nd ed.). Springer.

<a name="ref8"></a>8. Harbach, R. E. (2026). Valid extant species of Culicidae. Mosquito Taxonomic Inventory. Updated 23 December 2026. https://mosquito-taxonomic-inventory.myspecies.info/valid-species-list
