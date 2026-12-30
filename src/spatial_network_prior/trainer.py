"""Heavy training pipeline: raw data -> model state -> fitted prior -> cache.

The analysis notebooks call the same functions in the same order.  As a
result, ``SpatialPriorTrainer().run()`` reproduces the state the notebooks
pickle, and the cache it exports matches the one the notebooks export.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .similarity import ModelState

DEFAULT_SPECIES_CSV = "data/raw/mosq-spp/species_list.csv"
DEFAULT_SHAPEFILE = "data/raw/geographic-data/ne_10m_admin_0_countries/ne_10m_admin_0_countries.shp"


class SpatialPriorTrainer:
    """End-to-end pipeline.

    Heavy dependencies (geopandas, networkx, pygam) are imported lazily, so the
    lightweight install never needs them.

    Typical workflow
    ----------------
    >>> trainer = SpatialPriorTrainer(config)
    >>> trainer.run()                       # state + held-out fit of lam/gamma
    >>> trainer.export_cache("cache/v2")
    >>> trainer.export_pickle("models/spatial_network_models.pkl")

    Or start from the pickle written by ``notebooks/country-species-analysis.ipynb``:

    >>> trainer = SpatialPriorTrainer.from_pickle("models/spatial_network_models.pkl")
    >>> trainer.fit_prior()
    >>> trainer.export_cache("cache/v2")
    """

    def __init__(self, config=None):
        from .schemas import TrainingConfig

        self.config = config or TrainingConfig(species_csv=DEFAULT_SPECIES_CSV, shapefile=DEFAULT_SHAPEFILE)
        self.state: ModelState | None = None
        self.n_splines: int | None = None
        self.gam_r_squared: float | None = None
        self.spline_table = None
        self.cv_result = None
        self.cv_summary = None
        self.shape_fits: dict | None = None
        self.prior_params: dict | None = None
        self.selection: dict | None = None

    # ------------------------------------------------------------------
    @classmethod
    def from_pickle(cls, path: str | Path, config=None) -> "SpatialPriorTrainer":
        """Load a state pickled by the analysis notebook or :meth:`export_pickle`."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        trainer = cls(config)
        trainer.state = ModelState(
            species_df=data["species_df"],
            country_names=list(data["country_names"]),
            adj_matrix=data["adj_matrix"],
            geo_dist_matrix=data["geo_dist_matrix"],
            network_dist_matrix=data["network_dist_matrix"],
            jaccard_matrix=data["jaccard_matrix"],
            gam_model=data["gam_model"],
            network_gam_model=data.get("network_gam_model"),
        )
        gam_results = data.get("gam_results", {})
        trainer.gam_r_squared = gam_results.get("r_squared")
        trainer.n_splines = gam_results.get("n_splines") or int(trainer.state.gam_model.terms[0].n_splines)
        return trainer

    # ------------------------------------------------------------------
    def build_state(self) -> ModelState:
        """Harmonise species data, build geography, compute Jaccard, fit GAMs."""
        from .harmonize import load_and_harmonize_species_data
        from .network import build_geographic_matrices, load_geographic_units
        from .similarity import (fit_network_gam, gam_r_squared, jaccard_similarity_matrix, pair_index,
                                 select_gam_splines, fit_distance_gam)

        cfg = self.config
        units = load_geographic_units(cfg.shapefile, cfg.name_col, split_overseas=cfg.split_overseas_departments)
        geo = build_geographic_matrices(units, cfg.name_col)
        species_df, _ = load_and_harmonize_species_data(cfg.species_csv, geo["names"])

        keep = [i for i, c in enumerate(geo["names"]) if c in set(species_df.columns)]
        names = [geo["names"][i] for i in keep]
        ix = np.ix_(keep, keep)
        adj, geo_dist, net_dist = geo["adjacency"][ix], geo["geo_dist"][ix], geo["network_dist"][ix]
        species_df = species_df[names]
        jaccard = jaccard_similarity_matrix(species_df)

        if cfg.n_splines is None:
            self.n_splines, self.spline_table = select_gam_splines(geo_dist, jaccard, cfg.spline_candidates)
        else:
            self.n_splines = cfg.n_splines
        gam = fit_distance_gam(geo_dist, jaccard, n_splines=self.n_splines)
        i, j = pair_index(len(names))
        self.gam_r_squared = gam_r_squared(gam, geo_dist[i, j].reshape(-1, 1), jaccard[i, j])
        network_gam = fit_network_gam(geo_dist, net_dist, jaccard, n_splines=self.n_splines)

        self.state = ModelState(
            species_df=species_df,
            country_names=names,
            adj_matrix=adj,
            geo_dist_matrix=geo_dist,
            network_dist_matrix=net_dist,
            jaccard_matrix=jaccard,
            gam_model=gam,
            network_gam_model=network_gam,
        )
        return self.state

    def fit_prior(self, methods=None) -> dict:
        """Choose the scoring method and estimate ``lam`` and ``gamma``.

        Every method in *methods* (default :data:`.validation.DEFAULT_METHODS`)
        is evaluated by K-fold held-out log score.  If ``config.prior_method``
        is None, the method is chosen from ``config.prior_candidates`` by the
        one-standard-error rule (:func:`.validation.select_one_se`).
        Otherwise the configured method is used.  ``lam``/``gamma`` set in the
        config take precedence over the fitted values.
        """
        from .validation import (DEFAULT_METHODS, cross_validate, fit_shape, select_one_se, summarize,
                                 validation_metadata)

        if self.state is None:
            raise RuntimeError("No state - call run(), build_state() or from_pickle() first.")
        cfg = self.config
        methods = DEFAULT_METHODS if methods is None else methods
        by_name = {m.name: m for m in methods}
        st = self.state
        self.cv_result = cross_validate(
            st.presence, st.geo_dist_matrix, st.network_dist_matrix, st.adj_matrix,
            n_splines=self.n_splines, n_folds=cfg.n_folds, seed=cfg.seed, methods=methods,
            min_weight=cfg.min_weight,
        )
        self.shape_fits = {m.name: fit_shape(self.cv_result, m.name) for m in methods}
        self.cv_summary = summarize(self.cv_result, self.shape_fits)
        if cfg.prior_method is None:
            candidates = [c for c in cfg.prior_candidates if c in by_name]
            self.selection = select_one_se(self.cv_result, self.shape_fits, candidates)
            chosen = by_name[self.selection["chosen"]]
        else:
            if cfg.prior_method not in by_name:
                raise ValueError(f"Unknown prior_method {cfg.prior_method!r}; expected one of {list(by_name)}")
            self.selection = None
            chosen = by_name[cfg.prior_method]
        fit = self.shape_fits[chosen.name]
        self.prior_params = {
            "method": chosen.name,
            "similarity_model": chosen.similarity,
            "aggregation": chosen.aggregation,
            "lam": cfg.lam if cfg.lam is not None else fit["lam"],
            "gamma": cfg.gamma if cfg.gamma is not None else fit["gamma"],
            "epsilon": cfg.epsilon,
            "concentration": cfg.concentration,
            "validation": validation_metadata(self.cv_result, self.cv_summary, chosen.name),
        }
        return self.prior_params

    def run(self) -> ModelState:
        """Full pipeline from raw data: :meth:`build_state` then :meth:`fit_prior`."""
        self.build_state()
        self.fit_prior()
        return self.state

    # ------------------------------------------------------------------
    def export_cache(self, output_dir: str | Path, *, version: str = "v2") -> Path:
        """Write the Parquet + JSON cache served by :class:`SpatialPriorLookup`."""
        from .cache import generate_lookup_cache

        if self.state is None or self.prior_params is None:
            raise RuntimeError("Call run(), or build_state()/from_pickle() followed by fit_prior(), first.")
        pp = self.prior_params
        return generate_lookup_cache(
            self.state, output_dir,
            model=pp["similarity_model"], aggregation=pp["aggregation"],
            lam=pp["lam"], gamma=pp["gamma"], epsilon=pp["epsilon"], concentration=pp["concentration"],
            gam_n_splines=self.n_splines, gam_r_squared=self.gam_r_squared,
            validation=pp["validation"], version=version, min_weight=self.config.min_weight,
        )

    def export_pickle(self, path: str | Path) -> Path:
        """Pickle the model state (same keys as the analysis notebook writes)."""
        if self.state is None:
            raise RuntimeError("No state - call run() or build_state() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        st = self.state
        data = {
            "species_df": st.species_df,
            "country_names": st.country_names,
            "adj_matrix": st.adj_matrix,
            "geo_dist_matrix": st.geo_dist_matrix,
            "network_dist_matrix": st.network_dist_matrix,
            "jaccard_matrix": st.jaccard_matrix,
            "gam_model": st.gam_model,
            "network_gam_model": st.network_gam_model,
            "gam_results": {"r_squared": self.gam_r_squared, "n_splines": self.n_splines},
        }
        with open(path, "wb") as f:
            pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
        return path
