"""Heavy training pipeline — rebuilds the GAM model from raw data."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .similarity import ModelState


class SpatialPriorTrainer:
    """End-to-end pipeline: raw data -> fitted GAM -> Dirichlet cache.

    Heavy dependencies (geopandas, networkx, pygam, scipy) are imported
    lazily so that ``pip install spatial-network-prior`` (without
    ``[train]``) never pulls them in.

    Typical workflow
    ----------------
    >>> trainer = SpatialPriorTrainer(config)
    >>> trainer.run()                     # fit everything from raw data
    >>> trainer.export_cache("cache/v1")  # write Parquet + index.json
    >>> trainer.export_pickle("models/spatial_network_models.pkl")

    Or, migrate from an existing pickle:

    >>> trainer = SpatialPriorTrainer.from_pickle("models/spatial_network_models.pkl")
    >>> trainer.export_cache("cache/v1")
    """

    def __init__(self, config=None):
        from .schemas import TrainingConfig

        self.config = config or TrainingConfig(
            species_csv="data/raw/mosq-spp/species_list.csv",
            shapefile="data/raw/geographic-data/ne_10m_admin_0_countries/ne_10m_admin_0_countries.shp",
        )
        self.state: ModelState | None = None
        self._gam_r_squared: float | None = None

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_pickle(cls, path: str | Path) -> "SpatialPriorTrainer":
        """Load a legacy pickle exported by the analysis notebooks.

        The pickle must contain keys:
        ``species_df``, ``country_names``, ``adj_matrix``,
        ``geo_dist_matrix``, ``network_dist_matrix``, ``jaccard_matrix``,
        ``gam_model``.
        """
        path = Path(path)
        with open(path, "rb") as f:
            data = pickle.load(f)

        state = ModelState(
            species_df=data["species_df"],
            country_names=list(data["country_names"]),
            adj_matrix=data["adj_matrix"],
            geo_dist_matrix=data["geo_dist_matrix"],
            network_dist_matrix=data["network_dist_matrix"],
            jaccard_matrix=data["jaccard_matrix"],
            gam_model=data["gam_model"],
        )

        trainer = cls.__new__(cls)
        trainer.config = None
        trainer.state = state

        # Extract R² if available
        gam_results = data.get("gam_results", {})
        trainer._gam_r_squared = gam_results.get("r_squared")

        return trainer

    # ------------------------------------------------------------------
    # Full training pipeline
    # ------------------------------------------------------------------
    def run(self) -> ModelState:
        """Execute the full pipeline from raw data.

        1. Load & harmonise species data
        2. Load shapefile & build geographic networks
        3. Filter matrices to countries with species data
        4. Compute Jaccard similarity
        5. Fit GAM (10 splines)

        Returns
        -------
        ModelState
        """
        import geopandas as gpd

        from .harmonize import load_and_harmonize_species_data
        from .network import (
            build_adjacency_network,
            build_network_distance_matrix,
            haversine_distance,
        )
        from .similarity import jaccard_similarity_matrix

        cfg = self.config

        # --- Step 1: species data ---
        species_df, shapefile_countries = load_and_harmonize_species_data(
            cfg.species_csv, cfg.shapefile, name_col=cfg.name_col
        )
        species_country_set = set(species_df.columns)

        # --- Step 2: geographic networks ---
        gdf = gpd.read_file(cfg.shapefile)
        G, adj_matrix_full = build_adjacency_network(gdf, name_col=cfg.name_col)
        all_country_names = gdf[cfg.name_col].tolist()

        # Haversine distance matrix
        centroids = gdf.geometry.representative_point()
        coords = np.column_stack([centroids.y, centroids.x])
        n_full = len(all_country_names)
        geo_dist_full = np.zeros((n_full, n_full))
        for i in range(n_full):
            for j in range(i + 1, n_full):
                d = haversine_distance(
                    coords[i, 0], coords[i, 1], coords[j, 0], coords[j, 1]
                )
                geo_dist_full[i, j] = d
                geo_dist_full[j, i] = d

        # Network distance matrix
        net_dist_full = build_network_distance_matrix(G, all_country_names)

        # --- Step 3: filter to species countries ---
        keep_idx = [
            i
            for i, c in enumerate(all_country_names)
            if c in species_country_set
        ]
        adj_matrix = adj_matrix_full[np.ix_(keep_idx, keep_idx)]
        geo_dist_matrix = geo_dist_full[np.ix_(keep_idx, keep_idx)]
        network_dist_matrix = net_dist_full[np.ix_(keep_idx, keep_idx)]
        country_names = [all_country_names[i] for i in keep_idx]

        # Align species_df columns to country_names order
        species_df = species_df[country_names]

        # --- Step 4: Jaccard similarity ---
        jaccard_matrix = jaccard_similarity_matrix(species_df)

        # --- Step 5: fit GAM ---
        gam_model, r2 = self._fit_gam(
            geo_dist_matrix, jaccard_matrix, n_splines=cfg.n_splines
        )
        self._gam_r_squared = r2

        self.state = ModelState(
            species_df=species_df,
            country_names=country_names,
            adj_matrix=adj_matrix,
            geo_dist_matrix=geo_dist_matrix,
            network_dist_matrix=network_dist_matrix,
            jaccard_matrix=jaccard_matrix,
            gam_model=gam_model,
        )
        return self.state

    # ------------------------------------------------------------------
    # GAM fitting (best known config: 10 splines)
    # ------------------------------------------------------------------
    @staticmethod
    def _fit_gam(
        geo_dist_matrix: np.ndarray,
        jaccard_matrix: np.ndarray,
        n_splines: int = 10,
    ) -> tuple:
        """Fit a LinearGAM to the upper-triangle pairs.

        Returns
        -------
        gam : LinearGAM
            Fitted model.
        r_squared : float
            R² on training data (predictions clipped to [0, 1]).
        """
        from pygam import LinearGAM, s

        n = geo_dist_matrix.shape[0]
        triu = np.triu_indices(n, k=1)
        X = geo_dist_matrix[triu].reshape(-1, 1)
        y = jaccard_matrix[triu]

        gam = LinearGAM(s(0, n_splines=n_splines))
        gam = gam.gridsearch(X, y, progress=False)

        y_pred = np.clip(gam.predict(X), 0, 1)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot

        return gam, r2

    # ------------------------------------------------------------------
    # Export helpers
    # ------------------------------------------------------------------
    def export_cache(
        self,
        output_dir: str | Path,
        *,
        version: str = "v1",
        alpha_prior: float = 1.0,
    ) -> Path:
        """Generate the static Parquet + JSON lookup cache.

        Parameters
        ----------
        output_dir : path-like
            Target directory (created if needed).
        version : str
            Version label.
        alpha_prior : float
            Dirichlet base pseudocount.

        Returns
        -------
        Path
        """
        if self.state is None:
            raise RuntimeError("No fitted state — call run() or from_pickle() first.")

        from .cache import generate_lookup_cache

        return generate_lookup_cache(
            self.state,
            output_dir,
            alpha_prior=alpha_prior,
            version=version,
            gam_r_squared=self._gam_r_squared,
        )

    def export_pickle(self, path: str | Path) -> Path:
        """Save state to a pickle file (same format the notebooks use).

        Parameters
        ----------
        path : path-like
            Output pickle path.

        Returns
        -------
        Path
        """
        if self.state is None:
            raise RuntimeError("No fitted state — call run() or from_pickle() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "species_df": self.state.species_df,
            "country_names": self.state.country_names,
            "adj_matrix": self.state.adj_matrix,
            "geo_dist_matrix": self.state.geo_dist_matrix,
            "network_dist_matrix": self.state.network_dist_matrix,
            "jaccard_matrix": self.state.jaccard_matrix,
            "gam_model": self.state.gam_model,
            "gam_results": {"r_squared": self._gam_r_squared},
        }

        with open(path, "wb") as f:
            pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)

        return path
