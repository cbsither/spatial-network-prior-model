"""Pydantic models for configuration and cache metadata."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TrainingConfig(BaseModel):
    """Configuration for :class:`~spatial_network_prior.trainer.SpatialPriorTrainer`."""

    species_csv: str = Field(description="Path to the raw species CSV (latin-1).")
    shapefile: str = Field(description="Path to the Natural Earth 10m admin-0 countries shapefile.")
    name_col: str = Field(default="NAME", description="Shapefile column holding unit names.")
    split_overseas_departments: bool = Field(
        default=True, description="Split France's overseas departments into their own units."
    )
    n_splines: Optional[int] = Field(
        default=None, description="Distance-GAM basis size; None selects it by minimum GCV."
    )
    spline_candidates: list[int] = Field(
        default_factory=lambda: list(range(5, 30)), description="Basis sizes tried when n_splines is None."
    )
    prior_method: Optional[str] = Field(
        default=None,
        description="Validation method used for the prior (e.g. 'gam_wsum'); None selects one from "
                    "prior_candidates by the one-standard-error rule on the held-out log score.",
    )
    prior_candidates: list[str] = Field(
        default_factory=lambda: ["gam_max", "gam_wsum", "gamnet_max", "gamnet_wsum"],
        description="Candidates for automatic selection, from simplest to most complex.",
    )
    epsilon: float = Field(default=0.05, ge=0.0, le=1.0,
                           description="Prior probability that a specimen is not on the checklist.")
    concentration: Optional[float] = Field(
        default=None, description="Dirichlet total concentration; None uses the number of species."
    )
    lam: Optional[float] = Field(default=None, gt=0.0, description="Non-checklist floor; None fits it.")
    gamma: Optional[float] = Field(default=None, gt=0.0, description="Non-checklist sharpness; None fits it.")
    n_folds: int = Field(default=10, ge=2, description="Folds for the held-out fit of lam and gamma.")
    seed: int = Field(default=20261205, description="Seed for the fold assignment.")
    min_weight: float = Field(default=0.01, description="Minimum similarity weight for 'wsum'.")


class LookupIndex(BaseModel):
    """Metadata stored next to the Parquet cache (``index.json``)."""

    version: str
    package_version: str
    n_countries: int
    n_species: int
    species: list[str]
    countries: list[str]
    similarity_model: str
    aggregation: str
    lam: float = Field(description="Floor of the non-checklist weights.")
    gamma: float = Field(description="Sharpness of the non-checklist weights.")
    epsilon: float = Field(description="Default probability mass outside the checklist.")
    concentration: float = Field(description="Default Dirichlet total concentration.")
    gam_n_splines: int
    gam_r_squared: Optional[float] = None
    validation: dict = Field(default_factory=dict, description="Held-out validation summary.")
    created: str = Field(description="ISO-8601 creation timestamp.")
