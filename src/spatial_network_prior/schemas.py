"""Pydantic models for configuration, cache metadata, and data exchange."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TrainingConfig(BaseModel):
    """Configuration for the training pipeline."""

    species_csv: str = Field(
        description="Path to raw species CSV (latin1-encoded)."
    )
    shapefile: str = Field(
        description="Path to Natural Earth 10m admin-0 countries shapefile."
    )
    n_splines: int = Field(
        default=10,
        description="Number of GAM splines (best config from model selection).",
    )
    alpha_prior: float = Field(
        default=1.0,
        description="Dirichlet prior pseudocount.",
    )
    name_col: str = Field(
        default="NAME",
        description="Column in shapefile used for country names.",
    )


class PriorEntry(BaseModel):
    """A single country's Dirichlet prior vector."""

    country: str
    alpha: list[float]
    n_species_present: int = Field(
        description="Number of species with alpha > alpha_prior."
    )


class LookupIndex(BaseModel):
    """Metadata stored alongside the Parquet cache."""

    version: str
    n_countries: int
    n_species: int
    species: list[str]
    countries: list[str]
    alpha_prior: float
    gam_r_squared: Optional[float] = None
    created: str = Field(description="ISO-8601 creation timestamp.")
