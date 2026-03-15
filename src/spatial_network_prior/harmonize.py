"""Country-name harmonisation between species data and Natural Earth shapefile."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Mapping: species-data column name -> shapefile NAME(s)
# ---------------------------------------------------------------------------
COUNTRY_MAPPING: dict[str, str | list[str] | None] = {
    # Direct renames
    "Andora": "Andorra",
    "Costa Rica ": "Costa Rica",
    "Curacao": "Curaçao",
    "Czech Republic": "Czechia",
    "Democratic Republic of the Congo (Zaire)": "Dem. Rep. Congo",
    "Ivory Coast": "Côte d'Ivoire",
    "Israel (and Gaza Strip & West Bank)": "Israel",
    '"Korea, South"': "South Korea",
    "Macedonia": "North Macedonia",
    '"Madagascar (includes Glorioso, Juan De Nova Is. and Mayotte)"': "Madagascar",
    '"Micronesia, Federated States of"': "Micronesia",
    "Myanmar (Burma)": "Myanmar",
    "Russia": "Russia",
    '"Samoa (Ind. State of Samoa, American Samoa, Western Samoa)"': "Samoa",
    "Sao Tome and Principe": "São Tomé and Principe",
    "Timor": "Timor-Leste",
    '"United Kingdom (includes Guernsey, Jersey, Isle of Man)"': "United Kingdom",
    "Reunion": "France",
    "Yugoslavia (Serbia and Montenegro)": ["Serbia", "Montenegro"],
    # Borneo
    "Borneo (island)": ["Brunei", "Malaysia", "Indonesia"],
    "Borneo \x96 Brunei": "Brunei",
    "Borneo - Sabah & Sarawak, Malaysia (under construction)": "Malaysia",
    # New Guinea
    "New Guinea (Island) - Papua New Guinea": "Papua New Guinea",
    "New Guinea (Island) - West Papua (Indonesia) (under construction)": "Indonesia",
    # US territories
    '"United States, Alaska (under construction)"': "United States of America",
    '"United States, contiguous lower 48"': "United States of America",
    "Puerto Rico": "United States of America",
    "Guam": "United States of America",
    "Virgin Islands": "United States of America",
    # UK territories
    "Anguilla": "United Kingdom",
    "Bermuda": "United Kingdom",
    "Cayman Islands": "United Kingdom",
    "Montserrat": "United Kingdom",
    "Turks and Caicos Islands": "United Kingdom",
    # France territories
    "French Guiana": "France",
    "French Polynesia": "France",
    "Guadeloupe": "France",
    "Martinique": "France",
    "New Caledonia": "France",
    # Other territories
    "Hong Kong": "China",
    "Andaman Islands": "India",
    "Cocos (Keeling) Islands": "Australia",
    "Cook Islands (Polynesia)": "New Zealand",
    # Pacific islands
    "Marshall Islands": "Marshall Islands",
    "Palau": "Palau",
    "Niue": "New Zealand",
    "Tuvalu": "Tuvalu",
    # Historical regions
    "British East Africa": ["Kenya", "Uganda", "Tanzania"],
    "British West Africa": ["Nigeria", "Ghana", "Sierra Leone", "Gambia"],
    "British Indian Ocean Territory": "Mauritius",
    "Turkistan": [
        "Kazakhstan",
        "Uzbekistan",
        "Turkmenistan",
        "Kyrgyzstan",
        "Tajikistan",
    ],
    # Island groups spanning regions
    '"Polynesian Islands (Howland, Jarvis, Johnston Atol, Pitcairn, Wallis & Futuna)"': [
        "United States of America",
        "France",
        "United Kingdom",
    ],
    '"South China Sea Islands (Paracel, Spratly, Tokelau)"': [
        "China",
        "Vietnam",
        "Philippines",
    ],
    '"Antilles, Lesser (see also St. Kitts, St. Lucian, St. Vincent and the Grenadines)"': [
        "Antigua and Barbuda",
        "Dominica",
        "Grenada",
        "Saint Lucia",
        "Saint Vincent and the Grenadines",
        "Saint Kitts and Nevis",
    ],
    "Congo": "Republic of the Congo",
}


def adjust_country_columns(
    df: pd.DataFrame,
    mapping: dict[str, str | list[str] | None],
    shapefile_countries: list[str],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Align species DataFrame columns to shapefile country names.

    Handles renaming, splitting (one source -> many targets), and merging
    (many sources -> one target via OR logic).

    Parameters
    ----------
    df : DataFrame
        Raw species data with a ``'Genus/Species'`` column.
    mapping : dict
        ``{species_col: target}`` where *target* is a string, a list of
        strings, or ``None`` (skip).
    shapefile_countries : list[str]
        Valid country names from the shapefile.

    Returns
    -------
    result : DataFrame
        Adjusted species data.
    added_countries : dict[str, list[str]]
        ``{target_country: [source_columns]}`` log.
    """
    result = df[["Genus/Species"]].copy()
    added_countries: dict[str, list[str]] = {}

    for col in df.columns:
        if col == "Genus/Species":
            continue

        if col in mapping:
            target = mapping[col]
            if target is None:
                continue
            targets = target if isinstance(target, list) else [target]
        elif col in shapefile_countries:
            targets = [col]
        else:
            continue

        for t in targets:
            if t not in shapefile_countries:
                continue
            if t not in added_countries:
                result[t] = df[col].copy()
                added_countries[t] = [col]
            else:
                result[t] = result[t].clip(upper=2) | df[col].clip(upper=2)
                added_countries[t].append(col)

    return result, added_countries


def load_and_harmonize_species_data(
    species_csv: str | Path,
    shapefile_path: str | Path,
    name_col: str = "NAME",
) -> tuple[pd.DataFrame, list[str]]:
    """End-to-end pipeline: load raw CSV + shapefile, harmonise, filter zeros.

    Parameters
    ----------
    species_csv : path-like
        Path to the raw species CSV (latin1-encoded).
    shapefile_path : path-like
        Path to the Natural Earth admin-0 shapefile (``.shp``).
    name_col : str
        Column in the shapefile used for country names.

    Returns
    -------
    species_df : DataFrame
        Species (rows) x countries (columns), indexed by ``'Genus/Species'``.
        Only countries with at least one species are retained.
    shapefile_countries : list[str]
        Full list of country names from the shapefile (before filtering).
    """
    import geopandas as gpd

    # Load raw species data
    species_df = pd.read_csv(species_csv, encoding="latin1")

    # Load shapefile country names
    gdf = gpd.read_file(shapefile_path)
    shapefile_countries = sorted(gdf[name_col].unique())

    # Apply mapping
    adjusted, _ = adjust_country_columns(species_df, COUNTRY_MAPPING, shapefile_countries)

    # Add missing shapefile countries with zeros
    for c in shapefile_countries:
        if c not in adjusted.columns:
            adjusted[c] = 0

    # Set index
    adjusted.set_index("Genus/Species", inplace=True)

    # Sort columns alphabetically
    country_cols = sorted(adjusted.columns)
    adjusted = adjusted[country_cols]

    # Remove countries with zero total species
    col_sums = adjusted.sum(axis=0)
    adjusted = adjusted.loc[:, col_sums > 0]

    return adjusted, shapefile_countries
