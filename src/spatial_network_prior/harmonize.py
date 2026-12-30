"""Country-name harmonisation between the species table and the geographic units.

The raw species table (Walter Reed Biosystematics Unit catalogue export) has one
column per catalogue region.  Those regions must be aligned with the geographic
units built from the Natural Earth admin-0 layer (see :mod:`.network`).  Every
catalogue column is handled by exactly one documented rule:

``exact``
    The column name already equals a geographic-unit name.
``rename``
    Spelling or format variant of a unit name (e.g. ``Czech Republic``).
``territory``
    Dependent territory that has its own Natural Earth polygon.  It is kept as
    its own unit so that its fauna is located where it was collected.
``overseas_department``
    French overseas department.  It is split from Natural Earth's France
    multipolygon (see :func:`.network.split_overseas_departments`).
``contained``
    Place without its own polygon, assigned to the polygon that contains it.
``primary``
    Column naming one principal unit plus minor appended areas.  Records go to
    the principal unit only.
``split``
    Aggregate region (historical state, island shared by several countries,
    regional grouping).  Records are duplicated to every constituent unit.
``exclude``
    Explicitly excluded, with a recorded justification.

Harmonisation fails loudly.  It raises if a column with records matches no
rule, if a mapping key is absent from the table, or if a mapping target is not
a valid unit.  Nothing is dropped silently.  The 2025 version of this mapping
dropped 25 columns (~1,155 records) this way; see ``CHANGELOG.md``.

The catalogue also lists ten *Anopheles* species twice, once under the subgenus
name *Cellia* used as a genus.  Their records are merged under *Anopheles*; see
:data:`SPECIES_SYNONYMS`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SPECIES_COL = "Genus/Species"

RULES: dict[str, str] = {
    "exact": "Column name equals a geographic-unit name.",
    "rename": "Spelling/format variant of the Natural Earth name.",
    "territory": "Dependent territory with its own Natural Earth polygon; kept as its own unit.",
    "overseas_department": "French overseas department, split from Natural Earth's France multipolygon.",
    "contained": "No polygon of its own; assigned to the polygon that contains it.",
    "primary": "Principal unit plus minor appended areas; assigned to the principal unit only.",
    "split": "Aggregate region; records duplicated to every constituent unit.",
    "exclude": "Explicitly excluded (see note).",
    "ignored": "Column contains no records.",
}


@dataclass(frozen=True)
class MappingEntry:
    """How one catalogue column maps onto geographic units."""

    source: str
    targets: tuple[str, ...]
    rule: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"Unknown rule {self.rule!r} for {self.source!r}")
        if self.rule == "exclude" and self.targets:
            raise ValueError(f"Excluded column {self.source!r} must not have targets")
        if self.rule != "exclude" and not self.targets:
            raise ValueError(f"Column {self.source!r} needs at least one target")


_PREV_UK = "Previously merged into United Kingdom."
_PREV_US = "Previously merged into United States of America."
_PREV_FR = "Previously merged into France."
_PREV_NZ = "Previously merged into New Zealand."
_DOM = "Previously merged into France; split from France's multipolygon so its fauna is located in {}."
_DROPPED = "Previously unmatched and silently dropped."

# ---------------------------------------------------------------------------
# Catalogue column -> geographic unit(s).  Columns whose name already equals a
# unit name need no entry (rule ``exact``).
# ---------------------------------------------------------------------------
MAPPING_ENTRIES: tuple[MappingEntry, ...] = (
    # --- Name variants ---------------------------------------------------------
    MappingEntry("Andora", ("Andorra",), "rename"),
    MappingEntry("Antigua and Barbuda", ("Antigua and Barb.",), "rename", _DROPPED),
    MappingEntry("Bosnia and Herzegovina", ("Bosnia and Herz.",), "rename", _DROPPED),
    MappingEntry("Cape Verde", ("Cabo Verde",), "rename", _DROPPED),
    MappingEntry("Central African Republic", ("Central African Rep.",), "rename", _DROPPED),
    MappingEntry("Curacao", ("Curaçao",), "rename"),
    MappingEntry("Czech Republic", ("Czechia",), "rename"),
    MappingEntry("Democratic Republic of the Congo (Zaire)", ("Dem. Rep. Congo",), "rename"),
    MappingEntry("Dominican Republic", ("Dominican Rep.",), "rename", _DROPPED),
    MappingEntry("Equatorial Guinea", ("Eq. Guinea",), "rename", _DROPPED),
    MappingEntry("Guinea Bissau", ("Guinea-Bissau",), "rename", _DROPPED),
    MappingEntry("Ivory Coast", ("Côte d'Ivoire",), "rename"),
    MappingEntry("Korea, South", ("South Korea",), "rename", _DROPPED),
    MappingEntry("Macedonia", ("North Macedonia",), "rename"),
    MappingEntry("Marshall Islands", ("Marshall Is.",), "rename", _DROPPED),
    MappingEntry("Micronesia, Federated States of", ("Micronesia",), "rename", _DROPPED),
    MappingEntry("Myanmar (Burma)", ("Myanmar",), "rename"),
    MappingEntry("Saint Kitts and Nevis", ("St. Kitts and Nevis",), "rename", _DROPPED),
    MappingEntry("Saint Vincent and the Grenadines", ("St. Vin. and Gren.",), "rename", _DROPPED),
    MappingEntry("Sao Tome and Principe", ("São Tomé and Principe",), "rename"),
    MappingEntry("Solomon Islands", ("Solomon Is.",), "rename", _DROPPED),
    MappingEntry("Swaziland", ("eSwatini",), "rename", _DROPPED),
    MappingEntry(
        "Timor", ("Timor-Leste",), "rename",
        "Interpreted as the country Timor-Leste, as in the original protocol.",
    ),
    # --- Dependent territories with their own polygon ----------------------------
    MappingEntry("Anguilla", ("Anguilla",), "territory", _PREV_UK),
    MappingEntry("Bermuda", ("Bermuda",), "territory", _PREV_UK),
    MappingEntry(
        "British Indian Ocean Territory", ("Br. Indian Ocean Ter.",), "territory",
        "Previously assigned to Mauritius, about 2,000 km away.",
    ),
    MappingEntry("Cayman Islands", ("Cayman Is.",), "territory", _PREV_UK),
    MappingEntry(
        "Cocos (Keeling) Islands", ("Indian Ocean Ter.",), "territory",
        "Natural Earth's Indian Ocean Territories unit (Cocos (Keeling) and "
        "Christmas Islands). Previously merged into Australia.",
    ),
    MappingEntry("Cook Islands (Polynesia)", ("Cook Is.",), "territory", _PREV_NZ),
    MappingEntry("French Polynesia", ("Fr. Polynesia",), "territory", _PREV_FR),
    MappingEntry("Guam", ("Guam",), "territory", _PREV_US),
    MappingEntry("Hong Kong", ("Hong Kong",), "territory", "Previously merged into China."),
    MappingEntry(
        "Mariana Islands", ("N. Mariana Is.",), "territory",
        "Guam has its own column, so the remaining Mariana Islands are the Northern "
        "Mariana Islands (e.g. Aedes agrihanensis, from Agrihan). " + _DROPPED,
    ),
    MappingEntry("Montserrat", ("Montserrat",), "territory", _PREV_UK),
    MappingEntry("New Caledonia", ("New Caledonia",), "territory", _PREV_FR),
    MappingEntry("Niue", ("Niue",), "territory", _PREV_NZ),
    MappingEntry("Puerto Rico", ("Puerto Rico",), "territory", _PREV_US),
    MappingEntry("Turks and Caicos Islands", ("Turks and Caicos Is.",), "territory", _PREV_UK),
    MappingEntry(
        "Virgin Islands", ("U.S. Virgin Is.",), "territory",
        "Interpreted as the U.S. Virgin Islands, as in the original protocol. " + _PREV_US,
    ),
    # --- French overseas departments ----------------------------------------------
    MappingEntry("French Guiana", ("French Guiana",), "overseas_department", _DOM.format("South America")),
    MappingEntry("Guadeloupe", ("Guadeloupe",), "overseas_department", _DOM.format("the Lesser Antilles")),
    MappingEntry("Martinique", ("Martinique",), "overseas_department", _DOM.format("the Lesser Antilles")),
    MappingEntry("Reunion", ("Réunion",), "overseas_department", _DOM.format("the Indian Ocean")),
    # --- Places without their own polygon ---------------------------------------------
    MappingEntry("Andaman Islands", ("India",), "contained"),
    MappingEntry(
        "Borneo û Brunei", ("Brunei",), "contained",
        "The header byte 0xFB (read as 'û' under latin-1) stands for a dash. " + _DROPPED,
    ),
    MappingEntry("Borneo - Sabah & Sarawak, Malaysia (under construction)", ("Malaysia",), "contained"),
    MappingEntry("New Guinea (Island) - Papua New Guinea", ("Papua New Guinea",), "contained"),
    MappingEntry(
        "New Guinea (Island) - West Papua (Indonesia) (under construction)", ("Indonesia",), "contained",
    ),
    MappingEntry(
        "United States, Alaska (under construction)", ("United States of America",), "contained", _DROPPED,
    ),
    MappingEntry(
        "United States, contiguous lower 48", ("United States of America",), "contained", _DROPPED,
    ),
    # --- Principal unit plus minor appended areas -----------------------------------------
    MappingEntry("Israel (and Gaza Strip & West Bank)", ("Israel",), "primary"),
    MappingEntry(
        "Madagascar (includes Glorioso, Juan De Nova Is. and Mayotte)", ("Madagascar",), "primary", _DROPPED,
    ),
    MappingEntry(
        "Samoa (Ind. State of Samoa, American Samoa, Western Samoa)", ("Samoa",), "primary", _DROPPED,
    ),
    MappingEntry(
        "United Kingdom (includes Guernsey, Jersey, Isle of Man)", ("United Kingdom",), "primary",
        _DROPPED + " The model's 'United Kingdom' previously held only the Caribbean territories.",
    ),
    # --- Aggregate regions duplicated to their constituents -------------------------------
    MappingEntry(
        "Antilles, Lesser (see also St. Kitts, St. Lucian, St. Vincent and the Grenadines)",
        ("Antigua and Barb.", "Dominica", "Grenada", "Saint Lucia", "St. Vin. and Gren.", "St. Kitts and Nevis"),
        "split",
        "Independent Lesser Antillean states, as in the original protocol. " + _DROPPED,
    ),
    MappingEntry("Borneo (island)", ("Brunei", "Malaysia", "Indonesia"), "split"),
    MappingEntry("British East Africa", ("Kenya", "Uganda", "Tanzania"), "split"),
    MappingEntry("British West Africa", ("Nigeria", "Ghana", "Sierra Leone", "Gambia"), "split"),
    MappingEntry(
        "Polynesian Islands (Howland, Jarvis, Johnston Atol, Pitcairn, Wallis & Futuna)",
        ("U.S. Minor Outlying Is.", "Pitcairn Is.", "Wallis and Futuna Is."),
        "split",
        "Assigned to the polygons that contain the named islands rather than to their "
        "sovereigns (USA, France, UK). Holds the only record of Aedes futunae. " + _DROPPED,
    ),
    MappingEntry(
        "Turkistan", ("Kazakhstan", "Uzbekistan", "Turkmenistan", "Kyrgyzstan", "Tajikistan"), "split",
    ),
    MappingEntry("Yugoslavia (Serbia and Montenegro)", ("Serbia", "Montenegro"), "split"),
    # --- Explicit exclusions ---------------------------------------------------------------
    MappingEntry(
        "South China Sea Islands (Paracel, Spratly, Tokelau)", (), "exclude",
        "Single record (Aedes polynesiensis), a Polynesian species that is "
        "attributable to Tokelau.  Tokelau has no polygon of its own: it lies inside "
        "New Zealand's multipolygon, whose representative point is on South Island.  "
        "The original assignment to China, Vietnam and the Philippines was "
        "biologically implausible.  The species keeps 8 other records.",
    ),
)

#: ``{catalogue column: [unit, ...]}``; ``None`` for explicitly excluded columns.
COUNTRY_MAPPING: dict[str, list[str] | None] = {
    e.source: (list(e.targets) if e.targets else None) for e in MAPPING_ENTRIES
}

#: ``{duplicate catalogue name: accepted name}``.  *Cellia* is a subgenus of
#: *Anopheles*, and the catalogue lists these ten species under both names.  Each
#: pair corresponds to one valid species in the Mosquito Taxonomic Inventory
#: (R. E. Harbach, valid species list of 23 December 2026).
SPECIES_SYNONYMS: dict[str, str] = {
    f"Cellia {epithet}": f"Anopheles {epithet}"
    for epithet in (
        "cinereus", "garnhami", "ludlowae", "novaguinensis", "rhodesiensis",
        "rufipes", "sergentii", "tessellatus", "turkhudi", "wellcomei",
    )
}

_UNNAMED = re.compile(r"^Unnamed: \d+$")


def load_raw_species_table(path: str | Path) -> pd.DataFrame:
    """Read the raw catalogue export (latin-1), stripping stray whitespace.

    Header whitespace is stripped, so ``'Costa Rica '`` becomes ``'Costa Rica'``.
    Empty cells are read as 0.
    """
    df = pd.read_csv(path, encoding="latin1")
    df.columns = [str(c).strip() for c in df.columns]
    if SPECIES_COL not in df.columns:
        raise ValueError(f"Expected a {SPECIES_COL!r} column in {path}")
    df[SPECIES_COL] = df[SPECIES_COL].astype(str).str.strip()
    if df[SPECIES_COL].duplicated().any():
        dupes = df.loc[df[SPECIES_COL].duplicated(), SPECIES_COL].tolist()
        raise ValueError(f"Duplicated species names: {dupes[:10]}")
    return df


def merge_synonyms(presence: pd.DataFrame, synonyms: dict[str, str] = SPECIES_SYNONYMS) -> pd.DataFrame:
    """Merge rows listed under a duplicate name into the accepted name.

    A merged species is present wherever either name is recorded.  Row order is
    kept.  A duplicate whose accepted name is not in the table is renamed.
    """
    names = presence.index.to_series().replace(synonyms)
    if not names.duplicated().any():
        return presence.set_axis(pd.Index(names.to_numpy(), name=presence.index.name), axis=0)
    merged = presence.groupby(names.to_numpy(), sort=False).max()
    # An accepted name keeps its own position, not that of its duplicate.
    kept = presence.index[presence.index == names.to_numpy()].tolist()
    order = kept + merged.index.difference(kept, sort=False).tolist()
    return merged.loc[order].rename_axis(presence.index.name)


def harmonize_species_table(
    raw: pd.DataFrame,
    unit_names: list[str] | set[str],
    *,
    entries: tuple[MappingEntry, ...] = MAPPING_ENTRIES,
    exclude_rules: tuple[str, ...] = (),
    require_all_sources: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map catalogue columns onto geographic units as binary presence/absence.

    Parameters
    ----------
    raw : DataFrame
        Output of :func:`load_raw_species_table`.
    unit_names : collection of str
        Valid geographic-unit names (from :func:`.network.load_geographic_units`).
    entries : tuple of MappingEntry
        Mapping table (default :data:`MAPPING_ENTRIES`).
    exclude_rules : tuple of str
        Rules whose columns are left out.  ``("split",)`` drops every record
        that came from an aggregate region; it is used for robustness checks.
    require_all_sources : bool
        Raise if a mapping entry names a column absent from *raw*.  This guards
        against key typos such as literal quote characters.

    Returns
    -------
    presence : DataFrame
        Species (rows) x units (columns), ``int8`` 0/1.  Only units with at
        least one record are kept; columns are sorted alphabetically.
        Duplicate names are merged (:func:`merge_synonyms`).
    audit : DataFrame
        One row per catalogue column: ``source_column``, ``n_records``
        (before duplicate names are merged), ``rule``, ``targets``, ``note``.

    Raises
    ------
    ValueError
        On an unmapped populated column, a missing mapping key, an invalid
        target, or an ignored column that unexpectedly holds records.
    """
    units = set(unit_names)
    lookup = {e.source: e for e in entries}

    bad_targets = sorted({(e.source, t) for e in entries for t in e.targets if t not in units})
    if bad_targets:
        raise ValueError(f"Mapping targets that are not geographic units: {bad_targets}")

    columns = [c for c in raw.columns if c != SPECIES_COL]
    if require_all_sources:
        missing = sorted(set(lookup) - set(columns))
        if missing:
            raise ValueError(f"Mapping keys not found among the table's columns: {missing}")

    values = raw[columns].apply(pd.to_numeric, errors="raise").fillna(0)
    present = values.gt(0)

    merged: dict[str, pd.Series] = {}
    audit_rows: list[dict] = []
    unmatched: list[tuple[str, int]] = []

    for col in columns:
        n_records = int(present[col].sum())
        if col in lookup:
            entry = lookup[col]
            rule, targets, note = entry.rule, entry.targets, entry.note
        elif col in units:
            rule, targets, note = "exact", (col,), ""
        elif _UNNAMED.match(col):
            if n_records:
                raise ValueError(f"Unnamed column {col!r} holds {n_records} records")
            rule, targets, note = "ignored", (), "Empty column created by a trailing comma in the header."
        else:
            unmatched.append((col, n_records))
            continue

        used = rule not in ("exclude", "ignored") and rule not in exclude_rules
        if used:
            for t in targets:
                merged[t] = (merged[t] | present[col]) if t in merged else present[col].copy()
        audit_rows.append(
            {
                "source_column": col,
                "n_records": n_records,
                "rule": rule,
                "targets": "; ".join(targets),
                "used": used,
                "note": note,
            }
        )

    if unmatched:
        raise ValueError(f"Catalogue columns with no mapping rule: {unmatched}")

    presence = pd.DataFrame(
        {unit: s.to_numpy() for unit, s in merged.items()},
        index=pd.Index(raw[SPECIES_COL].to_numpy(), name=SPECIES_COL),
    ).astype("int8")
    presence = presence.loc[:, presence.sum(axis=0) > 0]
    presence = merge_synonyms(presence[sorted(presence.columns)])
    audit = pd.DataFrame(audit_rows)
    return presence, audit


def load_and_harmonize_species_data(
    species_csv: str | Path,
    unit_names: list[str] | set[str],
    *,
    exclude_rules: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw species CSV and harmonise it (see :func:`harmonize_species_table`)."""
    raw = load_raw_species_table(species_csv)
    return harmonize_species_table(raw, unit_names, exclude_rules=exclude_rules)
