import numpy as np
import pandas as pd
import pytest

from spatial_network_prior.harmonize import (
    MAPPING_ENTRIES,
    SPECIES_SYNONYMS,
    MappingEntry,
    harmonize_species_table,
    load_raw_species_table,
    merge_synonyms,
)


def _raw(columns: dict) -> pd.DataFrame:
    df = pd.DataFrame(columns)
    df.insert(0, "Genus/Species", [f"sp{i}" for i in range(len(df))])
    return df


# ----------------------------------------------------------------------------
# Real data: the bugs found in the 2026-12 audit must stay fixed
# ----------------------------------------------------------------------------
def test_every_record_is_mapped_except_documented_exclusion(raw_species, units):
    presence, audit = harmonize_species_table(raw_species, units["NAME"].tolist())
    unused = audit.loc[~audit["used"]]
    assert set(unused["rule"]) <= {"exclude", "ignored"}
    assert unused["n_records"].sum() == 1  # the single South China Sea Islands record
    total = int(raw_species.drop(columns="Genus/Species").fillna(0).gt(0).to_numpy().sum())
    assert audit["n_records"].sum() == total
    assert set(np.unique(presence.to_numpy())) == {0, 1}
    assert (presence.sum(axis=1) > 0).all(), "every species keeps at least one record"


@pytest.mark.parametrize(
    "unit, n_species",
    [
        ("Madagascar", 248),                 # quoted key previously dropped
        ("South Korea", 54),                 # quoted key previously dropped
        ("Congo", 124),                      # previously mapped to a non-existent name
        ("Central African Rep.", 122),       # Natural Earth abbreviation
        ("United States of America", 175),   # contiguous 48 + Alaska, territories separate
        ("United Kingdom", 36),              # mainland, not the Caribbean territories
        ("France", 68),                      # metropolitan France only
        ("French Guiana", 235),              # own unit
        ("Puerto Rico", 42),                 # own unit
    ],
)
def test_previously_lost_or_misplaced_units(raw_species, units, unit, n_species):
    presence, _ = harmonize_species_table(raw_species, units["NAME"].tolist())
    assert int(presence[unit].sum()) == n_species


def test_split_rule_can_be_excluded(raw_species, units):
    full, _ = harmonize_species_table(raw_species, units["NAME"].tolist())
    nosplit, _ = harmonize_species_table(raw_species, units["NAME"].tolist(), exclude_rules=("split",))
    assert "Serbia" in full.columns and "Serbia" not in nosplit.columns  # Serbia's data are all Yugoslavia
    assert nosplit.to_numpy().sum() < full.to_numpy().sum()


# ----------------------------------------------------------------------------
# Synthetic tables
# ----------------------------------------------------------------------------
def test_quoted_header_is_matched(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text('Genus/Species,"Korea, South",Costa Rica \nsp1,1,0\nsp2,0,2\n', encoding="latin1")
    raw = load_raw_species_table(csv)
    assert "Korea, South" in raw.columns and "Costa Rica" in raw.columns
    entries = (MappingEntry("Korea, South", ("South Korea",), "rename"),)
    presence, _ = harmonize_species_table(raw, ["South Korea", "Costa Rica"], entries=entries)
    assert presence["South Korea"].tolist() == [1, 0]
    assert presence["Costa Rica"].tolist() == [0, 1]


def test_unmapped_populated_column_raises():
    raw = _raw({"Atlantis": [1, 0]})
    with pytest.raises(ValueError, match="no mapping rule"):
        harmonize_species_table(raw, ["Kenya"], entries=())


def test_invalid_target_raises():
    raw = _raw({"A": [1, 0]})
    entries = (MappingEntry("A", ("Not A Unit",), "rename"),)
    with pytest.raises(ValueError, match="not geographic units"):
        harmonize_species_table(raw, ["Kenya"], entries=entries)


def test_mapping_key_absent_from_table_raises():
    raw = _raw({"Kenya": [1, 0]})
    entries = (MappingEntry('"Korea, South"', ("Kenya",), "rename"),)
    with pytest.raises(ValueError, match="not found among the table's columns"):
        harmonize_species_table(raw, ["Kenya"], entries=entries)


def test_merge_is_logical_or_and_binary():
    raw = _raw({"Kenya": [1, 0, 0], "British East Africa": [2, 3, 0]})
    entries = (MappingEntry("British East Africa", ("Kenya", "Uganda"), "split"),)
    presence, audit = harmonize_species_table(raw, ["Kenya", "Uganda"], entries=entries)
    assert presence["Kenya"].tolist() == [1, 1, 0]
    assert presence["Uganda"].tolist() == [1, 1, 0]
    assert presence.dtypes.eq("int8").all()
    assert audit.set_index("source_column").loc["British East Africa", "n_records"] == 2


def test_unnamed_empty_column_is_ignored_but_populated_one_raises():
    ok = _raw({"Kenya": [1, 0], "Unnamed: 9": [np.nan, np.nan]})
    presence, audit = harmonize_species_table(ok, ["Kenya"], entries=())
    assert audit.set_index("source_column").loc["Unnamed: 9", "rule"] == "ignored"
    bad = _raw({"Kenya": [1, 0], "Unnamed: 9": [1, np.nan]})
    with pytest.raises(ValueError, match="Unnamed column"):
        harmonize_species_table(bad, ["Kenya"], entries=())


def test_mapping_table_is_well_formed():
    sources = [e.source for e in MAPPING_ENTRIES]
    assert len(sources) == len(set(sources))
    assert not any(s.startswith('"') for s in sources), "keys must not carry literal quote characters"


def test_duplicate_names_are_merged_into_the_accepted_name(raw_species, units):
    presence, _ = harmonize_species_table(raw_species, units["NAME"].tolist())
    assert presence.shape[0] == len(raw_species) - len(SPECIES_SYNONYMS)
    assert presence.index.is_unique
    assert not presence.index.str.startswith("Cellia ").any()
    # Kenya is recorded only as Cellia sergentii, Egypt only as Anopheles sergentii.
    assert presence.loc["Anopheles sergentii", ["Kenya", "Egypt"]].tolist() == [1, 1]


def test_merge_synonyms_takes_the_union_and_keeps_order():
    table = pd.DataFrame(
        {"X": [1, 0, 0, 1], "Y": [0, 0, 1, 0]},
        index=pd.Index(["Cellia a", "Culex b", "Anopheles a", "Cellia c"], name="Genus/Species"),
    )
    merged = merge_synonyms(table, {"Cellia a": "Anopheles a", "Cellia c": "Anopheles c"})
    assert merged.index.tolist() == ["Culex b", "Anopheles a", "Anopheles c"]
    assert merged.index.name == "Genus/Species"
    assert merged.loc["Anopheles a"].tolist() == [1, 1]
    assert merged.loc["Anopheles c"].tolist() == [1, 0]
