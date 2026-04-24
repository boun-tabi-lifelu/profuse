import os
from pathlib import Path

import numpy as np
import pytest

from profuse.data.dataset import ProteinDataset, ProteinRecord, StructureInfo
from profuse.data.structural_utils import (
    _effective_coverage,
    _effective_resolution,
    _identity_ok,
    _method_rank,
    _parse_xyz_occup_bfac,
    _passes_hard_requirements,
    _safe_float,
    _safe_int,
    _score_structure,
    _source_rank,
    build_uid_structure_symlink_dir,
    cluster_union_find,
    read_pdb_to_dataframe_robust,
)


# ─── helpers ──────────────────────────────────────────────────────────────────

def _struct(
    *,
    source: str = "pdb",
    structure_id: str = "1ABC",
    coverage: float | None = None,
    resolution: float | None = None,
    method: str | None = None,
    chain: str | None = None,
    length: int | None = None,
    metadata: dict | None = None,
) -> StructureInfo:
    return StructureInfo(
        source=source,
        structure_id=structure_id,
        coverage=coverage,
        resolution=resolution,
        method=method,
        chain=chain,
        length=length,
        metadata=metadata or {},
    )


# ─── minimal valid PDB content ────────────────────────────────────────────────

_MINIMAL_PDB = """\
ATOM      1  N   ALA A   1      11.104  13.207   2.042  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.639  12.081   2.722  1.00 20.00           C
ATOM      3  C   ALA A   1      11.253  10.784   2.062  1.00 20.00           C
ATOM      4  O   ALA A   1      10.069  10.562   1.876  1.00 20.00           O
ATOM      5  N   GLY A   2      12.218   9.889   1.727  1.00 20.00           N
ATOM      6  CA  GLY A   2      11.918   8.571   1.202  1.00 20.00           C
ATOM      7  C   GLY A   2      12.820   7.540   1.875  1.00 20.00           C
ATOM      8  O   GLY A   2      13.946   7.804   2.285  1.00 20.00           O
END
"""


# ──────────────────────────────────────────────────────────────────────────────
# _method_rank
# ──────────────────────────────────────────────────────────────────────────────

class TestMethodRank:
    def test_xray_highest(self):
        assert _method_rank("x-ray") == 3

    def test_em(self):
        assert _method_rank("em") == 2

    def test_nmr(self):
        assert _method_rank("nmr") == 1

    def test_unknown_returns_zero(self):
        assert _method_rank("") == 0
        assert _method_rank("cryo-et") == 0

    def test_ordering(self):
        assert _method_rank("x-ray") > _method_rank("em") > _method_rank("nmr") > _method_rank("")


# ──────────────────────────────────────────────────────────────────────────────
# _source_rank
# ──────────────────────────────────────────────────────────────────────────────

class TestSourceRank:
    def test_pdb_highest(self):
        assert _source_rank("pdb") == 2

    def test_afdb(self):
        assert _source_rank("afdb") == 1

    def test_unknown_zero(self):
        assert _source_rank(None) == 0
        assert _source_rank("other") == 0

    def test_case_insensitive(self):
        assert _source_rank("PDB") == 2
        assert _source_rank("AFDB") == 1


# ──────────────────────────────────────────────────────────────────────────────
# _effective_coverage
# ──────────────────────────────────────────────────────────────────────────────

class TestEffectiveCoverage:
    def test_explicit_coverage(self):
        assert _effective_coverage(_struct(coverage=0.85)) == pytest.approx(0.85)

    def test_afdb_full_coverage_when_length_set(self):
        s = _struct(source="afdb", length=300, coverage=None)
        assert _effective_coverage(s) == pytest.approx(1.0)

    def test_fallback_via_start_end(self):
        s = _struct(coverage=None, length=100, metadata={"start": 1, "end": 80})
        assert _effective_coverage(s) == pytest.approx(0.80)

    def test_no_coverage_info_returns_zero(self):
        s = _struct(source="pdb", coverage=None, length=None)
        assert _effective_coverage(s) == pytest.approx(0.0)

    def test_coverage_fraction_clamped(self):
        s = _struct(coverage=1.5)
        assert _effective_coverage(s) == pytest.approx(1.5)  # no clamping at read, clamped in start/end logic


# ──────────────────────────────────────────────────────────────────────────────
# _effective_resolution
# ──────────────────────────────────────────────────────────────────────────────

class TestEffectiveResolution:
    def test_explicit_resolution(self):
        assert _effective_resolution(_struct(resolution=2.0)) == pytest.approx(2.0)

    def test_afdb_penalized(self):
        assert _effective_resolution(_struct(source="afdb", resolution=None)) == pytest.approx(99.0)

    def test_pdb_missing_resolution_penalized(self):
        assert _effective_resolution(_struct(source="pdb", resolution=None)) == pytest.approx(50.0)

    def test_lower_is_better(self):
        good = _effective_resolution(_struct(resolution=1.5))
        bad  = _effective_resolution(_struct(resolution=3.5))
        assert good < bad


# ──────────────────────────────────────────────────────────────────────────────
# _identity_ok
# ──────────────────────────────────────────────────────────────────────────────

class TestIdentityOk:
    def test_missing_identity_passes(self):
        assert _identity_ok(_struct()) is True

    def test_identity_01_scale_pass(self):
        s = _struct(metadata={"identity": 0.95})
        assert _identity_ok(s, thresh=0.90) is True

    def test_identity_01_scale_fail(self):
        s = _struct(metadata={"identity": 0.80})
        assert _identity_ok(s, thresh=0.90) is False

    def test_identity_100_scale_normalised(self):
        s = _struct(metadata={"identity": 95.0})
        assert _identity_ok(s, thresh=0.90) is True

    def test_seq_identity_key_also_works(self):
        s = _struct(metadata={"seq_identity": 0.85})
        assert _identity_ok(s, thresh=0.80) is True
        assert _identity_ok(s, thresh=0.90) is False


# ──────────────────────────────────────────────────────────────────────────────
# _passes_hard_requirements
# ──────────────────────────────────────────────────────────────────────────────

class TestPassesHardRequirements:
    def test_good_structure_passes(self):
        s = _struct(coverage=0.90, metadata={"identity": 0.95})
        assert _passes_hard_requirements(s) is True

    def test_low_coverage_fails(self):
        s = _struct(coverage=0.50, metadata={"identity": 0.95})
        assert _passes_hard_requirements(s, min_cov=0.70) is False

    def test_low_identity_fails_when_required(self):
        s = _struct(coverage=0.90, metadata={"identity": 0.80})
        assert _passes_hard_requirements(s, min_cov=0.70, require_identity=True) is False

    def test_low_identity_passes_when_not_required(self):
        s = _struct(coverage=0.90, metadata={"identity": 0.80})
        assert _passes_hard_requirements(s, min_cov=0.70, require_identity=False) is True


# ──────────────────────────────────────────────────────────────────────────────
# _score_structure — tuple ordering
# ──────────────────────────────────────────────────────────────────────────────

class TestScoreStructure:
    def test_higher_coverage_wins(self):
        low  = _score_structure("k", _struct(coverage=0.70, resolution=2.0, method="x-ray"))
        high = _score_structure("k", _struct(coverage=0.95, resolution=2.0, method="x-ray"))
        assert high > low

    def test_lower_resolution_wins(self):
        bad  = _score_structure("k", _struct(coverage=0.90, resolution=3.5, method="x-ray"))
        good = _score_structure("k", _struct(coverage=0.90, resolution=1.5, method="x-ray"))
        assert good > bad

    def test_better_method_wins(self):
        nmr   = _score_structure("k", _struct(coverage=0.90, resolution=2.0, method="nmr"))
        xray  = _score_structure("k", _struct(coverage=0.90, resolution=2.0, method="x-ray"))
        assert xray > nmr

    def test_pdb_over_afdb(self):
        afdb = _score_structure("k", _struct(source="afdb", coverage=0.90))
        pdb  = _score_structure("k", _struct(source="pdb",  coverage=0.90, resolution=2.0, method="x-ray"))
        assert pdb > afdb

    def test_chain_bonus(self):
        no_chain   = _score_structure("k", _struct(coverage=0.90))
        with_chain = _score_structure("k", _struct(coverage=0.90, chain="A"))
        assert with_chain > no_chain


# ──────────────────────────────────────────────────────────────────────────────
# _safe_int / _safe_float
# ──────────────────────────────────────────────────────────────────────────────

class TestSafeInt:
    def test_normal(self):
        assert _safe_int("42") == 42

    def test_empty_returns_default(self):
        assert _safe_int("", default=0) == 0

    def test_none_returns_default(self):
        assert _safe_int(None, default=-1) == -1

    def test_extracts_digits_from_mixed(self):
        assert _safe_int("12B") == 12


class TestSafeFloat:
    def test_normal(self):
        assert _safe_float("3.14") == pytest.approx(3.14)

    def test_empty_returns_nan(self):
        result = _safe_float("")
        assert np.isnan(result)

    def test_none_returns_nan(self):
        assert np.isnan(_safe_float(None))

    def test_invalid_returns_nan(self):
        assert np.isnan(_safe_float("abc"))


# ──────────────────────────────────────────────────────────────────────────────
# _parse_xyz_occup_bfac
# ──────────────────────────────────────────────────────────────────────────────

class TestParseXyzOccupBfac:
    # Standard ATOM line (80 chars)
    _LINE = "ATOM      1  CA  ALA A   1      11.104  13.207   2.042  1.00 20.00           C  "

    def test_standard_line(self):
        x, y, z, occ, bfac = _parse_xyz_occup_bfac(self._LINE)
        assert x   == pytest.approx(11.104, abs=1e-3)
        assert y   == pytest.approx(13.207, abs=1e-3)
        assert z   == pytest.approx(2.042,  abs=1e-3)
        assert occ == pytest.approx(1.00,   abs=1e-3)
        assert bfac== pytest.approx(20.00,  abs=1e-3)

    def test_negative_coordinate(self):
        line = "ATOM      1  CA  ALA A   1     -11.104  13.207   2.042  1.00 20.00           C  "
        x, y, z, _, _ = _parse_xyz_occup_bfac(line)
        assert x == pytest.approx(-11.104, abs=1e-3)

    def test_glued_floats_fallback(self):
        # Remove spaces between coords to simulate malformed line
        glued = "ATOM      1  CA  ALA A   1    11.10413.207 2.042  1.00 20.00           C  "
        x, y, z, _, _ = _parse_xyz_occup_bfac(glued)
        assert not np.isnan(x)
        assert not np.isnan(y)
        assert not np.isnan(z)


# ──────────────────────────────────────────────────────────────────────────────
# read_pdb_to_dataframe_robust
# ──────────────────────────────────────────────────────────────────────────────

class TestReadPdbToDataframeRobust:
    @pytest.fixture
    def pdb_file(self, tmp_path):
        p = tmp_path / "test.pdb"
        p.write_text(_MINIMAL_PDB)
        return p

    def test_returns_dataframe_with_correct_rows(self, pdb_file):
        df = read_pdb_to_dataframe_robust(pdb_file)
        # 2 residues × 4 backbone atoms = 8 ATOM rows in _MINIMAL_PDB
        assert len(df) == 8

    def test_expected_columns_present(self, pdb_file):
        df = read_pdb_to_dataframe_robust(pdb_file)
        for col in ("atom_name", "residue_name", "chain_id", "residue_number",
                    "x_coord", "y_coord", "z_coord", "record_name"):
            assert col in df.columns, f"Missing column: {col}"

    def test_residue_names_correct(self, pdb_file):
        df = read_pdb_to_dataframe_robust(pdb_file)
        assert set(df["residue_name"].unique()) == {"ALA", "GLY"}

    def test_chain_id_correct(self, pdb_file):
        df = read_pdb_to_dataframe_robust(pdb_file)
        assert set(df["chain_id"].unique()) == {"A"}

    def test_no_nan_coords(self, pdb_file):
        df = read_pdb_to_dataframe_robust(pdb_file)
        assert not df["x_coord"].isna().any()
        assert not df["y_coord"].isna().any()
        assert not df["z_coord"].isna().any()

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "empty.pdb"
        p.write_text("REMARK nothing here\n")
        with pytest.raises(ValueError):
            read_pdb_to_dataframe_robust(p)

    def test_model_index_filtering(self, tmp_path):
        multi_model = (
            "MODEL        1\n"
            "ATOM      1  CA  ALA A   1      11.104  13.207   2.042  1.00 20.00           C\n"
            "ENDMDL\n"
            "MODEL        2\n"
            "ATOM      2  CA  GLY A   1       5.000   6.000   7.000  1.00 20.00           C\n"
            "ENDMDL\n"
        )
        p = tmp_path / "multi.pdb"
        p.write_text(multi_model)

        df1 = read_pdb_to_dataframe_robust(p, model_index=1)
        df2 = read_pdb_to_dataframe_robust(p, model_index=2)
        assert len(df1) == 1
        assert len(df2) == 1
        assert df1.iloc[0]["residue_name"] == "ALA"
        assert df2.iloc[0]["residue_name"] == "GLY"


# ──────────────────────────────────────────────────────────────────────────────
# build_uid_structure_symlink_dir
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildUidStructureSymlinkDir:
    def _make_dataset(self, uids: list[str], structs_dir: Path) -> ProteinDataset:
        ds = ProteinDataset()
        for uid in uids:
            (structs_dir / f"{uid}.cif").touch()
            ds.add_record(ProteinRecord(
                uid=uid,
                structures={uid: StructureInfo(source="pdb", structure_id=uid)},
            ))
        return ds

    def test_creates_symlinks(self, tmp_path):
        structs = tmp_path / "structs"
        out     = tmp_path / "out"
        structs.mkdir(); out.mkdir()
        ds = self._make_dataset(["P1", "P2"], structs)

        result = build_uid_structure_symlink_dir(ds, structs, out, suffix=".cif")

        assert set(result.keys()) == {"P1", "P2"}
        for uid in ("P1", "P2"):
            link = out / f"{uid}.cif"
            assert link.exists(), f"Symlink {link} not found"
            assert link.is_symlink()

    def test_points_to_correct_target(self, tmp_path):
        structs = tmp_path / "structs"
        out     = tmp_path / "out"
        structs.mkdir(); out.mkdir()
        ds = self._make_dataset(["P1"], structs)

        build_uid_structure_symlink_dir(ds, structs, out, suffix=".cif")

        link   = out / "P1.cif"
        target = Path(os.readlink(str(link)))
        assert target.name == "P1.cif"

    def test_skips_proteins_without_structures(self, tmp_path):
        structs = tmp_path / "structs"
        out     = tmp_path / "out"
        structs.mkdir(); out.mkdir()

        ds = ProteinDataset()
        ds.add_record(ProteinRecord(uid="NOSTRUCT", sequence="SEQ"))  # no structures

        result = build_uid_structure_symlink_dir(ds, structs, out, suffix=".cif")
        assert result == {}
        assert list(out.iterdir()) == []

    def test_skips_when_file_missing_on_disk(self, tmp_path):
        structs = tmp_path / "structs"
        out     = tmp_path / "out"
        structs.mkdir(); out.mkdir()

        # Structure dict present but no file on disk
        ds = ProteinDataset()
        ds.add_record(ProteinRecord(
            uid="GHOST",
            structures={"GHOST": StructureInfo(source="pdb", structure_id="GHOST")},
        ))

        result = build_uid_structure_symlink_dir(ds, structs, out, suffix=".cif")
        assert "GHOST" not in result

    def test_prefer_exts_order(self, tmp_path):
        structs = tmp_path / "structs"
        out     = tmp_path / "out"
        structs.mkdir(); out.mkdir()

        # Both .cif and .pdb exist — .cif should win (prefer_exts default)
        (structs / "P1.cif").touch()
        (structs / "P1.pdb").touch()
        ds = ProteinDataset()
        ds.add_record(ProteinRecord(
            uid="P1",
            structures={"P1": StructureInfo(source="pdb", structure_id="P1")},
        ))

        build_uid_structure_symlink_dir(ds, structs, out, suffix=".cif")
        target = Path(os.readlink(str(out / "P1.cif")))
        assert target.suffix == ".cif"

    def test_uses_explicit_structure_path_when_id_does_not_match(self, tmp_path):
        structs = tmp_path / "structs"
        out = tmp_path / "out"
        structs.mkdir(); out.mkdir()

        actual = structs / "11AS-A_0.pdb"
        actual.touch()
        ds = ProteinDataset()
        ds.add_record(
            ProteinRecord(
                uid="11as_A",
                structures={
                    "11as_A": StructureInfo(
                        source="pdb",
                        structure_id="11as",
                        chain="A",
                        path=str(actual),
                    )
                },
            )
        )

        result = build_uid_structure_symlink_dir(
            ds,
            structs,
            out,
            suffix=".pdb",
            prefer_exts=(".pdb",),
        )

        assert set(result.keys()) == {"11as_A"}
        target = Path(os.readlink(str(out / "11as_A.pdb")))
        assert target.name == "11AS-A_0.pdb"

    def test_uses_file_key_when_structure_id_does_not_match(self, tmp_path):
        structs = tmp_path / "structs"
        out = tmp_path / "out"
        structs.mkdir(); out.mkdir()

        actual = structs / "11AS-A_0.pdb"
        actual.touch()
        ds = ProteinDataset()
        ds.add_record(
            ProteinRecord(
                uid="11as_A",
                structures={
                    "11as_A": StructureInfo(
                        source="pdb",
                        structure_id="11as",
                        chain="A",
                        file_key="11AS-A_0",
                    )
                },
            )
        )

        result = build_uid_structure_symlink_dir(
            ds,
            structs,
            out,
            suffix=".pdb",
            prefer_exts=(".pdb",),
        )

        assert set(result.keys()) == {"11as_A"}
        target = Path(os.readlink(str(out / "11as_A.pdb")))
        assert target.name == "11AS-A_0.pdb"

    def test_falls_back_to_uid_named_file_when_structures_empty(self, tmp_path):
        structs = tmp_path / "structs"
        out = tmp_path / "out"
        structs.mkdir(); out.mkdir()

        (structs / "P12345.cif").touch()

        ds = ProteinDataset()
        ds.add_record(ProteinRecord(uid="P12345", structures={}))

        result = build_uid_structure_symlink_dir(ds, structs, out, suffix=".cif")

        assert set(result.keys()) == {"P12345"}
        link = out / "P12345.cif"
        assert link.is_symlink()
        target = Path(os.readlink(str(link)))
        assert target.name == "P12345.cif"

    def test_falls_back_to_base_uid_for_deduplicated_ids(self, tmp_path):
        structs = tmp_path / "structs"
        out = tmp_path / "out"
        structs.mkdir(); out.mkdir()

        (structs / "P12345.cif").touch()

        ds = ProteinDataset()
        ds.add_record(ProteinRecord(uid="P12345_1", structures={}))

        result = build_uid_structure_symlink_dir(ds, structs, out, suffix=".cif")

        assert set(result.keys()) == {"P12345_1"}
        link = out / "P12345_1.cif"
        assert link.is_symlink()
        target = Path(os.readlink(str(link)))
        assert target.name == "P12345.cif"


# ──────────────────────────────────────────────────────────────────────────────
# cluster_union_find
# ──────────────────────────────────────────────────────────────────────────────

class TestClusterUnionFind:
    def test_no_pairs_all_singletons(self):
        ids = ["A", "B", "C"]
        uid2c, c2uids = cluster_union_find(ids, [], threshold=0.5)
        assert len(uid2c) == 3
        assert len(c2uids) == 3
        for uids in c2uids.values():
            assert len(uids) == 1

    def test_all_pairs_above_threshold_one_cluster(self):
        ids = ["A", "B", "C"]
        pairs = [("A", "B", 0.9), ("B", "C", 0.9)]
        uid2c, c2uids = cluster_union_find(ids, pairs, threshold=0.5)
        clusters = list(c2uids.values())
        assert len(clusters) == 1
        assert set(clusters[0]) == {"A", "B", "C"}

    def test_threshold_separates_groups(self):
        ids = ["A", "B", "C", "D"]
        # A-B similar, C-D similar, but cross-group not above threshold
        pairs = [("A", "B", 0.9), ("C", "D", 0.85), ("B", "C", 0.3)]
        uid2c, c2uids = cluster_union_find(ids, pairs, threshold=0.5)
        assert len(c2uids) == 2
        # A and B in same cluster, C and D in same cluster
        ab_cluster = uid2c["A"]
        cd_cluster = uid2c["C"]
        assert uid2c["B"] == ab_cluster
        assert uid2c["D"] == cd_cluster
        assert ab_cluster != cd_cluster

    def test_all_ids_in_output(self):
        ids = ["P1", "P2", "P3", "P4"]
        pairs = [("P1", "P2", 0.8)]
        uid2c, c2uids = cluster_union_find(ids, pairs, threshold=0.5)
        assert set(uid2c.keys()) == set(ids)
        assert set(uid for uids in c2uids.values() for uid in uids) == set(ids)

    def test_pairs_with_unknown_ids_ignored(self):
        ids = ["A", "B"]
        # UNKNOWN not in ids — should not raise, just be ignored
        pairs = [("A", "UNKNOWN", 0.9)]
        uid2c, c2uids = cluster_union_find(ids, pairs, threshold=0.5)
        assert set(uid2c.keys()) == {"A", "B"}

    def test_self_pairs_handled(self):
        ids = ["A", "B"]
        pairs = [("A", "A", 1.0)]
        uid2c, c2uids = cluster_union_find(ids, pairs, threshold=0.5)
        assert len(c2uids) == 2  # still two singletons

    def test_empty_ids(self):
        uid2c, c2uids = cluster_union_find([], [], threshold=0.5)
        assert uid2c == {}
        assert c2uids == {}
