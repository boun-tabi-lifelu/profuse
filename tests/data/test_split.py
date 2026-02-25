from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from profuse.data.dataset import GOAnnotation, ProteinDataset, ProteinRecord
from profuse.data.split import (
    RandomSplit,
    RunnerConfig,
    SequenceSimilaritySplit,
    SpeciesSplit,
    SplitContext,
    SplitType,
    StructuralSimilaritySplit,
    TemporalSplit,
    ThreeWayTemporalSplit,
    load_dataset_any,
    run_split_from_paths,
)


def _record(
    uid: str,
    *,
    sequence: str | None = None,
    anns: list[tuple[str, str]] | None = None,
    taxon_id: str | None = None,
    taxon_name: str | None = None,
) -> ProteinRecord:
    return ProteinRecord(
        uid=uid,
        sequence=sequence or f"SEQ_{uid}",
        go_annotations=[
            GOAnnotation(term_id=term_id, aspect=aspect, evidence_code=["EXP"])
            for term_id, aspect in (anns or [])
        ],
        taxon_id=taxon_id,
        taxon_name=taxon_name,
    )


def _dataset(uids: list[str]) -> ProteinDataset:
    ds = ProteinDataset()
    for uid in uids:
        ds.add_record(_record(uid))
    return ds


class TestSplitTypes:
    def test_enum_values(self):
        assert SplitType.RANDOM.value == "random"
        assert SplitType.SPECIES.value == "species"
        assert SplitType.TEMPORAL.value == "temporal"
        assert SplitType.THREE_WAY_TEMPORAL.value == "three_way_temporal"
        assert SplitType.SEQUENCE_SIMILARITY.value == "sequence_similarity"
        assert SplitType.STRUCTURAL_SIMILARITY.value == "structural_similarity"


class TestRandomSplit:
    def test_three_way_split_ids_small_dataset_raises(self):
        with pytest.raises(ValueError, match="Dataset too small"):
            RandomSplit.three_way_split_ids(["P1", "P2"], test_ratio=0.2, val_ratio=0.2, seed=1)

    def test_split_sets_partitions_and_metadata(self):
        ds = _dataset([f"P{i:03d}" for i in range(30)])
        split = RandomSplit(test_ratio=0.2, val_ratio=0.2, seed=7)

        result = split.split(ds)

        train_ids = set(result.train.get_protein_ids())
        val_ids = set(result.val.get_protein_ids())
        test_ids = set(result.test.get_protein_ids())

        assert len(train_ids | val_ids | test_ids) == 30
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

        for rec in result.train.records.values():
            assert rec.metadata["split"] == "train"
            assert rec.metadata["splits"]["random"]["partition"] == "train"
        for rec in result.val.records.values():
            assert rec.metadata["split"] == "val"
            assert rec.metadata["splits"]["random"]["partition"] == "val"
        for rec in result.test.records.values():
            assert rec.metadata["split"] == "test"
            assert rec.metadata["splits"]["random"]["partition"] == "test"


class TestTemporalSplit:
    def test_requires_t1_context(self):
        with pytest.raises(ValueError, match="context.dataset_t1"):
            TemporalSplit().split(_dataset(["P1", "P2", "P3"]))

    def test_nk_lk_classification(self):
        t0 = ProteinDataset()
        t1 = ProteinDataset()

        # unchanged
        t0.add_record(_record("A1", anns=[("GO:OLD_A", "BPO")]))
        t1.add_record(_record("A1", anns=[("GO:OLD_A", "BPO")]))

        # incremental in same aspect -> not NK/LK
        t0.add_record(_record("I1", anns=[("GO:OLD_I", "BPO")]))
        t1.add_record(_record("I1", anns=[("GO:OLD_I", "BPO"), ("GO:NEW_I", "BPO")]))

        # LK: had EXP in MFO, gains BPO
        t0.add_record(_record("L1", anns=[("GO:OLD_L", "MFO")]))
        t1.add_record(_record("L1", anns=[("GO:OLD_L", "MFO"), ("GO:NEW_L", "BPO")]))

        # NK: new protein in t1
        t1.add_record(_record("N1", anns=[("GO:NEW_N", "BPO")]))

        split = TemporalSplit(test_ratio=0.0, val_ratio=0.0, seed=0)
        result = split.split(t0, SplitContext(dataset_t1=t1))

        assert set(result.test.get_protein_ids()) == {"L1", "N1"}
        assert set(result.test_subsets["LK"].get_protein_ids()) == {"L1"}
        assert set(result.test_subsets["NK"].get_protein_ids()) == {"N1"}

        lk_meta = result.test.records["L1"].metadata["splits"]["temporal"]
        assert lk_meta["is_lk"] is True
        assert "BPO" in lk_meta["lk_aspects"]

        nk_meta = result.test.records["N1"].metadata["splits"]["temporal"]
        assert nk_meta["is_nk"] is True
        assert "BPO" in nk_meta["nk_aspects"]


class TestSpeciesSplit:
    def _species_dataset(self) -> ProteinDataset:
        ds = ProteinDataset()
        for i in range(8):
            ds.add_record(_record(f"H{i:02d}", taxon_id="9606", taxon_name="Homo sapiens"))
        for i in range(5):
            ds.add_record(_record(f"M{i:02d}", taxon_id="10090", taxon_name="Mus musculus"))
        for i in range(3):
            ds.add_record(_record(f"R{i:02d}", taxon_id="10116", taxon_name="Rattus norvegicus"))
        return ds

    def test_species_split_with_aliases(self):
        ds = self._species_dataset()
        split = SpeciesSplit(species="human", test_species="mouse", val_ratio=0.25, seed=0)
        result = split.split(ds)

        train_val_ids = set(result.train.get_protein_ids()) | set(result.val.get_protein_ids())
        test_ids = set(result.test.get_protein_ids())
        assert all(uid.startswith("H") for uid in train_val_ids)
        assert all(uid.startswith("M") for uid in test_ids)
        assert "taxon_10090" in result.test_subsets

        any_train = next(iter(result.train.records.values()))
        train_meta = any_train.metadata["splits"]["species"]
        assert train_meta["group"] == "source"
        assert "human" in train_meta["source_species"]

        any_test = next(iter(result.test.records.values()))
        test_meta = any_test.metadata["splits"]["species"]
        assert test_meta["group"] == "target"
        assert test_meta["record_taxon_id"] == "10090"

    def test_species_split_uses_all_non_source_when_test_not_provided(self):
        ds = self._species_dataset()
        split = SpeciesSplit(species="9606", val_ratio=0.0, seed=0)
        result = split.split(ds)

        assert all(uid.startswith("H") for uid in result.train.get_protein_ids())
        assert set(result.test.get_protein_ids()) == {f"M{i:02d}" for i in range(5)} | {f"R{i:02d}" for i in range(3)}

    def test_species_split_rejects_overlap(self):
        ds = self._species_dataset()
        split = SpeciesSplit(species="human", test_species="9606")
        with pytest.raises(ValueError, match="overlap"):
            split.split(ds)

    def test_species_split_rejects_unknown_taxonomy(self):
        ds = self._species_dataset()
        split = SpeciesSplit(species="unknown_species_zzz", test_species="mouse")
        with pytest.raises(ValueError, match="Could not resolve species"):
            split.split(ds)


class TestThreeWayTemporalSplit:
    def test_requires_t1_and_t2(self):
        with pytest.raises(ValueError, match="dataset_t1"):
            ThreeWayTemporalSplit().split(_dataset(["P1", "P2", "P3"]))

    def test_basic_three_way(self):
        t0 = ProteinDataset()
        t1 = ProteinDataset()
        t2 = ProteinDataset()

        t0.add_record(_record("A1", anns=[("GO:A", "BPO")]))
        t1.add_record(_record("A1", anns=[("GO:A", "BPO")]))
        t2.add_record(_record("A1", anns=[("GO:A", "BPO")]))

        # appears in t1 -> val NK
        t1.add_record(_record("N1", anns=[("GO:N1", "BPO")]))
        t2.add_record(_record("N1", anns=[("GO:N1", "BPO")]))

        # appears in t2 -> test NK
        t2.add_record(_record("N2", anns=[("GO:N2", "BPO")]))

        split = ThreeWayTemporalSplit(test_ratio=0.0, val_ratio=0.0, seed=0)
        result = split.split(t0, SplitContext(dataset_t1=t1, dataset_t2=t2))

        assert set(result.train.get_protein_ids()) == {"A1"}
        assert set(result.val.get_protein_ids()) == {"N1"}
        assert set(result.test.get_protein_ids()) == {"N2"}

        val_meta = result.val.records["N1"].metadata["splits"]["three_way_temporal"]
        test_meta = result.test.records["N2"].metadata["splits"]["three_way_temporal"]
        assert val_meta["interval"] == "t0_t1"
        assert test_meta["interval"] == "t1_t2"


class TestSequenceSimilaritySplit:
    def test_split_with_mocked_similarity_ops(self, monkeypatch):
        ds = _dataset([f"P{i:02d}" for i in range(9)])

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        def fake_filter(train_seqs, test_seqs, threshold, n_jobs):
            test_ids = sorted(test_seqs.keys())
            if threshold <= 0.5:
                return test_ids
            return test_ids[:1]

        mock_cdhit = Mock(side_effect=fake_cdhit)
        mock_filter = Mock(side_effect=fake_filter)

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", mock_cdhit)
        monkeypatch.setattr("profuse.data.split.filter_by_similarity", mock_filter)

        split = SequenceSimilaritySplit(thresholds=[0.8, 0.5], test_ratio=1 / 3, val_ratio=1 / 3, seed=1, n_jobs=1)
        result = split.split(ds)

        assert split.thresholds == [0.5, 0.8]
        assert "lt_50" in result.test_subsets
        assert "lt_80" in result.test_subsets
        assert len(result.test.records) >= 1

        some_uid = next(iter(result.test.records))
        meta = result.test.records[some_uid].metadata["splits"]["sequence_similarity"]
        assert meta["max_threshold"] == 0.8
        assert meta["min_threshold"] in {0.5, 0.8}

        assert mock_cdhit.call_count == 1
        assert mock_filter.call_count == 2

    def test_raises_on_insufficient_clusters(self, monkeypatch):
        ds = _dataset([f"P{i:02d}" for i in range(6)])

        monkeypatch.setattr(
            "profuse.data.split.cdhit_wrapper",
            lambda *args, **kwargs: (
                {uid: 0 for uid in ds.get_protein_ids()},
                {0: ds.get_protein_ids()},
            ),
        )

        split = SequenceSimilaritySplit(thresholds=[0.5], test_ratio=0.2, val_ratio=0.2)
        with pytest.raises(ValueError, match="Not enough clusters"):
            split.split(ds)


class TestStructuralSplitValidation:
    def test_requires_structures_dir(self):
        split = StructuralSimilaritySplit(thresholds=[0.5], foldseek=MagicMock())
        with pytest.raises(ValueError, match="context.structures_dir"):
            split.split(_dataset(["P1", "P2", "P3"]), SplitContext())


class TestLoadAndRunHelpers:
    def test_load_dataset_any_from_json(self, tmp_path: Path):
        ds = _dataset(["P1", "P2", "P3"])
        path = tmp_path / "dataset.json"
        ds.save(path)

        loaded = load_dataset_any(path)
        assert set(loaded.get_protein_ids()) == {"P1", "P2", "P3"}

    def test_run_split_from_paths_random(self, tmp_path: Path):
        ds = _dataset([f"P{i:02d}" for i in range(12)])
        dataset_path = tmp_path / "dataset.json"
        ds.save(dataset_path)

        out_dir = tmp_path / "split_out"
        strategy = RandomSplit(test_ratio=0.2, val_ratio=0.2, seed=3)
        cfg = RunnerConfig(
            dataset=str(dataset_path),
            output_path=str(out_dir),
            protein_ids=True,
            annotations=False,
            sequences=False,
        )

        result = run_split_from_paths(strategy, cfg)

        assert (out_dir / "train.txt").exists()
        assert (out_dir / "val.txt").exists()
        assert (out_dir / "test.txt").exists()
        assert len(result.train.records) + len(result.val.records) + len(result.test.records) == 12
