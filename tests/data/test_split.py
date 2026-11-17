from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pandas as pd
import pytest

from profuse.data.dataset import GOAnnotation, ProteinDataset, ProteinRecord, StructureInfo
from profuse.data.split import (
    RandomSplit,
    RunnerConfig,
    SimilarityStratifiedSplit,
    SequenceSimilaritySplit,
    SpeciesSplit,
    SplitArtifactWriter,
    SplitContext,
    TemporalSimilarityStratifiedSplit,
    SplitType,
    StructuralSimilaritySplit,
    TemporalSplit,
    ThreeWayTemporalSplit,
    _classify_similarity_bucket,
    _classify_temporal_similarity_bucket,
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
        assert SplitType.SIMILARITY_STRATIFIED.value == "similarity_stratified"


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

    @staticmethod
    def _snapshot(*records: ProteinRecord) -> ProteinDataset:
        ds = ProteinDataset()
        for rec in records:
            ds.add_record(rec)
        return ds

    @staticmethod
    def _rec(uid: str, *anns: tuple[str, str, str]) -> ProteinRecord:
        """anns: (term, aspect, evidence code)."""
        return ProteinRecord(
            uid=uid,
            sequence=f"SEQ_{uid}",
            go_annotations=[GOAnnotation(term_id=t, aspect=a, evidence_code=[c]) for t, a, c in anns],
        )

    @staticmethod
    def _terms(ds: ProteinDataset, uid: str) -> set[tuple[str, str]]:
        return {(ann.term_id, ann.aspect) for ann in ds.records[uid].go_annotations}

    def test_lk_test_record_keeps_only_new_terms_of_the_new_aspect(self):
        rec = self._rec
        t0 = self._snapshot(rec("K", ("GO:M1", "MFO", "IDA")))
        t1 = self._snapshot(rec("K", ("GO:M1", "MFO", "IDA")))
        t2 = self._snapshot(rec(
            "K",
            ("GO:M1", "MFO", "IDA"),  # known before the interval
            ("GO:M2", "MFO", "IMP"),  # new, but in an aspect that already had experimental terms
            ("GO:B1", "BPO", "IDA"),  # new in the newly annotated aspect: the LK target
            ("GO:B2", "BPO", "IEA"),  # not experimental
            ("GO:C1", "CCO", "HDA"),  # high-throughput: experimental under the default CAFA 5 rule
        ))
        context = SplitContext(dataset_t1=t1, dataset_t2=t2)

        result = ThreeWayTemporalSplit(test_ratio=0.0, val_ratio=0.0, seed=0).split(t0, context)

        assert self._terms(result.test, "K") == {("GO:B1", "BPO"), ("GO:C1", "CCO")}
        meta = result.test.records["K"].metadata["splits"]["three_way_temporal"]
        assert meta["is_lk"] and meta["lk_aspects"] == ["BPO", "CCO"]

        cafa2 = ThreeWayTemporalSplit(
            test_ratio=0.0, val_ratio=0.0, seed=0, exp_codes=ThreeWayTemporalSplit.CAFA2_EXP_CODES
        ).split(t0, context)
        assert self._terms(cafa2.test, "K") == {("GO:B1", "BPO")}
        assert cafa2.test.records["K"].metadata["splits"]["three_way_temporal"]["lk_aspects"] == ["BPO"]

    def test_val_protein_terms_do_not_reappear_in_test(self):
        rec = self._rec
        t0 = self._snapshot(rec("A1", ("GO:A", "BPO", "EXP")))
        t1 = self._snapshot(rec("A1", ("GO:A", "BPO", "EXP")), rec("V", ("GO:B0", "BPO", "IDA")))
        t2 = self._snapshot(
            rec("A1", ("GO:A", "BPO", "EXP")),
            rec("V", ("GO:B0", "BPO", "IDA"), ("GO:M1", "MFO", "IDA")),
        )

        result = ThreeWayTemporalSplit(test_ratio=0.0, val_ratio=0.0, seed=0).split(
            t0, SplitContext(dataset_t1=t1, dataset_t2=t2)
        )

        # NK in val (t0 -> t1), LK in test (t1 -> t2): each split holds only its own interval's terms
        assert self._terms(result.val, "V") == {("GO:B0", "BPO")}
        assert self._terms(result.test, "V") == {("GO:M1", "MFO")}

    def test_default_exp_codes_are_the_cafa5_rule(self):
        high_throughput = {"HTP", "HDA", "HMP", "HGI", "HEP"}
        assert TemporalSplit().exp_codes == set(TemporalSplit.CAFA2_EXP_CODES) | high_throughput
        assert ThreeWayTemporalSplit().exp_codes == TemporalSplit.EXP_CODES
        assert not TemporalSplit.CAFA2_EXP_CODES & high_throughput

    def test_nk_record_keeps_only_terms_whose_codes_count(self):
        rec = self._rec
        t0 = self._snapshot(rec("A1", ("GO:A", "BPO", "EXP")))
        t1 = self._snapshot(rec("A1", ("GO:A", "BPO", "EXP")))
        t2 = self._snapshot(
            rec("A1", ("GO:A", "BPO", "EXP")),
            rec("N", ("GO:B1", "BPO", "IDA"), ("GO:C1", "CCO", "HDA"), ("GO:M1", "MFO", "IEA")),
        )
        context = SplitContext(dataset_t1=t1, dataset_t2=t2)

        # Default (CAFA 5 rule): high-throughput HDA counts, electronic IEA never does.
        default = ThreeWayTemporalSplit(test_ratio=0.0, val_ratio=0.0, seed=0).split(t0, context)
        assert self._terms(default.test, "N") == {("GO:B1", "BPO"), ("GO:C1", "CCO")}
        meta = default.test.records["N"].metadata["splits"]["three_way_temporal"]
        assert meta["nk_aspects"] == ["BPO", "CCO"]

        cafa2 = ThreeWayTemporalSplit(
            test_ratio=0.0, val_ratio=0.0, seed=0, exp_codes=ThreeWayTemporalSplit.CAFA2_EXP_CODES
        ).split(t0, context)
        assert self._terms(cafa2.test, "N") == {("GO:B1", "BPO")}
        meta = cafa2.test.records["N"].metadata["splits"]["three_way_temporal"]
        assert meta["nk_aspects"] == ["BPO"]

    def test_two_way_lk_record_keeps_only_new_terms_of_the_new_aspect(self):
        rec = self._rec
        t0 = self._snapshot(rec("A1", ("GO:A", "BPO", "EXP")), rec("K", ("GO:M1", "MFO", "IDA")))
        t1 = self._snapshot(
            rec("A1", ("GO:A", "BPO", "EXP")),
            rec("K", ("GO:M1", "MFO", "IDA"), ("GO:M2", "MFO", "IMP"), ("GO:B1", "BPO", "IDA")),
        )

        result = TemporalSplit(test_ratio=0.0, val_ratio=0.0, seed=0).split(t0, SplitContext(dataset_t1=t1))

        assert self._terms(result.test, "K") == {("GO:B1", "BPO")}


class TestTemporalSimilarityBucketRules:
    def test_lk_is_kept_separate(self):
        assert _classify_temporal_similarity_bucket(
            is_nk=False,
            is_lk=True,
            seq_similarity=0.95,
            tm_score=0.95,
        ) == "LK"

    def test_easy_when_sequence_is_high(self):
        assert _classify_temporal_similarity_bucket(
            is_nk=True,
            is_lk=False,
            seq_similarity=0.70,
            tm_score=0.20,
        ) == "NK_easy"

    def test_easy_when_tm_score_is_very_high(self):
        assert _classify_temporal_similarity_bucket(
            is_nk=True,
            is_lk=False,
            seq_similarity=0.20,
            tm_score=0.80,
        ) == "NK_easy"

    def test_remote_when_sequence_is_twilight_zone_remote_but_structure_supported(self):
        assert _classify_temporal_similarity_bucket(
            is_nk=True,
            is_lk=False,
            seq_similarity=0.29,
            tm_score=0.60,
        ) == "NK_remote"

    def test_hard_when_sequence_is_twilight_zone_remote_and_structure_is_low(self):
        assert _classify_temporal_similarity_bucket(
            is_nk=True,
            is_lk=False,
            seq_similarity=0.29,
            tm_score=0.49,
        ) == "NK_hard"

    def test_intermediate_for_midrange_sequence_cases(self):
        assert _classify_temporal_similarity_bucket(
            is_nk=True,
            is_lk=False,
            seq_similarity=0.45,
            tm_score=0.60,
        ) == "NK_intermediate"


class TestSimilarityBucketRules:
    def test_easy_when_sequence_is_high(self):
        assert _classify_similarity_bucket(
            seq_similarity=0.70,
            tm_score=0.20,
        ) == "easy"

    def test_remote_when_sequence_is_low_and_structure_is_supported(self):
        assert _classify_similarity_bucket(
            seq_similarity=0.29,
            tm_score=0.60,
        ) == "remote"

    def test_hard_when_sequence_is_low_and_structure_is_low(self):
        assert _classify_similarity_bucket(
            seq_similarity=0.29,
            tm_score=0.49,
        ) == "hard"

    def test_intermediate_for_midrange_sequence_cases(self):
        assert _classify_similarity_bucket(
            seq_similarity=0.45,
            tm_score=0.60,
        ) == "intermediate"


class TestTemporalSimilarityStratifiedSplit:
    def test_uses_train_and_val_as_similarity_reference(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        train_ds = ProteinDataset(
            records={
                "TRN1": ProteinRecord(
                    uid="TRN1",
                    sequence="AAAA",
                    structures={"TRN1": StructureInfo(source="pdb", structure_id="TRN1")},
                )
            }
        )
        val_ds = ProteinDataset(
            records={
                "VAL1": ProteinRecord(
                    uid="VAL1",
                    sequence="CCCC",
                    structures={"VAL1": StructureInfo(source="pdb", structure_id="VAL1")},
                )
            }
        )
        test_ds = ProteinDataset(
            records={
                "TST1": ProteinRecord(
                    uid="TST1",
                    sequence="GGGG",
                    structures={"TST1": StructureInfo(source="pdb", structure_id="TST1")},
                    metadata={
                        "splits": {
                            "temporal": {
                                "is_nk": True,
                                "is_lk": False,
                            }
                        }
                    },
                )
            }
        )

        for stem in ("trn1", "val1", "tst1"):
            (structs_dir / f"{stem}.cif").touch()

        seq_aligner = MagicMock()
        seq_aligner.max_similarity_to_train.return_value = {"TST1": 20.0}

        foldseek = MagicMock()
        foldseek.work_dir = str(tmp_path / "foldseek_work")
        foldseek.max_similarity_to_train.return_value = {"TST1": 0.6}

        split = TemporalSimilarityStratifiedSplit(num_workers=1)
        monkeypatch.setattr(
            split.temporal_split,
            "split",
            lambda dataset, context: SimpleNamespace(train=train_ds, val=val_ds, test=test_ds),
        )
        monkeypatch.setattr(
            split,
            "_ensure_baselines",
            lambda context: (seq_aligner, foldseek),
        )

        symlink_calls: list[set[str]] = []

        def fake_build_uid_structure_symlink_dir(dataset, structures_dir, out_dir, suffix=".cif"):
            symlink_calls.append(set(dataset.get_protein_ids()))
            return {}

        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            fake_build_uid_structure_symlink_dir,
        )

        result = split.split(
            _dataset(["IGNORED"]),
            SplitContext(dataset_t1=_dataset(["IGNORED_T1"]), structures_dir=structs_dir),
        )

        reference_ids = set(seq_aligner.train.call_args.args[0].get_protein_ids())
        assert reference_ids == {"TRN1", "VAL1"}
        foldseek_reference_ids = set(foldseek.train.call_args.args[0].get_protein_ids())
        assert foldseek_reference_ids == {"TRN1", "VAL1"}
        assert symlink_calls[0] == {"TRN1", "VAL1"}
        assert symlink_calls[1] == {"TST1"}

        meta = result.test.records["TST1"].metadata["splits"]["temporal_similarity_stratified"]
        assert meta["seq_max_to_reference"] == pytest.approx(0.2)
        assert meta["struct_max_to_reference"] == pytest.approx(0.6)
        assert meta["reference_partitions"] == ["train", "val"]
        assert meta["category"] == "NK_remote"
        assert set(result.test_subsets["NK_remote"].get_protein_ids()) == {"TST1"}

    def test_reuses_existing_temporal_benchmark_partitions(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        dataset = ProteinDataset(
            records={
                "TRN1": ProteinRecord(
                    uid="TRN1",
                    sequence="AAAA",
                    structures={"TRN1": StructureInfo(source="pdb", structure_id="TRN1")},
                    metadata={
                        "split": "train",
                        "splits": {
                            "three_way_temporal": {
                                "partition": "train",
                            }
                        },
                    },
                ),
                "VAL1": ProteinRecord(
                    uid="VAL1",
                    sequence="CCCC",
                    structures={"VAL1": StructureInfo(source="pdb", structure_id="VAL1")},
                    metadata={
                        "split": "val",
                        "splits": {
                            "three_way_temporal": {
                                "partition": "val",
                                "interval": "t0_t1",
                                "is_nk": True,
                                "is_lk": False,
                            }
                        },
                    },
                ),
                "TST1": ProteinRecord(
                    uid="TST1",
                    sequence="GGGG",
                    structures={"TST1": StructureInfo(source="pdb", structure_id="TST1")},
                    metadata={
                        "split": "test",
                        "splits": {
                            "three_way_temporal": {
                                "partition": "test",
                                "interval": "t1_t2",
                                "is_nk": True,
                                "is_lk": False,
                            }
                        },
                    },
                ),
                "TST2": ProteinRecord(
                    uid="TST2",
                    sequence="TTTT",
                    structures={"TST2": StructureInfo(source="pdb", structure_id="TST2")},
                    metadata={
                        "split": "test",
                        "splits": {
                            "three_way_temporal": {
                                "partition": "test",
                                "interval": "t1_t2",
                                "is_nk": False,
                                "is_lk": True,
                            }
                        },
                    },
                ),
            }
        )

        for stem in ("trn1", "val1", "tst1", "tst2"):
            (structs_dir / f"{stem}.cif").touch()

        seq_aligner = MagicMock()
        seq_aligner.max_similarity_to_train.return_value = {
            "TST1": 20.0,
            "TST2": 95.0,
        }

        foldseek = MagicMock()
        foldseek.work_dir = str(tmp_path / "foldseek_work")
        foldseek.max_similarity_to_train.return_value = {
            "TST1": 0.6,
            "TST2": 0.9,
        }

        split = TemporalSimilarityStratifiedSplit(num_workers=1)
        monkeypatch.setattr(
            split,
            "_ensure_baselines",
            lambda context: (seq_aligner, foldseek),
        )

        symlink_calls: list[set[str]] = []

        def fake_build_uid_structure_symlink_dir(dataset, structures_dir, out_dir, suffix=".cif"):
            symlink_calls.append(set(dataset.get_protein_ids()))
            return {}

        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            fake_build_uid_structure_symlink_dir,
        )

        result = split.split(
            dataset,
            SplitContext(structures_dir=structs_dir),
        )

        reference_ids = set(seq_aligner.train.call_args.args[0].get_protein_ids())
        assert reference_ids == {"TRN1", "VAL1"}
        foldseek_reference_ids = set(foldseek.train.call_args.args[0].get_protein_ids())
        assert foldseek_reference_ids == {"TRN1", "VAL1"}
        assert symlink_calls[0] == {"TRN1", "VAL1"}
        assert symlink_calls[1] == {"TST1", "TST2"}

        nk_meta = result.test.records["TST1"].metadata["splits"]["temporal_similarity_stratified"]
        assert nk_meta["source_temporal_split"] == "three_way_temporal"
        assert nk_meta["source_interval"] == "t1_t2"
        assert nk_meta["category"] == "NK_remote"
        assert set(result.test_subsets["NK_remote"].get_protein_ids()) == {"TST1"}

        lk_meta = result.test.records["TST2"].metadata["splits"]["temporal_similarity_stratified"]
        assert lk_meta["source_temporal_split"] == "three_way_temporal"
        assert lk_meta["category"] == "LK"
        assert set(result.test_subsets["LK"].get_protein_ids()) == {"TST2"}

    def test_retains_structurally_unknown_by_default_and_reports_in_manifest(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        train_ds = ProteinDataset(
            records={
                "TRN1": ProteinRecord(
                    uid="TRN1",
                    sequence="AAAA",
                    structures={"TRN1": StructureInfo(source="pdb", structure_id="TRN1")},
                )
            }
        )
        val_ds = ProteinDataset(
            records={
                "VAL1": ProteinRecord(
                    uid="VAL1",
                    sequence="CCCC",
                    structures={"VAL1": StructureInfo(source="pdb", structure_id="VAL1")},
                )
            }
        )
        test_ds = ProteinDataset(
            records={
                "TST1": ProteinRecord(
                    uid="TST1",
                    sequence="GGGG",
                    structures={"TST1": StructureInfo(source="pdb", structure_id="TST1")},
                    metadata={"splits": {"temporal": {"is_nk": True, "is_lk": False}}},
                ),
                "TST2": ProteinRecord(
                    uid="TST2",
                    sequence="TTTT",
                    structures={"TST2": StructureInfo(source="pdb", structure_id="TST2")},
                    metadata={"splits": {"temporal": {"is_nk": True, "is_lk": False}}},
                ),
            }
        )

        for stem in ("trn1", "val1", "tst1"):
            (structs_dir / f"{stem}.cif").touch()

        seq_aligner = MagicMock()
        seq_aligner.max_similarity_to_train.return_value = {
            "TST1": 20.0,
            "TST2": 20.0,
        }

        foldseek = MagicMock()
        foldseek.work_dir = str(tmp_path / "foldseek_work")
        foldseek.max_similarity_to_train.return_value = {
            "TST1": 0.6,
            "TST2": 0.0,
        }

        split = TemporalSimilarityStratifiedSplit(num_workers=1)
        monkeypatch.setattr(
            split.temporal_split,
            "split",
            lambda dataset, context: SimpleNamespace(train=train_ds, val=val_ds, test=test_ds),
        )
        monkeypatch.setattr(split, "_ensure_baselines", lambda context: (seq_aligner, foldseek))

        def fake_build_uid_structure_symlink_dir(dataset, structures_dir, out_dir, suffix=".cif"):
            if set(dataset.get_protein_ids()) == {"TRN1", "VAL1"}:
                return {"TRN1": out_dir / "TRN1.cif", "VAL1": out_dir / "VAL1.cif"}
            return {"TST1": out_dir / "TST1.cif"}

        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            fake_build_uid_structure_symlink_dir,
        )

        result = split.split(
            _dataset(["IGNORED"]),
            SplitContext(dataset_t1=_dataset(["IGNORED_T1"]), structures_dir=structs_dir),
        )

        assert set(result.test.get_protein_ids()) == {"TST1", "TST2"}
        meta_known = result.test.records["TST1"].metadata["splits"]["temporal_similarity_stratified"]
        meta_unknown = result.test.records["TST2"].metadata["splits"]["temporal_similarity_stratified"]
        assert meta_known["has_usable_structure"] is True
        assert meta_known["struct_score_missing"] is False
        assert meta_unknown["has_usable_structure"] is False
        assert meta_unknown["struct_score_missing"] is True
        assert meta_unknown["category"] == "NK_hard"

        manifest = SplitArtifactWriter.build_test_subset_manifest(result)
        assert list(manifest["uid"]) == ["TST1", "TST2"]
        assert list(manifest["has_usable_structure"]) == [True, False]
        assert list(manifest["struct_score_missing"]) == [False, True]

    def test_omits_structurally_unknown_when_requested(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        train_ds = ProteinDataset(
            records={
                "TRN1": ProteinRecord(
                    uid="TRN1",
                    sequence="AAAA",
                    structures={"TRN1": StructureInfo(source="pdb", structure_id="TRN1")},
                )
            }
        )
        val_ds = ProteinDataset(
            records={
                "VAL1": ProteinRecord(
                    uid="VAL1",
                    sequence="CCCC",
                    structures={"VAL1": StructureInfo(source="pdb", structure_id="VAL1")},
                )
            }
        )
        test_ds = ProteinDataset(
            records={
                "TST1": ProteinRecord(
                    uid="TST1",
                    sequence="GGGG",
                    structures={"TST1": StructureInfo(source="pdb", structure_id="TST1")},
                    metadata={"splits": {"temporal": {"is_nk": True, "is_lk": False}}},
                ),
                "TST2": ProteinRecord(
                    uid="TST2",
                    sequence="TTTT",
                    structures={"TST2": StructureInfo(source="pdb", structure_id="TST2")},
                    metadata={"splits": {"temporal": {"is_nk": True, "is_lk": False}}},
                ),
            }
        )

        for stem in ("trn1", "val1", "tst1"):
            (structs_dir / f"{stem}.cif").touch()

        seq_aligner = MagicMock()
        seq_aligner.max_similarity_to_train.return_value = {"TST1": 20.0}

        foldseek = MagicMock()
        foldseek.work_dir = str(tmp_path / "foldseek_work")
        foldseek.max_similarity_to_train.return_value = {"TST1": 0.6}

        split = TemporalSimilarityStratifiedSplit(num_workers=1, omit_structurally_unknown=True)
        monkeypatch.setattr(
            split.temporal_split,
            "split",
            lambda dataset, context: SimpleNamespace(train=train_ds, val=val_ds, test=test_ds),
        )
        monkeypatch.setattr(split, "_ensure_baselines", lambda context: (seq_aligner, foldseek))

        def fake_build_uid_structure_symlink_dir(dataset, structures_dir, out_dir, suffix=".cif"):
            if set(dataset.get_protein_ids()) == {"TRN1", "VAL1"}:
                return {"TRN1": out_dir / "TRN1.cif", "VAL1": out_dir / "VAL1.cif"}
            return {"TST1": out_dir / "TST1.cif"}

        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            fake_build_uid_structure_symlink_dir,
        )

        result = split.split(
            _dataset(["IGNORED"]),
            SplitContext(dataset_t1=_dataset(["IGNORED_T1"]), structures_dir=structs_dir),
        )

        assert set(result.test.get_protein_ids()) == {"TST1"}
        assert "TST2" not in result.test.records


class TestSimilarityStratifiedSplit:
    def test_combined_buckets_use_train_and_val_as_reference(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        dataset = ProteinDataset(
            records={
                uid: ProteinRecord(
                    uid=uid,
                    sequence=f"SEQ_{uid}",
                    structures={uid: StructureInfo(source="pdb", structure_id=uid)},
                )
                for uid in ["TRN1", "VAL1", "EASY", "REMOTE", "INTER", "HARD", "MISS"]
            }
        )

        seq_aligner = MagicMock()
        seq_aligner.max_similarity_to_train.return_value = {
            "EASY": 85.0,
            "REMOTE": 20.0,
            "INTER": 45.0,
            "HARD": 20.0,
            "MISS": 20.0,
        }

        foldseek = MagicMock()
        foldseek.work_dir = str(tmp_path / "foldseek_work")
        foldseek.max_similarity_to_train.return_value = {
            "EASY": 0.20,
            "REMOTE": 0.60,
            "INTER": 0.60,
            "HARD": 0.40,
            "MISS": 0.0,
        }

        split = SimilarityStratifiedSplit(num_workers=1, test_subset_reference_partitions="train,val")
        monkeypatch.setattr(split, "_ensure_baselines", lambda context: (seq_aligner, foldseek))
        monkeypatch.setattr(
            split,
            "three_way_split_ids",
            lambda ids, test_ratio, val_ratio, seed: (
                ["TRN1"],
                ["VAL1"],
                ["EASY", "REMOTE", "INTER", "HARD", "MISS"],
            ),
        )

        def fake_build_uid_structure_symlink_dir(dataset, structures_dir, out_dir, suffix=".cif"):
            ids = set(dataset.get_protein_ids())
            if ids == {"TRN1", "VAL1"}:
                return {uid: out_dir / f"{uid}.cif" for uid in ids}
            return {
                uid: out_dir / f"{uid}.cif"
                for uid in ids
                if uid != "MISS"
            }

        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            fake_build_uid_structure_symlink_dir,
        )

        result = split.split(dataset, SplitContext(structures_dir=structs_dir))

        reference_ids = set(seq_aligner.train.call_args.args[0].get_protein_ids())
        assert reference_ids == {"TRN1", "VAL1"}
        foldseek_reference_ids = set(foldseek.train.call_args.args[0].get_protein_ids())
        assert foldseek_reference_ids == {"TRN1", "VAL1"}

        assert set(result.test_subsets["easy"].get_protein_ids()) == {"EASY"}
        assert set(result.test_subsets["remote"].get_protein_ids()) == {"REMOTE"}
        assert set(result.test_subsets["intermediate"].get_protein_ids()) == {"INTER"}
        assert set(result.test_subsets["hard"].get_protein_ids()) == {"HARD", "MISS"}
        assert set(result.test_subsets["seq_easy"].get_protein_ids()) == {"EASY"}
        assert set(result.test_subsets["seq_medium"].get_protein_ids()) == {"INTER"}
        assert set(result.test_subsets["seq_hard"].get_protein_ids()) == {"REMOTE", "HARD", "MISS"}
        assert set(result.test_subsets["struct_easy"].get_protein_ids()) == set()
        assert set(result.test_subsets["struct_medium"].get_protein_ids()) == {"REMOTE", "INTER", "HARD"}
        assert set(result.test_subsets["struct_hard"].get_protein_ids()) == {"EASY", "MISS"}

        remote_meta = result.test.records["REMOTE"].metadata["splits"]["similarity_stratified"]
        assert remote_meta["seq_max_to_reference"] == pytest.approx(0.2)
        assert remote_meta["struct_max_to_reference"] == pytest.approx(0.6)
        assert remote_meta["difficulty_bucket"] == "remote"
        assert remote_meta["seq_difficulty_bucket"] == "hard"
        assert remote_meta["struct_difficulty_bucket"] == "medium"
        assert remote_meta["reference_partitions"] == ["train", "val"]
        assert remote_meta["missing_structure"] is False

        missing_meta = result.test.records["MISS"].metadata["splits"]["similarity_stratified"]
        assert missing_meta["difficulty_bucket"] == "hard"
        assert missing_meta["seq_difficulty_bucket"] == "hard"
        assert missing_meta["struct_difficulty_bucket"] == "hard"
        assert missing_meta["missing_structure"] is True

        manifest = SplitArtifactWriter.build_test_subset_manifest(result).set_index("uid")
        assert list(manifest.columns) == [
            "missing_structure",
            "seq_hard",
            "seq_medium",
            "seq_easy",
            "struct_hard",
            "struct_medium",
            "struct_easy",
            "easy",
            "remote",
            "intermediate",
            "hard",
        ]
        assert bool(manifest.loc["MISS", "missing_structure"]) is True
        assert bool(manifest.loc["REMOTE", "seq_hard"]) is True
        assert bool(manifest.loc["INTER", "struct_medium"]) is True
        assert bool(manifest.loc["REMOTE", "remote"]) is True

    def test_omits_structurally_unknown_when_requested(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        dataset = ProteinDataset(
            records={
                uid: ProteinRecord(
                    uid=uid,
                    sequence=f"SEQ_{uid}",
                    structures={uid: StructureInfo(source="pdb", structure_id=uid)},
                )
                for uid in ["TRN1", "VAL1", "TST1", "TST2"]
            }
        )

        seq_aligner = MagicMock()
        seq_aligner.max_similarity_to_train.return_value = {
            "TST1": 20.0,
            "TST2": 20.0,
        }

        foldseek = MagicMock()
        foldseek.work_dir = str(tmp_path / "foldseek_work")
        foldseek.max_similarity_to_train.return_value = {"TST1": 0.6}

        split = SimilarityStratifiedSplit(
            num_workers=1,
            test_subset_reference_partitions="train,val",
            omit_structurally_unknown=True,
        )
        monkeypatch.setattr(split, "_ensure_baselines", lambda context: (seq_aligner, foldseek))
        monkeypatch.setattr(
            split,
            "three_way_split_ids",
            lambda ids, test_ratio, val_ratio, seed: (
                ["TRN1"],
                ["VAL1"],
                ["TST1", "TST2"],
            ),
        )

        def fake_build_uid_structure_symlink_dir(dataset, structures_dir, out_dir, suffix=".cif"):
            ids = set(dataset.get_protein_ids())
            if ids == {"TRN1", "VAL1"}:
                return {uid: out_dir / f"{uid}.cif" for uid in ids}
            return {"TST1": out_dir / "TST1.cif"}

        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            fake_build_uid_structure_symlink_dir,
        )

        result = split.split(dataset, SplitContext(structures_dir=structs_dir))

        assert set(result.test.get_protein_ids()) == {"TST1"}
        assert "TST2" not in result.test.records
        assert set(result.test_subsets["seq_hard"].get_protein_ids()) == {"TST1"}
        assert set(result.test_subsets["struct_medium"].get_protein_ids()) == {"TST1"}
        assert set(result.test_subsets["remote"].get_protein_ids()) == {"TST1"}


class TestSequenceSimilaritySplit:
    def test_split_with_mocked_similarity_ops(self, monkeypatch):
        ds = _dataset([f"P{i:02d}" for i in range(9)])

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        def fake_filter(train_seqs, test_seqs, threshold, n_jobs, backend="cdhit"):
            test_ids = sorted(test_seqs.keys())
            if threshold <= 0.5:
                return test_ids
            return test_ids[:1]

        mock_cdhit = Mock(side_effect=fake_cdhit)
        mock_filter = Mock(side_effect=fake_filter)

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", mock_cdhit)
        monkeypatch.setattr("profuse.data.split.filter_by_similarity", mock_filter)

        split = SequenceSimilaritySplit(
            thresholds=[0.8, 0.5],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        )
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

    def test_subset_only_mode_reuses_existing_partitions_and_writes_manifest(self, monkeypatch, tmp_path):
        train_ds = _dataset([f"TR{i:02d}" for i in range(4)])
        test_ds = _dataset([f"TE{i:02d}" for i in range(3)])

        train_path = tmp_path / "train.json"
        test_path = tmp_path / "test.json"
        train_ds.save(train_path)
        test_ds.save(test_path)

        def fake_filter(train_seqs, test_seqs, threshold, n_jobs, backend="cdhit"):
            test_ids = sorted(test_seqs.keys())
            if threshold <= 0.3:
                return test_ids[:1]
            if threshold <= 0.4:
                return test_ids[:2]
            return test_ids

        monkeypatch.setattr("profuse.data.split.filter_by_similarity", fake_filter)

        out_dir = tmp_path / "subset_out"
        result = run_split_from_paths(
            SequenceSimilaritySplit(thresholds=[30, 40, 50], n_jobs=1, sequence_backend="cdhit"),
            RunnerConfig(
                dataset=str(test_path),
                dataset_similarity=str(train_path),
                output_path=str(out_dir),
                protein_ids=True,
                annotations=False,
                sequences=False,
            ),
        )

        assert set(result.train.get_protein_ids()) == set(train_ds.get_protein_ids())
        assert result.val.get_protein_ids() == []
        assert set(result.test.get_protein_ids()) == set(test_ds.get_protein_ids())

        manifest = pd.read_csv(out_dir / "test.csv")
        assert list(manifest.columns) == ["uid", "seq_30", "seq_40", "seq_50"]
        assert manifest["uid"].tolist() == test_ds.get_protein_ids()
        assert manifest["seq_30"].tolist() == [True, False, False]
        assert manifest["seq_40"].tolist() == [True, True, False]
        assert manifest["seq_50"].tolist() == [True, True, True]

    def test_mmseqs_subset_only_mode_writes_legacy_and_difficulty_manifest(self, monkeypatch, tmp_path):
        train_ds = _dataset([f"TR{i:02d}" for i in range(4)])
        test_ds = _dataset([f"TE{i:02d}" for i in range(3)])

        train_path = tmp_path / "train.json"
        test_path = tmp_path / "test.json"
        train_ds.save(train_path)
        test_ds.save(test_path)

        mock_max_similarity = Mock(
            return_value={
                "TE00": 0.10,
                "TE01": 0.45,
                "TE02": 0.85,
            }
        )
        monkeypatch.setattr(
            "profuse.data.split.compute_mmseqs_max_similarity_to_train",
            mock_max_similarity,
        )

        out_dir = tmp_path / "subset_out_mmseqs"
        result = run_split_from_paths(
            SequenceSimilaritySplit(
                thresholds=[30, 40, 50, 70, 95],
                n_jobs=1,
                sequence_backend="mmseqs",
            ),
            RunnerConfig(
                dataset=str(test_path),
                dataset_similarity=str(train_path),
                output_path=str(out_dir),
                protein_ids=True,
                annotations=False,
                sequences=False,
            ),
        )

        assert set(result.train.get_protein_ids()) == set(train_ds.get_protein_ids())
        assert result.val.get_protein_ids() == []
        assert set(result.test.get_protein_ids()) == set(test_ds.get_protein_ids())
        assert set(result.test_subsets["lt_30"].get_protein_ids()) == {"TE00"}
        assert set(result.test_subsets["lt_40"].get_protein_ids()) == {"TE00"}
        assert set(result.test_subsets["lt_50"].get_protein_ids()) == {"TE00", "TE01"}
        assert set(result.test_subsets["lt_70"].get_protein_ids()) == {"TE00", "TE01"}
        assert set(result.test_subsets["lt_95"].get_protein_ids()) == {"TE00", "TE01", "TE02"}
        assert set(result.test_subsets["seq_hard"].get_protein_ids()) == {"TE00"}
        assert set(result.test_subsets["seq_medium"].get_protein_ids()) == {"TE01"}
        assert set(result.test_subsets["seq_easy"].get_protein_ids()) == {"TE02"}

        manifest = pd.read_csv(out_dir / "test.csv")
        assert list(manifest.columns) == [
            "uid",
            "seq_30",
            "seq_40",
            "seq_50",
            "seq_70",
            "seq_95",
            "seq_hard",
            "seq_medium",
            "seq_easy",
        ]
        assert manifest["uid"].tolist() == test_ds.get_protein_ids()
        assert manifest["seq_30"].tolist() == [True, False, False]
        assert manifest["seq_40"].tolist() == [True, False, False]
        assert manifest["seq_50"].tolist() == [True, True, False]
        assert manifest["seq_70"].tolist() == [True, True, False]
        assert manifest["seq_95"].tolist() == [True, True, True]
        assert manifest["seq_hard"].tolist() == [True, False, False]
        assert manifest["seq_medium"].tolist() == [False, True, False]
        assert manifest["seq_easy"].tolist() == [False, False, True]

        te00_meta = result.test.records["TE00"].metadata["splits"]["sequence_similarity"]
        te01_meta = result.test.records["TE01"].metadata["splits"]["sequence_similarity"]
        te02_meta = result.test.records["TE02"].metadata["splits"]["sequence_similarity"]
        assert te00_meta["seq_max_to_train"] == pytest.approx(0.10)
        assert te01_meta["seq_max_to_train"] == pytest.approx(0.45)
        assert te02_meta["seq_max_to_train"] == pytest.approx(0.85)
        assert te00_meta["difficulty_bucket"] == "hard"
        assert te01_meta["difficulty_bucket"] == "medium"
        assert te02_meta["difficulty_bucket"] == "easy"
        mock_max_similarity.assert_called_once()

    def test_regular_split_can_score_test_subsets_against_train_and_val(self, monkeypatch):
        ds = _dataset([f"P{i:02d}" for i in range(9)])
        captured_reference_ids: set[str] = set()

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        def fake_build(reference_dataset, test_dataset):
            nonlocal captured_reference_ids
            captured_reference_ids = set(reference_dataset.get_protein_ids())
            return {}, {0.5: set()}, {}, {}, {}

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)

        split = SequenceSimilaritySplit(
            thresholds=[0.5],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
            test_subset_reference_partitions="train,val",
        )
        monkeypatch.setattr(split, "_build_test_subsets", fake_build)

        result = split.split(ds)

        expected_reference_ids = (
            set(result.train.get_protein_ids()) | set(result.val.get_protein_ids())
        )
        assert captured_reference_ids == expected_reference_ids

    def test_raises_on_insufficient_clusters(self, monkeypatch):
        ds = _dataset([f"P{i:02d}" for i in range(6)])

        monkeypatch.setattr(
            "profuse.data.split.cdhit_wrapper",
            lambda *args, **kwargs: (
                {uid: 0 for uid in ds.get_protein_ids()},
                {0: ds.get_protein_ids()},
            ),
        )

        split = SequenceSimilaritySplit(
            thresholds=[0.5],
            test_ratio=0.2,
            val_ratio=0.2,
            sequence_backend="cdhit",
        )
        with pytest.raises(ValueError, match="Not enough clusters"):
            split.split(ds)

    def test_splits_are_disjoint(self, monkeypatch):
        """train, val, and test must have no overlapping protein IDs."""
        ds = _dataset([f"P{i:02d}" for i in range(9)])

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)
        monkeypatch.setattr(
            "profuse.data.split.filter_by_similarity",
            lambda train_seqs, test_seqs, threshold, n_jobs, backend="cdhit": list(test_seqs.keys()),
        )

        result = SequenceSimilaritySplit(
            thresholds=[0.5],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        ).split(ds)

        train_ids = set(result.train.get_protein_ids())
        val_ids   = set(result.val.get_protein_ids())
        test_ids  = set(result.test.get_protein_ids())

        assert train_ids.isdisjoint(val_ids),  f"train ∩ val  = {train_ids & val_ids}"
        assert train_ids.isdisjoint(test_ids), f"train ∩ test = {train_ids & test_ids}"
        assert val_ids.isdisjoint(test_ids),   f"val   ∩ test = {val_ids & test_ids}"

    def test_all_sequenced_proteins_assigned_to_exactly_one_split(self, monkeypatch):
        """Every protein with a sequence must appear in exactly one of train/val/test."""
        ds = _dataset([f"P{i:02d}" for i in range(9)])

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)
        monkeypatch.setattr(
            "profuse.data.split.filter_by_similarity",
            lambda train_seqs, test_seqs, threshold, n_jobs, backend="cdhit": list(test_seqs.keys()),
        )

        result = SequenceSimilaritySplit(
            thresholds=[0.5],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        ).split(ds)

        all_assigned = (
            set(result.train.get_protein_ids())
            | set(result.val.get_protein_ids())
            | set(result.test.get_protein_ids())
        )
        expected = set(ds.get_protein_ids())
        assert all_assigned == expected, f"Missing: {expected - all_assigned}  Extra: {all_assigned - expected}"

    def test_subsets_are_hierarchical(self, monkeypatch):
        """lt_50 ⊆ lt_80 ⊆ test must hold (stricter threshold → fewer proteins pass)."""
        ds = _dataset([f"P{i:02d}" for i in range(9)])

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        def fake_filter(train_seqs, test_seqs, threshold, n_jobs, backend="cdhit"):
            test_sorted = sorted(test_seqs.keys())
            return test_sorted[:1] if threshold <= 0.5 else test_sorted  # stricter → fewer

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)
        monkeypatch.setattr("profuse.data.split.filter_by_similarity", fake_filter)

        result = SequenceSimilaritySplit(
            thresholds=[0.5, 0.8],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        ).split(ds)

        lt_50    = set(result.test_subsets["lt_50"].get_protein_ids())
        lt_80    = set(result.test_subsets["lt_80"].get_protein_ids())
        test_ids = set(result.test.get_protein_ids())

        assert lt_50 <= lt_80,    f"lt_50 ⊄ lt_80: extra={lt_50 - lt_80}"
        assert lt_80 <= test_ids, f"lt_80 ⊄ test: extra={lt_80 - test_ids}"
        assert lt_50 <= test_ids, f"lt_50 ⊄ test: extra={lt_50 - test_ids}"

    def test_hierarchy_enforced_when_filter_returns_out_of_natural_order(self, monkeypatch):
        """Monotonicity must be enforced even if filter_by_similarity returns sets in reverse order."""
        ds = _dataset([f"P{i:02d}" for i in range(9)])

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        # Deliberately inverted: lower threshold (stricter) returns more, higher returns fewer.
        # The split must still produce lt_50 ⊆ lt_80 via its cumulative union enforcement.
        def fake_filter_inverted(train_seqs, test_seqs, threshold, n_jobs, backend="cdhit"):
            test_sorted = sorted(test_seqs.keys())
            return test_sorted if threshold <= 0.5 else test_sorted[:1]

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)
        monkeypatch.setattr("profuse.data.split.filter_by_similarity", fake_filter_inverted)

        result = SequenceSimilaritySplit(
            thresholds=[0.5, 0.8],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        ).split(ds)

        lt_50 = set(result.test_subsets["lt_50"].get_protein_ids())
        lt_80 = set(result.test_subsets["lt_80"].get_protein_ids())

        assert lt_50 <= lt_80, f"Hierarchy not enforced: lt_50={lt_50}, lt_80={lt_80}"

    def test_subsets_contain_only_test_proteins(self, monkeypatch):
        """No lt_X subset may contain proteins that belong to train or val."""
        ds = _dataset([f"P{i:02d}" for i in range(9)])

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)
        monkeypatch.setattr(
            "profuse.data.split.filter_by_similarity",
            lambda train_seqs, test_seqs, threshold, n_jobs, backend="cdhit": list(test_seqs.keys()),
        )

        result = SequenceSimilaritySplit(
            thresholds=[0.5, 0.8],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        ).split(ds)

        train_ids = set(result.train.get_protein_ids())
        val_ids   = set(result.val.get_protein_ids())
        test_ids  = set(result.test.get_protein_ids())

        for name, subset_ds in result.test_subsets.items():
            subset_ids = set(subset_ds.get_protein_ids())
            assert subset_ids <= test_ids,             f"{name} contains proteins not in test: {subset_ids - test_ids}"
            assert subset_ids.isdisjoint(train_ids),   f"{name} contains train proteins: {subset_ids & train_ids}"
            assert subset_ids.isdisjoint(val_ids),     f"{name} contains val proteins: {subset_ids & val_ids}"

    def test_filter_called_with_disjoint_train_and_test_seqs(self, monkeypatch):
        """filter_by_similarity must receive non-overlapping train/test sequence dicts (no leakage)."""
        ds = _dataset([f"P{i:02d}" for i in range(9)])
        filter_calls: list = []

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        def fake_filter(train_seqs, test_seqs, threshold, n_jobs, backend="cdhit"):
            filter_calls.append((frozenset(train_seqs), frozenset(test_seqs), threshold))
            return list(test_seqs.keys())

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)
        monkeypatch.setattr("profuse.data.split.filter_by_similarity", fake_filter)

        result = SequenceSimilaritySplit(
            thresholds=[0.5, 0.8],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        ).split(ds)

        assert len(filter_calls) == 2  # called once per threshold

        train_ids = set(result.train.get_protein_ids())
        test_ids  = set(result.test.get_protein_ids())

        for called_train, called_test, threshold in filter_calls:
            assert called_train.isdisjoint(called_test), (
                f"filter_by_similarity at threshold={threshold} received overlapping "
                f"train/test sequences: {called_train & called_test}"
            )
            assert called_train == train_ids, (
                f"filter_by_similarity at threshold={threshold} received wrong train set"
            )
            assert called_test <= test_ids, (
                f"filter_by_similarity at threshold={threshold} received non-test proteins: "
                f"{called_test - test_ids}"
            )

    def test_proteins_without_sequence_excluded_from_all_splits(self, monkeypatch):
        """Proteins with None or whitespace-only sequences must not appear in any split."""
        ds = ProteinDataset()
        for i in range(9):
            ds.add_record(_record(f"P{i:02d}"))
        ds.add_record(ProteinRecord(uid="NOSEQ1", sequence=None))
        ds.add_record(ProteinRecord(uid="NOSEQ2", sequence="   "))

        def fake_cdhit(ids, seqs, threshold, n_jobs):
            ids = list(ids)
            return (
                {uid: i // 3 for i, uid in enumerate(ids)},
                {0: ids[0:3], 1: ids[3:6], 2: ids[6:9]},
            )

        monkeypatch.setattr("profuse.data.split.cdhit_wrapper", fake_cdhit)
        monkeypatch.setattr(
            "profuse.data.split.filter_by_similarity",
            lambda train_seqs, test_seqs, threshold, n_jobs, backend="cdhit": list(test_seqs.keys()),
        )

        result = SequenceSimilaritySplit(
            thresholds=[0.5],
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            n_jobs=1,
            sequence_backend="cdhit",
        ).split(ds)

        no_seq_ids = {"NOSEQ1", "NOSEQ2"}
        all_split_ids = (
            set(result.train.get_protein_ids())
            | set(result.val.get_protein_ids())
            | set(result.test.get_protein_ids())
        )
        assert no_seq_ids.isdisjoint(all_split_ids), (
            f"Proteins without sequences found in splits: {no_seq_ids & all_split_ids}"
        )


class TestFoldseekAllVsAll:
    def test_uses_padded_target_db_when_gpu_enabled(self, monkeypatch, tmp_path):
        from profuse.data.split import _foldseek_all_vs_all

        all_dir = tmp_path / "all_structs"
        all_dir.mkdir()
        work = tmp_path / "work"
        work.mkdir()

        foldseek = MagicMock()
        foldseek.foldseek_exe = "foldseek"
        foldseek.similarity_metric = "pident"
        foldseek.outfmt = "query,target,pident"
        foldseek._field_idx = {"query": 0, "target": 1, "pident": 2}
        foldseek._outfmt_fields = ["query", "target", "pident"]
        foldseek.build_search_command.return_value = [
            "foldseek", "search", "all_db", "all_db_pad", "aln_db", "tmp_dir", "--gpu", "1"
        ]
        foldseek.prepare_search_target_db.return_value = "all_db_pad"

        def fake_run(cmd, operation_name, success_message=None):
            if operation_name == "Foldseek all-vs-all convertalis":
                Path(cmd[5]).write_text("")
            return None

        monkeypatch.setattr(
            "profuse.models.baselines.utils.run_command_with_error_handling",
            fake_run,
        )

        pairs = _foldseek_all_vs_all(foldseek, all_dir, work, n_prots=3)

        assert pairs == []
        foldseek.prepare_search_target_db.assert_called_once_with(
            str(work / "all_vs_all_db"),
            operation_name="create padded all-vs-all Foldseek database",
        )
        foldseek.build_search_command.assert_called_once_with(
            str(work / "all_vs_all_db"),
            "all_db_pad",
            str(work / "all_vs_all_aln"),
            str(work / "all_vs_all_tmp"),
            max_seqs=13,
        )

    def test_reads_the_column_of_the_similarity_metric(self, monkeypatch, tmp_path):
        """qtm_score must read qtmscore, not pident (all-vs-all used to pick pident for every non-tm_score metric)."""
        import types

        from profuse.data.split import _foldseek_all_vs_all
        from profuse.models.baselines.foldseek import FoldseekBaseline

        all_dir = tmp_path / "all_structs"
        all_dir.mkdir()
        work = tmp_path / "work"
        work.mkdir()
        fields = ["query", "target", "pident", "alntmscore", "qtmscore"]
        foldseek = MagicMock()
        foldseek.foldseek_exe = "foldseek"
        foldseek.similarity_metric = "qtm_score"
        foldseek.outfmt = ",".join(fields)
        foldseek._outfmt_fields = fields
        foldseek._field_idx = {f: i for i, f in enumerate(fields)}
        foldseek._resolve_similarity_field = types.MethodType(FoldseekBaseline._resolve_similarity_field, foldseek)
        foldseek.build_search_command.return_value = ["foldseek", "search"]
        foldseek.prepare_search_target_db.return_value = "all_db"

        def fake_run(cmd, operation_name, success_message=None):
            if operation_name == "Foldseek all-vs-all convertalis":
                Path(cmd[5]).write_text("P1\tP2\t25.0\t0.90\t0.45\nP1\tP1\t100.0\t1.0\t1.0\n")
            return None

        monkeypatch.setattr("profuse.models.baselines.utils.run_command_with_error_handling", fake_run)

        assert _foldseek_all_vs_all(foldseek, all_dir, work, n_prots=2) == [("P1", "P2", 0.45)]


class TestStructuralSplitValidation:
    def test_requires_structures_dir(self):
        split = StructuralSimilaritySplit(thresholds=[0.5], foldseek=MagicMock())
        with pytest.raises(ValueError, match="context.structures_dir"):
            split.split(_dataset(["P1", "P2", "P3"]), SplitContext())

    # ── helpers ────────────────────────────────────────────────────────────

    def _make_ds_with_structs(self, uids: list[str], structs_dir: Path) -> ProteinDataset:
        """Create a dataset whose records have StructureInfo and matching .cif files."""
        ds = ProteinDataset()
        for uid in uids:
            (structs_dir / f"{uid.lower()}.cif").touch()
            rec = ProteinRecord(
                uid=uid,
                sequence=f"SEQ_{uid}",
                structures={uid: StructureInfo(source="pdb", structure_id=uid)},
            )
            ds.add_record(rec)
        return ds

    def _make_foldseek(self, work_dir: Path) -> MagicMock:
        foldseek = MagicMock()
        foldseek.similarity_metric = "pident"   # threshold_scale = 100.0
        foldseek.work_dir = str(work_dir)
        return foldseek

    def _patch_externals(self, monkeypatch) -> None:
        """
        Patch _foldseek_all_vs_all, cluster_union_find, and
        build_uid_structure_symlink_dir so no real tool is called.
        Clusters are 3 roughly equal groups split by index position.
        """
        monkeypatch.setattr("profuse.data.split._foldseek_all_vs_all", lambda *a, **kw: [])

        def fake_cluster_union_find(ids, pairs, threshold):
            ids = list(ids)
            k = max(1, len(ids) // 3)
            groups = {0: ids[:k], 1: ids[k : 2 * k], 2: ids[2 * k :]}
            groups = {ci: g for ci, g in groups.items() if g}
            uid2cluster = {uid: ci for ci, g in groups.items() for uid in g}
            return uid2cluster, groups

        monkeypatch.setattr("profuse.data.split.cluster_union_find", fake_cluster_union_find)
        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir", lambda *a, **kw: {}
        )

    # ── TEST 0: disjointness ───────────────────────────────────────────────

    def test_splits_are_disjoint(self, monkeypatch, tmp_path):
        """train, val, and test must have no overlapping protein IDs."""
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(9)]
        ds = self._make_ds_with_structs(uids, structs_dir)
        foldseek = self._make_foldseek(tmp_path / "work")
        foldseek.max_similarity_to_train.return_value = {uid: 0.0 for uid in uids}
        self._patch_externals(monkeypatch)

        result = StructuralSimilaritySplit(
            thresholds=[0.9], foldseek=foldseek, test_ratio=1/3, val_ratio=1/3, seed=1
        ).split(ds, SplitContext(structures_dir=structs_dir))

        train_ids = set(result.train.get_protein_ids())
        val_ids   = set(result.val.get_protein_ids())
        test_ids  = set(result.test.get_protein_ids())

        assert train_ids.isdisjoint(val_ids),  f"train ∩ val  = {train_ids & val_ids}"
        assert train_ids.isdisjoint(test_ids), f"train ∩ test = {train_ids & test_ids}"
        assert val_ids.isdisjoint(test_ids),   f"val   ∩ test = {val_ids & test_ids}"

    def test_subset_only_mode_reuses_existing_partitions(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        train_ds = self._make_ds_with_structs([f"TR{i:02d}" for i in range(4)], structs_dir)
        test_ds = self._make_ds_with_structs([f"TE{i:02d}" for i in range(3)], structs_dir)

        foldseek = self._make_foldseek(tmp_path / "work")
        foldseek.max_similarity_to_train.return_value = {
            "TE00": 10.0,
            "TE01": 35.0,
            "TE02": 80.0,
        }

        monkeypatch.setattr(
            "profuse.data.split._foldseek_all_vs_all",
            lambda *a, **kw: pytest.fail("subset-only mode should not run all-vs-all clustering"),
        )
        monkeypatch.setattr(
            "profuse.data.split.cluster_union_find",
            lambda *a, **kw: pytest.fail("subset-only mode should not cluster existing partitions"),
        )
        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            lambda *a, **kw: {},
        )

        result = StructuralSimilaritySplit(
            thresholds=[0.3, 0.5, 0.9],
            foldseek=foldseek,
        ).split(
            test_ds,
            SplitContext(
                similarity_dataset=train_ds,
                structures_dir=structs_dir,
            ),
        )

        assert set(result.train.get_protein_ids()) == set(train_ds.get_protein_ids())
        assert result.val.get_protein_ids() == []
        assert set(result.test.get_protein_ids()) == set(test_ds.get_protein_ids())
        assert set(result.test_subsets["lt_30"].get_protein_ids()) == {"TE00"}
        assert set(result.test_subsets["lt_50"].get_protein_ids()) == {"TE00", "TE01"}
        assert set(result.test_subsets["lt_90"].get_protein_ids()) == {"TE00", "TE01", "TE02"}
        assert set(result.test_subsets["struct_hard"].get_protein_ids()) == {"TE00"}
        assert set(result.test_subsets["struct_medium"].get_protein_ids()) == {"TE01"}
        assert set(result.test_subsets["struct_easy"].get_protein_ids()) == {"TE02"}
        assert result.test.records["TE00"].metadata["splits"]["structural_similarity"]["difficulty_bucket"] == "hard"
        assert result.test.records["TE01"].metadata["splits"]["structural_similarity"]["difficulty_bucket"] == "medium"
        assert result.test.records["TE02"].metadata["splits"]["structural_similarity"]["difficulty_bucket"] == "easy"
        foldseek.max_similarity_to_train.assert_called_once()

    def test_regular_split_can_score_test_subsets_against_train_and_val(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(9)]
        ds = self._make_ds_with_structs(uids, structs_dir)
        foldseek = self._make_foldseek(tmp_path / "work")
        captured_reference_ids: set[str] = set()
        self._patch_externals(monkeypatch)

        def fake_build(reference_dataset, test_dataset, *, structures_dir, metric, threshold_scale):
            nonlocal captured_reference_ids
            captured_reference_ids = set(reference_dataset.get_protein_ids())
            return {}, {0.9: set()}, {}, {}, {}

        split = StructuralSimilaritySplit(
            thresholds=[0.9],
            foldseek=foldseek,
            test_ratio=1 / 3,
            val_ratio=1 / 3,
            seed=1,
            test_subset_reference_partitions="train,val",
        )
        monkeypatch.setattr(split, "_build_test_subsets", fake_build)

        result = split.split(ds, SplitContext(structures_dir=structs_dir))

        expected_reference_ids = (
            set(result.train.get_protein_ids()) | set(result.val.get_protein_ids())
        )
        assert captured_reference_ids == expected_reference_ids
    def test_subset_only_mode_resolves_pdbch_style_structure_files(self, monkeypatch, tmp_path):
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()

        train_ds = ProteinDataset()
        test_ds = ProteinDataset()

        train_file = structs_dir / "11AS-A_0.pdb"
        test_file = structs_dir / "22BB-B_1.pdb"
        train_file.touch()
        test_file.touch()

        train_ds.add_record(
            ProteinRecord(
                uid="11as_A",
                sequence="SEQ_TRAIN",
                structures={
                    "11as_A": StructureInfo(
                        source="pdb",
                        structure_id="11as",
                        chain="A",
                        file_key="11AS-A_0",
                        path=str(train_file),
                    )
                },
            )
        )
        test_ds.add_record(
            ProteinRecord(
                uid="22bb_B",
                sequence="SEQ_TEST",
                structures={
                    "22bb_B": StructureInfo(
                        source="pdb",
                        structure_id="22bb",
                        chain="B",
                        file_key="22BB-B_1",
                        path=str(test_file),
                    )
                },
            )
        )

        foldseek = self._make_foldseek(tmp_path / "work")
        foldseek.max_similarity_to_train.return_value = {"22bb_B": 20.0}

        monkeypatch.setattr(
            "profuse.data.split._foldseek_all_vs_all",
            lambda *a, **kw: pytest.fail("subset-only mode should not run all-vs-all clustering"),
        )
        monkeypatch.setattr(
            "profuse.data.split.cluster_union_find",
            lambda *a, **kw: pytest.fail("subset-only mode should not cluster existing partitions"),
        )
        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir",
            lambda *a, **kw: {},
        )

        result = StructuralSimilaritySplit(
            thresholds=[0.3, 0.5],
            foldseek=foldseek,
            query_suffix=".pdb",
        ).split(
            test_ds,
            SplitContext(
                similarity_dataset=train_ds,
                structures_dir=structs_dir,
            ),
        )

        assert set(result.train.get_protein_ids()) == {"11as_A"}
        assert set(result.test.get_protein_ids()) == {"22bb_B"}
        assert set(result.test_subsets["lt_30"].get_protein_ids()) == {"22bb_B"}
        assert set(result.test_subsets["lt_50"].get_protein_ids()) == {"22bb_B"}
        foldseek.max_similarity_to_train.assert_called_once()

    # ── TEST 1: coverage ──────────────────────────────────────────────────

    def test_all_structurable_proteins_assigned(self, monkeypatch, tmp_path):
        """Every protein with a matching structure file must appear in exactly one split."""
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(9)]
        ds = self._make_ds_with_structs(uids, structs_dir)
        foldseek = self._make_foldseek(tmp_path / "work")
        foldseek.max_similarity_to_train.return_value = {uid: 0.0 for uid in uids}
        self._patch_externals(monkeypatch)

        result = StructuralSimilaritySplit(
            thresholds=[0.9], foldseek=foldseek, test_ratio=1/3, val_ratio=1/3, seed=1
        ).split(ds, SplitContext(structures_dir=structs_dir))

        all_assigned = (
            set(result.train.get_protein_ids())
            | set(result.val.get_protein_ids())
            | set(result.test.get_protein_ids())
        )
        assert all_assigned == set(uids), (
            f"Missing: {set(uids) - all_assigned}  Extra: {all_assigned - set(uids)}"
        )

    def test_proteins_without_structure_file_excluded(self, monkeypatch, tmp_path):
        """Proteins with no matching .cif file must not appear in any split."""
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(9)]
        ds = self._make_ds_with_structs(uids, structs_dir)

        # NOFILE: has StructureInfo but no .cif on disk
        ds.add_record(ProteinRecord(
            uid="NOFILE", sequence="SEQNOFILE",
            structures={"NOFILE": StructureInfo(source="pdb", structure_id="NOFILE")},
        ))
        # NOSTRUCT: no structures dict at all
        ds.add_record(ProteinRecord(uid="NOSTRUCT", sequence="SEQNOSTRUCT"))

        foldseek = self._make_foldseek(tmp_path / "work")
        foldseek.max_similarity_to_train.return_value = {uid: 0.0 for uid in uids}
        self._patch_externals(monkeypatch)

        result = StructuralSimilaritySplit(
            thresholds=[0.9], foldseek=foldseek, test_ratio=1/3, val_ratio=1/3, seed=1
        ).split(ds, SplitContext(structures_dir=structs_dir))

        all_split_ids = (
            set(result.train.get_protein_ids())
            | set(result.val.get_protein_ids())
            | set(result.test.get_protein_ids())
        )
        assert "NOFILE"   not in all_split_ids, "NOFILE should be excluded (no .cif on disk)"
        assert "NOSTRUCT" not in all_split_ids, "NOSTRUCT should be excluded (no structures dict)"

    # ── TEST 2: subset hierarchy ──────────────────────────────────────────

    def test_subsets_are_hierarchical(self, monkeypatch, tmp_path):
        """lt_40 ⊆ lt_90 ⊆ test; proteins above threshold are excluded from tighter subsets."""
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(9)]
        ds = self._make_ds_with_structs(uids, structs_dir)
        foldseek = self._make_foldseek(tmp_path / "work")

        # pident values (0-100); stored as 0-1 after /100
        # P00=0, P01=10, ..., P08=80  →  all < 90 (in lt_90), only 0-3 < 40 (in lt_40)
        sim_map = {uid: float(i * 10) for i, uid in enumerate(uids)}
        foldseek.max_similarity_to_train.return_value = sim_map
        self._patch_externals(monkeypatch)

        result = StructuralSimilaritySplit(
            thresholds=[0.4, 0.9], foldseek=foldseek, test_ratio=1/3, val_ratio=1/3, seed=1
        ).split(ds, SplitContext(structures_dir=structs_dir))

        lt_40    = set(result.test_subsets["lt_40"].get_protein_ids())
        lt_90    = set(result.test_subsets["lt_90"].get_protein_ids())
        test_ids = set(result.test.get_protein_ids())

        assert lt_40    <= lt_90,    f"lt_40 ⊄ lt_90: extra={lt_40 - lt_90}"
        assert lt_90    <= test_ids, f"lt_90 ⊄ test:  extra={lt_90 - test_ids}"
        assert lt_40    <= test_ids, f"lt_40 ⊄ test:  extra={lt_40 - test_ids}"

    def test_subsets_contain_only_test_proteins(self, monkeypatch, tmp_path):
        """No lt_X subset may contain train or val proteins."""
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(9)]
        ds = self._make_ds_with_structs(uids, structs_dir)
        foldseek = self._make_foldseek(tmp_path / "work")
        foldseek.max_similarity_to_train.return_value = {uid: 0.0 for uid in uids}
        self._patch_externals(monkeypatch)

        result = StructuralSimilaritySplit(
            thresholds=[0.4, 0.6, 0.9], foldseek=foldseek, test_ratio=1/3, val_ratio=1/3, seed=1
        ).split(ds, SplitContext(structures_dir=structs_dir))

        train_ids = set(result.train.get_protein_ids())
        val_ids   = set(result.val.get_protein_ids())
        test_ids  = set(result.test.get_protein_ids())

        for name, subset_ds in result.test_subsets.items():
            subset_ids = set(subset_ds.get_protein_ids())
            assert subset_ids <= test_ids,           f"{name} contains non-test proteins: {subset_ids - test_ids}"
            assert subset_ids.isdisjoint(train_ids), f"{name} contains train proteins: {subset_ids & train_ids}"
            assert subset_ids.isdisjoint(val_ids),   f"{name} contains val proteins:   {subset_ids & val_ids}"

    # ── TEST 3: stored score consistency ─────────────────────────────────

    def test_stored_score_metadata_consistency(self, monkeypatch, tmp_path):
        """
        struct_max_to_train stored in metadata (0-1 scale) must be consistent
        with subset membership: uid in lt_X ↔ stored_sim < X.
        """
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(9)]
        ds = self._make_ds_with_structs(uids, structs_dir)
        foldseek = self._make_foldseek(tmp_path / "work")

        # Spread similarities so all threshold ranges are exercised
        # pident (0-100): P00=0, P01=10, ..., P08=80
        sim_map = {uid: float(i * 10) for i, uid in enumerate(uids)}
        foldseek.max_similarity_to_train.return_value = sim_map
        self._patch_externals(monkeypatch)

        result = StructuralSimilaritySplit(
            thresholds=[0.4, 0.6, 0.9], foldseek=foldseek, test_ratio=1/3, val_ratio=1/3, seed=1
        ).split(ds, SplitContext(structures_dir=structs_dir))

        for uid, rec in result.test.records.items():
            smeta = rec.metadata.get("splits", {}).get("structural_similarity", {})
            stored_sim = smeta.get("struct_max_to_train")   # normalized to 0-1
            assert stored_sim is not None, f"{uid} missing struct_max_to_train in metadata"

            for t, name in [(0.4, "lt_40"), (0.6, "lt_60"), (0.9, "lt_90")]:
                is_in_subset  = uid in result.test_subsets[name].records
                should_be_in  = stored_sim < t
                assert is_in_subset == should_be_in, (
                    f"{uid}: stored_sim={stored_sim:.3f}, threshold={t}, "
                    f"in_subset={is_in_subset}, expected={should_be_in}"
                )

    # ── error handling ────────────────────────────────────────────────────

    def test_raises_when_too_few_clusters(self, monkeypatch, tmp_path):
        """If all proteins land in a single cluster, split must raise ValueError."""
        structs_dir = tmp_path / "structs"
        structs_dir.mkdir()
        uids = [f"P{i:02d}" for i in range(6)]
        ds = self._make_ds_with_structs(uids, structs_dir)
        foldseek = self._make_foldseek(tmp_path / "work")

        monkeypatch.setattr("profuse.data.split._foldseek_all_vs_all", lambda *a, **kw: [])
        monkeypatch.setattr(
            "profuse.data.split.cluster_union_find",
            lambda ids, pairs, threshold: (
                {uid: 0 for uid in ids},
                {0: list(ids)},
            ),
        )
        monkeypatch.setattr(
            "profuse.data.split.build_uid_structure_symlink_dir", lambda *a, **kw: {}
        )

        split = StructuralSimilaritySplit(thresholds=[0.9], foldseek=foldseek)
        with pytest.raises(ValueError, match="Not enough clusters"):
            split.split(ds, SplitContext(structures_dir=structs_dir))


class TestLoadAndRunHelpers:
    def test_run_split_from_paths_sequence_similarity_can_use_train_and_val_reference(self, monkeypatch, tmp_path: Path):
        ds = ProteinDataset()
        train_ids = ["TR00", "TR01", "TR02"]
        val_ids = ["VA00", "VA01"]
        test_ids = ["TE00", "TE01"]

        for uid, partition in [
            *[(uid, "train") for uid in train_ids],
            *[(uid, "val") for uid in val_ids],
            *[(uid, "test") for uid in test_ids],
        ]:
            rec = _record(uid)
            rec.metadata["split"] = partition
            ds.add_record(rec)

        seen_reference_ids: list[set[str]] = []

        def fake_filter(train_seqs, test_seqs, threshold, n_jobs, backend="cdhit"):
            seen_reference_ids.append(set(train_seqs))
            return list(test_seqs)

        monkeypatch.setattr("profuse.data.split._load_dataset_with_manager", lambda *args, **kwargs: ds)
        monkeypatch.setattr("profuse.data.split.filter_by_similarity", fake_filter)

        result = run_split_from_paths(
            SequenceSimilaritySplit(thresholds=[0.3], n_jobs=1, sequence_backend="cdhit"),
            RunnerConfig(
                dataset="cafa3_s50",
                dataset_partition="test",
                dataset_similarity_partition="train,val",
                output_path=str(tmp_path / "split_out"),
                protein_ids=False,
                annotations=False,
                sequences=False,
            ),
        )

        assert seen_reference_ids == [set(train_ids) | set(val_ids)]
        assert set(result.train.get_protein_ids()) == set(train_ids) | set(val_ids)
        assert set(result.test.get_protein_ids()) == set(test_ids)
        assert result.test.records["TE00"].metadata["splits"]["sequence_similarity"]["reference_partitions"] == [
            "train",
            "val",
        ]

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

    def test_run_split_from_paths_random_preserves_existing_test(self, monkeypatch, tmp_path: Path):
        ds = ProteinDataset()
        train_ids = [f"P{i:02d}" for i in range(8)]
        test_ids = [f"P{i:02d}" for i in range(8, 12)]
        for uid in train_ids:
            rec = _record(uid)
            rec.metadata["split"] = "train"
            ds.add_record(rec)
        for uid in test_ids:
            rec = _record(uid)
            rec.metadata["split"] = "test"
            ds.add_record(rec)

        monkeypatch.setattr("profuse.data.split._load_dataset_with_manager", lambda *args, **kwargs: ds)

        out_dir = tmp_path / "split_out"
        strategy = RandomSplit(test_ratio=0.0, val_ratio=0.25, seed=3)
        cfg = RunnerConfig(
            dataset="cafa3_s50",
            dataset_partition="train",
            preserve_test=True,
            output_path=str(out_dir),
            protein_ids=True,
            annotations=False,
            sequences=False,
        )

        result = run_split_from_paths(strategy, cfg)

        assert set(result.test.get_protein_ids()) == set(test_ids)
        assert set(result.train.get_protein_ids()) | set(result.val.get_protein_ids()) == set(train_ids)
        assert (out_dir / "test.txt").exists()
        for rec in result.test.records.values():
            assert rec.metadata["split"] == "test"
            assert rec.metadata["splits"]["random"]["partition"] == "test"

    def test_run_split_from_paths_preserve_test_requires_empty_generated_test(self, monkeypatch, tmp_path: Path):
        ds = ProteinDataset()
        for uid in [f"P{i:02d}" for i in range(8)]:
            rec = _record(uid)
            rec.metadata["split"] = "train"
            ds.add_record(rec)
        for uid in [f"P{i:02d}" for i in range(8, 12)]:
            rec = _record(uid)
            rec.metadata["split"] = "test"
            ds.add_record(rec)

        monkeypatch.setattr("profuse.data.split._load_dataset_with_manager", lambda *args, **kwargs: ds)

        out_dir = tmp_path / "split_out"
        strategy = RandomSplit(test_ratio=0.2, val_ratio=0.2, seed=3)
        cfg = RunnerConfig(
            dataset="cafa3_s50",
            dataset_partition="train",
            preserve_test=True,
            output_path=str(out_dir),
            protein_ids=True,
            annotations=False,
            sequences=False,
        )

        with pytest.raises(ValueError, match="leave the generated test split empty"):
            run_split_from_paths(strategy, cfg)

    def test_run_split_from_paths_uses_manager_for_local_benchmark_alias(self, monkeypatch, tmp_path: Path):
        ds = _dataset([f"P{i:02d}" for i in range(12)])
        out_dir = tmp_path / "split_out"
        init_kwargs: list[dict] = []

        class FakeManager:
            def __init__(self, **kwargs):
                init_kwargs.append(kwargs)
                self.dataset = ds

            def ensure_ready(self):
                return None

        monkeypatch.setattr("profuse.data.split.ProteinDatasetManager", FakeManager)
        monkeypatch.setattr("profuse.data.split.get_data_root", lambda: tmp_path)

        strategy = RandomSplit(test_ratio=0.2, val_ratio=0.2, seed=3)
        cfg = RunnerConfig(
            dataset="cafa3-s50",
            output_path=str(out_dir),
            protein_ids=True,
            annotations=False,
            sequences=False,
        )

        result = run_split_from_paths(strategy, cfg)

        assert init_kwargs
        assert init_kwargs[0]["source"] == tmp_path / "benchmarks" / "cafa3-s50"
        assert init_kwargs[0]["dataset_name"] == "cafa3-s50"
        assert init_kwargs[0]["download_if_missing"] is False
        assert len(result.train.records) + len(result.val.records) + len(result.test.records) == 12
