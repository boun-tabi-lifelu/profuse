from __future__ import annotations

from unittest.mock import patch

from omegaconf import OmegaConf
import pytest

from profuse.create_split import build_split_strategy_and_runner
from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.split import (
    SimilarityStratifiedSplit,
    SequenceSimilaritySplit,
    SpeciesSplit,
    StructuralSimilaritySplit,
    TemporalSimilarityStratifiedSplit,
    TEMPORAL_NK_SEQ_REMOTE_MAX,
    TEMPORAL_NK_SEQ_EASY_MIN,
    TEMPORAL_NK_STRUCT_REMOTE_MIN,
    TEMPORAL_NK_STRUCT_EASY_MIN,
)


class TestBuildSplitStrategyAndRunner:
    def test_species_split_supported_from_hydra_config(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/species_dataset.json"],
                    },
                    "split": {
                        "type": "species",
                        "species": "human",
                        "test_species": "mouse",
                        "test_ratio": 0.2,
                        "val_ratio": 0.25,
                        "seed": 7,
                    },
                }
            }
        )

        output_dir = tmp_path / "species_split"
        strategy, runner_cfg = build_split_strategy_and_runner(cfg, output_dir)

        assert isinstance(strategy, SpeciesSplit)
        assert strategy.species == "human"
        assert strategy.test_species == "mouse"
        assert strategy.test_ratio == 0.2
        assert strategy.val_ratio == 0.25
        assert strategy.seed == 7

        assert runner_cfg.dataset == "/tmp/species_dataset.json"
        assert runner_cfg.output_path == str(output_dir)

    def test_species_split_requires_species_value(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/species_dataset.json"],
                    },
                    "split": {
                        "type": "species",
                    },
                }
            }
        )

        with pytest.raises(ValueError, match="split_creation.split.species is required"):
            build_split_strategy_and_runner(cfg, tmp_path / "species_split")

    def test_sequence_similarity_split_supports_mmseqs_backend(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/sequence_dataset.json"],
                    },
                    "split": {
                        "type": "sequence_similarity",
                        "thresholds": [0.4, 0.7, 0.95],
                        "sequence_backend": "mmseqs",
                    },
                }
            }
        )

        strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "sequence_split")

        assert isinstance(strategy, SequenceSimilaritySplit)
        assert strategy.sequence_backend == "mmseqs"

    def test_sequence_similarity_split_defaults_to_mmseqs(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/sequence_dataset.json"],
                    },
                    "split": {
                        "type": "sequence_similarity",
                        "thresholds": [0.4, 0.7, 0.95],
                    },
                }
            }
        )

        strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "sequence_split")

        assert isinstance(strategy, SequenceSimilaritySplit)
        assert strategy.sequence_backend == "mmseqs"

    def test_sequence_similarity_split_accepts_train_val_test_subset_reference(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/sequence_dataset.json"],
                    },
                    "split": {
                        "type": "sequence_similarity",
                        "thresholds": [0.4],
                        "test_subset_reference_partitions": "train,val",
                    },
                }
            }
        )

        strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "sequence_split")

        assert isinstance(strategy, SequenceSimilaritySplit)
        assert strategy.get_test_subset_reference_partitions() == ("train", "val")

    def test_sequence_similarity_split_rejects_unknown_backend(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/sequence_dataset.json"],
                    },
                    "split": {
                        "type": "sequence_similarity",
                        "thresholds": [0.4],
                        "sequence_backend": "unknown",
                    },
                }
            }
        )

        with pytest.raises(ValueError, match="Unsupported sequence similarity backend"):
            build_split_strategy_and_runner(cfg, tmp_path / "sequence_split")

    @pytest.mark.parametrize("metric,expected", [(None, "qtm_score"), ("pident", "pident")])
    def test_structural_similarity_metric_defaults_to_query_tm_score(self, tmp_path, metric, expected):
        """The structural split used to default to Foldseek sequence identity (pident)."""
        structures = tmp_path / "structs"
        structures.mkdir()
        (structures / "P1.pdb").write_text("HEADER\n")
        split_cfg = {"type": "structural_similarity", "thresholds": [0.5]}
        if metric is not None:
            split_cfg["foldseek_metric"] = metric
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {"paths": ["/tmp/structure_dataset.json"], "structures_dir": str(structures)},
                    "split": split_cfg,
                }
            }
        )

        with patch("profuse.models.baselines.foldseek.check_executable", return_value="foldseek"):
            strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "structural_split")

        assert isinstance(strategy, StructuralSimilaritySplit)
        assert strategy.foldseek.similarity_metric == expected

    def test_temporal_similarity_stratified_uses_fixed_tm_score_thresholds(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/t0.json", "/tmp/t1.json"],
                        "structures_dir": "/tmp/structs",
                    },
                    "split": {
                        "type": "temporal_similarity_stratified",
                        "foldseek_metric": "pident",
                    },
                }
            }
        )

        strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "temporal_similarity_split")

        assert isinstance(strategy, TemporalSimilarityStratifiedSplit)
        assert strategy.foldseek_kwargs["similarity_metric"] == "tm_score"
        assert TEMPORAL_NK_SEQ_REMOTE_MAX == 0.3
        assert TEMPORAL_NK_SEQ_EASY_MIN == 0.7
        assert TEMPORAL_NK_STRUCT_REMOTE_MIN == 0.5
        assert TEMPORAL_NK_STRUCT_EASY_MIN == 0.8

    def test_temporal_similarity_stratified_accepts_existing_partitioned_dataset(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/profuse-cafa5/dataset.json"],
                        "structures_dir": "/tmp/structs",
                    },
                    "split": {
                        "type": "temporal_similarity_stratified",
                    },
                }
            }
        )

        strategy, runner_cfg = build_split_strategy_and_runner(cfg, tmp_path / "temporal_similarity_split")

        assert isinstance(strategy, TemporalSimilarityStratifiedSplit)
        assert runner_cfg.dataset == "/tmp/profuse-cafa5/dataset.json"
        assert runner_cfg.dataset_t1 is None

    def test_temporal_similarity_stratified_accepts_omit_structurally_unknown(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/profuse-cafa5/dataset.json"],
                        "structures_dir": "/tmp/structs",
                    },
                    "split": {
                        "type": "temporal_similarity_stratified",
                        "omit_structurally_unknown": True,
                    },
                }
            }
        )

        strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "temporal_similarity_split")

        assert isinstance(strategy, TemporalSimilarityStratifiedSplit)
        assert strategy.omit_structurally_unknown is True

    def test_similarity_stratified_uses_fixed_tm_score_thresholds(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/dataset.json"],
                        "structures_dir": "/tmp/structs",
                    },
                    "split": {
                        "type": "similarity_stratified",
                        "foldseek_metric": "pident",
                    },
                }
            }
        )

        strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "similarity_split")

        assert isinstance(strategy, SimilarityStratifiedSplit)
        assert strategy.foldseek_kwargs["similarity_metric"] == "tm_score"
        assert strategy.get_test_subset_reference_partitions() == ("train", "val")

    def test_similarity_stratified_accepts_omit_structurally_unknown(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/dataset.json"],
                        "structures_dir": "/tmp/structs",
                    },
                    "split": {
                        "type": "similarity_stratified",
                        "omit_structurally_unknown": True,
                    },
                }
            }
        )

        strategy, _ = build_split_strategy_and_runner(cfg, tmp_path / "similarity_split")

        assert isinstance(strategy, SimilarityStratifiedSplit)
        assert strategy.omit_structurally_unknown is True


def test_sequence_similarity_mmseqs_subsets_use_single_similarity_pass():
    strategy = SequenceSimilaritySplit(
        thresholds=[0.4, 0.7, 0.95],
        sequence_backend="mmseqs",
    )
    train_dataset = ProteinDataset(
        records={
            "train_a": ProteinRecord(uid="train_a", sequence="AAAA"),
        }
    )
    test_dataset = ProteinDataset(
        records={
            "test_low": ProteinRecord(uid="test_low", sequence="BBBB"),
            "test_mid": ProteinRecord(uid="test_mid", sequence="CCCC"),
            "test_high": ProteinRecord(uid="test_high", sequence="DDDD"),
        }
    )

    with patch(
        "profuse.data.split.compute_mmseqs_max_similarity_to_train",
        return_value={
            "test_low": 0.35,
            "test_mid": 0.65,
            "test_high": 0.92,
        },
    ) as mock_max_similarity, patch(
        "profuse.data.split.filter_by_similarity"
    ) as mock_filter_by_similarity:
        (
            subsets,
            enforced_subsets,
            uid_to_min_threshold,
            max_similarity_to_train,
            uid_to_difficulty_bucket,
        ) = strategy._build_test_subsets(
            train_dataset,
            test_dataset,
        )

    mock_max_similarity.assert_called_once()
    mock_filter_by_similarity.assert_not_called()
    assert set(subsets["lt_40"].records) == {"test_low"}
    assert set(subsets["lt_70"].records) == {"test_low", "test_mid"}
    assert set(subsets["lt_95"].records) == {"test_low", "test_mid", "test_high"}
    assert set(subsets["seq_hard"].records) == set()
    assert set(subsets["seq_medium"].records) == {"test_low", "test_mid"}
    assert set(subsets["seq_easy"].records) == {"test_high"}
    assert enforced_subsets[0.4] == {"test_low"}
    assert enforced_subsets[0.7] == {"test_low", "test_mid"}
    assert enforced_subsets[0.95] == {"test_low", "test_mid", "test_high"}
    assert uid_to_min_threshold == {
        "test_low": 0.4,
        "test_mid": 0.7,
        "test_high": 0.95,
    }
    assert max_similarity_to_train == {
        "test_low": 0.35,
        "test_mid": 0.65,
        "test_high": 0.92,
    }
    assert uid_to_difficulty_bucket == {
        "test_low": "medium",
        "test_mid": "medium",
        "test_high": "easy",
    }
