from pathlib import Path

import pytest
from omegaconf import OmegaConf

from profuse.data import runtime_split
from profuse.data.split import RandomSplit, SequenceSimilaritySplit, SimilarityStratifiedSplit, SpeciesSplit


def test_run_runtime_split_disabled(tmp_path, monkeypatch):
    called = {"run": False}

    def _fake_run(*args, **kwargs):
        called["run"] = True

    monkeypatch.setattr(runtime_split, "run_split_from_paths", _fake_run)
    split_cfg = OmegaConf.create({"enabled": False})
    dataset_cfg = OmegaConf.create({"dataset_name": "cafa3"})

    out = runtime_split.run_runtime_split(split_cfg, dataset_cfg, default_output_dir=tmp_path / "splits")
    assert out is None
    assert called["run"] is False


def test_run_runtime_split_random_uses_dataset_name_fallback(tmp_path, monkeypatch):
    captured = {}

    def _fake_run(strategy, cfg):
        captured["strategy"] = strategy
        captured["cfg"] = cfg

    monkeypatch.setattr(runtime_split, "run_split_from_paths", _fake_run)
    monkeypatch.setattr(runtime_split, "get_data_root", lambda: tmp_path)

    split_cfg = OmegaConf.create(
        {
            "enabled": True,
            "type": "random",
            "output_dir": str(tmp_path / "out"),
        }
    )
    dataset_cfg = OmegaConf.create({"dataset_name": "cafa3", "source": None})

    out = runtime_split.run_runtime_split(split_cfg, dataset_cfg, default_output_dir=tmp_path / "default_out")
    assert out == tmp_path / "out"
    assert isinstance(captured["strategy"], RandomSplit)
    assert captured["cfg"].dataset == str(tmp_path / "benchmarks" / "cafa3")
    assert captured["cfg"].annotations is True
    assert captured["cfg"].sequences is True


def test_run_runtime_split_sequence_thresholds_from_csv(tmp_path, monkeypatch):
    captured = {}

    def _fake_run(strategy, cfg):
        captured["strategy"] = strategy
        captured["cfg"] = cfg

    monkeypatch.setattr(runtime_split, "run_split_from_paths", _fake_run)
    monkeypatch.setattr(runtime_split, "get_data_root", lambda: tmp_path)

    split_cfg = OmegaConf.create(
        {
            "enabled": True,
            "type": "sequence_similarity",
            "dataset": "cafa3",
            "thresholds": "0.5,0.7,0.95",
            "output_dir": str(tmp_path / "out"),
        }
    )
    dataset_cfg = OmegaConf.create({"dataset_name": "cafa3"})

    runtime_split.run_runtime_split(split_cfg, dataset_cfg, default_output_dir=tmp_path / "default_out")

    strategy = captured["strategy"]
    assert isinstance(strategy, SequenceSimilaritySplit)
    assert strategy.thresholds == [0.5, 0.7, 0.95]


def test_run_runtime_split_sequence_subset_mode_wires_similarity_dataset(tmp_path, monkeypatch):
    captured = {}

    def _fake_run(strategy, cfg):
        captured["strategy"] = strategy
        captured["cfg"] = cfg

    monkeypatch.setattr(runtime_split, "run_split_from_paths", _fake_run)
    monkeypatch.setattr(runtime_split, "get_data_root", lambda: tmp_path)

    split_cfg = OmegaConf.create(
        {
            "enabled": True,
            "type": "sequence_similarity",
            "dataset": "cafa3",
            "dataset_partition": "test",
            "dataset_similarity_partition": "train",
            "output_dir": str(tmp_path / "out"),
        }
    )
    dataset_cfg = OmegaConf.create({"dataset_name": "cafa3"})

    runtime_split.run_runtime_split(split_cfg, dataset_cfg, default_output_dir=tmp_path / "default_out")

    assert isinstance(captured["strategy"], SequenceSimilaritySplit)
    assert captured["cfg"].dataset == str(tmp_path / "benchmarks" / "cafa3")
    assert captured["cfg"].dataset_partition == "test"
    assert captured["cfg"].dataset_similarity == str(tmp_path / "benchmarks" / "cafa3")
    assert captured["cfg"].dataset_similarity_partition == "train"


def test_run_runtime_split_temporal_requires_t1(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_split, "get_data_root", lambda: tmp_path)
    split_cfg = OmegaConf.create({"enabled": True, "type": "temporal", "dataset": "cafa3"})
    dataset_cfg = OmegaConf.create({"dataset_name": "cafa3"})

    with pytest.raises(ValueError, match="dataset_t1"):
        runtime_split.run_runtime_split(split_cfg, dataset_cfg, default_output_dir=tmp_path / "out")


def test_run_runtime_split_species_builds_strategy(tmp_path, monkeypatch):
    captured = {}

    def _fake_run(strategy, cfg):
        captured["strategy"] = strategy
        captured["cfg"] = cfg

    monkeypatch.setattr(runtime_split, "run_split_from_paths", _fake_run)
    monkeypatch.setattr(runtime_split, "get_data_root", lambda: tmp_path)

    split_cfg = OmegaConf.create(
        {
            "enabled": True,
            "type": "species",
            "dataset": "cafa3",
            "species": "human",
            "test_species": "mouse",
            "output_dir": str(tmp_path / "out"),
        }
    )
    dataset_cfg = OmegaConf.create({"dataset_name": "cafa3"})

    runtime_split.run_runtime_split(split_cfg, dataset_cfg, default_output_dir=tmp_path / "default_out")

    strategy = captured["strategy"]
    assert isinstance(strategy, SpeciesSplit)
    assert strategy.species == "human"
    assert strategy.test_species == "mouse"


def test_run_runtime_split_similarity_stratified_builds_strategy(tmp_path, monkeypatch):
    captured = {}

    def _fake_run(strategy, cfg):
        captured["strategy"] = strategy
        captured["cfg"] = cfg

    monkeypatch.setattr(runtime_split, "run_split_from_paths", _fake_run)
    monkeypatch.setattr(runtime_split, "get_data_root", lambda: tmp_path)

    split_cfg = OmegaConf.create(
        {
            "enabled": True,
            "type": "similarity_stratified",
            "dataset": "cafa3",
            "structures_dir": str(tmp_path / "structs"),
            "output_dir": str(tmp_path / "out"),
        }
    )
    dataset_cfg = OmegaConf.create({"dataset_name": "cafa3"})

    runtime_split.run_runtime_split(split_cfg, dataset_cfg, default_output_dir=tmp_path / "default_out")

    strategy = captured["strategy"]
    assert isinstance(strategy, SimilarityStratifiedSplit)
    assert strategy.get_test_subset_reference_partitions() == ("train", "val")
    assert captured["cfg"].structures_dir == str(tmp_path / "structs")
