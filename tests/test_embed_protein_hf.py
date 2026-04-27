import json
import sys
import types

import torch
import pytest
from omegaconf import OmegaConf

import profuse.embed_protein as embed_protein
from profuse.embed_protein import _push_to_hub_from_local


class _FakeHfApi:
    create_repo_calls = []
    upload_file_calls = []

    def __init__(self, token=None):
        self.token = token

    def create_repo(self, **kwargs):
        self.__class__.create_repo_calls.append(kwargs)

    def upload_file(self, **kwargs):
        self.__class__.upload_file_calls.append(kwargs)


class _FakeLoadedDataset:
    push_calls = []

    def push_to_hub(self, **kwargs):
        self.__class__.push_calls.append(kwargs)


class _FakeDataset:
    from_dict_calls = []

    def __init__(self, data):
        self.data = data

    @classmethod
    def from_dict(cls, data):
        cls.from_dict_calls.append(data)
        return cls(data)


class _FakeDatasetDict(dict):
    push_calls = []

    def push_to_hub(self, **kwargs):
        self.__class__.push_calls.append(kwargs)


class _FakeDatasetsModule:
    load_dataset_calls = []
    Dataset = _FakeDataset
    DatasetDict = _FakeDatasetDict

    @staticmethod
    def load_dataset(fmt, data_files):
        _FakeDatasetsModule.load_dataset_calls.append(
            {"fmt": fmt, "data_files": data_files}
        )
        return _FakeLoadedDataset()


def _install_fake_hf_modules(monkeypatch):
    # reset call logs
    _FakeHfApi.create_repo_calls = []
    _FakeHfApi.upload_file_calls = []
    _FakeLoadedDataset.push_calls = []
    _FakeDataset.from_dict_calls = []
    _FakeDatasetDict.push_calls = []
    _FakeDatasetsModule.load_dataset_calls = []

    fake_hf = types.SimpleNamespace(HfApi=_FakeHfApi)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "datasets", _FakeDatasetsModule)


def _prepare_embedding_files(tmp_path):
    output_dir = tmp_path / "embs"
    output_dir.mkdir(parents=True)

    (output_dir / "manifest.json").write_text(json.dumps({"ok": True}))
    (output_dir / "index.json").write_text(json.dumps([]))

    shard_path = output_dir / "shard_000.pt"
    torch.save(
        {
            "ids": ["P1", "P2"],
            "embeddings": torch.randn(2, 4),
            "model_name": "ESM-1b",
            "level": "protein",
        },
        shard_path,
    )

    parquet_path = output_dir / "embeddings.parquet"
    parquet_path.write_text("fake parquet")

    return output_dir, ["shard_000.pt"], parquet_path


def test_push_to_hub_requires_repo_id(tmp_path):
    output_dir, shard_paths, parquet_path = _prepare_embedding_files(tmp_path)
    cfg = OmegaConf.create({"push_to_hub": True})

    with pytest.raises(ValueError, match="hf_repo_id"):
        _push_to_hub_from_local(
            output_dir=output_dir,
            shard_paths=shard_paths,
            model_name="ESM-1b",
            level="protein",
            embed_cfg=cfg,
            parquet_path=parquet_path,
        )


def test_push_to_hub_accepts_legacy_repo_keys_and_pushes_parquet(tmp_path, monkeypatch):
    _install_fake_hf_modules(monkeypatch)
    output_dir, shard_paths, parquet_path = _prepare_embedding_files(tmp_path)

    cfg = OmegaConf.create(
        {
            "repo_id": "org/embeddings-repo",
            "private": True,
            "hf_token": "token-123",
        }
    )

    _push_to_hub_from_local(
        output_dir=output_dir,
        shard_paths=shard_paths,
        model_name="ESM-1b",
        level="protein",
        embed_cfg=cfg,
        parquet_path=parquet_path,
    )

    assert len(_FakeHfApi.create_repo_calls) == 1
    assert _FakeHfApi.create_repo_calls[0]["repo_id"] == "org/embeddings-repo"
    assert _FakeHfApi.create_repo_calls[0]["private"] is True
    assert _FakeHfApi.create_repo_calls[0]["repo_type"] == "dataset"

    # manifest + index + 1 shard
    assert len(_FakeHfApi.upload_file_calls) == 3

    # protein-level with parquet uses load_dataset(...).push_to_hub
    assert len(_FakeDatasetsModule.load_dataset_calls) == 1
    assert _FakeDatasetsModule.load_dataset_calls[0]["fmt"] == "parquet"
    assert _FakeLoadedDataset.push_calls[0]["repo_id"] == "org/embeddings-repo"

    # no fallback tiny manifest dataset in this path
    assert len(_FakeDataset.from_dict_calls) == 0
    assert len(_FakeDatasetDict.push_calls) == 0


def test_push_to_hub_can_skip_raw_archive_uploads(tmp_path, monkeypatch):
    _install_fake_hf_modules(monkeypatch)
    output_dir, shard_paths, parquet_path = _prepare_embedding_files(tmp_path)

    cfg = OmegaConf.create(
        {
            "hf_repo_id": "org/embeddings-repo",
            "hf_private": False,
        }
    )

    _push_to_hub_from_local(
        output_dir=output_dir,
        shard_paths=shard_paths,
        model_name="ESM-1b",
        level="protein",
        embed_cfg=cfg,
        parquet_path=parquet_path,
        upload_archive_files=False,
    )

    assert len(_FakeHfApi.create_repo_calls) == 1
    assert len(_FakeHfApi.upload_file_calls) == 0
    assert len(_FakeDatasetsModule.load_dataset_calls) == 1
    assert _FakeLoadedDataset.push_calls[0]["repo_id"] == "org/embeddings-repo"


def test_push_to_hub_residue_falls_back_to_manifest_dataset(tmp_path, monkeypatch):
    _install_fake_hf_modules(monkeypatch)
    output_dir, shard_paths, _ = _prepare_embedding_files(tmp_path)

    cfg = OmegaConf.create(
        {
            "hf_repo_id": "org/residue-repo",
            "hf_repo_type": "dataset",
            "hf_private": False,
            "hf_token": None,
        }
    )

    _push_to_hub_from_local(
        output_dir=output_dir,
        shard_paths=shard_paths,
        model_name="ESM-1b",
        level="residue",
        embed_cfg=cfg,
        parquet_path=None,
    )

    # residue path should not call load_dataset(parquet)
    assert len(_FakeDatasetsModule.load_dataset_calls) == 0

    # tiny manifest dataset path
    assert len(_FakeDataset.from_dict_calls) == 1
    row = _FakeDataset.from_dict_calls[0]
    assert row["model_name"] == ["ESM-1b"]
    assert row["level"] == ["residue"]
    assert row["shards"] == [shard_paths]

    assert len(_FakeDatasetDict.push_calls) == 1
    assert _FakeDatasetDict.push_calls[0]["repo_id"] == "org/residue-repo"


def test_create_datamodule_strips_hydra_metadata(monkeypatch):
    captured = {}

    class _FakeDataModule:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(embed_protein, "ProteinDataModule", _FakeDataModule)

    cfg = OmegaConf.create(
        {
            "_target_": "profuse.data.modules.datamodule.ProteinDataModule",
            "source": "/tmp/dataset",
            "format": "profuse-cafa5",
            "dataset_name": "profuse-cafa5",
        }
    )

    embed_protein._create_datamodule(cfg)

    assert "_target_" not in captured
    assert captured["source"] == "/tmp/dataset"
    assert captured["format"] == "profuse-cafa5"
    assert captured["dataset_name"] == "profuse-cafa5"


def test_create_datamodule_applies_runtime_overrides(monkeypatch):
    captured = {}

    class _FakeDataModule:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(embed_protein, "ProteinDataModule", _FakeDataModule)

    cfg = OmegaConf.create(
        {
            "_target_": "profuse.data.modules.datamodule.ProteinDataModule",
            "source": "/tmp/dataset",
            "device": None,
            "batch_size": 16,
        }
    )

    embed_protein._create_datamodule(
        cfg,
        device="cuda",
        batch_size=32,
    )

    assert "_target_" not in captured
    assert captured["source"] == "/tmp/dataset"
    assert captured["device"] == "cuda"
    assert captured["batch_size"] == 32
