import json
import sys
import types
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from profuse import inference as inference_module
from profuse.inference import _load_model_from_hf, _extract_id_to_go_from_model


class _DummyModelClass:
    last_call = None

    @classmethod
    def from_pretrained(cls, repo_id, **kwargs):
        cls.last_call = {"repo_id": repo_id, "kwargs": kwargs}
        return {"loaded": True, "repo_id": repo_id}


def test_load_model_from_hf_uses_registry_and_repo(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"model_key": "dummy_model"}))

    hf_module = types.ModuleType("huggingface_hub")

    def fake_hf_hub_download(**kwargs):
        assert kwargs["repo_id"] == "my-org/my-profuse-model"
        assert kwargs["filename"] == "config.json"
        return str(cfg_path)

    hf_module.hf_hub_download = fake_hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf_module)
    model_registry = {"dummy_model": _DummyModelClass}
    monkeypatch.setattr(inference_module, "_get_model_registry", lambda: model_registry)

    cfg = OmegaConf.create(
        {
            "inference": {
                "hf_repo_id": "my-org/my-profuse-model",
                "hf_revision": "main",
                "hf_cache_dir": "/tmp/hf-cache",
                "hf_local_files_only": True,
                "hf_token": "token-xyz",
                "strict": False,
            }
        }
    )

    model = _load_model_from_hf(cfg, map_location="cpu")
    assert model["loaded"] is True
    assert _DummyModelClass.last_call["repo_id"] == "my-org/my-profuse-model"
    assert _DummyModelClass.last_call["kwargs"]["revision"] == "main"
    assert _DummyModelClass.last_call["kwargs"]["cache_dir"] == "/tmp/hf-cache"
    assert _DummyModelClass.last_call["kwargs"]["local_files_only"] is True
    assert _DummyModelClass.last_call["kwargs"]["token"] == "token-xyz"


def test_extract_id_to_go_from_model_prefers_id2label():
    class _Model:
        id2label = {"0": "GO:0000001", 1: "GO:0000002"}
        label2id = {"GO:9999999": 0}

    id_to_go = _extract_id_to_go_from_model(_Model())
    assert id_to_go == {0: "GO:0000001", 1: "GO:0000002"}


def test_extract_id_to_go_from_model_falls_back_to_label2id():
    class _Model:
        id2label = None
        label2id = {"GO:0001111": 0, "GO:0002222": 1}

    id_to_go = _extract_id_to_go_from_model(_Model())
    assert id_to_go == {0: "GO:0001111", 1: "GO:0002222"}


def test_main_resolves_local_model_and_dataset_paths_against_original_cwd(monkeypatch, tmp_path):
    repo_root = tmp_path
    model_dir_rel = Path("models/cafa3/MFO/esm1b_emb_v1_mfo/checkpoints")
    model_dir_abs = repo_root / model_dir_rel
    model_dir_abs.mkdir(parents=True)
    label_map_abs = repo_root / "labels/label2id.json"
    label_map_abs.parent.mkdir(parents=True)
    label_map_abs.write_text(json.dumps({"GO:0000001": 0}))
    (model_dir_abs / "config.yaml").write_text(
        "\n".join(
            [
                "model:",
                "  featuriser:",
                "    cfg:",
                "      precomputed_cfg:",
                "        local_dir: data/embeddings/cafa3-esm1b-all",
                "  label2id: labels/label2id.json",
                "  protein_encoder:",
                "    path: ~/.cache/profuse/esm",
                "dataset:",
                "  source: data/train_dataset",
            ]
        )
        + "\n"
    )

    calls = {}

    def fake_to_absolute_path(path_str):
        path = Path(path_str)
        return str(path if path.is_absolute() else repo_root / path)

    class _DummyModel:
        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval_called"] = True

        def predict_loader(self, loader, **kwargs):
            calls["loader"] = loader
            calls["predict_kwargs"] = kwargs
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            calls["dataset_kwargs"] = kwargs
            self.mgr = types.SimpleNamespace(go_terms_to_ids={"GO:0000001": 0})

        def setup(self, stage=None):
            calls["dataset_stage"] = stage

        def test_dataloader(self):
            return ["batch"]

    def fake_load_from_dir(load_dir, **kwargs):
        calls["load_dir"] = load_dir
        calls["load_kwargs"] = kwargs
        return _DummyModel()

    monkeypatch.setattr(inference_module, "to_absolute_path", fake_to_absolute_path)
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(
            get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir="outputs/inference"))
        ),
    )
    monkeypatch.setattr(inference_module.BaseModel, "load_from_dir", staticmethod(fake_load_from_dir))
    monkeypatch.setattr(inference_module, "ProteinDataModule", _DummyDataModule)

    cfg = OmegaConf.create(
        {
            "inference": {
                "model_source": "local",
                "model_dir": str(model_dir_rel),
                "model_filename": "model.pt",
                "map_location": "cpu",
                "source": "dataset",
                "split": "test",
                "batch_size": 2,
                "num_workers": 0,
                "device": "cpu",
                "threshold": 0.0,
                "output_csv": "predictions.csv",
                "dataset": {
                    "source": "data/new_benchmark",
                    "format": "json",
                    "dataset_type": "sequence",
                },
            }
        }
    )

    inference_module.main.__wrapped__(cfg)

    assert calls["load_dir"] == str(model_dir_abs)
    assert (
        calls["load_kwargs"]["config_override"]["featuriser"]["cfg"]["precomputed_cfg"]["local_dir"]
        == str(repo_root / "data/embeddings/cafa3-esm1b-all")
    )
    assert calls["load_kwargs"]["config_override"]["label2id"] == str(repo_root / "labels/label2id.json")
    assert (
        calls["load_kwargs"]["config_override"]["protein_encoder"]["path"]
        == str(Path("~/.cache/profuse/esm").expanduser())
    )
    assert calls["dataset_kwargs"]["source"] == str(repo_root / "data/new_benchmark")
    assert calls["dataset_stage"] == "test"
    assert (model_dir_abs / "predictions.csv").exists()
    sidecar_path = model_dir_abs / "predictions.go_terms_to_ids.json"
    assert sidecar_path.exists()
    assert json.loads(sidecar_path.read_text()) == {"GO:0000001": 0}


def test_main_falls_back_to_checkpoint_config_when_run_root_has_no_config(monkeypatch, tmp_path):
    repo_root = tmp_path
    run_dir_rel = Path("models/cafa3/BPO/esm1b_run")
    run_dir_abs = repo_root / run_dir_rel
    ckpt_dir = run_dir_abs / "checkpoints"
    hydra_dir = run_dir_abs / ".hydra"
    ckpt_dir.mkdir(parents=True)
    hydra_dir.mkdir(parents=True)

    (ckpt_dir / "config.yaml").write_text(
        "\n".join(
            [
                "model:",
                "  label2id:",
                "    GO:0000001: 0",
                "dataset:",
                "  source: data/checkpoint_dataset",
                "  format: json",
                "  dataset_type: sequence",
            ]
        )
        + "\n"
    )
    (hydra_dir / "config.yaml").write_text(
        "\n".join(
            [
                "model: {}",
                "dataset:",
                "  source: data/hydra_dataset",
                "  format: json",
                "  dataset_type: sequence",
            ]
        )
        + "\n"
    )

    calls = {}

    def fake_to_absolute_path(path_str):
        path = Path(path_str)
        return str(path if path.is_absolute() else repo_root / path)

    class _DummyModel:
        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval_called"] = True

        def predict_loader(self, loader, **kwargs):
            calls["loader"] = loader
            calls["predict_kwargs"] = kwargs
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            calls["dataset_kwargs"] = kwargs
            self.mgr = types.SimpleNamespace(go_terms_to_ids={"GO:0000001": 0})

        def setup(self, stage=None):
            calls["dataset_stage"] = stage

        def test_dataloader(self):
            return ["batch"]

    def fake_load_from_dir(load_dir, **kwargs):
        calls["load_dir"] = load_dir
        calls["load_kwargs"] = kwargs
        return _DummyModel()

    monkeypatch.setattr(inference_module, "to_absolute_path", fake_to_absolute_path)
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(
            get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir="outputs/inference"))
        ),
    )
    monkeypatch.setattr(inference_module.BaseModel, "load_from_dir", staticmethod(fake_load_from_dir))
    monkeypatch.setattr(inference_module, "ProteinDataModule", _DummyDataModule)

    cfg = OmegaConf.create(
        {
            "inference": {
                "model_source": "local",
                "model_dir": str(run_dir_rel),
                "model_filename": "checkpoints/best_model.ckpt",
                "map_location": "cpu",
                "source": "dataset",
                "split": "test",
                "batch_size": 2,
                "num_workers": 0,
                "device": "cpu",
                "threshold": 0.0,
                "output_csv": "predictions.csv",
            }
        }
    )

    inference_module.main.__wrapped__(cfg)

    assert calls["load_dir"] == str(run_dir_abs)
    assert calls["load_kwargs"]["filename"] == "checkpoints/best_model.ckpt"
    assert calls["load_kwargs"]["config_override"]["label2id"] == {"GO:0000001": 0}
    assert calls["dataset_kwargs"]["source"] == str(repo_root / "data/checkpoint_dataset")
    assert calls["dataset_stage"] == "test"
    assert (run_dir_abs / "predictions.csv").exists()
    assert (run_dir_abs / "predictions.go_terms_to_ids.json").exists()


def test_main_fails_on_dataset_label_space_mismatch(monkeypatch, tmp_path):
    repo_root = tmp_path
    run_dir_rel = Path("models/cafa3/BPO/esm1b_run")
    run_dir_abs = repo_root / run_dir_rel
    run_dir_abs.mkdir(parents=True)

    (run_dir_abs / "config.yaml").write_text(
        "\n".join(
            [
                "model:",
                "  label2id:",
                "    GO:0000001: 0",
                "dataset:",
                "  source: data/checkpoint_dataset",
                "  format: json",
                "  dataset_type: sequence",
            ]
        )
        + "\n"
    )

    def fake_to_absolute_path(path_str):
        path = Path(path_str)
        return str(path if path.is_absolute() else repo_root / path)

    class _DummyModel:
        def to(self, device):
            return self

        def eval(self):
            return None

        def predict_loader(self, loader, **kwargs):
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            self.mgr = types.SimpleNamespace(go_terms_to_ids={"GO:9999999": 0})

        def setup(self, stage=None):
            return None

        def test_dataloader(self):
            return ["batch"]

    monkeypatch.setattr(inference_module, "to_absolute_path", fake_to_absolute_path)
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(
            get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir="outputs/inference"))
        ),
    )
    monkeypatch.setattr(
        inference_module.BaseModel,
        "load_from_dir",
        staticmethod(lambda load_dir, **kwargs: _DummyModel()),
    )
    monkeypatch.setattr(inference_module, "ProteinDataModule", _DummyDataModule)

    cfg = OmegaConf.create(
        {
            "inference": {
                "model_source": "local",
                "model_dir": str(run_dir_rel),
                "model_filename": "model.pt",
                "map_location": "cpu",
                "source": "dataset",
                "split": "test",
                "batch_size": 2,
                "num_workers": 0,
                "device": "cpu",
                "threshold": 0.0,
                "output_csv": "predictions.csv",
            }
        }
    )

    with pytest.raises(ValueError, match="Inference aborted because the model checkpoint label space does not match"):
        inference_module.main.__wrapped__(cfg)


def test_main_realigns_dataset_label_space_when_only_indices_differ(monkeypatch, tmp_path):
    repo_root = tmp_path
    run_dir_rel = Path("models/cafa3/MFO/esm1b_run")
    run_dir_abs = repo_root / run_dir_rel
    run_dir_abs.mkdir(parents=True)

    (run_dir_abs / "config.yaml").write_text(
        "\n".join(
            [
                "model:",
                "  label2id:",
                "    GO:0000001: 0",
                "    GO:0000002: 1",
                "dataset:",
                "  source: data/checkpoint_dataset",
                "  format: json",
                "  dataset_type: sequence",
            ]
        )
        + "\n"
    )

    calls = {}

    def fake_to_absolute_path(path_str):
        path = Path(path_str)
        return str(path if path.is_absolute() else repo_root / path)

    class _DummyDataset:
        def transform_labels(self, mapping, multi_hot=True):
            calls["realigned_mapping"] = dict(mapping)

    class _DummyModel:
        def to(self, device):
            return self

        def eval(self):
            return None

        def predict_loader(self, loader, **kwargs):
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            self.mgr = types.SimpleNamespace(
                go_terms_to_ids={"GO:0000002": 0, "GO:0000001": 1},
                transform_labels=True,
                dataset=_DummyDataset(),
            )

        def setup(self, stage=None):
            return None

        def test_dataloader(self):
            return ["batch"]

    monkeypatch.setattr(inference_module, "to_absolute_path", fake_to_absolute_path)
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(
            get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir="outputs/inference"))
        ),
    )
    monkeypatch.setattr(
        inference_module.BaseModel,
        "load_from_dir",
        staticmethod(lambda load_dir, **kwargs: _DummyModel()),
    )
    monkeypatch.setattr(inference_module, "ProteinDataModule", _DummyDataModule)

    cfg = OmegaConf.create(
        {
            "inference": {
                "model_source": "local",
                "model_dir": str(run_dir_rel),
                "model_filename": "model.pt",
                "map_location": "cpu",
                "source": "dataset",
                "split": "test",
                "batch_size": 2,
                "num_workers": 0,
                "device": "cpu",
                "threshold": 0.0,
                "output_csv": "predictions.csv",
            }
        }
    )

    inference_module.main.__wrapped__(cfg)

    assert calls["realigned_mapping"] == {"GO:0000001": 0, "GO:0000002": 1}
    assert (run_dir_abs / "predictions.csv").exists()


def test_main_resolves_local_fasta_path_against_original_cwd(monkeypatch, tmp_path):
    repo_root = tmp_path
    model_dir_rel = Path("models/local/checkpoints")
    model_dir_abs = repo_root / model_dir_rel
    model_dir_abs.mkdir(parents=True)
    (model_dir_abs / "config.yaml").write_text("model: {}\n")

    fasta_rel = Path("data/queries.fasta")
    fasta_abs = repo_root / fasta_rel
    fasta_abs.parent.mkdir(parents=True)
    fasta_abs.write_text(">P1\nMSEQ\n")

    calls = {}

    def fake_to_absolute_path(path_str):
        path = Path(path_str)
        return str(path if path.is_absolute() else repo_root / path)

    class _DummyModel:
        def to(self, device):
            return self

        def eval(self):
            return None

        def predict_loader(self, loader, **kwargs):
            calls["loader"] = loader
            return []

    class _DummySequenceDataset:
        def __init__(self, records, device, external_sequences=None):
            self.records = records
            self.device = device
            self.external_sequences = external_sequences
            self.collate_fn = lambda batch: batch

    class _DummyLoader(list):
        def __init__(self):
            super().__init__([1])

    def fake_load_from_dir(load_dir, **kwargs):
        calls["load_dir"] = load_dir
        return _DummyModel()

    def fake_load_sequences(path):
        calls["fasta_path"] = path
        return types.SimpleNamespace(records={"P1": object()})

    monkeypatch.setattr(inference_module, "to_absolute_path", fake_to_absolute_path)
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(
            get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir="outputs/inference"))
        ),
    )
    monkeypatch.setattr(inference_module.BaseModel, "load_from_dir", staticmethod(fake_load_from_dir))
    monkeypatch.setattr(
        inference_module.ProteinDataset,
        "load_sequences",
        staticmethod(fake_load_sequences),
    )
    monkeypatch.setattr(inference_module, "SequenceDataset", _DummySequenceDataset)
    monkeypatch.setattr(inference_module, "DataLoader", lambda *args, **kwargs: _DummyLoader())

    cfg = OmegaConf.create(
        {
            "inference": {
                "model_source": "local",
                "model_dir": str(model_dir_rel),
                "model_filename": "model.pt",
                "map_location": "cpu",
                "source": "fasta",
                "fasta_path": str(fasta_rel),
                "batch_size": 1,
                "num_workers": 0,
                "device": "cpu",
                "threshold": 0.0,
                "output_csv": "predictions.csv",
            }
        }
    )

    inference_module.main.__wrapped__(cfg)

    assert calls["load_dir"] == str(model_dir_abs)
    assert calls["fasta_path"] == str(fasta_abs)
    assert (model_dir_abs / "predictions.csv").exists()
