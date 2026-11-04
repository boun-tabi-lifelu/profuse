import json
import sys
import types
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

import profuse.inference as inference_module
import profuse.models.hub as hub_module
from profuse.inference import _extract_id_to_go_from_model, _load_model_from_hf
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.sequential.protein_cnn import ProteinCNN, ProteinCNNConfig
from profuse.models.sequential.emb_mlp import EmbeddingMLP
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoderConfig


class _CustomHFLoaderModel:
    last_call = None

    @classmethod
    def from_pretrained(cls, repo_id, **kwargs):
        cls.last_call = {"repo_id": repo_id, "kwargs": kwargs}
        return {"loaded_from_custom_loader": True, "repo_id": repo_id}


def test_load_model_from_hf_preserves_class_specific_loader(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text('{"model_key": "custom_loader_model"}')

    def fake_hf_hub_download(repo_id, filename, **kwargs):
        assert repo_id == "my-org/custom-loader-model"
        if filename == "config.json":
            return str(config_path)
        raise AssertionError(f"Unexpected filename requested: {filename}")

    monkeypatch.setattr(hub_module, "hf_hub_download", fake_hf_hub_download)
    monkeypatch.setitem(hub_module.MODEL_REGISTRY, "custom_loader_model", _CustomHFLoaderModel)

    cfg = OmegaConf.create(
        {
            "inference": {
                "hf_repo_id": "my-org/custom-loader-model",
                "hf_local_files_only": True,
                "strict": False,
            }
        }
    )

    loaded = _load_model_from_hf(cfg, map_location="cpu")

    assert loaded["loaded_from_custom_loader"] is True
    assert _CustomHFLoaderModel.last_call["repo_id"] == "my-org/custom-loader-model"


def test_load_model_from_hf_supports_hub_style_repo(monkeypatch, tmp_path):
    model = ProteinCNN.from_config(
        ProteinCNNConfig(
            protein_encoder=ProteinCNNEncoderConfig(nb_filters=32, max_kernel=16, step=8),
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
        )
    )

    saved_dir = tmp_path / "saved_model"
    model._save_pretrained(str(saved_dir))

    config_path = saved_dir / "config.json"
    weights_path = saved_dir / "pytorch_model.safetensors"

    def fake_hf_hub_download(repo_id, filename, **kwargs):
        assert repo_id == "my-org/my-profuse-model"
        if filename == "config.json":
            return str(config_path)
        if filename == "pytorch_model.safetensors":
            return str(weights_path)
        if filename == "label_map.json":
            raise FileNotFoundError("label_map.json does not exist")
        raise AssertionError(f"Unexpected filename requested: {filename}")

    monkeypatch.setattr(hub_module, "hf_hub_download", fake_hf_hub_download)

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

    loaded = _load_model_from_hf(cfg, map_location="cpu")
    assert isinstance(loaded, ProteinCNN)

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), loaded.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6)


def test_load_model_from_hf_supports_base_model_style_repo(monkeypatch, tmp_path):
    model = EmbeddingMLP(
        encoder_dim=64,
        source_name="test_src",
        head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
    )

    config_path = tmp_path / "config.yaml"
    weights_path = tmp_path / "model.pt"
    OmegaConf.save(
        OmegaConf.create(
            {
                "_target_": "profuse.models.sequential.emb_mlp.EmbeddingMLP",
                "encoder_dim": 64,
                "source_name": "test_src",
                "head": {
                    "output_dim": 3,
                    "hidden_dims": [8],
                    "dropout": 0.0,
                },
            }
        ),
        config_path,
    )
    torch.save(model.state_dict(), weights_path)

    def fake_hf_hub_download(repo_id, filename, **kwargs):
        assert repo_id == "my-org/my-base-model-save"
        if filename == "config.json":
            raise FileNotFoundError("config.json does not exist")
        if filename == "config.yaml":
            return str(config_path)
        if filename == "pytorch_model.safetensors":
            raise FileNotFoundError("pytorch_model.safetensors does not exist")
        if filename == "model.pt":
            return str(weights_path)
        if filename == "label_map.json":
            raise FileNotFoundError("label_map.json does not exist")
        raise AssertionError(f"Unexpected filename requested: {filename}")

    monkeypatch.setattr(hub_module, "hf_hub_download", fake_hf_hub_download)

    cfg = OmegaConf.create(
        {
            "inference": {
                "hf_repo_id": "my-org/my-base-model-save",
                "hf_local_files_only": True,
                "strict": True,
            }
        }
    )

    loaded = _load_model_from_hf(cfg, map_location="cpu")
    assert isinstance(loaded, EmbeddingMLP)

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), loaded.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6)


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

def test_extract_id_to_go_from_model_ignores_go_featuriser_term2id():
    # The GO featuriser vocabulary covers every embedded GO term, not the
    # model's label space, so it must not be used as the label map.
    class _Model:
        id2label = None
        label2id = None
        go_featuriser = types.SimpleNamespace(
            term2id={"GO:0001111": 0, "GO:0002222": 1}
        )

    assert _extract_id_to_go_from_model(_Model()) is None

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


def test_main_recovers_label_map_from_local_run_sidecar(monkeypatch, tmp_path):
    repo_root = tmp_path
    run_dir_rel = Path("models/cafa5/MFO/go_term_decoder_run")
    run_dir_abs = repo_root / run_dir_rel
    run_dir_abs.mkdir(parents=True)

    (run_dir_abs / "config.yaml").write_text(
        "\n".join(
            [
                "model: {}",
                "dataset:",
                "  source: data/checkpoint_dataset",
                "  format: json",
                "  dataset_type: sequence",
            ]
        )
        + "\n"
    )
    run_label2id = {"GO:0000001": 0, "GO:0000002": 1}
    (run_dir_abs / "go_terms_to_ids.json").write_text(json.dumps(run_label2id))

    def fake_to_absolute_path(path_str):
        path = Path(path_str)
        return str(path if path.is_absolute() else repo_root / path)

    class _DummyModel:
        go_featuriser = types.SimpleNamespace(
            term2id={"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2}
        )

        def to(self, device):
            return self

        def eval(self):
            return None

        def predict_loader(self, loader, **kwargs):
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            self.mgr = types.SimpleNamespace(go_terms_to_ids=dict(run_label2id))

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

    label_map_path = run_dir_abs / "predictions.go_terms_to_ids.json"
    assert json.loads(label_map_path.read_text()) == run_label2id


@pytest.mark.parametrize("apply_constraint", [True, False])
def test_main_drops_hierarchy_constraint_only_when_disabled(monkeypatch, tmp_path, apply_constraint):
    repo_root = tmp_path
    run_dir_rel = Path("models/cafa5/BPO/attn_pool_mlp_run")
    run_dir_abs = repo_root / run_dir_rel
    run_dir_abs.mkdir(parents=True)
    (run_dir_abs / "config.yaml").write_text(
        "\n".join(["model: {}", "dataset:", "  source: data/checkpoint_dataset", "  format: json"]) + "\n"
    )
    run_label2id = {"GO:0000001": 0, "GO:0000002": 1}
    (run_dir_abs / "go_terms_to_ids.json").write_text(json.dumps(run_label2id))

    constraint = object()

    class _DummyModel:
        hierarchy_constraint = constraint

        def to(self, device):
            return self

        def eval(self):
            return None

        def predict_loader(self, loader, **kwargs):
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            self.mgr = types.SimpleNamespace(go_terms_to_ids=dict(run_label2id))

        def setup(self, stage=None):
            return None

        def test_dataloader(self):
            return ["batch"]

    model = _DummyModel()
    monkeypatch.setattr(
        inference_module,
        "to_absolute_path",
        lambda path_str: str(Path(path_str) if Path(path_str).is_absolute() else repo_root / path_str),
    )
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(
            get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir="outputs/inference"))
        ),
    )
    monkeypatch.setattr(inference_module.BaseModel, "load_from_dir", staticmethod(lambda load_dir, **kwargs: model))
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
                "apply_hierarchy_constraint": apply_constraint,
            }
        }
    )

    inference_module.main.__wrapped__(cfg)

    assert model.hierarchy_constraint is (constraint if apply_constraint else None)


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


def test_main_binds_model_label_space_when_mismatch_is_allowed(monkeypatch, tmp_path):
    repo_root = tmp_path
    run_dir_rel = Path("models/cafa5/MFO/go_query_run")
    run_dir_abs = repo_root / run_dir_rel
    run_dir_abs.mkdir(parents=True)
    (run_dir_abs / "config.yaml").write_text(
        "\n".join(["model:", "  label2id:", "    GO:0000001: 0", "    GO:0000002: 1",
                   "dataset:", "  source: data/checkpoint_dataset", "  format: json", "  dataset_type: sequence"])
        + "\n"
    )
    calls = {}

    class _DummyDataset:
        def transform_labels(self, mapping, multi_hot=True):
            calls["labels_mapping"] = dict(mapping)

    class _DummyModel:
        def bind_dataset(self, mgr):
            calls["bound_mapping"] = dict(mgr.go_terms_to_ids)

        def to(self, device):
            return self

        def eval(self):
            return None

        def predict_loader(self, loader, **kwargs):
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            # an inference dataset with a different label space (other proteins, other terms)
            self.mgr = types.SimpleNamespace(go_terms_to_ids={"GO:0000003": 0}, num_classes=1, dataset=_DummyDataset())

        def setup(self, stage=None):
            return None

        def test_dataloader(self):
            return ["batch"]

    monkeypatch.setattr(
        inference_module,
        "to_absolute_path",
        lambda path_str: str(Path(path_str) if Path(path_str).is_absolute() else repo_root / path_str),
    )
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir="outputs/inference"))),
    )
    monkeypatch.setattr(inference_module.BaseModel, "load_from_dir", staticmethod(lambda load_dir, **kwargs: _DummyModel()))
    monkeypatch.setattr(inference_module, "ProteinDataModule", _DummyDataModule)
    cfg = OmegaConf.create({"inference": {
        "model_source": "local", "model_dir": str(run_dir_rel), "model_filename": "model.pt",
        "map_location": "cpu", "source": "dataset", "split": "test", "batch_size": 2, "num_workers": 0,
        "device": "cpu", "threshold": 0.0, "output_csv": "predictions.csv", "enforce_label_space_match": False,
    }})

    inference_module.main.__wrapped__(cfg)

    # the model keeps its own terms (e.g. a GO-query model's queries), not the dataset's
    assert calls["bound_mapping"] == {"GO:0000001": 0, "GO:0000002": 1}
    assert calls["labels_mapping"] == {"GO:0000001": 0, "GO:0000002": 1}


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


def test_main_keeps_training_loader_featuriser_with_dataset_override(monkeypatch, tmp_path):
    model_dir = tmp_path / "checkpoints"
    model_dir.mkdir()
    (tmp_path / "label2id.json").write_text(json.dumps({"GO:0000001": 0}))
    OmegaConf.save(
        OmegaConf.create(
            {
                "model": {"featuriser": None, "label2id": str(tmp_path / "label2id.json")},
                "dataset": {
                    "source": "data/train_dataset",
                    "featurize_in_dataloader": True,
                    "input_featuriser": {"_target_": "types.SimpleNamespace", "feature_key": "esm1b"},
                },
            }
        ),
        model_dir / "config.yaml",
    )
    calls = {}

    class _DummyModel:
        def to(self, device):
            return self

        def eval(self):
            pass

        def predict_loader(self, loader, **kwargs):
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            calls["dataset_kwargs"] = kwargs
            self.mgr = types.SimpleNamespace(go_terms_to_ids={"GO:0000001": 0})

        def setup(self, stage=None):
            pass

        def test_dataloader(self):
            return ["batch"]

    monkeypatch.setattr(inference_module, "to_absolute_path", lambda p: str(Path(p) if Path(p).is_absolute() else tmp_path / p))
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir=str(tmp_path / "run")))),
    )
    monkeypatch.setattr(inference_module.BaseModel, "load_from_dir", staticmethod(lambda load_dir, **kwargs: _DummyModel()))
    monkeypatch.setattr(inference_module, "ProteinDataModule", _DummyDataModule)

    cfg = OmegaConf.create(
        {
            "inference": {
                "model_source": "local",
                "model_dir": str(model_dir),
                "model_filename": "best_model.ckpt",
                "map_location": "cpu",
                "source": "dataset",
                "split": "test",
                "batch_size": 2,
                "num_workers": 0,
                "device": "cpu",
                "threshold": 0.0,
                "output_csv": str(tmp_path / "predictions.csv"),
                "dataset": {"source": "data/full_test", "format": None, "dataset_type": "sequence"},
            }
        }
    )

    inference_module.main.__wrapped__(cfg)

    assert calls["dataset_kwargs"]["source"] == str(tmp_path / "data/full_test")
    assert calls["dataset_kwargs"]["input_featuriser"] == types.SimpleNamespace(feature_key="esm1b")
    assert calls["dataset_kwargs"]["featurize_in_dataloader"] is True


def test_main_recovers_label_map_from_run_dir_above_checkpoints(monkeypatch, tmp_path):
    run_dir = tmp_path / "models/cafa5/MFO/run"
    model_dir = run_dir / "checkpoints"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("model: {}\ndataset:\n  source: data/train\n")
    run_label2id = {"GO:0000001": 0, "GO:0000002": 1}
    (run_dir / "go_terms_to_ids.json").write_text(json.dumps(run_label2id))
    calls = {}

    class _DummyModel:
        def to(self, device):
            return self

        def eval(self):
            pass

        def bind_dataset(self, mgr):
            calls["bound_label2id"] = dict(mgr.go_terms_to_ids)

        def predict_loader(self, loader, **kwargs):
            calls["id_to_go"] = kwargs.get("id_to_go")
            return []

    class _DummyDataModule:
        def __init__(self, **kwargs):
            # a different dataset whose label space differs from the model's
            self.mgr = types.SimpleNamespace(go_terms_to_ids={"GO:0000002": 0})

        def setup(self, stage=None):
            pass

        def test_dataloader(self):
            return ["batch"]

    monkeypatch.setattr(inference_module, "to_absolute_path", lambda p: str(Path(p) if Path(p).is_absolute() else tmp_path / p))
    monkeypatch.setattr(
        inference_module,
        "HydraConfig",
        types.SimpleNamespace(get=lambda: types.SimpleNamespace(run=types.SimpleNamespace(dir=str(tmp_path / "out")))),
    )
    monkeypatch.setattr(inference_module.BaseModel, "load_from_dir", staticmethod(lambda load_dir, **kwargs: _DummyModel()))
    monkeypatch.setattr(inference_module, "ProteinDataModule", _DummyDataModule)
    monkeypatch.setattr(inference_module, "_realign_dataset_label_space_to_model",
                        lambda model_label2id, dataset_manager, dataset_split: setattr(dataset_manager, "go_terms_to_ids", dict(model_label2id)))

    cfg = OmegaConf.create(
        {
            "inference": {
                "model_source": "local",
                "model_dir": str(model_dir),
                "model_filename": "best_model.ckpt",
                "map_location": "cpu",
                "source": "dataset",
                "split": "test",
                "batch_size": 2,
                "num_workers": 0,
                "device": "cpu",
                "threshold": 0.0,
                "enforce_label_space_match": False,
                "output_csv": str(tmp_path / "predictions.csv"),
            }
        }
    )

    inference_module.main.__wrapped__(cfg)

    assert calls["bound_label2id"] == run_label2id
    assert calls["id_to_go"] == {0: "GO:0000001", 1: "GO:0000002"}
