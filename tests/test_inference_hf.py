import torch
from omegaconf import OmegaConf

import profuse.models.hub as hub_module
from profuse.inference import _extract_id_to_go_from_model, _load_model_from_hf
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.sequential.deepgoplus import DeepGOPlus, DeepGOPlusConfig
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
    model = DeepGOPlus.from_config(
        DeepGOPlusConfig(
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
    assert isinstance(loaded, DeepGOPlus)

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
