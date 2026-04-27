import torch
from omegaconf import OmegaConf

import profuse.models.hub as hub_module
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoderConfig
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.sequential.protein_cnn import ProteinCNN, ProteinCNNConfig
from profuse.models.sequential.emb_mlp import EmbeddingMLP


def test_from_pretrained_hub_works_without_label_map(monkeypatch, tmp_path):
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
        if filename == "config.json":
            return str(config_path)
        if filename == "pytorch_model.safetensors":
            return str(weights_path)
        if filename == "label_map.json":
            raise FileNotFoundError("label_map.json does not exist")
        raise AssertionError(f"Unexpected filename requested: {filename}")

    monkeypatch.setattr(hub_module, "hf_hub_download", fake_hf_hub_download)

    loaded = ProteinCNN._from_pretrained(
        model_id="org/repo",
        revision="main",
        cache_dir=str(tmp_path),
        force_download=False,
        local_files_only=True,
        token=None,
    )

    assert isinstance(loaded, ProteinCNN)

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), loaded.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6)


def test_from_pretrained_local_dir_supports_base_model_style_layout(tmp_path):
    model = EmbeddingMLP(
        encoder_dim=64,
        source_name="test_src",
        head=FunctionHeadConfig(output_dim=3, hidden_dims=[8], dropout=0.0),
    )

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
        tmp_path / "config.yaml",
    )
    torch.save(model.state_dict(), tmp_path / "model.pt")

    loaded = EmbeddingMLP.from_pretrained(str(tmp_path))
    assert isinstance(loaded, EmbeddingMLP)

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), loaded.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-6)
