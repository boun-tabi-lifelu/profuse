"""Integration tests for constructor parity across checkpoint/config layouts."""

import torch
import pytest
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

from profuse.models.base_model import BaseModel
from profuse.models.encoders.sequence.esm import ESMProteinEncoder, ESMEncoderConfig
from profuse.models.encoders.structure.gnn import GNNEncoderConfig
from profuse.models.ensemble.base import (
    GlobalFixedLabelSpace,
    NeuralEnsembleMember,
    WeightedSumCombiner,
)
from profuse.models.ensemble.hub import HubEnsembleModel
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.fusion.mlp_fusion import MLPFusion, MLPFusionConfig
from profuse.models.pooling.base import ReducePoolingConfig
from profuse.models.schema.inputs import BatchProteinInput
from profuse.models.sequential.emb_mlp import (
    EmbeddingMLP,
    EmbeddingMLPConfig,
    EmbeddingMLPPresetConfig,
    build_embedding_mlp,
)
from profuse.models.sequential.protein_cnn import (
    ProteinCNN,
    ProteinCNNConfig,
    ProteinCNNPresetConfig,
    build_protein_cnn,
)
from profuse.models.sequential.esm_mlp import (
    ESMMLP,
    ESMMLPConfig,
    ESMMLPPresetConfig,
    build_esm_mlp,
)
from profuse.models.structural.protein_structure_gnn import (
    ProteinStructureGNN,
    ProteinStructureGNNConfig,
    ProteinStructureGNNPresetConfig,
    build_protein_structure_gnn,
)
from profuse.models.sequential.protein_layer_fusion import (
    ProteinLayerFusion,
    ProteinLayerFusionConfig,
    ProteinLayerFusionPresetConfig,
    build_protein_layer_fusion,
)
from profuse.models.sequential.protein_go_fusion import ProteinGOFusion, ProteinGOFusionConfig
from profuse.models.encoders.go.sbert import SBertGOEncoder
from profuse.models.prediction_heads.classifier import FunctionPredictionHead
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoderConfig

pytestmark = [pytest.mark.model_parity, pytest.mark.integration]


class _DummyESMAlphabet:
    def get_batch_converter(self):
        def _converter(data):
            return None, None, torch.zeros(len(data), 4, dtype=torch.long)

        return _converter


class _DummyESMModel(torch.nn.Module):
    def forward(self, *args, **kwargs):
        return {"representations": {6: torch.zeros(1, 4, 320)}}


class _DummyTokenizer:
    def __call__(self, texts, **kwargs):
        return {"input_ids": torch.zeros(len(texts), 4, dtype=torch.long), "attention_mask": torch.ones(len(texts), 4, dtype=torch.long)}


class _DummyHFModel(torch.nn.Module):
    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        batch = input_ids.shape[0] if input_ids is not None else 1
        seq_len = input_ids.shape[1] if input_ids is not None else 4
        hidden = torch.zeros(batch, seq_len, 768)
        return type("_DummyOutput", (), {"last_hidden_state": hidden})()


@pytest.fixture(autouse=True)
def _patch_external_loaders(monkeypatch):
    monkeypatch.setattr(
        "profuse.models.encoders.sequence.esm.ESMArchitecture._load_esm_model",
        lambda self: (_DummyESMModel(), _DummyESMAlphabet()),
    )
    monkeypatch.setattr(
        "profuse.models.encoders.go.sbert.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _DummyTokenizer(),
    )
    monkeypatch.setattr(
        "profuse.models.encoders.go.sbert.AutoModel.from_pretrained",
        lambda *args, **kwargs: _DummyHFModel(),
    )


def _make_batch(feature_key: str, batch_size: int = 2, dim: int = 8):
    return BatchProteinInput(
        protein_ids=[f"p{i}" for i in range(batch_size)],
        sequences=["AAA" for _ in range(batch_size)],
        labels=torch.zeros(batch_size, 3),
        features={feature_key: torch.randn(batch_size, dim)},
    )


def _model_cfg(source_name: str):
    return OmegaConf.create(
        {
            "model": {
                "_target_": "profuse.models.sequential.emb_mlp.EmbeddingMLP",
                "encoder_dim": 8,
                "source_name": source_name,
                "head": {
                    "output_dim": 3,
                    "hidden_dims": [4],
                    "dropout": 0.0,
                },
            }
        }
    )


def _construct(constructor: str):
    if constructor == "base_model":
        return BaseModel.create(
            EmbeddingMLP,
            config=EmbeddingMLPConfig(
                encoder_dim=8,
                source_name="int_base",
                head=FunctionHeadConfig(output_dim=3, hidden_dims=[4], dropout=0.0),
            ),
        )
    if constructor == "specific_class":
        return EmbeddingMLP(
            encoder_dim=8,
            source_name="int_direct",
            head=FunctionHeadConfig(output_dim=3, hidden_dims=[4], dropout=0.0),
        )
    if constructor == "preset_builder":
        return build_embedding_mlp(
            EmbeddingMLPPresetConfig(
                encoder_dim=8,
                source_name="int_preset",
                head_hidden=[4],
                head_dropout=0.0,
                num_classes=3,
            )
        )
    raise AssertionError(f"Unknown constructor path: {constructor}")


@pytest.mark.integration
@pytest.mark.parametrize("constructor", ["base_model", "specific_class", "preset_builder"])
def test_constructor_parity_end_to_end_hydra_checkpoint_layout(tmp_path, constructor: str):
    model = _construct(constructor)
    model.eval()

    batch = _make_batch(model.protein_encoder.feature_key)
    with torch.no_grad():
        logits_before = model(batch).logits

    run_dir = tmp_path / f"run_{constructor}"
    ckpt_dir = run_dir / "checkpoints"
    hydra_dir = run_dir / ".hydra"
    ckpt_dir.mkdir(parents=True)
    hydra_dir.mkdir(parents=True)

    lightning_style_state = {"state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}}
    torch.save(lightning_style_state, ckpt_dir / "model.pt")
    OmegaConf.save(_model_cfg(model.protein_encoder.source_name), hydra_dir / "config.yaml")

    loaded = BaseModel.load_from_dir(str(run_dir), filename="checkpoints/model.pt")
    assert isinstance(loaded, EmbeddingMLP)
    assert loaded.protein_encoder.feature_key == model.protein_encoder.feature_key

    loaded.eval()
    with torch.no_grad():
        logits_after = loaded(batch).logits

    assert logits_before.shape == logits_after.shape == (2, 3)
    assert torch.allclose(logits_before, logits_after, atol=1e-6)


def _save_hf_roundtrip(model, tmp_path, name: str):
    if isinstance(model, ProteinStructureGNN):
        graphs = []
        for _ in range(2):
            num_nodes = 4
            src = list(range(num_nodes))
            dst = [(i + 1) % num_nodes for i in range(num_nodes)]
            edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)
            graphs.append(
                Data(
                    x=torch.randn(num_nodes, 26),
                    edge_index=edge_index,
                    edge_weight=torch.ones(edge_index.size(1)),
                )
            )
        pyg_batch = Batch.from_data_list(graphs)
        init_batch = BatchProteinInput(
            protein_ids=["p1", "p2"],
            structures=pyg_batch,
            labels=torch.zeros(2, 3),
        )
        with torch.no_grad():
            model(init_batch)

    save_dir = tmp_path / name
    save_dir.mkdir()
    model._save_pretrained(str(save_dir))
    loaded = type(model).from_pretrained(str(save_dir))
    assert loaded.to_config_dict()["model_key"] == model.to_config_dict()["model_key"]
    return loaded


@pytest.mark.parametrize(
    "name,build_fn",
    [
        (
            "embedding_mlp",
            lambda: build_embedding_mlp(
                EmbeddingMLPPresetConfig(
                    encoder_dim=8,
                    source_name="rt_emb",
                    head_hidden=[4],
                    head_dropout=0.0,
                    num_classes=3,
                )
            ),
        ),
        (
            "protein_cnn",
            lambda: build_protein_cnn(
                ProteinCNNPresetConfig(
                    nb_filters=16,
                    min_kernel=8,
                    max_kernel=8,
                    step=8,
                    num_classes=3,
                )
            ),
        ),
        (
            "esm_mlp",
            lambda: build_esm_mlp(
                ESMMLPPresetConfig(
                    esm_model="ESM-2-8M",
                    pooling="mean",
                    head_hidden=[4],
                    head_dropout=0.0,
                    num_classes=3,
                )
            ),
        ),
        (
            "protein_layer_fusion",
            lambda: build_protein_layer_fusion(
                ProteinLayerFusionPresetConfig(
                    esm_model="ESM-2-3B",
                    esm_layers=[34, 35, 36],
                    pooling="mean",
                    branch_hidden=[16],
                    branch_dropout=0.1,
                    head_hidden=[4],
                    dropout=0.0,
                    num_classes=3,
                )
            ),
        ),
    ],
)
def test_hub_model_save_pretrained_roundtrip(tmp_path, name, build_fn):
    model = build_fn()
    loaded = _save_hf_roundtrip(model, tmp_path, name)
    assert loaded.to_config_dict()["model_key"] == model.to_config_dict()["model_key"]


def test_po2go_save_pretrained_roundtrip(tmp_path):
    model = ProteinGOFusion(
        protein_encoder=ESMEncoderConfig(model="ESM-2-8M", layers=None),
        pooling=ReducePoolingConfig("mean"),
        go_encoder={},
        fusion={},
        head={"output_dim": 3},
        candidate_go_terms=["GO:0000001", "GO:0000002", "GO:0000003"],
    )
    loaded = _save_hf_roundtrip(model, tmp_path, "protein_go_fusion")
    assert loaded.to_config_dict()["model_key"] == model.to_config_dict()["model_key"]


def test_ensemble_constructor_smoke(tmp_path):
    member_model = EmbeddingMLP(
        encoder_dim=8,
        source_name="ensemble_src",
        head=FunctionHeadConfig(output_dim=3, hidden_dims=[4], dropout=0.0),
    )
    member = NeuralEnsembleMember(
        name="m1",
        model=member_model,
        id2label={"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2},
    )
    ensemble = HubEnsembleModel(
        members=[member],
        label_space=GlobalFixedLabelSpace(
            {"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2}
        ),
        combiner=WeightedSumCombiner(normalize_weights=True),
        member_sources={"m1": "local://ensemble_src"},
    )
    cfg = ensemble.to_config_dict()
    assert cfg["model_key"] == "ensemble"
    assert cfg["members"][0]["source"] == "local://ensemble_src"


@pytest.mark.integration
def test_constructor_parity_end_to_end_override_with_hydra_layout(tmp_path):
    model = _construct("preset_builder")

    run_dir = tmp_path / "override_run"
    ckpt_dir = run_dir / "checkpoints"
    hydra_dir = run_dir / ".hydra"
    ckpt_dir.mkdir(parents=True)
    hydra_dir.mkdir(parents=True)

    torch.save(model.state_dict(), ckpt_dir / "model.pt")
    OmegaConf.save(_model_cfg("orig_key"), hydra_dir / "config.yaml")

    loaded = BaseModel.load_from_dir(
        str(run_dir),
        filename="checkpoints/model.pt",
        config_override={"source_name": "override_key"},
    )

    assert isinstance(loaded, EmbeddingMLP)
    assert loaded.protein_encoder.feature_key == "override_key"

    batch = _make_batch("override_key")
    out = loaded(batch)
    assert out.logits.shape == (2, 3)
