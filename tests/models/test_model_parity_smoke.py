"""Issue-200 smoke matrix for registry-backed model construction paths."""

import pytest
import torch

from profuse.models.base_model import BaseModel
from profuse.models.ensemble.base import (
    FilePredictionEnsembleMember,
    GlobalFixedLabelSpace,
    NeuralEnsembleMember,
    WeightedSumCombiner,
)
from profuse.models.ensemble.hub import HubEnsembleModel
from profuse.models.ensemble.deepgoplus import (
    DEFAULT_ALPHA,
    DeepGOPlusEnsemble,
)
from profuse.models.prediction_heads.classifier import FunctionHeadConfig
from profuse.models.pooling.base import ReducePoolingConfig
from profuse.models.encoders.sequence.cnn import ProteinCNNEncoderConfig
from profuse.models.encoders.sequence.esm import ESMEncoderConfig
from profuse.models.encoders.structure.gnn import GNNEncoderConfig
from profuse.models.fusion.mlp_fusion import MLPFusionConfig
from profuse.models.sequential.protein_cnn import (
    ProteinCNN,
    ProteinCNNConfig,
    ProteinCNNPresetConfig,
    build_protein_cnn,
)
from profuse.models.sequential.emb_mlp import (
    EmbeddingMLP,
    EmbeddingMLPConfig,
    EmbeddingMLPPresetConfig,
    build_embedding_mlp,
)
from profuse.models.sequential.esm_mlp import (
    ESMMLP,
    ESMMLPConfig,
    ESMMLPPresetConfig,
    build_esm_mlp,
)
from profuse.models.sequential.protein_layer_fusion import (
    ProteinLayerFusion,
    ProteinLayerFusionConfig,
    ProteinLayerFusionPresetConfig,
    build_protein_layer_fusion,
)
from profuse.models.sequential.protein_go_fusion import ProteinGOFusion, ProteinGOFusionConfig
from profuse.models.structural.protein_structure_gnn import (
    ProteinStructureGNN,
    ProteinStructureGNNConfig,
    ProteinStructureGNNPresetConfig,
    build_protein_structure_gnn,
)


pytestmark = [pytest.mark.model_parity, pytest.mark.unit]


def _embedding_head():
    return FunctionHeadConfig(output_dim=3, hidden_dims=[4], dropout=0.0)


def _smoke_batch(feature_key: str = "seq"):
    return {
        "protein_ids": ["p1", "p2"],
        "sequences": ["AAA", "GGG"],
        "labels": torch.zeros(2, 3),
        "features": {feature_key: torch.randn(2, 8)},
    }


@pytest.mark.parametrize(
    "name,builder,expected_cls",
    [
        (
            "embedding_mlp",
            lambda: BaseModel.create(
                EmbeddingMLP,
                config=EmbeddingMLPConfig(
                    encoder_dim=8,
                    source_name="smoke_emb",
                    head=_embedding_head(),
                ),
            ),
            EmbeddingMLP,
        ),
        (
            "embedding_mlp_preset",
            lambda: build_embedding_mlp(
                EmbeddingMLPPresetConfig(
                    encoder_dim=8,
                    source_name="smoke_emb",
                    head_hidden=[4],
                    head_dropout=0.0,
                    num_classes=3,
                )
            ),
            EmbeddingMLP,
        ),
        (
            "protein_cnn",
            lambda: BaseModel.create(
                ProteinCNN,
                config=ProteinCNNConfig(
                    protein_encoder=ProteinCNNEncoderConfig(nb_filters=16, max_kernel=8, step=8),
                    head=_embedding_head(),
                ),
            ),
            ProteinCNN,
        ),
        (
            "protein_cnn_preset",
            lambda: build_protein_cnn(
                ProteinCNNPresetConfig(
                    nb_filters=16,
                    min_kernel=8,
                    max_kernel=8,
                    step=8,
                    num_classes=3,
                )
            ),
            ProteinCNN,
        ),
        (
            "esm_mlp",
            lambda: BaseModel.create(
                ESMMLP,
                config=ESMMLPConfig(
                    protein_encoder=ESMEncoderConfig(model="ESM-2-8M", path="~/.cache/profuse/esm"),
                    pooling=ReducePoolingConfig("mean"),
                    head=_embedding_head(),
                ),
            ),
            ESMMLP,
        ),
        (
            "esm_mlp_preset",
            lambda: build_esm_mlp(
                ESMMLPPresetConfig(
                    esm_model="ESM-2-8M",
                    pooling="mean",
                    head_hidden=[4],
                    head_dropout=0.0,
                    num_classes=3,
                )
            ),
            ESMMLP,
        ),
        (
            "protein_structure_gnn",
            lambda: BaseModel.create(
                ProteinStructureGNN,
                config=ProteinStructureGNNConfig(
                    protein_encoder=GNNEncoderConfig(
                        model_name="GCN",
                        n_hid=[8, 8],
                        activations=["relu", "relu"],
                        heads=1,
                    ),
                    pooling=ReducePoolingConfig("sum"),
                    head=_embedding_head(),
                ),
            ),
            ProteinStructureGNN,
        ),
        (
            "protein_structure_gnn_preset",
            lambda: build_protein_structure_gnn(
                ProteinStructureGNNPresetConfig(
                    gnn_kind="GCN",
                    hidden=[8, 8],
                    activations=["relu", "relu"],
                    heads=1,
                    num_classes=3,
                )
            ),
            ProteinStructureGNN,
        ),
        (
            "protein_layer_fusion",
            lambda: BaseModel.create(
                ProteinLayerFusion,
                config=ProteinLayerFusionConfig(
                    protein_encoder=ESMEncoderConfig(model="ESM-2-3B", layers=[34, 35, 36]),
                    pooling=ReducePoolingConfig("mean"),
                    fusion=MLPFusionConfig(
                        branch_hidden=[16],
                        branch_dropout=0.1,
                        branch_activation="gelu",
                        shared_weights=False,
                        pre_input_norm="bn",
                        post_concat_dim=16,
                        add_residual=False,
                        residual_dropout=0.1,
                        residual_activation="gelu",
                        residual_norm="bn",
                    ),
                    head=FunctionHeadConfig(output_dim=3, hidden_dims=[4], dropout=0.0),
                ),
            ),
            ProteinLayerFusion,
        ),
        (
            "protein_layer_fusion_preset",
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
            ProteinLayerFusion,
        ),
        (
            "protein_go_fusion",
            lambda: BaseModel.create(
                ProteinGOFusion,
                config=ProteinGOFusionConfig(
                    protein_encoder=ESMEncoderConfig(model="ESM-2-8M", layers=None),
                    pooling=ReducePoolingConfig("mean"),
                    go_encoder={},
                    fusion={},
                    head={"output_dim": 3},
                    candidate_go_terms=["GO:0000001", "GO:0000002", "GO:0000003"],
                ),
            ),
            ProteinGOFusion,
        ),
    ],
)
def test_registry_smoke_matrix(name, builder, expected_cls):
    model = builder()
    assert isinstance(model, expected_cls), name


def test_ensemble_registry_smoke():
    member_model = EmbeddingMLP(
        encoder_dim=8,
        source_name="ensemble_src",
        head=_embedding_head(),
    )
    member = NeuralEnsembleMember(
        name="member_a",
        model=member_model,
        id2label={"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2},
    )
    model = HubEnsembleModel(
        members=[member],
        label_space=GlobalFixedLabelSpace(
            {"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2}
        ),
        combiner=WeightedSumCombiner(normalize_weights=True),
        member_sources={"member_a": "local://ensemble_src"},
    )

    assert isinstance(model, HubEnsembleModel)
    cfg = model.to_config_dict()
    assert cfg["model_key"] == "ensemble"


def test_deepgoplus_ensemble_registry_smoke(tmp_path):
    """CNN (neural member) + BLASTp (file member) blended by alpha."""
    label_map = {"GO:0000001": 0, "GO:0000002": 1, "GO:0000003": 2}
    cnn_member = NeuralEnsembleMember(
        name="cnn",
        model=EmbeddingMLP(
            encoder_dim=8,
            source_name="deepgoplus_src",
            head=_embedding_head(),
        ),
        id2label=label_map,
    )
    blast_csv = tmp_path / "blastp.csv"
    blast_csv.write_text("protein_id,go_term_id,score\np1,GO:0000001,0.9\n")

    model = DeepGOPlusEnsemble(
        members=[cnn_member, FilePredictionEnsembleMember("blastp", str(blast_csv))],
        label_space=GlobalFixedLabelSpace(label_map),
        aspect="MFO",
        member_sources={"cnn": "local://deepgoplus_src", "blastp": str(blast_csv)},
    )

    assert isinstance(model, DeepGOPlusEnsemble)
    assert model.alpha == DEFAULT_ALPHA
    # alpha * S_blastp + (1 - alpha) * S_cnn, with no renormalisation.
    assert model.combiner.normalize_weights is False
    assert model.combiner.weight_resolver.alpha_map["blastp"] == DEFAULT_ALPHA
    assert model.to_config_dict()["model_key"] == "deepgoplus_ensemble"
