import json

from profuse.models.sequential.protein_layer_fusion import (
    ProteinLayerFusionPresetConfig,
    make_protein_layer_fusion_config,
)


def test_make_protein_layer_fusion_config_matches_paper_defaults_for_bpo():
    cfg = make_protein_layer_fusion_config(
        ProteinLayerFusionPresetConfig(
            aspect="BPO",
            num_classes=5,
        )
    )

    assert cfg.protein_encoder.model == "ESM-2-3B"
    assert cfg.protein_encoder.layers == [34, 35, 36]
    assert cfg.fusion.branch_hidden == [2048]
    assert cfg.fusion.branch_dropout == 0.3
    assert cfg.fusion.branch_activation == "gelu"
    assert cfg.fusion.shared_weights is False
    assert cfg.fusion.pre_input_norm == "bn"
    assert cfg.fusion.post_concat_dim == 2048
    assert cfg.fusion.add_residual is True
    assert cfg.fusion.residual_dropout == 0.1
    assert cfg.head.hidden_dims == []
    assert cfg.head.dropout == 0.0
    assert cfg.head.output_dim == 5


def test_make_protein_layer_fusion_config_disables_residual_for_mfo():
    cfg = make_protein_layer_fusion_config(
        ProteinLayerFusionPresetConfig(
            aspect="MFO",
            num_classes=3,
        )
    )
    assert cfg.fusion.add_residual is False


def test_make_protein_layer_fusion_config_loads_label_map_path(tmp_path):
    label_map_path = tmp_path / "go_terms_to_ids.json"
    label2id = {"GO:0000001": 0, "GO:0000002": 1}
    label_map_path.write_text(json.dumps(label2id))

    cfg = make_protein_layer_fusion_config(
        ProteinLayerFusionPresetConfig(
            aspect="CCO",
            label2id=str(label_map_path),
            num_classes=None,
        )
    )

    assert cfg.label2id == label2id
    assert cfg.head.output_dim == 2
