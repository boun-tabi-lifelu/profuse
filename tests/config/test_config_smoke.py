"""Smoke tests for Hydra composition of library + experiment configs."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from profuse.utils.hydra_plugins import register_experiments_searchpath


PROJECT_ROOT = Path(__file__).parent.parent.parent
LIBRARY_CONF = PROJECT_ROOT / "profuse" / "conf"


@pytest.fixture(autouse=True)
def _reset_hydra():
    GlobalHydra.instance().clear()
    register_experiments_searchpath()
    yield
    GlobalHydra.instance().clear()


@pytest.mark.parametrize(
    ("model", "dataset"),
    [
        ("default_model", "cafa3"),
        ("component_protein_esm1b", "profuse-cafa5"),
        ("component_protein_esm1b_go_latent", "profuse-cafa5"),
        ("protein_structure_gnn", "pdb"),
        ("protein_cnn", "cafa3"),
        ("interplm", "cafa3"),
        ("interprot", "cafa3"),
        ("esm_precomputed", "cafa3"),
        ("protein_go_fusion", "cafa3"),
        ("protein_go_fusion_precomputed", "cafa3"),
        ("protein_go_fusion_onehot", "cafa3"),
        ("protein_go_fusion_transformer", "cafa3"),
        ("protein_cnn_preset", "cafa3"),
        ("esm_mlp_preset", "cafa3"),
        ("protein_layer_fusion", "cafa3"),
        ("esm_precomputed_preset", "profuse-cafa5"),
        ("cross_attn_fusion_esm1b_anc2vec", "profuse-cafa5"),
        ("cross_attn_fusion_esm1b_sbert", "profuse-cafa5"),
        ("cross_attn_fusion_esm1b_index", "profuse-cafa5"),
        ("attn_pool_mlp_esm1b", "profuse-cafa5"),
    ],
)
def test_train_config_composes_with_models(model: str, dataset: str):
    """train.yaml should compose with representative library + experiment model configs."""
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(
            config_name="train",
            overrides=[f"model={model}", f"dataset={dataset}", "callbacks=none", "scheduler=none"],
        )

    assert cfg.model is not None
    assert cfg.dataset is not None


@pytest.mark.parametrize(
    "objective",
    [
        "asl",
        "fbeta",
        "zlpr",
        "interlabelgo",
        "interlabelgo_paper",
        "interlabelgo_zlpr",
        "interlabelgo_zlpr_ptf1",
        "interlabelgo_zlpr_gof1",
        "interlabelgo_bce",
        "interlabelgo_bce_ptf1_gof1",
    ],
)
def test_train_config_composes_with_interlabelgo_objective_variants(objective: str):
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(
            config_name="train",
            overrides=[
                "model=protein_layer_fusion",
                "dataset=cafa3",
                f"objective={objective}",
                "callbacks=none",
                "scheduler=none",
            ],
        )

    assert cfg.model is not None
    assert cfg.objective is not None


@pytest.mark.parametrize(
    "split_runtime",
    ["none", "cafa3_random", "cafa3_sequence_similarity_s50"],
)
def test_train_config_composes_with_split_runtime(split_runtime: str):
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(
            config_name="train",
            overrides=[
                "model=protein_cnn",
                "dataset=cafa3",
                f"split_runtime={split_runtime}",
                "callbacks=none",
                "scheduler=none",
            ],
        )

    assert cfg.split_runtime is not None


@pytest.mark.parametrize(
    "overrides",
    [
        ["dataset_creation=custom"],
        ["dataset_creation=cafa5"],
        ["dataset_creation=blastknn"],
    ],
)
def test_create_dataset_composes(overrides):
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(config_name="create_dataset", overrides=overrides)

    assert cfg.dataset_creation is not None


@pytest.mark.parametrize(
    "overrides",
    [
        ["split_creation=default"],
        ["split_creation=cafa5_split"],
        ["split_creation=blastknn_split"],
    ],
)
def test_create_split_composes(overrides):
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(config_name="create_split", overrides=overrides)

    assert cfg.split_creation is not None


@pytest.mark.parametrize(
    "pipeline_name",
    ["default", "cafa5", "cafa6", "blastknn"],
)
def test_data_pipeline_composes(pipeline_name: str):
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(config_name="data_pipeline", overrides=[f"pipeline={pipeline_name}"])

    # pipeline/* configs are merged at _global_ package level
    assert cfg.name is not None
    assert cfg.dataset_creation is not None
    assert cfg.split_creation is not None


def test_embed_protein_with_experiment_overlay_composes():
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(
            config_name="embed_protein",
            overrides=[
                "dataset=profuse-cafa5",
                "encoder=esm1b",
                "pooling=mean",
                "+embed_protein=profuse_cafa5_esm1b",
            ],
        )

    assert cfg.embedding.level == "protein"
    assert "profuse-cafa5-esm1b-all" in cfg.embedding.output_dir


def test_embed_residue_with_experiment_overlay_composes():
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(
            config_name="embed_residue",
            overrides=[
                "dataset=profuse-cafa5",
                "encoder=esm1b",
                "pooling=none",
                "+embed_residue=profuse_cafa5_esm1b",
            ],
        )

    assert cfg.embedding.level == "residue"
    assert "profuse-cafa5-esm1b-residue-all" in cfg.embedding.output_dir


def test_baseline_config_composes_with_foldseek_and_pdb_dataset():
    with initialize_config_dir(config_dir=str(LIBRARY_CONF), version_base="1.1"):
        cfg = compose(
            config_name="baseline",
            overrides=["baseline=foldseek", "dataset=pdb"],
        )

    assert cfg.baseline.baseline_type == "foldseek"
    assert cfg.dataset.dataset_name == "pdbch"
