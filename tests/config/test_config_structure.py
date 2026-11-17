"""
Tests for Hydra configuration structure and loading.

Validates that:
1. Library configs contain only generic defaults
2. Experiment configs are properly organized
3. Hydra searchpath plugin works correctly
4. Configs can be loaded without errors
"""

import pytest
from pathlib import Path
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf


# Get project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
LIBRARY_CONF = PROJECT_ROOT / "profuse" / "conf"
EXPERIMENTS_CONF = PROJECT_ROOT / "experiments" / "configs"


class TestConfigStructure:
    """Test that config directories have the expected structure."""

    def test_library_dataset_ships_benchmarks(self):
        """Library dataset/ holds default.yaml and the benchmark datasets shipped with the library."""
        names = {f.name for f in (LIBRARY_CONF / "dataset").glob("*.yaml")}

        expected = {"default.yaml", "cafa3.yaml", "cafa5.yaml", "cafa6.yaml", "profuse-cafa5.yaml", "pdb.yaml"}
        assert expected <= names, f"Missing library dataset configs: {sorted(expected - names)}"
        # the custom-dataset template stays with the experiment configs
        assert "example.yaml" not in names

    def test_library_model_has_only_default_model(self):
        """Library model/ should only contain default_model.yaml."""
        model_dir = LIBRARY_CONF / "model"
        yaml_files = list(model_dir.glob("*.yaml"))

        assert len(yaml_files) == 1, f"Expected only default_model.yaml, found: {[f.name for f in yaml_files]}"
        assert yaml_files[0].name == "default_model.yaml"

    def test_library_dataset_creation_has_only_custom(self):
        """Library dataset_creation/ should only contain custom.yaml."""
        dir_path = LIBRARY_CONF / "dataset_creation"
        yaml_files = list(dir_path.glob("*.yaml"))
        
        assert len(yaml_files) == 1, f"Expected only custom.yaml, found: {[f.name for f in yaml_files]}"
        assert yaml_files[0].name == "custom.yaml"

    def test_library_split_creation_has_only_default(self):
        """Library split_creation/ should only contain default.yaml."""
        dir_path = LIBRARY_CONF / "split_creation"
        yaml_files = list(dir_path.glob("*.yaml"))
        
        assert len(yaml_files) == 1, f"Expected only default.yaml, found: {[f.name for f in yaml_files]}"
        assert yaml_files[0].name == "default.yaml"

    def test_library_split_runtime_has_expected_templates(self):
        """Library split_runtime/ should provide default + none templates."""
        dir_path = LIBRARY_CONF / "split_runtime"
        assert dir_path.exists(), "profuse/conf/split_runtime/ does not exist"

        yaml_files = {f.name for f in dir_path.glob("*.yaml")}
        assert "default.yaml" in yaml_files, "Missing split_runtime/default.yaml"
        assert "none.yaml" in yaml_files, "Missing split_runtime/none.yaml"

    def test_library_ensemble_members_has_generic_templates(self):
        """Library ensemble_members/ should only contain generic templates."""
        dir_path = LIBRARY_CONF / "ensemble_members"
        yaml_files = [f.name for f in dir_path.glob("*.yaml")]
        
        # Should not contain experiment-specific configs
        for f in yaml_files:
            assert not f.startswith("cafa3_"), f"Experiment-specific config {f} found in library"
            assert not f.startswith("cafa5_"), f"Experiment-specific config {f} found in library"
        
        # Should contain at least file_neural.yaml
        assert "file_neural.yaml" in yaml_files, "Missing generic template file_neural.yaml"

    def test_library_pipeline_has_only_default(self):
        """Library pipeline/ should only contain default.yaml."""
        dir_path = LIBRARY_CONF / "pipeline"
        yaml_files = list(dir_path.glob("*.yaml"))
        
        assert len(yaml_files) == 1, f"Expected only default.yaml, found: {[f.name for f in yaml_files]}"
        assert yaml_files[0].name == "default.yaml"

    def test_library_prediction_head_group_exists(self):
        """Library prediction_head/ should provide reusable head templates."""
        dir_path = LIBRARY_CONF / "prediction_head"
        assert dir_path.exists(), "profuse/conf/prediction_head/ does not exist"

        yaml_files = [f.name for f in dir_path.glob("*.yaml")]
        assert "default.yaml" in yaml_files, "Missing default prediction_head config"
        assert "linear.yaml" in yaml_files, "Missing linear prediction_head config"
        assert "common_mlp.yaml" in yaml_files, "Missing common_mlp prediction_head config"
        assert "common_mlp_deep.yaml" in yaml_files, "Missing common_mlp_deep prediction_head config"
        assert "common_mlp_large.yaml" in yaml_files, "Missing common_mlp_large prediction_head config"

    def test_library_objective_group_has_interlabelgo_variants(self):
        """Library objective/ should include the InterLabelGO composite variants."""
        dir_path = LIBRARY_CONF / "objective"
        assert dir_path.exists(), "profuse/conf/objective/ does not exist"

        yaml_files = [f.name for f in dir_path.glob("*.yaml")]
        assert "default.yaml" in yaml_files, "Missing default objective config"
        assert "bce.yaml" in yaml_files, "Missing bce objective config"
        assert "asl.yaml" in yaml_files, "Missing asl objective config"
        assert "fbeta.yaml" in yaml_files, "Missing fbeta objective config"
        assert "zlpr.yaml" in yaml_files, "Missing zlpr objective config"
        assert "interlabelgo.yaml" in yaml_files, "Missing interlabelgo objective config"
        assert "interlabelgo_paper.yaml" in yaml_files, "Missing interlabelgo_paper objective config"
        assert "interlabelgo_zlpr.yaml" in yaml_files, "Missing interlabelgo_zlpr objective config"
        assert "interlabelgo_zlpr_ptf1.yaml" in yaml_files, "Missing interlabelgo_zlpr_ptf1 objective config"
        assert "interlabelgo_zlpr_gof1.yaml" in yaml_files, "Missing interlabelgo_zlpr_gof1 objective config"
        assert "interlabelgo_bce.yaml" in yaml_files, "Missing interlabelgo_bce objective config"
        assert "interlabelgo_bce_ptf1_gof1.yaml" in yaml_files, "Missing interlabelgo_bce_ptf1_gof1 objective config"

    def test_library_fusion_group_has_default(self):
        """Library fusion/ should provide generic fusion defaults."""
        dir_path = LIBRARY_CONF / "fusion"
        assert dir_path.exists(), "profuse/conf/fusion/ does not exist"

        yaml_files = [f.name for f in dir_path.glob("*.yaml")]
        assert "default.yaml" in yaml_files, "Missing fusion/default.yaml"

    def test_experiments_pipeline_exist(self):
        """Experiment configs should contain pipeline configs."""
        dir_path = EXPERIMENTS_CONF / "pipeline"
        assert dir_path.exists(), "experiments/configs/pipeline/ does not exist"
        
        yaml_files = [f.name for f in dir_path.glob("*.yaml")]
        assert "cafa5.yaml" in yaml_files, "Missing cafa5.yaml pipeline"

    def test_experiments_ensemble_members_exist(self):
        """Experiment configs should contain cafa3 ensemble members."""
        dir_path = EXPERIMENTS_CONF / "ensemble_members"
        assert dir_path.exists(), "experiments/configs/ensemble_members/ does not exist"
        
        yaml_files = list(dir_path.glob("cafa3_*.yaml"))
        assert len(yaml_files) >= 1, "No cafa3 experiment configs found"

    def test_experiments_dataset_exist(self):
        """Experiment configs should contain dataset example."""
        dir_path = EXPERIMENTS_CONF / "dataset"
        assert dir_path.exists(), "experiments/configs/dataset/ does not exist"
        
        yaml_files = [f.name for f in dir_path.glob("*.yaml")]
        # example template should always be present for custom datasets
        assert "example.yaml" in yaml_files, "Missing example.yaml"

    def test_experiments_model_exist(self):
        """Experiment configs should contain model presets."""
        dir_path = EXPERIMENTS_CONF / "model"
        assert dir_path.exists(), "experiments/configs/model/ does not exist"

        yaml_files = [f.name for f in dir_path.glob("*.yaml")]
        assert len(yaml_files) >= 1, "No experiment model configs found"

    def test_esm_family_defaults_use_common_mlp(self):
        """ESM-family experiment defaults should share the common MLP preset."""
        expected_refs = {
            "esm_precomputed.yaml": "/prediction_head@heads: common_mlp",
            "esm_precomputed_preset.yaml": "/prediction_head@head: common_mlp",
            "esm_mlp_preset.yaml": "/prediction_head@head_cfg: common_mlp",
        }

        model_dir = EXPERIMENTS_CONF / "model"
        for filename, expected_ref in expected_refs.items():
            contents = (model_dir / filename).read_text()
            assert expected_ref in contents, (
                f"{filename} should reference '{expected_ref}' but does not."
            )

    def test_component_ablation_presets_use_generic_component_configs(self):
        """Component ablation presets should reference generic component presets, not model-family names."""
        model_dir = EXPERIMENTS_CONF / "model"

        protein_only = (model_dir / "component_protein_esm1b.yaml").read_text()
        assert "/prediction_head@heads: common_mlp" in protein_only
        assert "go_encoder: null" in protein_only
        assert "fusion: null" in protein_only

        protein_go = (model_dir / "component_protein_esm1b_go_latent.yaml").read_text()
        assert "/fusion@fusion: latent_crossmodal_go" in protein_go
        assert "/prediction_head@heads: classwise_refine" in protein_go
        assert "/go_featuriser@go_featuriser: default" in protein_go

    def test_experiments_reusable_groups_exist(self):
        """Experiment configs should include reusable component groups."""
        pred_head_dir = EXPERIMENTS_CONF / "prediction_head"
        fusion_dir = EXPERIMENTS_CONF / "fusion"

        assert pred_head_dir.exists(), "experiments/configs/prediction_head/ does not exist"
        assert fusion_dir.exists(), "experiments/configs/fusion/ does not exist"

        assert len(list(pred_head_dir.glob("*.yaml"))) >= 1, "No reusable prediction head configs found"
        assert len(list(fusion_dir.glob("*.yaml"))) >= 1, "No reusable fusion configs found"

    def test_protein_layer_fusion_preset_uses_component_presets(self):
        """Protein-layer-fusion preset should wire reusable fusion and linear head presets."""
        model_path = EXPERIMENTS_CONF / "model" / "protein_layer_fusion.yaml"
        contents = model_path.read_text()

        assert "/fusion@fusion_cfg: protein_layer_fusion_preset" in contents
        assert "/prediction_head@head_cfg: protein_layer_fusion_linear" in contents

    def test_experiments_split_creation_exist(self):
        """Experiment configs should contain split creation configs."""
        dir_path = EXPERIMENTS_CONF / "split_creation"
        assert dir_path.exists(), "experiments/configs/split_creation/ does not exist"
        
        yaml_files = list(dir_path.glob("*_split.yaml"))
        assert len(yaml_files) >= 1, "No split configs found"

    def test_experiments_split_runtime_exist(self):
        """Experiment configs should contain runtime split presets."""
        dir_path = EXPERIMENTS_CONF / "split_runtime"
        assert dir_path.exists(), "experiments/configs/split_runtime/ does not exist"

        yaml_files = list(dir_path.glob("*.yaml"))
        assert len(yaml_files) >= 1, "No runtime split presets found"


class TestConfigLoading:
    """Test that configs can be loaded via Hydra."""

    @pytest.fixture(autouse=True)
    def clear_hydra(self):
        """Clear Hydra state before each test."""
        GlobalHydra.instance().clear()
        yield
        GlobalHydra.instance().clear()

    @pytest.mark.skip(reason="Requires full Hydra environment setup with all dependencies")
    def test_library_dataset_default_loads(self):
        """Library dataset/default.yaml should load without error."""
        with initialize_config_dir(
            config_dir=str(LIBRARY_CONF),
            version_base="1.1"
        ):
            cfg = compose(config_name="train", overrides=["dataset=default"])
            assert cfg is not None
            assert "dataset" in cfg or hasattr(cfg, "dataset")

    @pytest.mark.skip(reason="Requires full Hydra environment setup with all dependencies")
    def test_library_ensemble_file_neural_loads(self):
        """Library ensemble_members/file_neural.yaml should load."""
        with initialize_config_dir(
            config_dir=str(LIBRARY_CONF),
            version_base="1.1"
        ):
            cfg = compose(config_name="ensemble", overrides=["ensemble_members=file_neural"])
            assert cfg is not None


class TestSearchPathPlugin:
    """Test the Hydra SearchPathPlugin for experiments configs."""

    def test_plugin_can_be_imported(self):
        """SearchPathPlugin should be importable."""
        from profuse.utils.hydra_plugins import ExperimentsConfigPlugin, register_experiments_searchpath
        
        assert ExperimentsConfigPlugin is not None
        assert register_experiments_searchpath is not None

    def test_plugin_registers_without_error(self):
        """Plugin registration should not raise errors."""
        from profuse.utils.hydra_plugins import register_experiments_searchpath
        
        # Should not raise
        register_experiments_searchpath()


class TestConfigYamlValidity:
    """Test that all YAML config files are valid."""

    @pytest.mark.parametrize("config_dir", [LIBRARY_CONF, EXPERIMENTS_CONF])
    def test_all_yaml_files_are_valid(self, config_dir):
        """All YAML files should be parseable."""
        if not config_dir.exists():
            pytest.skip(f"{config_dir} does not exist")
        
        yaml_files = list(config_dir.rglob("*.yaml"))
        
        for yaml_file in yaml_files:
            try:
                cfg = OmegaConf.load(yaml_file)
                if cfg is None:
                    # Allow intentional placeholder configs:
                    # - none.yaml: explicit null config-group option
                    # - example.yaml: comments-only starter template
                    assert yaml_file.name in {"none.yaml", "example.yaml"}, \
                        f"Unexpected null YAML document in {yaml_file}"
            except Exception as e:
                pytest.fail(f"Invalid YAML in {yaml_file}: {e}")

    def test_library_defaults_have_required_structure(self):
        """Library default configs should have expected structure."""
        # dataset/default.yaml should have _target_
        dataset_default = LIBRARY_CONF / "dataset" / "default.yaml"
        if dataset_default.exists():
            cfg = OmegaConf.load(dataset_default)
            assert "_target_" in cfg or "batch_size" in cfg, \
                "dataset/default.yaml missing expected fields"

        # split_creation/default.yaml should have split key
        split_default = LIBRARY_CONF / "split_creation" / "default.yaml"
        if split_default.exists():
            cfg = OmegaConf.load(split_default)
            assert "split" in cfg or "datasets" in cfg, \
                "split_creation/default.yaml missing expected fields"
