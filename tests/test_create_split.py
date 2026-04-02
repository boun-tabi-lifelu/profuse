from __future__ import annotations

from omegaconf import OmegaConf
import pytest

from profuse.create_split import build_split_strategy_and_runner
from profuse.data.split import SpeciesSplit


class TestBuildSplitStrategyAndRunner:
    def test_species_split_supported_from_hydra_config(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/species_dataset.json"],
                    },
                    "split": {
                        "type": "species",
                        "species": "human",
                        "test_species": "mouse",
                        "test_ratio": 0.2,
                        "val_ratio": 0.25,
                        "seed": 7,
                    },
                }
            }
        )

        output_dir = tmp_path / "species_split"
        strategy, runner_cfg = build_split_strategy_and_runner(cfg, output_dir)

        assert isinstance(strategy, SpeciesSplit)
        assert strategy.species == "human"
        assert strategy.test_species == "mouse"
        assert strategy.test_ratio == 0.2
        assert strategy.val_ratio == 0.25
        assert strategy.seed == 7

        assert runner_cfg.dataset == "/tmp/species_dataset.json"
        assert runner_cfg.output_path == str(output_dir)

    def test_species_split_requires_species_value(self, tmp_path):
        cfg = OmegaConf.create(
            {
                "split_creation": {
                    "datasets": {
                        "paths": ["/tmp/species_dataset.json"],
                    },
                    "split": {
                        "type": "species",
                    },
                }
            }
        )

        with pytest.raises(ValueError, match="split_creation.split.species is required"):
            build_split_strategy_and_runner(cfg, tmp_path / "species_split")
