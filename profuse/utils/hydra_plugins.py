"""
Hydra SearchPathPlugin to add experiments/configs to the search path.

This allows experiment-specific configs to be loaded alongside library defaults.
"""

from hydra.core.global_hydra import GlobalHydra
from hydra.core.plugins import Plugins
from hydra.plugins.search_path_plugin import SearchPathPlugin
from hydra.core.config_search_path import ConfigSearchPath
from pathlib import Path


class ExperimentsConfigPlugin(SearchPathPlugin):
    """
    Adds experiments/configs to Hydra's search path.
    
    This allows loading experiment-specific configs (e.g., cafa3_deepgoplus_*.yaml)
    from experiments/configs/ while library defaults remain in profuse/conf/.
    """

    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        # Find the experiments/configs directory
        # Priority:
        # 1. PROFUSE_EXPERIMENTS_CONFIG_PATH environment variable
        # 2. default relative path: project_root/experiments/configs
        
        import os
        env_config_path = os.environ.get("PROFUSE_EXPERIMENTS_CONFIG_PATH")
        
        if env_config_path:
            experiments_configs = Path(env_config_path)
        else:
            project_root = Path(__file__).parent.parent.parent  # profuse/utils -> profuse -> project
            experiments_configs = project_root / "experiments" / "configs"
        
        if experiments_configs.exists():
            search_path.append(
                provider="experiments-configs",
                path=experiments_configs.resolve().as_uri()
            )


_REGISTERED = False


def register_experiments_searchpath():
    """Register the experiments config search path plugin."""
    global _REGISTERED
    if _REGISTERED:
        return

    # Only register if not already registered
    Plugins.instance().register(ExperimentsConfigPlugin)
    _REGISTERED = True
