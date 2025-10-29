import os, io, json, shutil, tempfile, tarfile
from typing import Dict, Any, Optional, Union
from huggingface_hub import ModelHubMixin, hf_hub_download

class ProfuseHubArtifactMixin(ModelHubMixin,
    library_name="profuse",
    tags=["profuse", "artifact", "model"],
    repo_url="https://github.com/boun-tabi-lifelu/profuse",
):
    """
    For classes that mainly produce files (datasets, indices, downloads).
    Expect the implementing class to define:
      - to_config_dict(self) -> Dict[str, Any]
      - from_config_dict(cls, cfg: Dict[str, Any]) -> "Self"
      - artifact_dir(self) -> str : path containing files to save
      - restore_artifact(self, root: str) -> None : place files under root and re-point internal paths
    """

    # ---- save ----
    def _save_pretrained(self, save_directory: str, **kwargs):
        os.makedirs(save_directory, exist_ok=True)
        # 1) config
        cfg = self.to_config_dict()
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

        # 2) tar the artifact_dir
        root = self.artifact_dir()
        tar_path = os.path.join(save_directory, "artifact.tar")
        with tarfile.open(tar_path, "w") as tar:
            tar.add(root, arcname="artifact")

    # ---- load ----
    @classmethod
    def _from_pretrained(cls, *,
        model_id: str, revision: str, cache_dir: str,
        force_download: bool, local_files_only: bool, token: Optional[Union[str,bool]],
        **kwargs
    ):
        if os.path.isdir(model_id) and os.path.exists(os.path.join(model_id, "config.json")):
            # local
            cfg_path  = os.path.join(model_id, "config.json")
            tar_path  = os.path.join(model_id, "artifact.tar")
        else:
            # hub
            cfg_path = hf_hub_download(model_id, "config.json",
                                       revision=revision, cache_dir=cache_dir,
                                       force_download=force_download, token=token,
                                       local_files_only=local_files_only)
            tar_path = hf_hub_download(model_id, "artifact.tar",
                                       revision=revision, cache_dir=cache_dir,
                                       force_download=force_download, token=token,
                                       local_files_only=local_files_only)

        with open(cfg_path) as f:
            cfg = json.load(f)
        obj = cls.from_config_dict(cfg)

        # extract tar to a temp cache folder
        extract_root = os.path.join(cache_dir or ".", f"{cls.__name__}_artifact")
        os.makedirs(extract_root, exist_ok=True)
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(path=extract_root)

        obj.restore_artifact(os.path.join(extract_root, "artifact"))
        return obj


class ProfuseHubEstimatorMixin(ProfuseHubArtifactMixin):
    """
    Same as artifact mixin, but name hints it represents a “trainable/initializable” estimator
    that may produce indices (BLAST, DIAMOND, MMseqs2).
    """
    pass