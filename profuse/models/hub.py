import os, json, tarfile
import torch.nn as nn
from safetensors.torch import save_model as st_save_model, load_model as st_load_model
from safetensors.torch import save_file as st_save_file, load_file as st_load_file
import hashlib
from typing import Dict, Any, Optional, Union, Type
import abc
from omegaconf import OmegaConf
from profuse.models.base_model import BaseModel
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
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)

        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(cfg_dict, f, indent=2)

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
            # cfg = json.load(f)
            cfg = OmegaConf.create(json.load(f))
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


# ==============================
# Model Registry (models only)
# ==============================
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}

def register_model(key: str):
    def deco(cls):
        cls.model_key = key
        MODEL_REGISTRY[key] = cls
        return cls
    return deco


class ProfuseHubMixin(ModelHubMixin, 
        library_name="profuse",
        tags=["protein", "bioinformatics", "deep learning"],
        repo_url="https://github.com/boun-tabi-lifelu/profuse",
        paper_url="",
        docs_url="",):
    """
    A thin adapter over huggingface_hub.ModelHubMixin that:
      - Saves config.json via to_config_dict()
      - Saves optional label_map.json
      - Saves weights as pytorch_model.safetensors
      - Loads via model registry + from_config_dict()
    """

    def _save_pretrained(self, save_directory: str, **kwargs):
        os.makedirs(save_directory, exist_ok=True)

        raw_cfg = self.to_config_dict()
        cfg = OmegaConf.to_container(
            OmegaConf.create(raw_cfg),
            resolve=True,
            enum_to_str=True,
        )

        # 1) config
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

        # # 2) label map
        # label_map = getattr(self, "label_map", None)
        # if label_map is not None:
        #     with open(os.path.join(save_directory, "label_map.json"), "w") as f:
        #         json.dump(label_map, f, indent=2)
        #     cfg_hash = hashlib.sha256(json.dumps(label_map, sort_keys=True).encode()).hexdigest()
        #     cfg["label_map_sha256"] = cfg_hash
        #     with open(os.path.join(save_directory, "config.json"), "w") as f:
        #         json.dump(cfg, f, indent=2)

        # 3) weights
        weights_path = os.path.join(save_directory, "pytorch_model.safetensors")
        st_save_model(self, weights_path)
        
    @classmethod
    def from_pretrained(cls, repo_or_path: str, **kwargs):
        """
        Accepts EITHER a Hub repo_id ('user/model' or 'org/model') OR a local directory.
        If it's a directory with a config.json, load locally; otherwise delegate to Hub.
        """
        if os.path.isdir(repo_or_path) and os.path.exists(os.path.join(repo_or_path, "config.json")):
            # Local directory: call our hook directly with the folder path
            return cls._from_pretrained(
                model_id=repo_or_path,
                revision=kwargs.get("revision", None),
                cache_dir=kwargs.get("cache_dir", None),
                force_download=kwargs.get("force_download", False),
                local_files_only=kwargs.get("local_files_only", True),
                token=kwargs.get("token", None),
                **{k: v for k, v in kwargs.items()
                   if k not in ("revision", "cache_dir", "force_download", "local_files_only", "token")},
            )
        # Hub path: use HF mixin to download to cache, then it will call _from_pretrained
        return super().from_pretrained(repo_or_path, **kwargs)

    @classmethod
    def _from_pretrained(cls, 
                         *,
                            model_id: str,
                            revision: Optional[str],
                            cache_dir: Optional[str],
                            force_download: bool,
                            local_files_only: bool,
                            token: Union[str, bool, None],
                            map_location: str = "cpu", # additional argument
                            strict: bool = False, # additional argument
                            **model_kwargs,) -> nn.Module:
        """Load Pytorch pretrained weights and return the loaded model."""
        lm_path: Optional[str] = None

        if os.path.isdir(model_id):
            print("Loading weights from local directory")
            config_path = os.path.join(model_id, "config.json")
            candidate_lm_path = os.path.join(model_id, "label_map.json")
            lm_path = candidate_lm_path if os.path.exists(candidate_lm_path) else None
            # weights
            weights_path = os.path.join(model_id, "pytorch_model.safetensors")
            # Try model-level load first (works both with tied and untied; extra keys are ignored if absent)
          
        else: 
            config_path = hf_hub_download(
                repo_id=model_id,
                filename="config.json",
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                token=token,
                local_files_only=local_files_only,
                )

            # label_map.json is optional; do not fail load if absent
            try:
                lm_path = hf_hub_download(
                    repo_id=model_id,
                    filename="label_map.json",
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    token=token,
                    local_files_only=local_files_only,
                    )
            except Exception:
                lm_path = None
        
            weights_path = hf_hub_download(
                repo_id=model_id,
                filename="pytorch_model.safetensors",
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                token=token,
                local_files_only=local_files_only,
                )
            
        with open(config_path) as f:
            cfg = json.load(f)

        model_key = cfg.get("model_key")
        if not model_key:
            raise ValueError("config.json must include 'model_key'.")
        model_cls = MODEL_REGISTRY.get(model_key)
        if model_cls is None:
            raise ValueError(f"Unknown model_key '{model_key}'. Import & register the class first.")

        model = model_cls.from_config_dict(cfg)
        # label map
        if lm_path and os.path.exists(lm_path):
            with open(lm_path) as f:
                model.label_map = json.load(f)
        try:
            st_load_model(model, weights_path)
            return model
        except Exception:
            # Fallback to raw state_dict; allow missing ESM keys when not saved
            state = st_load_file(weights_path)
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or unexpected:
                print(f"[from_pretrained] missing={missing}, unexpected={unexpected}")
            return model

class HubBaseModel(BaseModel, ProfuseHubMixin, abc.ABC):
    """
    BaseModel + ProfuseHubMixin combo.

    Subclasses must implement:
      - to_config_dict(self) -> Dict[str, Any]
      - from_config_dict(cls, cfg: Dict[str, Any]) -> Self
    """
    @abc.abstractmethod
    def to_config_dict(self) -> Dict[str, Any]:
        ...

    @classmethod
    @abc.abstractmethod
    def from_config_dict(cls, cfg: Dict[str, Any]):
        ...
