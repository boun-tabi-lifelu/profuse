import importlib
import os, json, tarfile
import torch
import torch.nn as nn
from safetensors.torch import save_model as st_save_model, load_model as st_load_model
from safetensors.torch import save_file as st_save_file, load_file as st_load_file
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, Union, Type, Tuple
import abc
from omegaconf import DictConfig, OmegaConf
from profuse.models.base_model import BaseModel
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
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

CANONICAL_MODEL_IMPORT_PATHS: Dict[str, str] = {
    "protein_cnn": "profuse.models.sequential.protein_cnn",
    "protein_sequence_transformer_mlp": "profuse.models.sequential.esm_mlp",
    "embedding_mlp": "profuse.models.sequential.emb_mlp",
    "protein_embedding_mlp": "profuse.models.sequential.emb_mlp",
    "protein_layer_fusion": "profuse.models.sequential.protein_layer_fusion",
    "protein_go_fusion": "profuse.models.sequential.protein_go_fusion",
    "protein_go_residual_fusion": "profuse.models.sequential.protein_go_residual_fusion",
    "protein_structure_gnn": "profuse.models.structural.protein_structure_gnn",
}

LEGACY_MODEL_KEY_ALIASES: Dict[str, str] = {
    "deepgoplus": "protein_cnn",          
    "esm_mlp": "protein_sequence_transformer_mlp",
    "deepfri": "protein_structure_gnn",  
    "po2go": "protein_go_fusion",       
    "interlabel_go": "protein_layer_fusion", 
}

MODEL_IMPORT_PATHS: Dict[str, str] = {
    **CANONICAL_MODEL_IMPORT_PATHS,
    **{
        legacy_key: CANONICAL_MODEL_IMPORT_PATHS[new_key]
        for legacy_key, new_key in LEGACY_MODEL_KEY_ALIASES.items()
    },
}

SUPPORTED_CONFIG_FILES: Tuple[str, ...] = ("config.json", "config.yaml")

def register_model(key: str):
    def deco(cls):
        cls.model_key = key
        MODEL_REGISTRY[key] = cls
        return cls
    return deco


def resolve_model_key(model_key: str) -> str:
    return LEGACY_MODEL_KEY_ALIASES.get(model_key, model_key)


def ensure_model_registered(model_key: str) -> None:
    canonical_key = resolve_model_key(model_key)

    if model_key in MODEL_REGISTRY:
        return

    if canonical_key in MODEL_REGISTRY:
        MODEL_REGISTRY[model_key] = MODEL_REGISTRY[canonical_key]
        return

    module_path = MODEL_IMPORT_PATHS.get(model_key)
    if module_path is None:
        raise ValueError(
            f"Unknown model_key '{model_key}' and no import path is registered for it."
        )

    importlib.import_module(module_path)

    if canonical_key in MODEL_REGISTRY:
        MODEL_REGISTRY[model_key] = MODEL_REGISTRY[canonical_key]
        return

    if model_key in MODEL_REGISTRY:
        return

    raise ValueError(
        f"Model key '{model_key}' was not registered after importing '{module_path}'."
    )


def _preferred_weight_filenames(config_name: str) -> Tuple[str, ...]:
    if config_name.endswith(".yaml"):
        return ("model.pt", "pytorch_model.safetensors")
    return ("pytorch_model.safetensors", "model.pt")


def _first_existing_local_file(root: str, filenames: Tuple[str, ...]) -> Tuple[str, str]:
    for filename in filenames:
        path = os.path.join(root, filename)
        if os.path.exists(path):
            return path, filename

    raise FileNotFoundError(
        f"No supported files found in '{root}'. Expected one of: {', '.join(filenames)}"
    )


def _download_optional_hf_file(
    repo_id: str,
    filename: str,
    *,
    revision: Optional[str],
    cache_dir: Optional[str],
    force_download: bool,
    local_files_only: bool,
    token: Union[str, bool, None],
) -> Optional[str]:
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            token=token,
            local_files_only=local_files_only,
        )
    except (EntryNotFoundError, LocalEntryNotFoundError, FileNotFoundError):
        return None


def _download_required_hf_file(
    repo_id: str,
    filenames: Tuple[str, ...],
    *,
    revision: Optional[str],
    cache_dir: Optional[str],
    force_download: bool,
    local_files_only: bool,
    token: Union[str, bool, None],
) -> Tuple[str, str]:
    for filename in filenames:
        path = _download_optional_hf_file(
            repo_id,
            filename,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        if path is not None:
            return path, filename

    raise FileNotFoundError(
        f"HF repo '{repo_id}' is missing a supported file. Expected one of: {', '.join(filenames)}"
    )


def resolve_pretrained_artifacts(
    source: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
    local_files_only: bool = False,
    token: Union[str, bool, None] = None,
) -> Tuple[str, str, Optional[str]]:
    if os.path.isdir(source):
        config_path, config_name = _first_existing_local_file(source, SUPPORTED_CONFIG_FILES)
        weights_path, _ = _first_existing_local_file(
            source, _preferred_weight_filenames(config_name)
        )
        label_map_path = os.path.join(source, "label_map.json")
        return config_path, weights_path, label_map_path if os.path.exists(label_map_path) else None

    config_path, config_name = _download_required_hf_file(
        source,
        SUPPORTED_CONFIG_FILES,
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
    weights_path, _ = _download_required_hf_file(
        source,
        _preferred_weight_filenames(config_name),
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
    label_map_path = _download_optional_hf_file(
        source,
        "label_map.json",
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
    return config_path, weights_path, label_map_path


def resolve_pretrained_config_path(
    source: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
    local_files_only: bool = False,
    token: Union[str, bool, None] = None,
) -> str:
    if os.path.isdir(source):
        config_path, _ = _first_existing_local_file(source, SUPPORTED_CONFIG_FILES)
        return config_path

    config_path, _ = _download_required_hf_file(
        source,
        SUPPORTED_CONFIG_FILES,
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
    return config_path


def load_model_config(config_path: str):
    if config_path.endswith(".json"):
        with open(config_path) as f:
            return json.load(f)
    return OmegaConf.load(config_path)


def _extract_model_key(config: Any) -> Optional[str]:
    if isinstance(config, DictConfig):
        if "model" in config and isinstance(config.model, DictConfig):
            return config.model.get("model_key", None)
        return config.get("model_key", None)

    if isinstance(config, dict):
        model_cfg = config.get("model", None)
        if isinstance(model_cfg, dict):
            return model_cfg.get("model_key", None)
        return config.get("model_key", None)

    return None


def extract_model_key(config: Any) -> Optional[str]:
    return _extract_model_key(config)


def _strip_state_dict_prefix(state_dict: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    if any(key.startswith(prefix) for key in state_dict.keys()):
        return {key[len(prefix):]: value for key, value in state_dict.items()}
    return state_dict


def _load_weights_into_model(
    model: nn.Module,
    weights_path: str,
    *,
    map_location: str = "cpu",
    strict: bool = False,
) -> nn.Module:
    if weights_path.endswith(".safetensors"):
        if any(isinstance(p, nn.parameter.UninitializedParameter) for p in model.parameters()):
            # A freshly built model can still hold lazy params (e.g. PyG layers built
            # with in_channels=-1), which st_load_model cannot inspect. Lazy modules
            # materialise them from the saved shapes in a load_state_dict pre-hook.
            model.load_state_dict(st_load_file(weights_path, device=map_location), strict=False)
        missing, unexpected = st_load_model(
            model, weights_path, strict=strict, device=map_location
        )
        if missing or unexpected:
            print(f"[from_pretrained] missing={missing}, unexpected={unexpected}")
        return model

    checkpoint = torch.load(weights_path, map_location=map_location, weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    state_dict = _strip_state_dict_prefix(state_dict, "model.")
    state_dict = _strip_state_dict_prefix(state_dict, "module.")

    if strict:
        model.load_state_dict(state_dict, strict=True)
    else:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"[from_pretrained] missing={missing}, unexpected={unexpected}")
    return model


def load_pretrained_model_from_artifacts(
    *,
    config_path: str,
    weights_path: str,
    label_map_path: Optional[str] = None,
    map_location: str = "cpu",
    strict: bool = False,
) -> nn.Module:
    config = load_model_config(config_path)
    model_key = _extract_model_key(config)
    if model_key:
        ensure_model_registered(model_key)

    model = BaseModel.create(config=config)
    if label_map_path and os.path.exists(label_map_path):
        with open(label_map_path) as f:
            model.label_map = json.load(f)
    return _load_weights_into_model(
        model, weights_path, map_location=map_location, strict=strict
    )


def load_pretrained_model(
    source: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    force_download: bool = False,
    local_files_only: bool = False,
    token: Union[str, bool, None] = None,
    map_location: str = "cpu",
    strict: bool = False,
) -> nn.Module:
    config_path, weights_path, label_map_path = resolve_pretrained_artifacts(
        source,
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
    return load_pretrained_model_from_artifacts(
        config_path=config_path,
        weights_path=weights_path,
        label_map_path=label_map_path,
        map_location=map_location,
        strict=strict,
    )


def is_saved_pretrained_dir(model_dir: Union[str, Path]) -> bool:
    model_dir = Path(model_dir)
    return (model_dir / "config.json").is_file() and any(
        (model_dir / filename).is_file()
        for filename in ("pytorch_model.safetensors", "model.pt", "pytorch_model.bin")
    )


def push_saved_pretrained_dir_to_hub(
    *,
    model_dir: Union[str, Path],
    repo_id: str,
    private: bool = True,
    token: Optional[str] = None,
    commit_message: str = "Upload ProFuSE model",
) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Pushing saved model directories requires `huggingface_hub`."
        ) from exc

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(model_dir),
        commit_message=commit_message,
    )


def push_checkpoint_model_to_hub(
    *,
    model_dir: Union[str, Path],
    repo_id: str,
    model_filename: Optional[str] = None,
    private: bool = True,
    token: Optional[str] = None,
    commit_message: str = "Upload ProFuSE model",
    map_location: str = "cpu",
    strict: bool = True,
) -> None:
    resolved_model_filename = model_filename or BaseModel.discover_model_filename(model_dir)
    model = BaseModel.load_from_dir(
        str(model_dir),
        filename=resolved_model_filename,
        map_location=map_location,
        strict=strict,
    )
    if not hasattr(model, "push_to_hub"):
        raise TypeError(
            f"Loaded model type {type(model).__name__} does not support push_to_hub()."
        )

    model.push_to_hub(
        repo_id=repo_id,
        private=private,
        token=token,
        commit_message=commit_message,
    )


def push_local_model_to_hub(
    *,
    model_dir: Union[str, Path],
    repo_id: str,
    model_filename: Optional[str] = None,
    private: bool = True,
    token: Optional[str] = None,
    commit_message: str = "Upload ProFuSE model",
    map_location: str = "cpu",
    strict: bool = True,
) -> None:
    if is_saved_pretrained_dir(model_dir):
        push_saved_pretrained_dir_to_hub(
            model_dir=model_dir,
            repo_id=repo_id,
            private=private,
            token=token,
            commit_message=commit_message,
        )
        return

    push_checkpoint_model_to_hub(
        model_dir=model_dir,
        repo_id=repo_id,
        model_filename=model_filename,
        private=private,
        token=token,
        commit_message=commit_message,
        map_location=map_location,
        strict=strict,
    )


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
      - Loads via the unified model factory
      - Accepts both Hub-style and BaseModel-style saved artifacts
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
        If it's a directory with a supported config file, load locally; otherwise delegate to Hub.
        """
        if os.path.isdir(repo_or_path) and any(
            os.path.exists(os.path.join(repo_or_path, filename))
            for filename in SUPPORTED_CONFIG_FILES
        ):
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
        return load_pretrained_model(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
            map_location=map_location,
            strict=strict,
        )


def has_custom_pretrained_loader(model_cls: Type[nn.Module]) -> bool:
    model_loader = getattr(model_cls.from_pretrained, "__func__", model_cls.from_pretrained)
    default_loader = getattr(
        ProfuseHubMixin.from_pretrained,
        "__func__",
        ProfuseHubMixin.from_pretrained,
    )
    return model_loader is not default_loader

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
