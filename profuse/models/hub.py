import json, os
from typing import Any, Dict, Type, Union
from huggingface_hub import ModelHubMixin
import torch.nn as nn
from safetensors.torch import save_model as st_save_model, load_model as st_load_model
from safetensors.torch import save_file as st_save_file, load_file as st_load_file
from profuse.models.encoders.sequence.esm import ESMProteinEncoder
from huggingface_hub import hf_hub_download
import hashlib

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
        cfg = self.to_config_dict()

        # 1) config
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)

        # 2) label map
        label_map = getattr(self, "label_map", None)
        if label_map is not None:
            with open(os.path.join(save_directory, "label_map.json"), "w") as f:
                json.dump(label_map, f, indent=2)
            cfg_hash = hashlib.sha256(json.dumps(label_map, sort_keys=True).encode()).hexdigest()
            cfg["label_map_sha256"] = cfg_hash
            with open(os.path.join(save_directory, "config.json"), "w") as f:
                json.dump(cfg, f, indent=2)

        # 3) weights
        # Detect if any encoder needs backbone saved (finetuned / explicit)
        # def _needs_tied_safe_model(m: nn.Module) -> bool:
        #     # Adjust this heuristic if you add other backbones with ties
        #     enc = getattr(m, "protein_encoder", None)
        #     if isinstance(enc, ESMProteinEncoder):
        #         # save_model only if we actually want to save the backbone
        #         return getattr(enc, "_save_backbone", getattr(enc.architecture, "finetune", False)) is True
        #     return False

        weights_path = os.path.join(save_directory, "pytorch_model.safetensors")
        st_save_model(self, weights_path)

        # if _needs_tied_safe_model(self):
        #     # Preserve tied weights (embed_tokens <-> lm_head) when finetuned
        #     st_save_model(self, weights_path)
        # else:
        #     # Filtered state_dict (no backbone) via encoder.state_dict()
        #     st_save_file(self.state_dict(), weights_path)
    @classmethod
    def from_pretrained(cls, repo_or_path: str, *args, **kwargs):
        """
        Accepts EITHER a Hub repo_id ('user/model' or 'org/model') OR a local directory.
        If it's a directory with a config.json, load locally; otherwise delegate to Hub.
        """
        print("Loading model from:", repo_or_path)
        print( os.path.isdir(repo_or_path) 
               , os.path.exists(os.path.join(repo_or_path, "config.json")) )
        if os.path.isdir(repo_or_path) and os.path.exists(os.path.join(repo_or_path, "config.json")):
            # Local directory: call our hook directly with the folder path
            return cls._from_pretrained(repo_or_path, *args, **kwargs)
        # Hub path: use HF mixin to download to cache, then it will call _from_pretrained
        return super().from_pretrained(repo_or_path, *args, **kwargs)

    @classmethod
    def _from_pretrained(cls, 
                         *,
                            model_id: str,
                            revision: str,
                            cache_dir: str,
                            force_download: bool,
                            local_files_only: bool,
                            token: Union[str, bool, None],
                            map_location: str = "cpu", # additional argument
                            strict: bool = False, # additional argument
                            **model_kwargs,) -> nn.Module:
        """Load Pytorch pretrained weights and return the loaded model."""
        if os.path.isdir(model_id):
            print("Loading weights from local directory")
            config_path = os.path.join(model_id, "config.json")
            lm_path = os.path.join(model_id, "label_map.json")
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
            
            lm_path = hf_hub_download(
                repo_id=model_id,
                filename="label_map.json",
                revision=revision,
                cache_dir=cache_dir,
                force_download=force_download,
                token=token,
                local_files_only=local_files_only,
                )
        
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
        if os.path.exists(lm_path):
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
