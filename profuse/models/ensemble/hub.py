from dataclasses import dataclass
from typing import Dict, List, Any

import os
import json
import logging
from pathlib import Path
from huggingface_hub import hf_hub_download

from profuse.models.hub import ProfuseHubMixin, register_model, MODEL_REGISTRY
from profuse.models.ensemble import (
    EnsembleModel,
    EnsembleMember,
    NeuralEnsembleMember,
    BaselineEnsembleMember,
    FilePredictionEnsembleMember,
    LabelSpacePolicy,
    GlobalFixedLabelSpace,
    GlobalDynamicLabelSpace,
    EnsembleCombiner,
    WeightedSumCombiner
)

logger = logging.getLogger(__name__)


# ============================================================
# HF-serializable config for a single ensemble member
# ============================================================

@dataclass
class EnsembleMemberConfigHF:
    name: str
    kind: str           # "neural", "baseline", "file"
    source: str         # HF repo id or local dir
    weight: float = 1.0
    use_probabilities: bool = True   # neural only

    def to_dict(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "weight": self.weight,
            "use_probabilities": self.use_probabilities,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            name=d["name"],
            kind=d["kind"],
            source=d["source"],
            weight=d.get("weight", 1.0),
            use_probabilities=d.get("use_probabilities", True),
        )


# ============================================================
# HF-compatible ensemble model
# ============================================================

@register_model("ensemble")
class HubEnsembleModel(EnsembleModel, ProfuseHubMixin):
    """
    A HuggingFace-savable ensemble model that preserves:
    - members (with HF sources)
    - label_space (fixed global map stored in HF repo)
    - combiner (WeightedSum for now)
    """

    def __init__(
        self,
        members: List[EnsembleMember],
        *,
        label_space: LabelSpacePolicy,
        combiner: EnsembleCombiner,
        apply_sigmoid: bool = False,
        member_sources: Dict[str, str] = None,
    ):
        super().__init__(
            members=members,
            label_space=label_space,
            combiner=combiner,
            apply_sigmoid=apply_sigmoid,
        )
        self._member_sources = member_sources or {}

    # ============================================================
    # ---- Serialization (save to HF) ----
    # ============================================================

    def _member_to_cfg(self, m: EnsembleMember) -> EnsembleMemberConfigHF:
        """Convert a member to a minimal HF config."""
        source = self._member_sources.get(m.name)
        if source is None:
            raise ValueError(
                f"HubEnsembleModel: member '{m.name}' missing source repo id. "
                "Set member_sources[name] before saving."
            )

        if isinstance(m, NeuralEnsembleMember):
            return EnsembleMemberConfigHF(
                name=m.name,
                kind="neural",
                source=source,
                weight=m.weight,
                use_probabilities=m.use_probabilities,
            )

        elif isinstance(m, BaselineEnsembleMember):
            return EnsembleMemberConfigHF(
                name=m.name,
                kind="baseline",
                source=source,
                weight=m.weight,
            )

        elif isinstance(m, FilePredictionEnsembleMember):
            return EnsembleMemberConfigHF(
                name=m.name,
                kind="file",
                source=source,
                weight=m.weight,
            )

        else:
            raise TypeError(f"Unsupported member type for HF serialization: {type(m)}")

    def to_config_dict(self) -> Dict[str, Any]:
        """Serialize entire ensemble config for HF."""
        members_cfg = [self._member_to_cfg(m).to_dict() for m in self.members]

        # Only WeightedSum for now
        if isinstance(self.combiner, WeightedSumCombiner):
            comb_cfg = {
                "type": "weighted_sum",
                "normalize_weights": self.combiner.normalize_weights,
            }
        else:
            comb_cfg = {"type": self.combiner.__class__.__name__}

        return {
            "model_key": "ensemble",
            "schema_version": 1,
            "members": members_cfg,
            "combiner": comb_cfg,
            "apply_sigmoid": self.apply_sigmoid,
        }

    # ============================================================
    # ---- Reconstruction (load from HF) ----
    # ============================================================

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "HubEnsembleModel":
        members_cfg = cfg.get("members", [])
        members = []
        member_sources = {}

        # -------- Load each member --------
        for mc_raw in members_cfg:
            mc = EnsembleMemberConfigHF.from_dict(mc_raw)
            source = mc.source
            member_sources[mc.name] = source

            # Load member HF config.json
            if os.path.isdir(source):
                config_path = os.path.join(source, "config.json")
            else:
                config_path = hf_hub_download(source, filename="config.json")

            with open(config_path) as f:
                sub_cfg = json.load(f)

            model_key = sub_cfg["model_key"]
            model_cls = MODEL_REGISTRY.get(model_key)
            if model_cls is None:
                raise ValueError(f"Unknown model_key '{model_key}' for member '{mc.name}'.")

            # Load underlying HF model
            sub_model = model_cls.from_pretrained(source)

            # Build correct wrapper
            if mc.kind == "neural":
                member = NeuralEnsembleMember(
                    name=mc.name,
                    model=sub_model,
                    weight=mc.weight,
                    use_probabilities=mc.use_probabilities,
                    id2label=getattr(sub_model, "id2label", None),
                )

            elif mc.kind == "baseline":
                # Baseline models must also be HF-loadable
                member = BaselineEnsembleMember(
                    name=mc.name,
                    baseline=sub_model,
                    weight=mc.weight,
                )

            elif mc.kind == "file":
                member = FilePredictionEnsembleMember(
                    name=mc.name,
                    filepath=source,    # HF file path / local file path
                    weight=mc.weight,
                )

            else:
                raise ValueError(f"Unknown member kind: {mc.kind}")

            members.append(member)

        # -------- Load combiner --------
        comb_cfg = cfg.get("combiner", {"type": "weighted_sum"})
        if comb_cfg["type"] == "weighted_sum":
            combiner = WeightedSumCombiner(
                normalize_weights=comb_cfg.get("normalize_weights", True)
            )
        else:
            raise NotImplementedError("Only WeightedSumCombiner supported in HF ensembles so far.")

        # -------- Load label map --------
        source_repo_id = cfg.get("source_repo_id")
        label_space: LabelSpacePolicy
        if source_repo_id:
            label_map_path = hf_hub_download(source_repo_id, filename="label_map.json")
            with open(label_map_path) as f:
                label_space = GlobalFixedLabelSpace(json.load(f))
        else:
            # An empty fixed map would silently drop every prediction; use the union
            # of member labels instead (from_pretrained loads the saved label_map.json).
            logger.warning(
                "HubEnsembleModel.from_config_dict: no source_repo_id in config; "
                "using a GlobalDynamicLabelSpace instead of the saved label map."
            )
            label_space = GlobalDynamicLabelSpace()

        return cls(
            members=members,
            label_space=label_space,
            combiner=combiner,
            apply_sigmoid=cfg.get("apply_sigmoid", False),
            member_sources=member_sources,
        )
    
    def save_pretrained(self, save_directory: str, **kwargs):
        """
        Save ensemble into a HuggingFace-style directory or repo.
        """
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Save config.json
        cfg = self.to_config_dict()
        with open(save_dir / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)

        # Save label_map.json
        if hasattr(self.label_space, "label_map"):
            with open(save_dir / "label_map.json", "w") as f:
                json.dump(self.label_space.label_map, f, indent=2)

        # HF card
        with open(save_dir / "README.md", "w") as f:
            f.write("# Profuse Ensemble Model\n\nAutomatically generated.")

        return save_dir

    # ==========================================================================
    # LOAD PRETRAINED (← HF or local)
    # ==========================================================================

    @classmethod
    def from_pretrained(cls, source: str, **kwargs):
        """
        Load ensemble from:
          - a local directory OR
          - a HuggingFace repo id

        Automatically loads:
          - config.json
          - label_map.json
          - all member models from their HF repos
        """

        # Where is config.json?
        if os.path.isdir(source):
            config_path = os.path.join(source, "config.json")
        else:
            config_path = hf_hub_download(
                repo_id=source,
                filename="config.json",
            )

        with open(config_path) as f:
            cfg = json.load(f)

        # --- Load label_map.json ---
        if os.path.isdir(source):
            lm_path = os.path.join(source, "label_map.json")
        else:
            lm_path = hf_hub_download(source, "label_map.json")

        with open(lm_path) as f:
            label_map = json.load(f)

        label_space = GlobalFixedLabelSpace(label_map)

        # --- Load members ---
        members = []
        member_sources = {}

        for mc_raw in cfg["members"]:
            mc = EnsembleMemberConfigHF.from_dict(mc_raw)
            member_sources[mc.name] = mc.source

            # Load member underlying HF model
            if os.path.isdir(mc.source):
                member_cfg_path = os.path.join(mc.source, "config.json")
            else:
                member_cfg_path = hf_hub_download(mc.source, "config.json")

            with open(member_cfg_path) as f:
                sub_cfg = json.load(f)

            model_key = sub_cfg["model_key"]
            model_cls = MODEL_REGISTRY[model_key]

            sub_model = model_cls.from_pretrained(mc.source)

            # Wrap in EnsembleMember type
            if mc.kind == "neural":
                member = NeuralEnsembleMember(
                    name=mc.name,
                    model=sub_model,
                    weight=mc.weight,
                    use_probabilities=mc.use_probabilities,
                    id2label=getattr(sub_model, "id2label", None),
                )
            elif mc.kind == "baseline":
                member = BaselineEnsembleMember(
                    name=mc.name,
                    baseline=sub_model,
                    weight=mc.weight,
                )
            elif mc.kind == "file":
                member = FilePredictionEnsembleMember(
                    name=mc.name,
                    filepath=mc.source,
                    weight=mc.weight,
                )
            else:
                raise ValueError(f"Unknown member kind: {mc.kind}")

            members.append(member)

        # --- Load combiner ---
        comb_cfg = cfg.get("combiner", {"type": "weighted_sum"})
        if comb_cfg["type"] == "weighted_sum":
            combiner = WeightedSumCombiner(
                normalize_weights=comb_cfg.get("normalize_weights", True)
            )
        else:
            raise NotImplementedError("Only WeightedSumCombiner supported.")

        model = cls(
            members=members,
            label_space=label_space,
            combiner=combiner,
            apply_sigmoid=cfg.get("apply_sigmoid", False),
            member_sources=member_sources,
        )

        return model
