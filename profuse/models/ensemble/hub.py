from dataclasses import dataclass

from profuse.models.hub import ProfuseHubMixin, register_model

from typing import Dict, List, Optional, Any, Union
import os
import tarfile
import json
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from profuse.models.ensemble.base import EnsembleModel, EnsembleMember, NeuralEnsembleMember, EnsembleCombiner, WeightedSumCombiner

@dataclass
class EnsembleMemberConfigHF:
    """
    Minimal HF-serializable description of a member.

    This is deliberately simpler than the full Hydra config: we assume
    that for HF publishing, each member is itself a Hub model and can
    be reconstructed via from_pretrained(source).
    """
    name: str
    kind: str          # "neural" (for now)
    source: str        # HF repo id or local dir
    weight: float = 1.0
    use_probabilities: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "source": self.source,
            "weight": self.weight,
            "use_probabilities": self.use_probabilities,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EnsembleMemberConfigHF":
        return cls(
            name=d["name"],
            kind=d["kind"],
            source=d["source"],
            weight=d.get("weight", 1.0),
            use_probabilities=d.get("use_probabilities", True),
        )


@register_model("ensemble")
class HubEnsembleModel(EnsembleModel, ProfuseHubMixin):
    """
    HF-aware ensemble that *extends* the Hydra-friendly EnsembleModel.

    - For training / local use, you still instantiate `EnsembleModel` via Hydra.
    - For Hub, you can construct a HubEnsembleModel with the same members,
      and implement to_config_dict / from_config_dict for HF upload.
    """

    def __init__(
        self,
        members: List[EnsembleMember],
        label_map: Dict[str, int],
        combiner: Optional[EnsembleCombiner] = None,
        apply_sigmoid: bool = False,
        member_sources: Optional[Dict[str, str]] = None,
    ):
        """
        member_sources: mapping member.name -> HF repo id or local directory
        (used ONLY for HF serialization).
        """
        super().__init__(
            members=members,
            label_map=label_map,
            combiner=combiner,
            apply_sigmoid=apply_sigmoid,
        )
        self._member_sources = member_sources or {}

    def _member_to_cfg(self, m: EnsembleMember) -> EnsembleMemberConfigHF:
        if not isinstance(m, NeuralEnsembleMember):
            raise TypeError(
                "HubEnsembleModel currently only supports NeuralEnsembleMember for HF serialization."
            )
        source = self._member_sources.get(m.name)
        if source is None:
            raise ValueError(
                f"HubEnsembleModel: member '{m.name}' has no entry in member_sources; "
                "cannot serialize to HF config."
            )
        return EnsembleMemberConfigHF(
            name=m.name,
            kind="neural",
            source=source,
            weight=m.weight,
            use_probabilities=m.use_probabilities,
        )

    # ---------- ProfuseHubMixin API ----------
    def to_config_dict(self) -> Dict[str, Any]:
        members_cfg = [self._member_to_cfg(m).to_dict() for m in self._members_all]

        if isinstance(self.combiner, WeightedSumCombiner):
            combiner_cfg = {
                "type": "weighted_sum",
                "normalize_weights": self.combiner.normalize_weights,
            }
        else:
            combiner_cfg = {
                "type": self.combiner.__class__.__name__,
            }

        return {
            "model_key": getattr(self.__class__, "model_key", "ensemble"),
            "schema_version": 1,
            "members": members_cfg,
            "combiner": combiner_cfg,
            "apply_sigmoid": self.apply_sigmoid,
        }

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "HubEnsembleModel":
        """
        Reconstruct a HubEnsembleModel from a HF config.
        NOTE: this requires that member sources are valid Hub repos or local dirs,
        and that the underlying models are registered in MODEL_REGISTRY.
        """
        from profuse.models.hub import MODEL_REGISTRY  # avoid circular import
        import json, os
        from huggingface_hub import hf_hub_download

        members_cfg_raw = cfg.get("members", [])
        members: List[EnsembleMember] = []

        member_sources: Dict[str, str] = {}
        for mc_raw in members_cfg_raw:
            mc = EnsembleMemberConfigHF.from_dict(mc_raw)
            if mc.kind != "neural":
                raise NotImplementedError("Only 'neural' kind supported in HubEnsembleModel.from_config_dict.")

            # Load config.json for the member to discover model_key
            source = mc.source
            if os.path.isdir(source):
                config_path = os.path.join(source, "config.json")
            else:
                config_path = hf_hub_download(
                    repo_id=source,
                    filename="config.json",
                    local_files_only=False,
                )
            with open(config_path) as f:
                sub_cfg = json.load(f)
            model_key = sub_cfg.get("model_key")
            if not model_key:
                raise ValueError(f"Member '{mc.name}' missing model_key in its config.json.")
            model_cls = MODEL_REGISTRY.get(model_key)
            if model_cls is None:
                raise ValueError(
                    f"Unknown model_key '{model_key}' for member '{mc.name}'. "
                    "Import and register the model class before loading the ensemble."
                )
            sub_model = model_cls.from_pretrained(source)  # HubBaseModel/ProfuseHubMixin subclass
            member = NeuralEnsembleMember(
                name=mc.name,
                model=sub_model,
                weight=mc.weight,
                use_probabilities=mc.use_probabilities,
            )
            members.append(member)
            member_sources[mc.name] = source

        comb_cfg = cfg.get("combiner", {"type": "weighted_sum"})
        ctype = comb_cfg.get("type", "weighted_sum")
        if ctype == "weighted_sum":
            combiner = WeightedSumCombiner(
                normalize_weights=comb_cfg.get("normalize_weights", True)
            )
        else:
            raise NotImplementedError(f"Combiner '{ctype}' not supported yet in HubEnsembleModel.")

        # label_map will be attached by ProfuseHubMixin._from_pretrained (via label_map.json)
        dummy_label_map: Dict[str, int] = {}

        model = cls(
            members=members,
            label_map=dummy_label_map,
            combiner=combiner,
            apply_sigmoid=cfg.get("apply_sigmoid", False),
            member_sources=member_sources,
        )
        return model
