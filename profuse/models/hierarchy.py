"""GO-hierarchy max constraint on classifier logits.

C-HMCNN (Giunchiglia & Lukasiewicz, NeurIPS 2020), as used by SPROF-GO (Yuan
et al., Brief. Bioinform. 2023), has two parts:

* MCM, the inference-time output: a term's score is the max over itself and
  its descendants, so a parent never scores below a child. This lives in the
  model (``HierarchyMaxConstraint``, applied in eval mode).
* MCLoss, the training-time loss: a negative term takes the max over itself
  and all descendants, a positive term over itself and its positive
  descendants only. This lives in the objective
  (``profuse.models.losses.hierarchy.MaxConstraintLoss``).

SPROF-GO takes the max over sigmoid probabilities with a dense (C, C) child
matrix. Sigmoid is monotone, so the max is taken on logits here, and the
ancestor -> descendant pairs are kept as a sparse edge list (O(B * E) memory
rather than O(B * C^2)).
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_EDGE_CACHE: Dict[Tuple[str, Tuple[str, ...]], Tuple[torch.Tensor, torch.Tensor]] = {}


def build_descendant_edges(
    label2id: Dict[str, int],
    ontology,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (ancestor_idx, descendant_idx) for every ancestor pair inside the label space.

    Ancestors are transitive over the ontology's relations (is_a + part_of by
    default, matching label propagation). Self pairs are not included.
    """
    ancestors, descendants = [], []
    for term, desc_idx in label2id.items():
        primary = ontology.primary_id(term)
        aspect = ontology.aspect_of(primary)
        if aspect is None:
            continue
        for anc in ontology.get_ontology(aspect).get_ancestor_ids(primary):
            anc_idx = label2id.get(anc)
            if anc_idx is not None and anc_idx != desc_idx:
                ancestors.append(int(anc_idx))
                descendants.append(int(desc_idx))
    return (
        torch.tensor(ancestors, dtype=torch.long),
        torch.tensor(descendants, dtype=torch.long),
    )


def load_descendant_edges(
    label2id: Dict[str, int],
    go_obo_path,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load the OBO and build descendant edges; cached so the model and the
    objective share one ontology parse."""
    if go_obo_path is None or not Path(go_obo_path).exists():
        raise FileNotFoundError(
            "The GO hierarchy constraint needs a GO OBO file to build the label "
            f"hierarchy; got {go_obo_path!r}. Set go_obo_path or dataset.go_obo_path."
        )
    key = (str(Path(go_obo_path).resolve()), tuple(sorted(label2id, key=label2id.get)))
    if key not in _EDGE_CACHE:
        from profuse.data.goontology import GOOntology

        ontology = GOOntology().load(obo_file=go_obo_path)
        _EDGE_CACHE[key] = build_descendant_edges(label2id, ontology)
        logger.info(
            "GO hierarchy: %d ancestor->descendant pairs over %d labels (%s).",
            _EDGE_CACHE[key][0].numel(), len(label2id), go_obo_path,
        )
    return _EDGE_CACHE[key]


def max_over_descendants(
    logits: torch.Tensor,
    ancestor_index: torch.Tensor,
    descendant_index: torch.Tensor,
    positive: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Max of each label's logit and its descendants' logits.

    With ``positive`` (B, C), labels marked positive only take the max over
    their positive descendants (the MCLoss form); other labels are unchanged
    from the plain max.
    """
    if ancestor_index.numel() == 0:
        return logits
    anc = ancestor_index.to(logits.device)
    desc = descendant_index.to(logits.device)
    index = anc.unsqueeze(0).expand(logits.shape[0], -1)
    desc_logits = logits[:, desc]                                          # (B, E)
    all_max = logits.scatter_reduce(1, index, desc_logits, reduce="amax", include_self=True)
    if positive is None:
        return all_max
    positive = positive.to(device=logits.device, dtype=torch.bool)
    pos_desc_logits = desc_logits.masked_fill(~positive[:, desc], float("-inf"))
    pos_max = logits.scatter_reduce(1, index, pos_desc_logits, reduce="amax", include_self=True)
    return torch.where(positive, pos_max, all_max)


class HierarchyMaxConstraint(nn.Module):
    """MCM output layer: replace each logit by the max over the term and its descendants.

    ``BaseModel`` applies it in eval mode only; in training the raw logits go
    to the objective, which applies the label-aware MCLoss form (use
    ``objective=mcloss``). With a plain objective such as BCE, this gives
    hierarchy-consistent predictions on top of an unconstrained model.

    The edge list is built in ``bind_dataset`` from the label map and GO OBO
    and saved in the state dict, so a loaded checkpoint does not need the OBO.
    """

    def __init__(self, go_obo_path: Optional[str] = None):
        super().__init__()
        self.go_obo_path = go_obo_path
        self.register_buffer("ancestor_index", torch.zeros(0, dtype=torch.long))
        self.register_buffer("descendant_index", torch.zeros(0, dtype=torch.long))
        self.register_buffer("num_labels", torch.zeros((), dtype=torch.long))

    @property
    def is_bound(self) -> bool:
        return int(self.num_labels) > 0

    def bind_dataset(self, dataset_manager, label2id: Dict[str, int]) -> None:
        if self.is_bound:
            # A loaded hierarchy describes the model's output space; never rebuild it
            # from another dataset's label map.
            if int(self.num_labels) != len(label2id):
                logger.warning(
                    "HierarchyMaxConstraint: keeping the loaded hierarchy (%d labels); "
                    "the bound label map has %d terms.",
                    int(self.num_labels), len(label2id),
                )
            else:
                logger.info("HierarchyMaxConstraint: keeping %d loaded edges.", self.ancestor_index.numel())
            return
        anc, desc = load_descendant_edges(
            label2id, self.go_obo_path or getattr(dataset_manager, "go_obo_path", None)
        )
        device = self.ancestor_index.device
        self.ancestor_index = anc.to(device)
        self.descendant_index = desc.to(device)
        self.num_labels = torch.tensor(len(label2id), device=device)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Edge lists are dataset-sized: resize the empty buffers before copying.
        for name in ("ancestor_index", "descendant_index"):
            key = prefix + name
            if key in state_dict:
                setattr(self, name, torch.empty_like(state_dict[key], device=getattr(self, name).device))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.is_bound:
            raise RuntimeError(
                "HierarchyMaxConstraint has no label hierarchy; call bind_dataset() "
                "or load a checkpoint that contains it."
            )
        if logits.shape[-1] != int(self.num_labels):
            raise ValueError(
                f"HierarchyMaxConstraint was built for {int(self.num_labels)} labels, "
                f"got logits with {logits.shape[-1]}."
            )
        return max_over_descendants(logits, self.ancestor_index, self.descendant_index)
