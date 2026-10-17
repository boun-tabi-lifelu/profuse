"""C-HMCNN max-constraint loss (MCLoss) over the GO hierarchy, as used by SPROF-GO."""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .classification import BaseClassificationObjective
from profuse.models.hierarchy import load_descendant_edges, max_over_descendants


class MaxConstraintLoss(BaseClassificationObjective):
    """BCE on hierarchy-constrained logits (Giunchiglia & Lukasiewicz, NeurIPS 2020).

    Training: a negative term's logit becomes the max over itself and all of
    its descendants, a positive term's the max over itself and its positive
    descendants; BCE is taken on the result. Eval: the plain max over
    descendants (idempotent when the model already applies
    ``HierarchyMaxConstraint``), so the validation loss scores the
    predictions the model outputs.

    Expects raw logits during training: pair with a model whose
    ``hierarchy_constraint`` is applied in eval mode only (BaseModel does this).
    The hierarchy is built in ``bind_dataset`` from the label map and GO OBO.
    """

    def __init__(self, go_obo_path: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.go_obo_path = go_obo_path
        # Rebuilt from the dataset on every run, so kept out of checkpoints.
        self.register_buffer("ancestor_index", torch.zeros(0, dtype=torch.long), persistent=False)
        self.register_buffer("descendant_index", torch.zeros(0, dtype=torch.long), persistent=False)
        self._bound = False

    def bind_dataset(self, dataset_manager, label2id: Dict[str, int]) -> None:
        if len(label2id) != self.num_classes:
            raise ValueError(
                f"MaxConstraintLoss num_classes={self.num_classes} but the label map has {len(label2id)} terms."
            )
        anc, desc = load_descendant_edges(
            label2id, self.go_obo_path or getattr(dataset_manager, "go_obo_path", None)
        )
        self.ancestor_index = anc.to(self.ancestor_index.device)
        self.descendant_index = desc.to(self.descendant_index.device)
        self._bound = True

    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self._bound:
            raise RuntimeError("MaxConstraintLoss has no label hierarchy; call bind_dataset() first.")
        constrained = max_over_descendants(
            predictions,
            self.ancestor_index,
            self.descendant_index,
            positive=targets if self.training else None,
        )
        return nn.functional.binary_cross_entropy_with_logits(constrained, targets)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config["go_obo_path"] = self.go_obo_path
        return config
