"""
DeepGOPlus ensemble: multi-kernel CNN + BLASTp homology, blended by alpha.

DeepGOPlus (Kulmanov & Hoehndorf, 2020) is two predictors glued together:

1. **DeepGOCNN** – a multi-kernel 1D CNN over amino-acid one-hot sequences.
   In profuse this is :class:`~profuse.models.sequential.protein_cnn.ProteinCNN`
   (``"deepgoplus"`` is a legacy registry alias for ``"protein_cnn"``).

2. **A homology score** – align the query against the training set and spread the
   hits' bitscores over their GO terms. In profuse this is
   :class:`~profuse.models.baselines.blast.BlastBaseline` with the ``"bitscore"``
   scoring scheme, which computes exactly
   ``S(q) = Σ_k bitscore_k(q) / Σ_k bitscore_k`` (see
   :mod:`profuse.models.baselines.scoring`).

The final score is a convex blend::

    S = alpha * S_blastp + (1 - alpha) * S_cnn

with **no renormalisation**: when BLASTp finds no hits for a protein its row is
all zeros, so the blend degrades to ``(1 - alpha) * S_cnn`` on its own. That is
the behaviour of the reference implementation and is reproduced here by pairing
the existing :class:`~profuse.models.ensemble.base.WeightedSumCombiner`
(``normalize_weights=False``) with the existing
:class:`~profuse.models.ensemble.base.AlphaWeightResolver`. No combiner,
resolver or label-space code is modified — this module only wires them up.

Two homology sources are supported, and exactly one must be configured:

* ``blast_predictions_csv`` – a precomputed ``protein_id,go_term_id,score`` CSV
  (what ``profuse baseline`` writes via ``Baseline.save_predictions_csv``).
  Fast, and the shape the existing ``cafa3_deepgoplus_diamond_*`` configs use.
* ``blast_work_dir`` – a live :class:`BlastBaseline` that runs ``blastp`` at
  inference time against a prebuilt database.

``alpha`` defaults to :data:`DEFAULT_ALPHA`, the de-facto value already baked
into this repo's ``cafa3_deepgoplus_*`` ensemble configs. It is *not* a value
taken from the paper; prefer measuring it on a validation split with
:meth:`DeepGOPlusEnsemble.tune_alpha`, which is the grid search the original
work performs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from profuse.evaluation.metrics_calculator import MetricsCalculator
from profuse.label_space import normalize_label2id
from profuse.models.base_model import BaseModel
from profuse.models.baselines.blast import BlastBaseline
from profuse.models.ensemble.base import (
    AlphaWeightResolver,
    BaselineEnsembleMember,
    EnsembleCombiner,
    EnsembleMember,
    FilePredictionEnsembleMember,
    GlobalFixedLabelSpace,
    LabelSpacePolicy,
    NeuralEnsembleMember,
    WeightedSumCombiner,
    _BaseWeightedCombiner,
)
from profuse.models.ensemble.hub import HubEnsembleModel
from profuse.models.hub import register_model

logger = logging.getLogger(__name__)


#: Weight of the homology (BLASTp) member. Matches the 0.55 already used by this
#: repo's ``experiments/configs/ensemble_members/cafa3_deepgoplus_*.yaml``.
DEFAULT_ALPHA = 0.55

#: Per-aspect overrides. Identical by default — tune per aspect with
#: :meth:`DeepGOPlusEnsemble.tune_alpha` rather than trusting these.
DEFAULT_ALPHAS_BY_ASPECT: Dict[str, float] = {
    "MFO": DEFAULT_ALPHA,
    "BPO": DEFAULT_ALPHA,
    "CCO": DEFAULT_ALPHA,
}

DEFAULT_CNN_MEMBER_NAME = "cnn"
DEFAULT_BLAST_MEMBER_NAME = "blastp"


def resolve_default_alpha(aspect: Optional[str]) -> float:
    """Per-aspect default alpha, falling back to :data:`DEFAULT_ALPHA`."""
    if aspect is None:
        return DEFAULT_ALPHA
    return DEFAULT_ALPHAS_BY_ASPECT.get(str(aspect).upper(), DEFAULT_ALPHA)


def _load_label_map(label_map: Union[str, Dict[str, int], None]) -> Dict[str, int]:
    """Accept a ``{GO: idx}`` dict or a path to a JSON file holding one."""
    if label_map is None:
        raise ValueError(
            "DeepGOPlusEnsemble requires a label_map ({'GO:0003674': 0, ...}) "
            "or a path to a JSON file containing one."
        )
    if isinstance(label_map, str):
        with open(label_map) as f:
            label_map = json.load(f)
    if isinstance(label_map, DictConfig):
        label_map = OmegaConf.to_container(label_map, resolve=True)
    return normalize_label2id(label_map)


class DeviceSafeFixedLabelSpace(GlobalFixedLabelSpace):
    """
    :class:`GlobalFixedLabelSpace` whose triple -> tensor scatter runs on the CPU.

    The inherited ``map_triples_to_tensor`` reads and writes one tensor element per
    triple *on the target device*. On MPS/CUDA every such access is a device sync, so
    a batch of 16 proteins x 6393 labels spends ~13 s there versus ~0.75 s when the
    scatter happens on the CPU and the finished ``[B, L]`` tensor is moved once. The
    result is bit-identical; only where the loop runs changes. Used by the preset
    builder and by the ``label_map=`` constructor argument.
    """

    def map_triples_to_tensor(self, triples, batch_ids, device):
        return super().map_triples_to_tensor(
            triples, batch_ids, torch.device("cpu")
        ).to(device)


# ==============================
# DI-style detailed config
# ==============================
@dataclass
class DeepGOPlusEnsembleConfig:
    """Full config: the two members are supplied directly (or as hydra specs)."""

    cnn_member: Any = None
    blast_member: Any = None
    label_map: Optional[Union[str, Dict[str, int]]] = None
    label_space: Optional[LabelSpacePolicy] = None
    alpha: Optional[float] = None
    aspect: Optional[str] = None
    apply_sigmoid: bool = False
    cnn_member_name: str = DEFAULT_CNN_MEMBER_NAME
    blast_member_name: str = DEFAULT_BLAST_MEMBER_NAME
    member_sources: Optional[Dict[str, str]] = None


# ==============================
# Beginner preset (flat config)
# ==============================
@dataclass
class DeepGOPlusEnsemblePresetConfig:
    """
    Flat config describing a trained CNN checkpoint plus a BLASTp source.

    Exactly one of ``blast_predictions_csv`` / ``blast_work_dir`` must be set.
    """

    cnn_checkpoint_dir: Optional[str] = None
    cnn_checkpoint_filename: str = "best_model.ckpt"
    label_map: Optional[Union[str, Dict[str, int]]] = None
    aspect: Optional[str] = None
    alpha: Optional[float] = None
    apply_sigmoid: bool = False
    use_probabilities: bool = True
    cnn_member_name: str = DEFAULT_CNN_MEMBER_NAME
    blast_member_name: str = DEFAULT_BLAST_MEMBER_NAME
    unknown_label_policy: str = "drop"

    # --- homology source A: precomputed predictions -------------------------
    blast_predictions_csv: Optional[str] = None
    blast_predictions_delimiter: Optional[str] = None

    # --- homology source B: live blastp ------------------------------------
    blast_work_dir: Optional[str] = None
    blast_scoring_scheme: str = "bitscore"
    blast_k: int = 500
    blast_evalue: float = 1e-3
    blast_coverage_threshold: Optional[float] = None
    blast_max_predictions: int = -1
    blast_exe: str = "blastp"
    blast_db_basename: str = "blast_db"

    @property
    def resolved_alpha(self) -> float:
        return resolve_default_alpha(self.aspect) if self.alpha is None else float(self.alpha)

    def validate(self) -> None:
        has_csv = bool(self.blast_predictions_csv)
        has_live = bool(self.blast_work_dir)
        if has_csv == has_live:
            raise ValueError(
                "DeepGOPlusEnsemblePresetConfig: set exactly one of "
                "'blast_predictions_csv' (precomputed CSV) or 'blast_work_dir' "
                f"(live blastp); got blast_predictions_csv={self.blast_predictions_csv!r}, "
                f"blast_work_dir={self.blast_work_dir!r}."
            )
        if not self.cnn_checkpoint_dir:
            raise ValueError(
                "DeepGOPlusEnsemblePresetConfig: 'cnn_checkpoint_dir' is required."
            )
        if not 0.0 <= self.resolved_alpha <= 1.0:
            raise ValueError(f"alpha must lie in [0, 1]; got {self.resolved_alpha}.")


def _build_blast_member(
    cfg: DeepGOPlusEnsemblePresetConfig, weight: float
) -> Tuple[EnsembleMember, str]:
    """Build the homology member and the ``member_sources`` entry describing it."""
    if cfg.blast_predictions_csv:
        member = FilePredictionEnsembleMember(
            name=cfg.blast_member_name,
            filepath=cfg.blast_predictions_csv,
            weight=weight,
            delimiter=cfg.blast_predictions_delimiter,
        )
        return member, cfg.blast_predictions_csv

    baseline = BlastBaseline(
        scoring_scheme=cfg.blast_scoring_scheme,
        k=cfg.blast_k,
        coverage_threshold=cfg.blast_coverage_threshold,
        evalue_threshold=cfg.blast_evalue,
        max_predictions=cfg.blast_max_predictions,
        blast_exe=cfg.blast_exe,
        work_dir=cfg.blast_work_dir,
        db_basename=cfg.blast_db_basename,
    )
    # Fail early and legibly if the database / train records were never built.
    baseline.ensure_train_records_loaded()
    member = BaselineEnsembleMember(
        name=cfg.blast_member_name,
        baseline=baseline,
        weight=weight,
    )
    return member, cfg.blast_work_dir


def build_deepgoplus_ensemble(
    cfg: DeepGOPlusEnsemblePresetConfig,
) -> "DeepGOPlusEnsemble":
    """Beginner-friendly builder: trained CNN checkpoint + BLASTp source → ensemble."""
    if isinstance(cfg, (dict, DictConfig)):
        payload = (
            OmegaConf.to_container(cfg, resolve=True)
            if isinstance(cfg, DictConfig)
            else dict(cfg)
        )
        cfg = DeepGOPlusEnsemblePresetConfig(**payload)
    cfg.validate()

    alpha = cfg.resolved_alpha
    label_map = _load_label_map(cfg.label_map)

    cnn_model = BaseModel.load_from_dir(
        cfg.cnn_checkpoint_dir,
        filename=cfg.cnn_checkpoint_filename,
    )
    cnn_member = NeuralEnsembleMember(
        name=cfg.cnn_member_name,
        model=cnn_model,
        id2label=label_map,
        weight=1.0 - alpha,
        use_probabilities=cfg.use_probabilities,
    )
    blast_member, blast_source = _build_blast_member(cfg, weight=alpha)

    model = DeepGOPlusEnsemble(
        members=[cnn_member, blast_member],
        label_space=DeviceSafeFixedLabelSpace(
            label_map, unknown_label_policy=cfg.unknown_label_policy
        ),
        alpha=alpha,
        aspect=cfg.aspect,
        apply_sigmoid=cfg.apply_sigmoid,
        cnn_member_name=cfg.cnn_member_name,
        blast_member_name=cfg.blast_member_name,
        member_sources={
            cfg.cnn_member_name: cfg.cnn_checkpoint_dir,
            cfg.blast_member_name: blast_source,
        },
    )
    model._preset_cache = cfg
    return model


# ==============================
# Model definition
# ==============================
@register_model("deepgoplus_ensemble")
class DeepGOPlusEnsemble(HubEnsembleModel):
    """
    ``S = alpha * S_blastp + (1 - alpha) * S_cnn`` over a fixed GO label space.

    Builds the alpha blend out of the stock ensemble parts: a
    :class:`WeightedSumCombiner` with ``normalize_weights=False`` driven by an
    :class:`AlphaWeightResolver`. Because nothing renormalises, a protein with no
    BLASTp hits falls back to ``(1 - alpha) * S_cnn`` on its own.

    Pass either ``label_space`` or ``label_map`` (a ``{GO: idx}`` dict or a path to
    a JSON file holding one); the latter is turned into a
    :class:`GlobalFixedLabelSpace`. With neither, the inherited batch-local
    fallback applies and :meth:`tune_alpha` is unavailable. A ``label_space`` you pass
    yourself is used as-is; prefer ``label_map`` (or the preset builder) on MPS/CUDA
    so the faster :class:`DeviceSafeFixedLabelSpace` is used.
    """

    def __init__(
        self,
        members: Sequence[EnsembleMember],
        *,
        label_space: Optional[LabelSpacePolicy] = None,
        label_map: Optional[Union[str, Dict[str, int]]] = None,
        alpha: Optional[float] = None,
        aspect: Optional[str] = None,
        combiner: Optional[EnsembleCombiner] = None,
        apply_sigmoid: bool = False,
        member_sources: Optional[Dict[str, str]] = None,
        cnn_member_name: str = DEFAULT_CNN_MEMBER_NAME,
        blast_member_name: str = DEFAULT_BLAST_MEMBER_NAME,
    ):
        members = [_instantiate_member(m) for m in members]
        if label_space is None and label_map is not None:
            label_space = DeviceSafeFixedLabelSpace(_load_label_map(label_map))
        if label_space is None:
            logger.warning(
                "DeepGOPlusEnsemble: no label_space/label_map given; falling back to a "
                "batch-local label space. tune_alpha() and cross-batch score "
                "concatenation both require a GlobalFixedLabelSpace."
            )
        self.cnn_member_name = cnn_member_name
        self.blast_member_name = blast_member_name
        self.aspect = aspect

        alpha_explicit = alpha is not None
        if alpha_explicit:
            alpha = float(alpha)
        else:
            # An incoming combiner may already carry the alpha (e.g. hydra's
            # ensemble_combiner=deepgoplus_alpha); adopt it so there is one
            # source of truth rather than two.
            alpha = self._alpha_from_combiner(combiner)
            if alpha is None:
                alpha = resolve_default_alpha(aspect)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must lie in [0, 1]; got {alpha}.")

        resolver = AlphaWeightResolver(self._alpha_map(alpha))
        combiner, resolver = self._prepare_combiner(combiner, resolver, alpha_explicit)

        super().__init__(
            members=list(members),
            label_space=label_space,
            combiner=combiner,
            apply_sigmoid=apply_sigmoid,
            member_sources=member_sources,
        )

        self._alpha = alpha
        self._weight_resolver = resolver
        self._preset_cache: Optional[DeepGOPlusEnsemblePresetConfig] = None
        self._sync_member_weights()

        names = [m.name for m in self.members]
        for required in (cnn_member_name, blast_member_name):
            if required not in names:
                logger.warning(
                    "DeepGOPlusEnsemble: no member named '%s' in %s; alpha will not "
                    "apply to it.",
                    required,
                    names,
                )

    # --------------------------
    # Combiner / weight plumbing
    # --------------------------
    def _alpha_map(self, alpha: float) -> Dict[str, float]:
        return {
            self.blast_member_name: alpha,
            self.cnn_member_name: 1.0 - alpha,
        }

    def _alpha_from_combiner(
        self, combiner: Optional[EnsembleCombiner]
    ) -> Optional[float]:
        """Read alpha off an incoming combiner's AlphaWeightResolver, if it has one."""
        resolver = getattr(combiner, "weight_resolver", None)
        if isinstance(resolver, AlphaWeightResolver):
            alpha = resolver.alpha_map.get(self.blast_member_name)
            if alpha is not None:
                return float(alpha)
        return None

    def _prepare_combiner(
        self,
        combiner: Optional[EnsembleCombiner],
        resolver: AlphaWeightResolver,
        alpha_explicit: bool,
    ) -> Tuple[EnsembleCombiner, AlphaWeightResolver]:
        """
        Honour an externally supplied combiner where possible.

        ``None`` builds the canonical DeepGOPlus combiner. A weighted combiner
        coming from hydra (e.g. ``ensemble_combiner=weighted_sum``) gets the alpha
        resolver injected so the existing ``conf/ensemble.yaml`` keeps working. If
        it already carries an :class:`AlphaWeightResolver`, an explicitly passed
        ``alpha`` wins and replaces it; otherwise that resolver is adopted as-is.
        Any other combiner is used verbatim and alpha is inert.

        Returns the combiner and the resolver that :attr:`alpha` must mutate.
        """
        if combiner is None:
            return (
                WeightedSumCombiner(
                    normalize_weights=False,
                    ignore_missing=False,
                    weight_resolver=resolver,
                ),
                resolver,
            )
        if isinstance(combiner, _BaseWeightedCombiner):
            existing = combiner.weight_resolver
            if isinstance(existing, AlphaWeightResolver) and not alpha_explicit:
                resolver = existing          # adopt the config's alpha
            else:
                if isinstance(existing, AlphaWeightResolver):
                    logger.info(
                        "DeepGOPlusEnsemble: explicit alpha overrides the combiner's "
                        "alpha_map %s.",
                        existing.alpha_map,
                    )
                elif existing is not None:
                    logger.warning(
                        "DeepGOPlusEnsemble: replacing the combiner's %s with an "
                        "AlphaWeightResolver so alpha applies.",
                        type(existing).__name__,
                    )
                combiner.weight_resolver = resolver
            combiner.normalize_weights = False
            return combiner, resolver
        logger.warning(
            "DeepGOPlusEnsemble: combiner %s is not weight-resolver aware; alpha is "
            "ignored and the combiner's own logic applies.",
            type(combiner).__name__,
        )
        return combiner, resolver

    def _sync_member_weights(self) -> None:
        """Keep base member weights in step with alpha (used when no resolver runs)."""
        alpha_map = self._alpha_map(self._alpha)
        for member in self.members:
            if member.name in alpha_map:
                member.weight = float(alpha_map[member.name])

    @property
    def alpha(self) -> float:
        """Weight of the BLASTp member; the CNN gets ``1 - alpha``."""
        return self._alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"alpha must lie in [0, 1]; got {value}.")
        self._alpha = value
        self._weight_resolver.alpha_map = self._alpha_map(value)
        self._sync_member_weights()

    def _member_index(self, name: str) -> int:
        names = [m.name for m in self.members]
        try:
            return names.index(name)
        except ValueError:
            raise ValueError(
                f"DeepGOPlusEnsemble: no member named '{name}' in {names}."
            ) from None

    # --------------------------
    # Alpha tuning
    # --------------------------
    def tune_alpha(
        self,
        dataloader,
        *,
        grid: Optional[Sequence[float]] = None,
        tau_step: float = 0.01,
        device=None,
    ) -> Tuple[float, float, pd.DataFrame]:
        """
        Grid-search alpha against protein-centric Fmax, as DeepGOPlus does.

        Collects each member's ``[N, L]`` scores once (via the inherited
        :meth:`~profuse.models.ensemble.base.EnsembleModel.collect_scores_`),
        then sweeps ``alpha`` re-using the CAFA confusion counts from
        :class:`~profuse.evaluation.metrics_calculator.MetricsCalculator` rather
        than reimplementing Fmax.

        Sets :attr:`alpha` to the winner and returns
        ``(best_alpha, best_fmax, history)``.

        .. warning::
           The optimum is only as good as the validation split. A *random* hold-out
           from the training set has close homologs in the BLAST database, which
           makes BLASTp look stronger than it will on a temporal / low-identity test
           set, so alpha tends to be pushed towards 1. On CAFA3 MFO with a prior as
           the second member, a random 10% val split selected ``alpha=1.0`` and did
           worse on test than the default. Tune on a split whose similarity to the
           database resembles the test set (e.g. ``profuse create-split
           sequence_similarity``) and check the ``history`` curve, not just the argmax.
        """
        if not isinstance(self.label_space, GlobalFixedLabelSpace):
            raise ValueError(
                "tune_alpha requires a GlobalFixedLabelSpace: scores from different "
                f"batches are not column-aligned under {type(self.label_space).__name__}."
            )

        grid = np.arange(0.0, 1.0 + 1e-9, 0.01) if grid is None else np.asarray(
            list(grid), dtype=float
        )
        if grid.size == 0:
            raise ValueError("tune_alpha: 'grid' is empty.")

        member_scores, labels = self.collect_scores_(dataloader, device=device)
        cnn = member_scores[self._member_index(self.cnn_member_name)].numpy()
        blast = member_scores[self._member_index(self.blast_member_name)].numpy()
        ground_truth = labels.numpy().astype(bool)
        num_ground_truth = ground_truth.sum(axis=1)
        n_proteins = ground_truth.shape[0]
        taus = np.arange(tau_step, 1.0, tau_step)

        rows = []
        for alpha in grid:
            combined = alpha * blast + (1.0 - alpha) * cnn
            rows.append(
                {
                    "alpha": float(alpha),
                    "fmax": self._fmax(
                        combined, ground_truth, num_ground_truth, n_proteins, taus
                    ),
                }
            )

        history = pd.DataFrame(rows)
        best = history.loc[history["fmax"].idxmax()]
        best_alpha, best_fmax = float(best["alpha"]), float(best["fmax"])
        logger.info(
            "tune_alpha: best alpha=%.2f (Fmax=%.4f) over %d candidates.",
            best_alpha,
            best_fmax,
            len(history),
        )
        self.alpha = best_alpha
        return best_alpha, best_fmax, history

    @staticmethod
    def _fmax(
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        num_ground_truth: np.ndarray,
        n_proteins: int,
        taus: np.ndarray,
    ) -> float:
        """CAFA protein-centric Fmax, built on MetricsCalculator's confusion counts."""
        best = 0.0
        for tau in taus:
            n, _tp, _fp, _fn, pr_sum, rc_sum = MetricsCalculator._confusion_for_tau(
                tau, ground_truth, predictions, num_ground_truth
            )
            if n == 0 or n_proteins == 0:
                continue
            precision = pr_sum / n
            recall = rc_sum / n_proteins
            f = float(
                MetricsCalculator._compute_f(
                    np.array([precision]), np.array([recall])
                )[0]
            )
            best = max(best, f)
        return best

    # --------------------------
    # Builders
    # --------------------------
    @classmethod
    def from_config(cls, cfg: DeepGOPlusEnsembleConfig) -> "DeepGOPlusEnsemble":
        if isinstance(cfg, (dict, DictConfig)):
            payload = (
                OmegaConf.to_container(cfg, resolve=True)
                if isinstance(cfg, DictConfig)
                else dict(cfg)
            )
            cfg = DeepGOPlusEnsembleConfig(**payload)

        label_space = cfg.label_space
        if label_space is None:
            label_space = DeviceSafeFixedLabelSpace(_load_label_map(cfg.label_map))

        return cls(
            members=[cfg.cnn_member, cfg.blast_member],
            label_space=label_space,
            alpha=cfg.alpha,
            aspect=cfg.aspect,
            apply_sigmoid=cfg.apply_sigmoid,
            cnn_member_name=cfg.cnn_member_name,
            blast_member_name=cfg.blast_member_name,
            member_sources=cfg.member_sources,
        )

    # --------------------------
    # Serialization
    # --------------------------
    def to_config_dict(self) -> Dict[str, Any]:
        base = {
            "model_key": getattr(self, "model_key", "deepgoplus_ensemble"),
            "schema_version": 1,
            "alpha": self.alpha,
            "aspect": self.aspect,
            "apply_sigmoid": self.apply_sigmoid,
            "cnn_member_name": self.cnn_member_name,
            "blast_member_name": self.blast_member_name,
        }
        if self._preset_cache is not None:
            # Rebuild from the preset: the CNN member is a Lightning checkpoint
            # loaded through BaseModel.load_from_dir, which the parent's
            # MODEL_REGISTRY/from_pretrained member loader cannot reproduce.
            preset = asdict(self._preset_cache)
            preset["alpha"] = self.alpha
            base.update({"kind": "preset", "preset": preset})
            return base

        base.update(super().to_config_dict())
        base["model_key"] = getattr(self, "model_key", "deepgoplus_ensemble")
        base["kind"] = "members"
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "DeepGOPlusEnsemble":
        if isinstance(cfg, DictConfig):
            cfg = OmegaConf.to_container(cfg, resolve=True)
        if cfg.get("kind") == "preset":
            model = build_deepgoplus_ensemble(
                DeepGOPlusEnsemblePresetConfig(**cfg["preset"])
            )
            if cfg.get("alpha") is not None:
                model.alpha = float(cfg["alpha"])
            return model

        model = super().from_config_dict(cfg)
        if cfg.get("alpha") is not None:
            model.alpha = float(cfg["alpha"])
        return model


def _instantiate_member(member: Any) -> EnsembleMember:
    """Accept an ``EnsembleMember``, or a hydra/dict/dataclass spec for one."""
    if isinstance(member, EnsembleMember):
        return member
    if isinstance(member, (DictConfig, dict)) or is_dataclass(member):
        return instantiate(member)
    raise TypeError(
        f"DeepGOPlusEnsemble: unsupported member spec of type {type(member)!r}."
    )
