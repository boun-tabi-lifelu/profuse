# profuse/models/baselines/factory.py

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Dict, Any, Optional

from profuse.models.baselines.alignment_based import AlignmentBasedBaseline
from profuse.models.baselines.base import Baseline
from profuse.models.baselines.naive import NaiveBaseline
from profuse.models.baselines.blast import BlastBaseline
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.foldseek import FoldseekBaseline
from profuse.models.baselines.label_diffusion import LabelDiffusionBaseline
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline


BaselineType = Literal["naive", "blast", "diamond", "mmseqs2", "foldseek", "label_diffusion"]
AlignerType = Literal["blast", "diamond", "mmseqs2", "foldseek"]

ScoringScheme = Literal[
    "best_hit",
    "bitscore",
    "bitscore_identity",
    "query_norm_identity",
    "template_norm_identity",
    "aligned_norm_identity",
    "identity",
    "template_frequency",
    "max_query_norm_identity",
    "max_template_norm_identity",
    "max_aligned_norm_identity",
    "max_identity",
    "tm_score",
    "max_tm_score",
]


@dataclass
class BaselineConfig:
    """
    Default config for alignment-like baselines.
    """

    # What to build
    baseline_type: BaselineType = "blast"

    # Generic scoring & filtering
    scoring_scheme: ScoringScheme = "best_hit"
    k: int = 5
    max_predictions: int = 100
    e_value: float = 1e-3
    coverage_threshold: float = 0.5

    # Tool-specific knobs
    sensitivity: str = "sensitive"          # Only used by diamond/mmseqs2
    blast_exe: str = "blastp"
    diamond_exe: str = "diamond"
    mmseqs_exe: str = "mmseqs"
    foldseek_exe: str = "foldseek"
    foldseek_sensitivity: float = 9.5
    foldseek_outfmt: str = (
        "query,target,evalue,bits,qcov,pident,qlen,tlen,alnlen,alntmscore,qtmscore"
    )
    db_input_dir: Optional[str] = None
    query_input_dir: Optional[str] = None
    structure_suffix: str = ".pdb"
    similarity_metric: Literal["pident", "tm_score"] = "pident"
    foldseek_use_gpu: Optional[bool] = None

    # Label diffusion (baseline_type="label_diffusion"); the aligner is built
    # from the tool-specific knobs above.
    aligner: AlignerType = "diamond"
    diffusion_lambda: float = 1.0
    identity_cutoff: float = 0.1
    prior_predictions: Optional[str] = None
    prior_label_map: Optional[str] = None
    min_score: float = 0.0

    # Artifacts / paths for alignment-based baselines
    work_dir: str = "./models/baselines/alignment_based"
    db_basename: str = "database"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _create_aligner(cfg: BaselineConfig, baseline_type: str) -> AlignmentBasedBaseline:
    """BLAST / DIAMOND / MMseqs2 / Foldseek baseline built from ``cfg``."""
    if baseline_type == "blast":
        return BlastBaseline(
            scoring_scheme=cfg.scoring_scheme,
            k=cfg.k,
            coverage_threshold=cfg.coverage_threshold,
            evalue_threshold=cfg.e_value,
            blast_exe=cfg.blast_exe,
            work_dir=cfg.work_dir,
            db_basename=cfg.db_basename,
        )

    if baseline_type == "diamond":
        return DiamondBaseline(
            max_predictions=cfg.max_predictions,
            scoring_scheme=cfg.scoring_scheme,
            k=cfg.k,
            coverage_threshold=cfg.coverage_threshold,
            evalue_threshold=cfg.e_value,
            sensitivity=cfg.sensitivity,
            diamond_exe=cfg.diamond_exe,
            work_dir=cfg.work_dir,
            db_basename=cfg.db_basename,
        )

    if baseline_type == "mmseqs2":
        return MMSeqs2Baseline(
            scoring_scheme=cfg.scoring_scheme,
            k=cfg.k,
            coverage_threshold=cfg.coverage_threshold,
            evalue_threshold=cfg.e_value,
            sensitivity=cfg.sensitivity,
            mmseqs_exe=cfg.mmseqs_exe,
            work_dir=cfg.work_dir,
            db_basename=cfg.db_basename,
        )

    if baseline_type == "foldseek":
        return FoldseekBaseline(
            max_predictions=cfg.max_predictions,
            scoring_scheme=cfg.scoring_scheme,
            k=cfg.k,
            coverage_threshold=cfg.coverage_threshold,
            evalue_threshold=cfg.e_value,
            sensitivity=cfg.foldseek_sensitivity,
            foldseek_exe=cfg.foldseek_exe,
            outfmt=cfg.foldseek_outfmt,
            work_dir=cfg.work_dir,
            db_basename=cfg.db_basename,
            db_input_dir=cfg.db_input_dir,
            query_input_dir=cfg.query_input_dir,
            structure_suffix=cfg.structure_suffix,
            similarity_metric=cfg.similarity_metric,
            use_gpu=cfg.foldseek_use_gpu,
        )

    raise ValueError(f"Unknown aligner: {baseline_type}")


def create_baseline(cfg: BaselineConfig) -> Baseline:
    """
    Factory that builds the correct baseline model from a BaselineConfig.

    Returns:
        An instance of NaiveBaseline / BlastBaseline / DiamondBaseline /
        MMSeqs2Baseline / FoldseekBaseline / LabelDiffusionBaseline
    """
    if cfg.baseline_type == "naive":
        # Assume NaiveBaseline only needs max_predictions (or nothing)
        return NaiveBaseline(max_predictions=cfg.max_predictions)

    if cfg.baseline_type == "label_diffusion":
        return LabelDiffusionBaseline(
            aligner=_create_aligner(cfg, cfg.aligner),
            lamda=cfg.diffusion_lambda,
            identity_cutoff=cfg.identity_cutoff,
            prior_predictions=cfg.prior_predictions,
            prior_label_map=cfg.prior_label_map,
            min_score=cfg.min_score,
        )

    if cfg.baseline_type in ("blast", "diamond", "mmseqs2", "foldseek"):
        return _create_aligner(cfg, cfg.baseline_type)

    raise ValueError(f"Unknown baseline_type: {cfg.baseline_type}")
