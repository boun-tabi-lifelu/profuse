# profuse/models/baselines/factory.py

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Dict, Any

from profuse.models.baselines.base import Baseline
from profuse.models.baselines.naive import NaiveBaseline
from profuse.models.baselines.blast import BlastBaseline
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.baselines.mmseqs2 import MMSeqs2Baseline


BaselineType = Literal["naive", "blast", "diamond", "mmseqs2"]

ScoringScheme = Literal[
    "best_hit",
    "s1_bitscore",
    "s2_bitscore_identity",
    "s3_query_norm_identity",
    "s4_template_norm_identity",
    "s5_aligned_norm_identity",
    "s6_max_norm_identity",
    "s7_template_frequency",
    "s8_max_query_norm_identity",
    "s9_max_template_norm_identity",
    "s10_max_aligned_norm_identity",
    "s11_max_identity",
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

    # Artifacts / paths for alignment-based baselines
    work_dir: str = "./models/baselines/alignment_based"
    db_basename: str = "database"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def create_baseline(cfg: BaselineConfig) -> Baseline:
    """
    Factory that builds the correct baseline model from a BaselineConfig.

    Returns:
        An instance of NaiveBaseline / BlastBaseline / DiamondBaseline / MMSeqs2Baseline
    """
    if cfg.baseline_type == "naive":
        # Assume NaiveBaseline only needs max_predictions (or nothing)
        return NaiveBaseline(max_predictions=cfg.max_predictions)

    if cfg.baseline_type == "blast":
        return BlastBaseline(
            max_predictions=cfg.max_predictions,
            scoring_scheme=cfg.scoring_scheme,
            k=cfg.k,
            coverage_threshold=cfg.coverage_threshold,
            evalue_threshold=cfg.e_value,
            blast_exe=cfg.blast_exe,
            work_dir=cfg.work_dir,
            db_basename=cfg.db_basename,
        )

    if cfg.baseline_type == "diamond":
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

    if cfg.baseline_type == "mmseqs2":
        return MMSeqs2Baseline(
            max_predictions=cfg.max_predictions,
            scoring_scheme=cfg.scoring_scheme,
            k=cfg.k,
            coverage_threshold=cfg.coverage_threshold,
            evalue_threshold=cfg.e_value,
            sensitivity=cfg.sensitivity,
            mmseqs_exe=cfg.mmseqs_exe,
            work_dir=cfg.work_dir,
            db_basename=cfg.db_basename,
        )

    raise ValueError(f"Unknown baseline_type: {cfg.baseline_type}")
