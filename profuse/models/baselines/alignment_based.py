from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List, Dict, Optional, Any, Literal, Tuple
from profuse.data.dataset import ProteinDataset
from profuse.models.baselines.base import Baseline
from profuse.models.hub import ProfuseHubArtifactMixin
import os
class AlignmentBasedBaseline(Baseline, ProfuseHubArtifactMixin):
    """
    Abstract base class for alignment-based baseline function predictors.

    This class provides common functionality for BLAST, DIAMOND, MMSeqs2, etc.
    Subclasses need to implement the specific alignment tool integration.
    """

    def __init__(
        self,
        max_predictions: int = 100,
        scoring_scheme: Literal[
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
        ] = "best_hit",
        k: int = 5,
        coverage_threshold: float = 0.5,
        evalue_threshold: float = 1e-5,
        work_dir: str = "./models/baselines/alignment_based",
        db_basename: str = "database",
    ):
        """
        Initialize alignment-based baseline.
        Args:
            max_predictions: Maximum number of predictions to return
            scoring_scheme: Method for scoring and combining hits
                - Legacy schemes:
                  - "best_hit": Only use GO terms from the top hit
                - Paper schemes (from academic.oup.com/bib/article/25/4/bbae349/7717955):
                  - "s1_bitscore": S₁(q) = Σ bitscore_k(q) / Σ bitscore_k
                  - "s2_bitscore_identity": S₂(q) = Σ bitscore_k(q)·ID_k(q) / Σ bitscore_k·ID_k
                  - "s3_query_norm_identity": S₃(q) = Σ qID_k(q) / Σ qID_k
                  - "s4_template_norm_identity": S₄(q) = Σ tID_k(q) / Σ tID_k
                  - "s5_aligned_norm_identity": S₅(q) = Σ aID_k(q) / Σ aID_k
                  - "s6_max_norm_identity": S₆(q) = Σ ID_k(q) / Σ ID_k
                  - "s7_template_frequency": S₇(q) = K(q)/K
                  - "s8_max_query_norm_identity": S₈(q) = max_k(qID_k(q))
                  - "s9_max_template_norm_identity": S₉(q) = max_k(tID_k(q))
                  - "s10_max_aligned_norm_identity": S₁₀(q) = max_k(aID_k(q))
                  - "s11_max_identity": S₁₁(q) = max_k(ID_k(q))
            k: Number of top hits to consider from alignment search
            coverage_threshold: Minimum query coverage for hits
            evalue_threshold: Maximum e-value for hits
        """
        self.max_predictions = max_predictions
        self.scoring_scheme = scoring_scheme
        self.k = k
        self.coverage_threshold = coverage_threshold
        self.evalue_threshold = evalue_threshold
        self.train_records = None
        """
        Initialize alignment-based baseline.

        Args:
            aspect: GO aspect to predict ("MFO", "BPO", or "CCO")
            max_predictions: Maximum number of predictions to return
            scoring_scheme: Method for scoring and combining hits
            k: Number of top hits to consider from alignment search
            coverage_threshold: Minimum query coverage for hits
            evalue_threshold: Maximum e-value for hits
        """
        self.max_predictions = max_predictions
        self.scoring_scheme = scoring_scheme
        self.k = k
        self.coverage_threshold = coverage_threshold
        self.evalue_threshold = evalue_threshold
        self.train_records = None

        # Hub / artifact state (shared for all alignment baselines)
        self._work_dir = os.path.abspath(work_dir)
        os.makedirs(self._work_dir, exist_ok=True)
        self.db_path = os.path.join(self._work_dir, db_basename)

    @property
    def work_dir(self) -> str:
        return self._work_dir

    def artifact_dir(self) -> str:
        return self._work_dir

    def restore_artifact(self, root: str) -> None:
        self._work_dir = os.path.abspath(root)
        # keep same db basename if subclass changed it at init
        base = os.path.basename(self.db_path) if hasattr(self, "db_path") else "database"
        self.db_path = os.path.join(self._work_dir, base)

    def _extra_config(self) -> Dict[str, Any]:
        """
        Subclasses override to inject tool-specific fields
        (e.g., executable path, sensitivity, output_format).
        """
        return {}

    def to_config_dict(self) -> Dict[str, Any]:
        base = dict(
            max_predictions=self.max_predictions,
            scoring_scheme=self.scoring_scheme,
            k=self.k,
            coverage_threshold=self.coverage_threshold,
            evalue_threshold=self.evalue_threshold,
            work_dir=self._work_dir,
            db_basename=os.path.basename(self.db_path),
        )
        base.update(self._extra_config())
        return base

    @classmethod
    def from_config_dict(cls, cfg: Dict[str, Any]) -> "AlignmentBasedBaseline":
        # Note: concrete subclasses should override this to pass all params
        return cls(**cfg)

    @abstractmethod
    def _build_database(self, train_data: ProteinDataset) -> None:
        """
        Build alignment database from training data.
        Each tool (BLAST, DIAMOND, MMSeqs2) implements this differently.

        Args:
            train_data: ProteinDataset containing training proteins and their annotations
        """
        pass

    @abstractmethod
    def _run_alignment_search(self, query_seq: str, query_id: str) -> List[Dict[str, Any]]:
        """
        Run alignment search against the database.
        Each tool implements this differently.

        Args:
            query_seq: Query protein sequence
            query_id: Query protein ID (to exclude self-hits)

        Returns:
            List of (hit_id, score) tuples sorted by score (descending)
        """
        pass

    def train(self, train_data: ProteinDataset) -> None:
        """
        Prepare alignment-based baseline model from training data.

        Args:
            train_data: Dataset containing training proteins and their annotations
        """
        self.train_records = train_data.records
        self._build_database(train_data)

    def predict(self, protein_id: str) -> List[str]:
        """
        Predict GO terms using alignment for the single aspect this baseline was trained on.

        Args:
            protein_id: ID of the protein to predict for

        Returns:
            List of predicted GO terms for the single aspect this baseline was trained on
        """
        if self.train_records is None:
            raise ValueError("Model not trained yet. Call train() first.")

        if protein_id not in self.train_records:
            return []  # No prediction for unknown proteins

        query_seq = self.train_records[protein_id].sequence

        # Run alignment search
        hits = self._run_alignment_search(query_seq, protein_id)

        # Transfer GO terms based on scoring scheme
        return self.transfer_go_terms(hits)

    def _score_alignment_hits(self, hits: List[Dict[str, Any]]) -> List[str]:
        """
        Score alignment hits and return ranked GO terms for the single aspect.

        Args:
            hits: List of alignment hits

        Returns:
            List of GO terms ranked by score
        """
        term_scores = defaultdict(float)

        # Handle max-based schemes (S8-S11) differently - select best hit by score first
        if (
            self.scoring_scheme == "s8_max_query_norm_identity"
            or self.scoring_scheme == "s9_max_target_norm_identity"
            or self.scoring_scheme == "s10_max_alignment_norm_identity"
            or self.scoring_scheme == "s11_max_identity"
        ):

            # Find the hit with maximum score for each GO term
            term_max_scores = defaultdict(float)
            term_hits = defaultdict(list)

            for hit in hits:
                target_id = hit["sseqid"]
                hit_score = self._calculate_hit_score(hit)

                if target_id in self.train_records:
                    target_record = self.train_records[target_id]
                    go_terms = target_record.get_go_terms()

                    for go_term in go_terms:
                        term_hits[go_term].append((hit_score, hit))

            # For each term, take the maximum score across all hits containing it
            for go_term, hit_list in term_hits.items():
                max_score = max(score for score, _ in hit_list)
                term_scores[go_term] = max_score

        # Handle frequency-based scheme (S7) - count templates with term
        elif self.scoring_scheme == "s7_template_frequency":
            total_templates = len(hits)
            term_template_counts = defaultdict(int)

            for hit in hits:
                target_id = hit["sseqid"]
                if target_id in self.train_records:
                    target_record = self.train_records[target_id]
                    go_terms = target_record.get_go_terms()

                    for go_term in go_terms:
                        term_template_counts[go_term] += 1

            # S₇(q) = K(q)/K - frequency of templates with term
            for go_term, count in term_template_counts.items():
                term_scores[go_term] = count / total_templates if total_templates > 0 else 0

        # Handle sum-based schemes (S1-S6, legacy schemes)
        else:
            # For sum-based schemes, we need to normalize by the sum of weights
            if self.scoring_scheme in [
                "s1_bitscore",
                "s2_bitscore_identity",
                "s3_evalue_identity",
                "s4_bitscore_coverage",
                "s5_evalue_coverage",
                "s6_bitscore_identity_coverage",
            ]:

                # First pass: calculate term numerators and total denominators
                term_numerators = defaultdict(float)
                total_denominator = 0.0

                for hit in hits:
                    target_id = hit["sseqid"]
                    hit_score = self._calculate_hit_score(hit)
                    total_denominator += hit_score

                    if target_id in self.train_records:
                        target_record = self.train_records[target_id]
                        go_terms = target_record.get_go_terms()

                        for go_term in go_terms:
                            term_numerators[go_term] += hit_score

                # Second pass: normalize by total denominator
                for go_term, numerator in term_numerators.items():
                    term_scores[go_term] = (
                        numerator / total_denominator if total_denominator > 0 else 0
                    )

            else:
                # Legacy schemes (best_hit) - simple accumulation
                for hit in hits:
                    target_id = hit["sseqid"]
                    hit_score = self._calculate_hit_score(hit)

                    if target_id in self.train_records:
                        target_record = self.train_records[target_id]
                        go_terms = target_record.get_go_terms()

                        for go_term in go_terms:
                            term_scores[go_term] += hit_score

        # Sort by score and return terms
        sorted_terms = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)
        return [term for term, score in sorted_terms]

    def _calculate_hit_score(self, hit: Dict[str, Any]) -> float:
        """
        Calculate a score for an alignment hit based on scoring scheme.

        Args:
            hit: Alignment hit with keys like evalue, bitscore, qcovs, pident, qlen, slen, length

        Returns:
            Numerical score for the hit
        """
        # Legacy schemes
        if self.scoring_scheme == "best_hit":
            return 1.0  # All hits get equal weight
        elif self.scoring_scheme == "s1_bitscore":
            # S₁(q) = Σ bitscore_k(q) - sum of bitscores
            return float(hit.get("bitscore", 1))

        # Identity-based schemes - need to compute normalized identities
        pident = float(hit.get("pident", 0)) / 100.0  # Convert percentage to fraction
        qlen = float(hit.get("qlen", 1))  # Query length
        slen = float(hit.get("slen", 1))  # Subject/template length
        length = float(hit.get("length", 1))  # Alignment length (aligned residues)
        bitscore = float(hit.get("bitscore", 1))

        if self.scoring_scheme == "s2_bitscore_identity":
            # S₂(q) = Σ bitscore_k(q)·ID_k(q) / Σ bitscore_k·ID_k
            return bitscore * pident
        elif self.scoring_scheme == "s3_evalue_identity":
            # S₃(q) = Σ evalue_k(q)·ID_k(q) / Σ evalue_k·ID_k
            evalue = float(hit.get("evalue", 1e-10))
            return (1.0 / (evalue + 1e-10)) * pident
        elif self.scoring_scheme == "s4_bitscore_coverage":
            # S₄(q) = Σ bitscore_k(q)·cov_k(q) / Σ bitscore_k·cov_k
            coverage = float(hit.get("qcovs", 0)) / 100.0  # Query coverage as fraction
            return bitscore * coverage
        elif self.scoring_scheme == "s5_evalue_coverage":
            # S₅(q) = Σ evalue_k(q)·cov_k(q) / Σ evalue_k·cov_k
            evalue = float(hit.get("evalue", 1e-10))
            coverage = float(hit.get("qcovs", 0)) / 100.0
            return (1.0 / (evalue + 1e-10)) * coverage
        elif self.scoring_scheme == "s6_bitscore_identity_coverage":
            # S₆(q) = Σ bitscore_k(q)·ID_k(q)·cov_k(q) / Σ bitscore_k·ID_k·cov_k
            coverage = float(hit.get("qcovs", 0)) / 100.0
            return bitscore * pident * coverage
        elif self.scoring_scheme == "s7_template_frequency":
            # S₇(q) = Frequency-based scoring (binary presence/absence)
            return 1.0  # Each hit contributes equally
        elif self.scoring_scheme == "s8_max_query_norm_identity":
            # S₈(q) = max_k(qID_k(q)) - max query-normalized identity
            return pident * length / qlen
        elif self.scoring_scheme == "s9_max_target_norm_identity":
            # S₉(q) = max_k(tID_k(q)) - max template-normalized identity
            return pident * length / slen
        elif self.scoring_scheme == "s10_max_alignment_norm_identity":
            # S₁₀(q) = max_k(aID_k(q)) - max aligned-residues normalized identity
            return pident
        elif self.scoring_scheme == "s11_max_identity":
            # S₁₁(q) = max_k(ID_k(q)) - max raw identity
            return pident
        else:
            return 1.0

    def transfer_go_terms(self, hits: List[Dict[str, Any]]) -> List[str]:
        """
        Transfer GO terms from alignment hits using the scoring scheme.
        Works with the single aspect this baseline was trained on.

        Args:
            hits: List of alignment hits with keys: qseqid, sseqid, evalue, bitscore, qcovs, pident, qlen, slen, length

        Returns:
            List of predicted GO terms for the single aspect this baseline was trained on
        """
        if not hits:
            return []

        # For best_hit scoring, only consider the first hit (highest alignment score)
        if self.scoring_scheme == "best_hit":
            hits_to_process = hits[:1]
        else:
            # For all other schemes (sum-based S1-S6, frequency S7, max-based S8-S11),
            # we need to process all hits to perform proper aggregation
            hits_to_process = hits

        # Score alignment hits and get top predictions for the single aspect
        scored_terms = self._score_alignment_hits(hits_to_process)

        # Return top predictions based on max_predictions
        return scored_terms[: self.max_predictions]

    def predict_with_scores(self, protein_id: str) -> List[Tuple[str, float]]:
        """
        Predict GO terms with their scores for a protein.

        Args:
            protein_id: The protein ID to predict for

        Returns:
            List of (GO_term, score) tuples ranked by score
        """
        if self.train_records is None:
            raise ValueError("Model not trained yet. Call train() first.")

        if protein_id not in self.train_records:
            return []  # No prediction for unknown proteins

        query_seq = self.train_records[protein_id].sequence

        # Run alignment search
        hits = self._run_alignment_search(query_seq, protein_id)

        # Get scored terms with actual scores
        return self._score_alignment_hits_with_scores(hits)

    def _score_alignment_hits_with_scores(self, hits: List[Dict[str, Any]]) -> List[Tuple[str, float]]:
        """
        Score alignment hits and return ranked GO terms with their scores.

        Args:
            hits: List of alignment hits

        Returns:
            List of (GO_term, score) tuples ranked by score
        """
        term_scores = defaultdict(float)

        # Handle max-based schemes (S8-S11) differently - select best hit by score first
        if (
            self.scoring_scheme == "s8_max_query_norm_identity"
            or self.scoring_scheme == "s9_max_target_norm_identity"
            or self.scoring_scheme == "s10_max_alignment_norm_identity"
            or self.scoring_scheme == "s11_max_identity"
        ):

            # Find the hit with maximum score for each GO term
            term_max_scores = defaultdict(float)
            term_hits = defaultdict(list)

            for hit in hits:
                target_id = hit["sseqid"]
                hit_score = self._calculate_hit_score(hit)

                if target_id in self.train_records:
                    target_record = self.train_records[target_id]
                    go_terms = target_record.get_go_terms()

                    for go_term in go_terms:
                        term_hits[go_term].append((hit_score, hit))

            # For each term, take the maximum score across all hits containing it
            for go_term, hit_list in term_hits.items():
                max_score = max(score for score, _ in hit_list)
                term_scores[go_term] = max_score

        # Handle frequency-based scheme (S7) - count templates with term
        elif self.scoring_scheme == "s7_template_frequency":
            total_templates = len(hits)
            term_template_counts = defaultdict(int)

            for hit in hits:
                target_id = hit["sseqid"]
                if target_id in self.train_records:
                    target_record = self.train_records[target_id]
                    go_terms = target_record.get_go_terms()

                    for go_term in go_terms:
                        term_template_counts[go_term] += 1

            # S₇(q) = K(q)/K - frequency of templates with term
            for go_term, count in term_template_counts.items():
                term_scores[go_term] = count / total_templates if total_templates > 0 else 0

        # Handle sum-based schemes (S1-S6, legacy schemes)
        else:
            # For sum-based schemes, we need to normalize by the sum of weights
            if self.scoring_scheme in [
                "s1_bitscore",
                "s2_bitscore_identity",
                "s3_evalue_identity",
                "s4_bitscore_coverage",
                "s5_evalue_coverage",
                "s6_bitscore_identity_coverage",
            ]:

                # First pass: calculate term numerators and total denominators
                term_numerators = defaultdict(float)
                total_denominator = 0.0

                for hit in hits:
                    target_id = hit["sseqid"]
                    hit_score = self._calculate_hit_score(hit)
                    total_denominator += hit_score

                    if target_id in self.train_records:
                        target_record = self.train_records[target_id]
                        go_terms = target_record.get_go_terms()

                        for go_term in go_terms:
                            term_numerators[go_term] += hit_score

                # Second pass: normalize by total denominator
                for go_term, numerator in term_numerators.items():
                    term_scores[go_term] = (
                        numerator / total_denominator if total_denominator > 0 else 0
                    )

            else:
                # Legacy schemes (best_hit) - simple accumulation
                for hit in hits:
                    target_id = hit["sseqid"]
                    hit_score = self._calculate_hit_score(hit)

                    if target_id in self.train_records:
                        target_record = self.train_records[target_id]
                        go_terms = target_record.get_go_terms()

                        for go_term in go_terms:
                            term_scores[go_term] += hit_score

        # Sort by score (descending) and return top predictions with scores
        scored_terms = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)
        return scored_terms[: self.max_predictions]
