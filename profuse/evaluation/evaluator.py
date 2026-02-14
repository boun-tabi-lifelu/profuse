# profuse/evaluation/evaluator.py

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import logging
import numpy as np
from dataclasses import field
from profuse.data.goontology import GOOntology, OntologyAspect  # GOATOOLS-backed
from profuse.evaluation.metrics_calculator import MetricsCalculator
from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.evaluation.schema import Prediction, GroundTruth
from profuse.evaluation.plotting import generate_all_plots

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_EXCLUDE_GENERIC = {
    "BPO": {"GO:0008150"},              # biological_process root
    "MFO": {"GO:0003674"},              # molecular_function root
    "CCO": {"GO:0005575"},              # cellular component root
}


class Evaluator:
    
    @staticmethod
    def _prescan_prediction_files(pred_files: List[Path]) -> set:
        """
        Quickly scan all prediction files to extract unique protein IDs.
        This enables filtering ground truth to only proteins with predictions,
        dramatically reducing memory usage for sparse predictions.
        
        Args:
            pred_files: List of prediction file paths to scan
            
        Returns:
            Set of unique protein IDs found across all prediction files
        """
        protein_ids = set()
        
        for pred_file in pred_files:
            with pred_file.open("r", encoding="utf-8") as f:
                for line in f:
                    # Support both comma and whitespace-separated formats
                    if ',' in line:
                        parts = line.strip().split(',')
                    else:
                        parts = line.strip().split()
                    if len(parts) >= 3:
                        protein_ids.add(parts[0])  # First column is protein ID
        
        return protein_ids
    
    def __init__(
        self,
        obo_file: Union[str, Path],
        predictions: Union[str, Path, Sequence[Union[str, Path]]],
        ground_truth: Union[str, Path] = None,
        ia_file: Optional[Union[str, Path]] = None,
        valid_rel: Sequence[str] = ("is_a", "part_of"),
        allow_orphans: bool = True,
        max_terms: Optional[int] = None,
        propagate_mode: Optional[str] = "fill",   # "max" or "fill"
        th_step: float = 0.001,
        norm: str = "cafa",
        n_cpu: int = 0,
        exclude_generic: bool = False,
        split: str = "test",
        filter_by_predictions: bool = False,
        threshold_split: Optional[str] = None,
    ):
        """
        Initialize the evaluator.

        Args:
            ground_truth: Path to the ground truth file either a dataset or csv/tsv file (lines: "<protein_id> <GO:term> <aspect>").
            predictions: Path to a prediction file, directory of files, or list of files (lines: "<protein_id> <GO:term> <score>").
            obo_file: Path to go-basic.obo (or equivalent).
            ia_file: Optional IA file (GO -> float); used by GOOntology for IA, not required for parsing.
            valid_rel: Relations to include as parent edges (default: is_a + part_of).
            allow_orphans: Keep isolated terms (no in-namespace parents) in the ontology.
            max_terms: Optional row-wise cap when ingesting predictions (silently ignores extras).
            propagate_mode: "max" or "fill" for score propagation.
            th_step: Threshold step size (kept for compatibility; not used here).
            norm: Normalization method tag (kept for compatibility).
            n_cpu: Worker hint (kept for compatibility).
            exclude_generic: If True, drop umbrella terms (e.g., GO:0008150, GO:0009987, GO:0003674).
            split: Dataset split to use when loading from manager ("train", "test", "val").
            filter_by_predictions: If True (default), only load ground truth for proteins that appear in predictions.
                This dramatically reduces memory usage for sparse predictions but requires pre-scanning prediction files.
            threshold_split: Optional split to determine best thresholds from (e.g., "val").
                When set and different from split, thresholds for "best" metrics are determined from this split.
        """
        self.obo_file = obo_file
        self.go = GOOntology(valid_rel=tuple(valid_rel), allow_orphans=allow_orphans).load(
            obo_file=Path(obo_file),
            ia_file=Path(ia_file) if ia_file else None,
        )
    
        self.pred_files = self._collect_prediction_files(predictions)
        self.th_step = th_step
        self.norm = norm
        self.n_cpu = n_cpu
        self.max_terms = max_terms
        self.propagate_mode = propagate_mode or "max"
        self.exclude_generic = exclude_generic
        self.split = split
        self.filter_by_predictions = filter_by_predictions 
        self.threshold_split = threshold_split

        # Cached state
        self._label_space_terms: Dict[OntologyAspect, List[str]] = {}  # columns actually used in GT
        
        # Pre-scan predictions to get protein IDs for filtering (if enabled)
        predicted_protein_ids: Optional[set] = None
        if self.filter_by_predictions:
            logger.info("Pre-scanning prediction files to identify proteins (filter_by_predictions=True)...")
            predicted_protein_ids = self._prescan_prediction_files(self.pred_files)
            logger.info(f"Found {len(predicted_protein_ids)} unique proteins in prediction files")
            logger.warning(
                "filter_by_predictions=True: Ground-truth will be limited to predicted proteins. "
                "This may bias metrics if predictions are incomplete. Use filter_by_predictions=False for unbiased evaluation."
            )
 
        if isinstance(ground_truth, Path) and ground_truth.exists(): 
            self.ground_truth: Dict[OntologyAspect, GroundTruth] = self._parse_ground_truth(
                ground_truth,
                filter_protein_ids=predicted_protein_ids
            )
        elif isinstance(ground_truth, str) and (ground_truth.endswith(".tsv") or ground_truth.endswith(".csv")) and Path(ground_truth).exists():
            self.ground_truth: Dict[OntologyAspect, GroundTruth] = self._parse_ground_truth(
                Path(ground_truth),
                filter_protein_ids=predicted_protein_ids
            )
        else:
            try: 
                self.ground_truth: Dict[OntologyAspect, GroundTruth] = self._get_ground_truth_from_manager(
                    ground_truth, 
                    split=self.split,
                    filter_protein_ids=predicted_protein_ids
                )
            except Exception as e:
                raise ValueError(f"Error getting ground truth from manager: {e}")

        self.predictions: Dict[Path, Dict[OntologyAspect, Prediction]] = self.parse_all_predictions()
        
        # Load threshold split GT & predictions if specified and different from main split
        self.threshold_ground_truth: Optional[Dict[OntologyAspect, GroundTruth]] = None
        self.threshold_predictions: Optional[Dict[Path, Dict[OntologyAspect, Prediction]]] = None
        if self.threshold_split and self.threshold_split != self.split:
            logger.info(f"Loading ground truth for threshold split '{self.threshold_split}' to determine best thresholds")
            try:
                self.threshold_ground_truth = self._get_ground_truth_from_manager(
                    ground_truth,
                    split=self.threshold_split,
                    filter_protein_ids=predicted_protein_ids
                )
                # Parse predictions for threshold split
                self.threshold_predictions = {
                    p: self._parse_prediction_file(p, self.threshold_ground_truth) 
                    for p in self.pred_files
                }
                logger.info(f"Ground Truth for threshold split '{self.threshold_split}' loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load ground truth for threshold split '{self.threshold_split}': {e}. Using main split for thresholds.")
                self.threshold_split = None
        elif self.threshold_split and self.threshold_split == self.split:
            logger.info(f"Given threshold split '{self.threshold_split}' is the same as evaluation split '{self.split}'. Best thresholds will be determined from the same data regularly.")
        
        self.metrics_calculator = MetricsCalculator(tau_step=self.th_step, normalization=self.norm, n_cpu=self.n_cpu)


    def parse_predictions(self, pred_file: Union[str, Path]) -> Dict[OntologyAspect, Prediction]:
        return self._parse_prediction_file(Path(pred_file), self.ground_truth)

    def parse_all_predictions(self) -> Dict[Path, Dict[OntologyAspect, Prediction]]:
        return {p: self.parse_predictions(p) for p in self.pred_files}

    def _collect_prediction_files(
        self, predictions: Union[str, Path, Sequence[Union[str, Path]]]
    ) -> List[Path]:
        p = Path(predictions) if isinstance(predictions, (str, Path)) else None
        if p and p.is_dir():
            # Support both .tsv and .csv files
            tsv_files = list(p.glob("*.tsv"))
            csv_files = list(p.glob("*.csv"))
            return list(sorted(tsv_files + csv_files))
        if p and p.is_file():
            return [p]
        if isinstance(predictions, Sequence):
            return [Path(x) for x in predictions]
        raise ValueError("Invalid type for 'predictions' (expect file, dir, or list of files).")

    def _build_ground_truth_from_pid2gos(self, pid2gos_per_aspect: Dict[OntologyAspect, Dict[str, List[str]]], replaced_count: Dict[OntologyAspect, int]
    ) -> Dict[OntologyAspect, GroundTruth]:
        """Shared internal helper for building GroundTruth objects.
        1. For each aspect, get the list of GO terms in topological order.
        2. If exclude_generic is set, filter out generic terms from this list.
        3. Construct a binary matrix of shape (P, T) where P is the number of proteins
        and T is the number of GO terms. Each entry (i, j) is True if protein i is annotated with term j.
        """
        gts: Dict[OntologyAspect, GroundTruth] = {}
        self._label_space_terms.clear()

        for aspect in ("MFO", "BPO", "CCO"):
            pid2gos = pid2gos_per_aspect[aspect]
            if not pid2gos:
                continue

            # Get all terms from the ontology in topological order
            ids_topo, idx_topo = self.go.to_label_space(aspect, order="topo")

            if self.exclude_generic:
                excl = _EXCLUDE_GENERIC.get(aspect, set())
                ids_topo = [t for t in ids_topo if t not in excl]
                idx_topo = {t: i for i, t in enumerate(ids_topo)}

            P, T = len(pid2gos), len(ids_topo)
            mat = np.zeros((P, T), dtype=bool)
            pid_index: Dict[str, int] = {}

            for i, (pid, gos) in enumerate(pid2gos.items()):
                pid_index[pid] = i
                for g in gos:
                    j = idx_topo.get(g)
                    if j is not None: # necessary because pid2gos may contain GO terms from different aspects hence not in this idx_topo
                        mat[i, j] = True

            gt = GroundTruth(
                ids=pid_index,
                matrix=mat, # for each aspect we have a matrix of proteins x GO terms from the Go-obo file
                namespace=aspect,
                idx_topo=idx_topo
            )
            gt.propagated_matrix = self.go.propagate_matrix(
                aspect, gt.matrix, idx_topo=idx_topo, mode=self.propagate_mode
            )
            self._label_space_terms[aspect] = ids_topo
            gts[aspect] = gt

            logger.info(
                "GT[%s]: proteins=%d, positives=%d, replaced_alt=%d, labels=%d",
                aspect, len(pid_index), int(np.count_nonzero(mat)),
                replaced_count.get(aspect, 0), T
            )

        return gts

    def _get_ground_truth_from_manager(
        self, 
        dataset_name: str, 
        split: str = "test",
        filter_protein_ids: Optional[set] = None
    ) -> Dict[OntologyAspect, GroundTruth]:
        """Load ground truth from registered datasets via ProteinDatasetManager.
        
        Args:
            dataset_name: Name of registered dataset (e.g., "cafa5", "blast_knn") 
            split: Dataset split to use ("test", "train", "validation")
            filter_protein_ids: Optional set of protein IDs to filter by (only load these proteins)
            
        Returns:
            GroundTruth objects by ontology aspect with processed annotations
            
        Note:
            Converts alternative GO IDs to primary IDs and filters invalid terms.
            If filter_protein_ids is provided, only loads ground truth for those proteins.
        """
        pid2gos = {"MFO": {}, "BPO": {}, "CCO": {}}
        replaced = {"MFO": 0, "BPO": 0, "CCO": 0}
        # TODO: add support for local loaders as well, with filepath, and other parameters. 
        mgr = ProteinDatasetManager(dataset_name=dataset_name, transform_labels=False, go_obo_path=self.obo_file)
        split_records = mgr.get_split_records(split)
        
        # Free memory immediately after loading records
        del mgr
        import gc
        gc.collect()
        
        # Filter records if protein IDs provided
        total_records = len(split_records)
        if filter_protein_ids is not None:
            split_records = [r for r in split_records if r.uid in filter_protein_ids]
            logger.info(
                f"Filtered ground truth: {len(split_records)}/{total_records} proteins "
                f"(kept only proteins with predictions, {total_records - len(split_records)} filtered out)"
            )
        
        for rec in split_records:
            for ann in rec.go_annotations:
                primary = self.go.primary_id(ann.term_id)
                aspect = self.go.aspect_of(primary)
                if aspect is None or not self.go.has_aspect(aspect):
                    continue
                if primary not in self.go.id_to_index(aspect):
                    if primary != ann.term_id:
                        replaced[aspect] += 1
                    continue
                pid2gos[aspect].setdefault(rec.uid, []).append(primary)
                if primary != ann.term_id:
                    replaced[aspect] += 1

        return self._build_ground_truth_from_pid2gos(pid2gos, replaced)

    def _parse_ground_truth(
        self, 
        gt_file: Path,
        filter_protein_ids: Optional[set] = None
    ) -> Dict[OntologyAspect, GroundTruth]:
        """
        Parse ground truth annotations from a file.
        The file should have lines formatted as "<protein_id> <GO:term>".
        Converts alternative GO IDs to primary IDs and filters invalid terms.
        
        Args:
            gt_file: Path to ground truth file
            filter_protein_ids: Optional set of protein IDs to filter by (only load these proteins)
        """
        per: Dict[OntologyAspect, Dict[str, List[str]]] = {"MFO": {}, "BPO": {}, "CCO": {}}
        replaced: Dict[OntologyAspect, int] = {"MFO": 0, "BPO": 0, "CCO": 0}
        
        total_lines = 0
        filtered_lines = 0

        with gt_file.open("r", encoding="utf-8") as f:
            for raw in f:
                parts = raw.strip().split()
                if len(parts) < 2:
                    continue
                pid, term_in = parts[0], parts[1]
                total_lines += 1
                
                # Filter by protein IDs if provided
                if filter_protein_ids is not None and pid not in filter_protein_ids:
                    filtered_lines += 1
                    continue
                    
                primary = self.go.primary_id(term_in)
                aspect = self.go.aspect_of(primary)
                if aspect is None or not self.go.has_aspect(aspect):
                    continue
                idx_map = self.go.id_to_index(aspect)
                if primary not in idx_map:
                    if primary != term_in:
                        replaced[aspect] += 1
                    continue
                per[aspect].setdefault(pid, []).append(primary)
                if primary != term_in:
                    replaced[aspect] += 1

        if filter_protein_ids is not None and filtered_lines > 0:
            logger.info(
                f"Filtered ground truth file: {total_lines - filtered_lines}/{total_lines} annotations "
                f"(kept only proteins with predictions, {filtered_lines} filtered out)"
            )

        return self._build_ground_truth_from_pid2gos(per, replaced)

        # gts: Dict[OntologyAspect, GroundTruth] = {}
        # self._label_space_terms.clear()

        # for aspect in ("MFO", "BPO", "CCO"):
        #     pid2gos = per[aspect]
        #     if not pid2gos:
        #         continue

        #     # *** use TOPOLOGICAL order ***
        #     ids_topo, idx_topo = self.go.to_label_space(aspect, order="topo")

        #     if self.exclude_generic:
        #         excl = _EXCLUDE_GENERIC.get(aspect, set())
        #         ids_topo = [t for t in ids_topo if t not in excl]
        #         idx_topo = {t: i for i, t in enumerate(ids_topo)}

        #     P, T = len(pid2gos), len(ids_topo)
        #     mat = np.zeros((P, T), dtype=bool)
        #     pid_index: Dict[str, int] = {}

        #     for i, (pid, gos) in enumerate(pid2gos.items()):
        #         pid_index[pid] = i
        #         for g in gos:
        #             j = idx_topo.get(g)
        #             if j is not None:
        #                 mat[i, j] = True
        #     print(aspect, pid2gos)
        #     ground_truth = GroundTruth(ids=pid_index, matrix=mat, namespace=aspect, idx_topo=idx_topo)
        #     ground_truth.propagated_matrix = self.go.propagate_matrix(aspect, ground_truth.matrix, idx_topo=idx_topo, mode=self.propagate_mode)
        #     self._label_space_terms[aspect] = ids_topo
        #     gts[aspect] = ground_truth

        #     logger.info(
        #         "GT[%s]: proteins=%d, positives=%d, replaced_alt=%d, labels=%d",
        #         aspect, len(pid_index), int(np.count_nonzero(mat)), replaced.get(aspect, 0), T
        #     )

        # return gts

    def _parse_prediction_file(
        self, pred_file: Path, gts: Mapping[OntologyAspect, GroundTruth],
    ) -> Dict[OntologyAspect, Prediction]:
        """
        Parse a prediction file into Prediction objects aligned with the provided GroundTruth.
        The prediction file should have lines formatted as "<protein_id> <GO:term> <score>".
        Args:
            pred_file: Path to the prediction file.
            gts: Mapping of OntologyAspect to GroundTruth for alignment.
            Example : BPO -> Matrix with proteins x GO terms
        Returns:
            A dictionary mapping OntologyAspect to Prediction objects.
        """
        logger.info("Parsing predictions from %s", pred_file)
        ids_map: Dict[OntologyAspect, Dict[str, int]] = {}
        matrices: Dict[OntologyAspect, np.ndarray] = {}
        idx_topo: Dict[OntologyAspect, Dict[str, int]] = {}

        for aspect, gt in gts.items():
            ids_map[aspect] = dict(gt.ids)
            # Matrix size matches filtered ground truth (small if filter_by_predictions=True)
            matrices[aspect] = np.zeros_like(gt.matrix, dtype=float)
            label_terms = self._label_space_terms.get(aspect, [])
            idx_topo[aspect] = {t: i for i, t in enumerate(label_terms)}
            logger.info(
                "Preparing Prediction[%s]: proteins=%d, labels=%d",
                aspect, len(ids_map[aspect]), len(label_terms)
            )

        replaced: Dict[OntologyAspect, int] = {"MFO": 0, "BPO": 0, "CCO": 0}
        
        # Track skipped predictions to avoid excessive logging
        skipped_unknown_proteins = {}  # protein_id -> count
        skipped_unknown_terms = {}      # term_id -> count
        skipped_unknown_aspects = {}    # term_id -> count
        
        logger.info("Reading prediction file %s", pred_file)
        with pred_file.open("r", encoding="utf-8") as f:
            # Check if first line is a header
            first_line = f.readline()
            if not first_line:
                return preds  # Empty file
            
            # Parse first line to check if it's a header
            if ',' in first_line:
                parts = first_line.strip().split(',')
            else:
                parts = first_line.strip().split()
            
            # Check if it looks like a header (common patterns)
            is_header = False
            if len(parts) >= 3:
                is_header = (parts[0].strip() in ['0', 'protein', 'protein_id', 'id'] or
                             parts[1].strip() in ['1', 'term', 'go_term', 'go'] or
                             parts[2].strip() in ['2', 'score', 'confidence', 'prob'])
            
            if is_header:
                logger.info("Skipped header row: %s", first_line.strip())
                lines_to_process = f
            else:
                # Not a header - process it along with the rest of the file
                import itertools
                lines_to_process = itertools.chain([first_line], f)
            
            for raw in lines_to_process:
                # Support both comma and whitespace-separated formats
                if ',' in raw:
                    parts = raw.strip().split(',')
                else:
                    parts = raw.strip().split()
                if len(parts) < 3:
                    logger.warning(
                        "Skipping malformed prediction line (expected 3 columns): %s", raw.strip()
                    )
                    continue
                pid, term_in, prob_s = parts[0], parts[1], parts[2]
                try:
                    prob = float(prob_s)
                except ValueError:
                    logger.warning(
                        "Skipping prediction with invalid score (not a float): %s", raw.strip()
                    )
                    continue

                primary = self.go.primary_id(term_in)
                aspect = self.go.aspect_of(primary)
                if aspect is None or aspect not in gts:
                    # Track for summary logging instead of logging each line
                    skipped_unknown_aspects[term_in] = skipped_unknown_aspects.get(term_in, 0) + 1
                    continue

                row_map = ids_map[aspect]
                if pid not in row_map:
                    # Track for summary logging instead of logging each line
                    skipped_unknown_proteins[pid] = skipped_unknown_proteins.get(pid, 0) + 1
                    continue
                i = row_map[pid]

                j = idx_topo[aspect].get(primary)
                if j is None:
                    if primary != term_in:
                        replaced[aspect] += 1
                    # Track for summary logging instead of logging each line
                    skipped_unknown_terms[term_in] = skipped_unknown_terms.get(term_in, 0) + 1
                    continue

                # logger.info(f"Max terms: {self.max_terms} Non-zero: {np.count_nonzero(matrices[aspect][i])}")
                if (self.max_terms is None) or (np.count_nonzero(matrices[aspect][i]) <= self.max_terms):
                    matrices[aspect][i, j] = max(matrices[aspect][i, j], prob)
                    if primary != term_in:
                        replaced[aspect] += 1


        logger.info("Finished reading prediction file %s", pred_file)
        
        # Log summary of skipped predictions
        if skipped_unknown_proteins:
            total_skipped_protein_predictions = sum(skipped_unknown_proteins.values())
            logger.warning(
                "Skipped %d predictions for %d proteins not in ground truth",
                total_skipped_protein_predictions,
                len(skipped_unknown_proteins)
            )
            # Log all proteins sorted by count
            sorted_proteins = sorted(skipped_unknown_proteins.items(), key=lambda x: x[1], reverse=True)
            for pid, count in sorted_proteins:
                logger.warning("  %s: %d predictions skipped", pid, count)
        
        if skipped_unknown_terms:
            total_skipped_term_predictions = sum(skipped_unknown_terms.values())
            logger.warning(
                "Skipped %d predictions for %d GO terms not in ground truth",
                total_skipped_term_predictions,
                len(skipped_unknown_terms)
            )
            # Log all terms sorted by count
            sorted_terms = sorted(skipped_unknown_terms.items(), key=lambda x: x[1], reverse=True)
            for term, count in sorted_terms:
                logger.warning("  %s: %d predictions skipped", term, count)
        
        if skipped_unknown_aspects:
            total_skipped_aspect_predictions = sum(skipped_unknown_aspects.values())
            logger.warning(
                "Skipped %d predictions for %d GO terms with unknown/unsupported aspects",
                total_skipped_aspect_predictions,
                len(skipped_unknown_aspects)
            )
            # Log all terms sorted by count
            sorted_aspects = sorted(skipped_unknown_aspects.items(), key=lambda x: x[1], reverse=True)
            for term, count in sorted_aspects:
                logger.warning("  %s: %d predictions skipped", term, count)
        
        logger.info("Replaced alternative GO IDs in predictions: %s", replaced)
        
        preds: Dict[OntologyAspect, Prediction] = {}
        for aspect, mat in matrices.items():
            if not ids_map[aspect]:
                logger.warning("No proteins with predictions for aspect %s in file %s", aspect, pred_file)
                continue
            # Skip aspects with no predictions (empty matrix)
            if np.count_nonzero(mat) == 0:
                logger.warning("No predictions for aspect %s in file %s", aspect, pred_file)
                continue
            pred = Prediction(ids=ids_map[aspect], matrix=mat, namespace=aspect, idx_topo=idx_topo[aspect])
            pred.propagated_matrix = self.go.propagate_matrix(aspect, pred.matrix, idx_topo=idx_topo[aspect], mode=self.propagate_mode)
            preds[aspect] = pred

            logger.info(
                "Pred[%s:%s]: proteins=%d, nonzero=%d, replaced_alt=%d",
                aspect, pred_file.name, len(ids_map[aspect]), int(np.count_nonzero(mat)), replaced.get(aspect, 0)
            )

        if not preds:
            logger.warning("Empty predictions for %s (no overlap with GT?)", pred_file)

        return preds
    
    def _format_metrics_dataframe(self, df):
        """
        Format metrics dataframe for output:
        - n column: integer
        - all other numeric columns: 4 decimal places (always displayed)
        
        Args:
            df: pandas DataFrame with metrics
            
        Returns:
            Formatted DataFrame
        """
        import pandas as pd
        import numpy as np
        
        df = df.copy()
        
        # Columns that should remain as integers
        integer_columns = ['n', 'n_w']
        
        # Columns that should not be formatted (typically non-numeric or special columns)
        exclude_columns = ['ns', 'best_metric']
        
        # Format the integer columns
        for col in integer_columns:
            if col in df.columns:
                df[col] = df[col].astype(int)
        
        # Format all other numeric columns to always show 4 decimal places
        for col in df.columns:
            if col not in integer_columns and col not in exclude_columns and pd.api.types.is_numeric_dtype(df[col]):
                # Use string formatting to ensure 4 decimal places are always shown
                df[col] = df[col].apply(lambda x: f'{x:.4f}' if pd.notna(x) else x)
        
        return df

    def evaluate(self, save_dir: Optional[Path] = None, plot: bool = False):
        self.results = {}
        
        # STEP 1: Get best thresholds from threshold split if specified
        threshold_taus: Optional[Dict[Path, Dict[str, Dict[str, float]]]] = None
        if self.threshold_split and self.threshold_ground_truth and self.threshold_predictions:
            logger.info(f"Computing best thresholds from '{self.threshold_split}' split for threshold-split evaluation")
            threshold_taus = {}
            for pred_file, preds in self.threshold_predictions.items():
                # Run evaluation on threshold split to get best taus
                # Save to temporary directory to capture metrics_full for threshold split to enable double check 
                import tempfile
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    thresh_results = self.metrics_calculator.evaluate(
                        preds, self.threshold_ground_truth, self.go, pred_file.name, save_dir=tmp_path
                    )
                    
                    # Save metrics_full_{threshold-split}.csv if save_dir is specified
                    if save_dir is not None and (tmp_path / "metrics_full.csv").exists():
                        import pandas as pd
                        base_save_dir = Path(save_dir)
                        
                        # Determine output directory based on multi-file mode
                        if len(self.predictions) > 1 or plot:
                            all_dir = base_save_dir / "all"
                            all_dir.mkdir(parents=True, exist_ok=True)
                            output_path = all_dir / f"{pred_file.stem}_metrics_full_{self.threshold_split}.csv"
                        else:
                            # Create base directory for single-file mode
                            base_save_dir.mkdir(parents=True, exist_ok=True)
                            output_path = base_save_dir / f"metrics_full_{self.threshold_split}.csv"
                        
                        # Copy and format the metrics file
                        df = pd.read_csv(tmp_path / "metrics_full.csv")
                        df = self._format_metrics_dataframe(df)
                        df.to_csv(output_path, index=False)
                        logger.info(f"Saved metrics_full_{self.threshold_split}.csv for debugging")
                    
                    # Extract best_taus per namespace
                    best_taus_per_ns = {}
                    for ns_eval in thresh_results.items:
                        best_taus_per_ns[ns_eval.ns] = ns_eval.best_taus
                    threshold_taus[pred_file] = best_taus_per_ns
                    logger.info(f"Extracted best thresholds from '{self.threshold_split}' for {pred_file.name}")
        
        # STEP 2: Evaluate main split
        multi_file = len(self.predictions) > 1
        use_structured_output = multi_file or plot
        
        for pred_file, preds in self.predictions.items():
            # For multi-file mode or plotting, create subdirectories for organization
            if use_structured_output and save_dir is not None:
                base_save_dir = Path(save_dir)
                # Create all/ and best/ subdirectories
                all_dir = base_save_dir / "all"
                best_dir = base_save_dir / "best"
                
                # Use a temporary directory for metrics_calculator
                import tempfile
                import pandas as pd
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    
                    # Evaluate to temp directory
                    results_struct = self.metrics_calculator.evaluate(
                        preds, self.ground_truth, self.go, pred_file.name, save_dir=tmp_path
                    )
                    
                    # Move files with model name prefix
                    model_name = pred_file.stem
                    all_dir.mkdir(parents=True, exist_ok=True)
                    best_dir.mkdir(parents=True, exist_ok=True)
                    
                    import shutil
                    if (tmp_path / "metrics_full.csv").exists():
                        # Format and save metrics_full
                        df_full = pd.read_csv(tmp_path / "metrics_full.csv")
                        df_full = self._format_metrics_dataframe(df_full)
                        df_full.to_csv(all_dir / f"{model_name}_metrics_full.csv", index=False)
                    
                    # Save original best metrics first (test metrics at test thresholds)
                    if (tmp_path / "metrics_best.csv").exists():
                        # Format and save metrics_best
                        df_best = pd.read_csv(tmp_path / "metrics_best.csv")
                        df_best = self._format_metrics_dataframe(df_best)
                        df_best.to_csv(best_dir / f"{model_name}_metrics_best.csv", index=False)
                    
                    # If threshold split is different, create additional best file with val thresholds
                    if threshold_taus and pred_file in threshold_taus:
                        logger.info(f"Creating best metrics file using thresholds from '{self.threshold_split}' split")
                        
                        # Read the full metrics to extract rows at specific thresholds
                        metrics_full_path = all_dir / f"{model_name}_metrics_full.csv"
                        if metrics_full_path.exists():
                            dfs = pd.read_csv(metrics_full_path)
                            # Convert tau back to float for comparison (it may be string after formatting)
                            if dfs['tau'].dtype == 'object':
                                dfs['tau'] = dfs['tau'].astype(float)
                            
                            all_best_rows = []
                            
                            for ns, ns_taus in threshold_taus[pred_file].items():
                                ns_data = dfs[dfs['ns'] == ns]
                                for metric, best_tau in ns_taus.items():
                                    if metric in dfs.columns:
                                        # Find row with this tau value (use approximate matching for float comparison)
                                        tau_row = ns_data[abs(ns_data['tau'] - best_tau) < 0.0001]
                                        if not tau_row.empty:
                                            tau_row = tau_row.copy()
                                            tau_row['best_metric'] = metric
                                            all_best_rows.append(tau_row)
                            
                            if all_best_rows:
                                best_df = pd.concat(all_best_rows, ignore_index=True)
                                # Reorder columns to put best_metric first
                                cols = best_df.columns.tolist()
                                cols.remove('best_metric')
                                best_df = best_df[['best_metric'] + cols]
                                # Format before saving
                                best_df = self._format_metrics_dataframe(best_df)
                                # Save to separate file with threshold_split name
                                best_df.to_csv(
                                    best_dir / f"{model_name}_metrics_best_tau_{self.threshold_split}.csv",
                                    index=False
                                )
                                logger.info(f"Saved best metrics using '{self.threshold_split}' thresholds to metrics_best_tau_{self.threshold_split}.csv")
                        
                        # Also update results_struct for consistency
                        for ns_eval in results_struct.items:
                            if ns_eval.ns in threshold_taus[pred_file]:
                                ns_eval.best_taus = threshold_taus[pred_file][ns_eval.ns]
            else:
                # Single file mode: use original behavior
                import pandas as pd
                effective_save_dir = pred_file.parent if save_dir is None else save_dir
                
                results_struct = self.metrics_calculator.evaluate(
                    preds, self.ground_truth, self.go, pred_file.name, 
                    save_dir=effective_save_dir
                )
                
                # Apply formatting to metrics_full.csv and metrics_best.csv
                metrics_full_path = Path(effective_save_dir) / "metrics_full.csv"
                metrics_best_path = Path(effective_save_dir) / "metrics_best.csv"
                
                if metrics_full_path.exists():
                    df_full = pd.read_csv(metrics_full_path)
                    df_full = self._format_metrics_dataframe(df_full)
                    df_full.to_csv(metrics_full_path, index=False)
                
                if metrics_best_path.exists():
                    df_best = pd.read_csv(metrics_best_path)
                    df_best = self._format_metrics_dataframe(df_best)
                    df_best.to_csv(metrics_best_path, index=False)
                
                # If threshold split is different, create additional best file with val thresholds
                if threshold_taus and pred_file in threshold_taus:
                    logger.info(f"Creating best metrics file using thresholds from '{self.threshold_split}' split")
                    
                    if metrics_full_path.exists():
                        dfs = pd.read_csv(metrics_full_path)
                        # Convert tau back to float for comparison (it may be string after formatting)
                        if dfs['tau'].dtype == 'object':
                            dfs['tau'] = dfs['tau'].astype(float)
                        
                        all_best_rows = []
                        
                        for ns, ns_taus in threshold_taus[pred_file].items():
                            ns_data = dfs[dfs['ns'] == ns]
                            for metric, best_tau in ns_taus.items():
                                if metric in dfs.columns:
                                    # Find row with this tau value (use approximate matching for float comparison)
                                    tau_row = ns_data[abs(ns_data['tau'] - best_tau) < 0.0001]
                                    if not tau_row.empty:
                                        tau_row = tau_row.copy()
                                        tau_row['best_metric'] = metric
                                        all_best_rows.append(tau_row)
                        
                        if all_best_rows:
                            best_df = pd.concat(all_best_rows, ignore_index=True)
                            # Reorder columns to put best_metric first
                            cols = best_df.columns.tolist()
                            cols.remove('best_metric')
                            best_df = best_df[['best_metric'] + cols]
                            # Format before saving
                            best_df = self._format_metrics_dataframe(best_df)
                            # Save to separate file with threshold_split name
                            best_df.to_csv(
                                Path(effective_save_dir) / f"metrics_best_tau_{self.threshold_split}.csv",
                                index=False
                            )
                            logger.info(f"Saved best metrics using '{self.threshold_split}' thresholds to metrics_best_tau_{self.threshold_split}.csv")
                    
                    # Also update results_struct for consistency
                    for ns_eval in results_struct.items:
                        if ns_eval.ns in threshold_taus[pred_file]:
                            ns_eval.best_taus = threshold_taus[pred_file][ns_eval.ns]
            
            self.results[pred_file] = results_struct
        
        if plot and save_dir is not None:
            generate_all_plots(save_dir)

        return self.results
