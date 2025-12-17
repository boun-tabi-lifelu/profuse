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
        logger.info("Reading prediction file %s", pred_file)
        with pred_file.open("r", encoding="utf-8") as f:
            for raw in f:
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
                    aspect_str = aspect if aspect else "unknown"
                    logger.warning(
                        "Skipping prediction with unknown or unsupported aspect [%s]: %s", aspect_str, term_in
                    )
                    continue

                row_map = ids_map[aspect]
                if pid not in row_map:
                    logger.warning(
                        "Skipping prediction for unknown protein ID in GT [%s]: %s", aspect, pid
                    )
                    continue
                i = row_map[pid]

                j = idx_topo[aspect].get(primary)
                if j is None:
                    if primary != term_in:
                        replaced[aspect] += 1
                    logger.warning(
                        "Skipping prediction for unknown GO term in GT [%s]: %s (protein: %s)", aspect, term_in, pid
                    )
                    continue

                # logger.info(f"Max terms: {self.max_terms} Non-zero: {np.count_nonzero(matrices[aspect][i])}")
                if (self.max_terms is None) or (np.count_nonzero(matrices[aspect][i]) <= self.max_terms):
                    matrices[aspect][i, j] = max(matrices[aspect][i, j], prob)
                    if primary != term_in:
                        replaced[aspect] += 1


        logger.info("Finished reading prediction file %s", pred_file)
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

    def _parse_term_filters(self, term_filters: str) -> Dict[str, callable]:
        """
        Parse term filter specification into filter functions.
        
        Format: 'property:min-max' separated by semicolons
        Use 'max' for open upper bound (no limit).
        
        Examples:
            'ic:0-5;ic:5-max'           - Split by IC: [0,5) and [5,∞)
            'depth:0-3;depth:3-max'     - Split by depth: [0,3) and [3,∞)
            'frequency:0-100;frequency:100-max'  - Split by frequency: [0,100) and [100,∞)
        
        Args:
            term_filters: Semicolon-separated filter specifications
            
        Returns:
            Dict mapping filter name to filter function that takes a DataFrame row
        """
        filters = {}
        for spec in term_filters.split(';'):
            spec = spec.strip()
            if not spec:
                continue
                
            if ':' not in spec:
                logger.warning(f"Invalid filter spec '{spec}', expected format 'property:min-max'")
                continue
                
            prop, range_str = spec.split(':', 1)
            prop = prop.strip().lower()
            
            if '-' not in range_str:
                logger.warning(f"Invalid range '{range_str}', expected format 'min-max'")
                continue
                
            min_str, max_str = range_str.split('-', 1)
            min_str = min_str.strip()
            max_str = max_str.strip().lower()
            
            try:
                min_val = float(min_str)
            except ValueError:
                logger.warning(f"Invalid min value '{min_str}' in '{spec}'")
                continue
            
            # Handle 'max' as special value for infinity
            if max_str == 'max':
                max_val = float('inf')
                max_display = 'max'
            else:
                try:
                    max_val = float(max_str)
                    max_display = str(max_val) if max_val != float('inf') else 'max'
                except ValueError:
                    logger.warning(f"Invalid max value '{max_str}' in '{spec}', use 'max' for no upper limit")
                    continue
            
            filter_name = f"{prop}_{min_val}-{max_display}"
            
            # Create filter function based on whether max is infinity
            if max_val == float('inf'):
                # For infinity, use >= comparison (no upper bound)
                filters[filter_name] = lambda row, p=prop, mn=min_val: mn <= row.get(p, float('nan'))
            else:
                # For finite max, use >= min and < max
                filters[filter_name] = lambda row, p=prop, mn=min_val, mx=max_val: mn <= row.get(p, float('nan')) < mx
        
        return filters
    
    def _apply_term_filter(self, df_terms, filter_func) -> Dict[str, set]:
        """
        Apply filter function to term DataFrame and return filtered terms by namespace.
        
        Returns:
            Dict mapping namespace -> set of term IDs that match the filter
        """
        import pandas as pd
        import numpy as np
        
        filtered_terms = {}
        for ns in df_terms['ns'].unique():
            ns_terms = df_terms[df_terms['ns'] == ns]
            matching_rows = ns_terms[ns_terms.apply(filter_func, axis=1)]
            filtered_terms[ns] = set(matching_rows['term_id'].unique())
        
        return filtered_terms
    
    def _filter_by_terms(self, ground_truth, predictions, term_sets):
        """
        Filter ground truth and predictions to only include specified terms.
        Uses masking approach (zeros out excluded terms) to preserve idx_topo alignment.
        
        Args:
            ground_truth: Dict[Aspect, GroundTruth]
            predictions: Dict[Aspect, Prediction]
            term_sets: Dict[Aspect, Set[term_ids]]
            
        Returns:
            Tuple of (filtered_gt, filtered_preds)
        """
        filtered_gt = {}
        filtered_preds = {}
        
        for aspect in ground_truth:
            if aspect not in term_sets:
                continue
            
            gt = ground_truth[aspect]
            keep_terms = term_sets[aspect]
            
            # Find indices to drop (terms not in keep set)
            indices_to_drop = []
            for term, idx in gt.idx_topo.items():
                if term not in keep_terms:
                    indices_to_drop.append(idx)
            
            # Create filtered GT with same structure but masked values
            new_gt = GroundTruth(
                ids=gt.ids,
                matrix=gt.matrix.copy(),
                namespace=gt.namespace,
                idx_topo=gt.idx_topo  # Keep original mapping
            )
            
            if indices_to_drop:
                new_gt.matrix[:, indices_to_drop] = False
            
            if gt.propagated_matrix is not None:
                new_gt.propagated_matrix = gt.propagated_matrix.copy()
                if indices_to_drop:
                    new_gt.propagated_matrix[:, indices_to_drop] = 0
            
            filtered_gt[aspect] = new_gt
            
            # Filter predictions similarly
            if aspect in predictions:
                pred = predictions[aspect]
                new_pred = Prediction(
                    ids=pred.ids,
                    matrix=pred.matrix.copy(),
                    namespace=pred.namespace,
                    idx_topo=pred.idx_topo  # Keep original mapping
                )
                
                if indices_to_drop:
                    new_pred.matrix[:, indices_to_drop] = 0.0
                
                if pred.propagated_matrix is not None:
                    new_pred.propagated_matrix = pred.propagated_matrix.copy()
                    if indices_to_drop:
                        new_pred.propagated_matrix[:, indices_to_drop] = 0.0
                
                filtered_preds[aspect] = new_pred
        
        return filtered_gt, filtered_preds

    def evaluate(self, save_dir: Optional[Path] = None, term_filters: Optional[str] = None):
        """
        Evaluate predictions against ground truth.
        
        Args:
            save_dir: Directory to save results
            term_filters: Optional term filtering specification. Format: 'property:min-max' separated by semicolons.
                         Examples: 'ic:0-5;ic:5-10' or 'depth:0-3;depth:3-999' or 'frequency:0-100;frequency:100-999999'
                         Each filter creates a separate evaluation with only terms matching the criteria.
        """
        self.results = {}
        
        # Check if we have multiple prediction files
        multi_file = len(self.predictions) > 1
        
        for pred_file, preds in self.predictions.items():
            # For term filtering: first run full evaluation, then filter based on metrics_terms_best.csv
            if term_filters:
                logger.info(f"Term Filtered Evaluation requested: {term_filters}")
                logger.info("Step 1: Running full evaluation to generate term-level metrics")
                
                # Run full evaluation first to generate metrics_terms_best.csv
                import tempfile
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_path = Path(tmpdir)
                    full_results, df_terms = self.metrics_calculator.evaluate(
                        preds, self.ground_truth, self.go, pred_file.name, save_dir=tmp_path
                    )
                    
                    # Check if per-term metrics were generated
                    if df_terms is None or df_terms.empty:
                        logger.warning(f"No per-term metrics generated, skipping term filtering")
                        self.results[pred_file] = full_results
                        continue
                    
                    import pandas as pd
                    
                    logger.info(f"Step 2: Applying term filters and re-evaluating")
                    # Parse filter specification
                    filter_specs = self._parse_term_filters(term_filters)
                    
                    file_results = {}
                    for filter_name, filter_func in filter_specs.items():
                        logger.info(f"Evaluating for filter: {filter_name}")
                        
                        # Apply filter to get relevant terms
                        filtered_terms = self._apply_term_filter(df_terms, filter_func)
                        
                        if len(filtered_terms) == 0:
                            logger.warning(f"No terms match filter {filter_name}, skipping")
                            continue
                        
                        logger.info(f"Filter {filter_name} matched {len(filtered_terms)} terms")
                        
                        # Create filtered ground truth and predictions
                        filtered_gt, filtered_preds = self._filter_by_terms(
                            self.ground_truth, preds, filtered_terms
                        )
                        
                        # Determine save directory for this filter
                        filter_save_dir = None
                        if save_dir:
                            safe_filter = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in filter_name)
                            filter_save_dir = Path(save_dir) / "term_filtered" / safe_filter
                            filter_save_dir.mkdir(parents=True, exist_ok=True)
                        
                        # Evaluate filtered data
                        results_struct, _ = self.metrics_calculator.evaluate(
                            filtered_preds, filtered_gt, self.go, pred_file.name, 
                            save_dir=filter_save_dir
                        )
                        
                        file_results[filter_name] = results_struct
                    
                    # Also save full results in "All" category
                    if save_dir:
                        all_dir = Path(save_dir) / "term_filtered" / "All"
                        all_dir.mkdir(parents=True, exist_ok=True)
                        import shutil
                        if (tmp_path / "metrics_full.csv").exists():
                            shutil.copy(str(tmp_path / "metrics_full.csv"), str(all_dir / "metrics_full.csv"))
                        if (tmp_path / "metrics_best.csv").exists():
                            shutil.copy(str(tmp_path / "metrics_best.csv"), str(all_dir / "metrics_best.csv"))
                        if (tmp_path / "metrics_terms_best.csv").exists():
                            shutil.copy(str(tmp_path / "metrics_terms_best.csv"), str(all_dir / "metrics_terms_best.csv"))
                    
                    file_results["All"] = full_results
                    self.results[pred_file] = file_results

            else:
                # Standard evaluation without filtering
                if multi_file and save_dir is not None:
                    base_save_dir = Path(save_dir)
                    # Create all/ and best/ subdirectories
                    all_dir = base_save_dir / "all"
                    best_dir = base_save_dir / "best"
                    
                    # Use a temporary directory for metrics_calculator
                    import tempfile
                    with tempfile.TemporaryDirectory() as tmpdir:
                        tmp_path = Path(tmpdir)
                        
                        # Evaluate to temp directory
                        results_struct, _ = self.metrics_calculator.evaluate(
                            preds, self.ground_truth, self.go, pred_file.name, save_dir=tmp_path
                        )
                        
                        # Move files with model name prefix
                        model_name = pred_file.stem
                        all_dir.mkdir(parents=True, exist_ok=True)
                        best_dir.mkdir(parents=True, exist_ok=True)
                        
                        import shutil
                        if (tmp_path / "metrics_full.csv").exists():
                            shutil.move(
                                str(tmp_path / "metrics_full.csv"),
                                str(all_dir / f"{model_name}_metrics_full.csv")
                            )
                        if (tmp_path / "metrics_best.csv").exists():
                            shutil.move(
                                str(tmp_path / "metrics_best.csv"),
                                str(best_dir / f"{model_name}_metrics_best.csv")
                            )
                else:
                    # Single file mode: use original behavior
                    results_struct, _ = self.metrics_calculator.evaluate(
                        preds, self.ground_truth, self.go, pred_file.name, 
                        save_dir=pred_file.parent if save_dir is None else save_dir
                    )
                
                self.results[pred_file] = results_struct
        
        return self.results
