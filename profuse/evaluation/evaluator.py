import logging
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from profuse.data.goontology import GOOntology, OntologyAspect
from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.evaluation.metrics_calculator import MetricsCalculator
from profuse.evaluation.schema import GroundTruth, Prediction
from profuse.evaluation.schema import Prediction, GroundTruth
from profuse.evaluation.plotting import generate_all_plots

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_ASPECTS: tuple[OntologyAspect, ...] = ("MFO", "BPO", "CCO")

_EXCLUDE_GENERIC: Dict[OntologyAspect, set[str]] = {
    "BPO": {"GO:0008150"},
    "MFO": {"GO:0003674"},
    "CCO": {"GO:0005575"},
}

from profuse.evaluation.term_slices import (
    build_slices_from_df_terms,
    build_keep_mask_from_terms,
    apply_column_mask_views,
)

def _split_pred_line(raw: str) -> Optional[tuple[str, str, float]]:
    raw = raw.strip()
    if not raw:
        return None
    parts = raw.split(",") if "," in raw else raw.split()
    if len(parts) < 3:
        return None
    pid, term, score_s = parts[0], parts[1], parts[2]
    try:
        score = float(score_s)
    except ValueError:
        return None
    return pid, term, score


class Evaluator:
    """
    Key invariants:
      1) Ontology label space is *always* full topo order (never filtered).
      2) GT and Pred matrices are built in this full space.
      3) Exclusion is applied only via masks (zero/False out columns) for evaluation.
    """

    @staticmethod
    def _collect_prediction_files(
        predictions: Union[str, Path, Sequence[Union[str, Path]]]
    ) -> List[Path]:
        if isinstance(predictions, (str, Path)):
            p = Path(predictions)
            if p.is_dir():
                files = sorted(list(p.glob("*.tsv")) + list(p.glob("*.csv")))
                return files
            if p.is_file():
                return [p]
            raise ValueError(f"predictions path does not exist: {p}")
        # Sequence[str|Path]
        return [Path(x) for x in predictions]

    @staticmethod
    def _prescan_prediction_files(pred_files: List[Path]) -> set[str]:
        protein_ids: set[str] = set()
        for pred_file in pred_files:
            with pred_file.open("r", encoding="utf-8") as f:
                for raw in f:
                    parsed = _split_pred_line(raw)
                    if parsed is None:
                        continue
                    pid, _, _ = parsed
                    protein_ids.add(pid)
        return protein_ids

    def __init__(
        self,
        obo_file: Union[str, Path],
        predictions: Union[str, Path, Sequence[Union[str, Path]]],
        ground_truth: Union[str, Path, None] = None,
        ia_file: Optional[Union[str, Path]] = None,
        valid_rel: Sequence[str] = ("is_a", "part_of"),
        allow_orphans: bool = True,
        max_terms: Optional[int] = None,
        propagate_mode: str = "fill",   # "max" or "fill"
        th_step: float = 0.001,
        norm: str = "cafa",
        n_cpu: int = 0,
        exclude_generic: bool = False,
        exclude_terms: Optional[List[str]] = None,
        split: str = "test",
        filter_by_predictions: bool = False,
        # optional future: labelspace_terms_by_aspect to enforce evaluation subset
        labelspace_terms: Optional[Dict[OntologyAspect, List[str]]] = None,
    ):
        self.obo_file = Path(obo_file)
        self.pred_files = self._collect_prediction_files(predictions)

        self.th_step = float(th_step)
        self.norm = str(norm)
        self.n_cpu = int(n_cpu)

        self.max_terms = max_terms
        self.propagate_mode = propagate_mode or "fill"

        self.exclude_generic = bool(exclude_generic)
        self.exclude_terms = set(exclude_terms or [])
        self.split = split
        self.filter_by_predictions = bool(filter_by_predictions)

        # Load ontology once (stable)
        self.go = GOOntology(valid_rel=tuple(valid_rel), allow_orphans=allow_orphans).load(
            obo_file=self.obo_file,
            ia_file=Path(ia_file) if ia_file else None,
        )

        # Full label space cached once (stable)
        self._terms_full: Dict[OntologyAspect, List[str]] = {}
        self._idx_full: Dict[OntologyAspect, Dict[str, int]] = {}
        for a in _ASPECTS:
            if not self.go.has_aspect(a):
                continue
            ids_topo, idx_topo = self.go.to_label_space(a, order="topo")
            self._terms_full[a] = ids_topo
            self._idx_full[a] = idx_topo

        # Optional “evaluation subset” (e.g., from LabelSpace artifact):
        # IMPORTANT: still a mask only; we do NOT rebuild label space.
        self._label_space_terms: Dict[OntologyAspect, List[str]] = labelspace_terms or {}

        # Build keep masks once (stable given options)
        self._keep_mask: Dict[OntologyAspect, np.ndarray] = {
            a: self._build_keep_mask(a) for a in self._terms_full.keys()
        }

        # Optionally prefilter GT proteins by prediction proteins
        predicted_protein_ids: Optional[set[str]] = None
        if self.filter_by_predictions:
            logger.info("Pre-scanning predictions (filter_by_predictions=True)...")
            predicted_protein_ids = self._prescan_prediction_files(self.pred_files)
            logger.info("Found %d unique proteins in predictions", len(predicted_protein_ids))
            logger.warning(
                "filter_by_predictions=True: GT restricted to predicted proteins. "
                "This can bias metrics if predictions are incomplete."
            )

        # Load GT (full space matrices)
        self.ground_truth = self._load_ground_truth(
            ground_truth=ground_truth,
            split=self.split,
            filter_protein_ids=predicted_protein_ids,
        )

        # Parse all predictions (full space matrices aligned to GT protein rows)
        self.predictions: Dict[Path, Dict[OntologyAspect, Prediction]] = {
            p: self._parse_prediction_file(p, self.ground_truth) for p in self.pred_files
        }

        self.metrics_calculator = MetricsCalculator(
            tau_step=self.th_step, normalization=self.norm, n_cpu=self.n_cpu
        )

    # -----------------------------
    # Masks (the main fix)
    # -----------------------------
    def _build_keep_mask(self, aspect: OntologyAspect) -> np.ndarray:
        terms = self._terms_full[aspect]
        keep = np.ones(len(terms), dtype=bool)

        if self.exclude_generic:
            excl = _EXCLUDE_GENERIC.get(aspect, set())
            if excl:
                keep &= np.array([t not in excl for t in terms], dtype=bool)

        if self.exclude_terms:
            keep &= np.array([t not in self.exclude_terms for t in terms], dtype=bool)

        # Optional labelspace (subset) → mask
        allowed = set(self._label_space_terms.get(aspect, []))
        if allowed:
            keep &= np.array([t in allowed for t in terms], dtype=bool)

        return keep

    def _masked_views(
        self,
        preds: Dict[OntologyAspect, Prediction],
        gts: Dict[OntologyAspect, GroundTruth],
    ) -> tuple[Dict[OntologyAspect, Prediction], Dict[OntologyAspect, GroundTruth]]:
        """
        Returns copies where excluded columns are zeroed/False.
        Keeps idx_topo stable (full space) => no mismatch.
        """
        out_preds: Dict[OntologyAspect, Prediction] = {}
        out_gts: Dict[OntologyAspect, GroundTruth] = {}

        for a, gt in gts.items():
            keep = self._keep_mask.get(a)
            if keep is None:
                continue
            drop = np.flatnonzero(~keep)
            if drop.size == 0:
                out_gts[a] = gt
                if a in preds:
                    out_preds[a] = preds[a]
                continue

            # GT view
            gt2 = GroundTruth(ids=gt.ids, matrix=gt.matrix.copy(), namespace=gt.namespace, idx_topo=gt.idx_topo)
            gt2.matrix[:, drop] = False
            if gt.propagated_matrix is not None:
                gt2.propagated_matrix = gt.propagated_matrix.copy()
                gt2.propagated_matrix[:, drop] = 0
            out_gts[a] = gt2

            # Pred view
            if a in preds:
                pr = preds[a]
                pr2 = Prediction(ids=pr.ids, matrix=pr.matrix.copy(), namespace=pr.namespace, idx_topo=pr.idx_topo)
                pr2.matrix[:, drop] = 0.0
                if pr.propagated_matrix is not None:
                    pr2.propagated_matrix = pr.propagated_matrix.copy()
                    pr2.propagated_matrix[:, drop] = 0.0
                out_preds[a] = pr2

        return out_preds, out_gts

    # -----------------------------
    # Ground truth loading (full space)
    # -----------------------------
    def _load_ground_truth(
        self,
        ground_truth: Union[str, Path, None],
        split: str,
        filter_protein_ids: Optional[set[str]],
    ) -> Dict[OntologyAspect, GroundTruth]:
        if ground_truth is None:
            raise ValueError("ground_truth must be a dataset name or a file path.")

        gt_path = Path(ground_truth) if isinstance(ground_truth, (str, Path)) else None
        if gt_path and gt_path.exists() and gt_path.suffix.lower() in {".tsv", ".csv", ".txt"}:
            return self._parse_ground_truth_file(gt_path, filter_protein_ids=filter_protein_ids)

        # otherwise treat as dataset name
        return self._get_ground_truth_from_manager(
            dataset_name=str(ground_truth),
            split=split,
            filter_protein_ids=filter_protein_ids,
        )

    def _build_ground_truth_from_pid2gos(
        self,
        pid2gos_per_aspect: Dict[OntologyAspect, Dict[str, List[str]]],
        replaced_count: Dict[OntologyAspect, int],
    ) -> Dict[OntologyAspect, GroundTruth]:
        gts: Dict[OntologyAspect, GroundTruth] = {}

        for a in _ASPECTS:
            if a not in self._terms_full:
                continue
            pid2gos = pid2gos_per_aspect.get(a, {})
            if not pid2gos:
                continue

            ids_topo = self._terms_full[a]
            idx_topo = self._idx_full[a]

            P, T = len(pid2gos), len(ids_topo)
            mat = np.zeros((P, T), dtype=bool)
            pid_index: Dict[str, int] = {}

            for i, (pid, gos) in enumerate(pid2gos.items()):
                pid_index[pid] = i
                for g in gos:
                    j = idx_topo.get(g)
                    if j is not None:
                        mat[i, j] = True

            gt = GroundTruth(ids=pid_index, matrix=mat, namespace=a, idx_topo=idx_topo)
            gt.propagated_matrix = self.go.propagate_matrix(
                a, gt.matrix, idx_topo=idx_topo, mode=self.propagate_mode
            )
            gts[a] = gt

            logger.info(
                "GT[%s]: proteins=%d, positives=%d, replaced_alt=%d, labels(full)=%d",
                a, len(pid_index), int(np.count_nonzero(mat)), replaced_count.get(a, 0), T
            )

        return gts

    def _get_ground_truth_from_manager(
        self,
        dataset_name: str,
        split: str,
        filter_protein_ids: Optional[set[str]],
    ) -> Dict[OntologyAspect, GroundTruth]:
        pid2gos: Dict[OntologyAspect, Dict[str, List[str]]] = {a: {} for a in _ASPECTS}
        replaced: Dict[OntologyAspect, int] = {a: 0 for a in _ASPECTS}

        mgr = ProteinDatasetManager(dataset_name=dataset_name, transform_labels=False, go_obo_path=str(self.obo_file))
        records = mgr.get_split_records(split)
        del mgr

        if filter_protein_ids is not None:
            before = len(records)
            records = [r for r in records if r.uid in filter_protein_ids]
            logger.info("Filtered GT proteins: %d/%d kept", len(records), before)

        for rec in records:
            for ann in rec.go_annotations:
                primary = self.go.primary_id(ann.term_id)
                a = self.go.aspect_of(primary)
                if a is None or a not in self._idx_full:
                    continue
                if primary not in self._idx_full[a]:
                    if primary != ann.term_id:
                        replaced[a] += 1
                    continue
                pid2gos[a].setdefault(rec.uid, []).append(primary)
                if primary != ann.term_id:
                    replaced[a] += 1

        return self._build_ground_truth_from_pid2gos(pid2gos, replaced)

    def _parse_ground_truth_file(
        self,
        gt_file: Path,
        filter_protein_ids: Optional[set[str]],
    ) -> Dict[OntologyAspect, GroundTruth]:
        pid2gos: Dict[OntologyAspect, Dict[str, List[str]]] = {a: {} for a in _ASPECTS}
        replaced: Dict[OntologyAspect, int] = {a: 0 for a in _ASPECTS}

        total = 0
        filtered = 0

        with gt_file.open("r", encoding="utf-8") as f:
            for raw in f:
                parts = raw.strip().split()
                if len(parts) < 2:
                    continue
                pid, term_in = parts[0], parts[1]
                total += 1

                if filter_protein_ids is not None and pid not in filter_protein_ids:
                    filtered += 1
                    continue

                primary = self.go.primary_id(term_in)
                a = self.go.aspect_of(primary)
                if a is None or a not in self._idx_full:
                    continue
                if primary not in self._idx_full[a]:
                    if primary != term_in:
                        replaced[a] += 1
                    continue

                pid2gos[a].setdefault(pid, []).append(primary)
                if primary != term_in:
                    replaced[a] += 1

        if filter_protein_ids is not None and filtered:
            logger.info("Filtered GT annotations: %d/%d kept", total - filtered, total)

        return self._build_ground_truth_from_pid2gos(pid2gos, replaced)

    # -----------------------------
    # Predictions parsing (full space, aligned to GT proteins)
    # -----------------------------
    def _parse_prediction_file(
        self,
        pred_file: Path,
        gts: Mapping[OntologyAspect, GroundTruth],
    ) -> Dict[OntologyAspect, Prediction]:
        logger.info("Parsing predictions from %s", pred_file)

        # Prepare matrices aligned to GT proteins, full label space columns
        matrices: Dict[OntologyAspect, np.ndarray] = {}
        ids_map: Dict[OntologyAspect, Dict[str, int]] = {}
        idx_topo = self._idx_full  # full mapping

        for a, gt in gts.items():
            ids_map[a] = dict(gt.ids)
            matrices[a] = np.zeros_like(gt.matrix, dtype=float)  # same shape as GT (P x Tfull)
            logger.info("Pred init [%s]: proteins=%d labels(full)=%d", a, len(ids_map[a]), matrices[a].shape[1])

        replaced: Dict[OntologyAspect, int] = {a: 0 for a in _ASPECTS}

        with pred_file.open("r", encoding="utf-8") as f:
            for raw in f:
                parsed = _split_pred_line(raw)
                if parsed is None:
                    continue
                pid, term_in, prob = parsed

                primary = self.go.primary_id(term_in)
                a = self.go.aspect_of(primary)
                if a is None or a not in gts:
                    continue

                row_map = ids_map[a]
                i = row_map.get(pid)
                if i is None:
                    continue

                j = idx_topo[a].get(primary)
                if j is None:
                    if primary != term_in:
                        replaced[a] += 1
                    continue

                # enforce per-protein cap if requested
                if self.max_terms is not None:
                    # Strict cap: if already at cap (>=), skip
                    if np.count_nonzero(matrices[a][i]) >= self.max_terms:
                        continue

                if primary != term_in:
                    replaced[a] += 1
                matrices[a][i, j] = max(matrices[a][i, j], prob)

        preds: Dict[OntologyAspect, Prediction] = {}
        for a, mat in matrices.items():
            if np.count_nonzero(mat) == 0:
                continue
            pr = Prediction(ids=ids_map[a], matrix=mat, namespace=a, idx_topo=idx_topo[a])
            pr.propagated_matrix = self.go.propagate_matrix(a, pr.matrix, idx_topo=idx_topo[a], mode=self.propagate_mode)
            preds[a] = pr

            logger.info(
                "Pred[%s:%s]: proteins=%d nonzero=%d replaced_alt=%d",
                a, pred_file.name, len(ids_map[a]), int(np.count_nonzero(mat)), replaced.get(a, 0)
            )

        if not preds:
            logger.warning("No usable predictions for %s (no overlap with GT?)", pred_file)
        return preds

    # -----------------------------
    # Evaluation
    # -----------------------------

    def evaluate(
        self,
        save_dir: Optional[Union[str, Path]] = None,
        term_filters: Optional[str] = None,
        plot: bool = False,
    ) -> Dict[Path, object]:
        """
        Runs evaluation for each prediction file.

        Exclusions are handled via mask views:
        - generic roots
        - exclude_terms
        - optional labelspace subset (if you add it to _build_keep_mask)

        Term slicing (depth/ia/frequency) is handled via term_slices.py and produces:
        - "All" (full masked view)
        - one result per slice from `term_filters`

        save_dir is passed through to MetricsCalculator; evaluator stays clean.
        """
        out: Dict[Path, object] = {}
        save_path = Path(save_dir) if save_dir is not None else None

        for pred_file, preds in self.predictions.items():
            logger.info("Evaluating %s", pred_file.name)
            
            # Extract model name from prediction filename (remove extension)
            model_name = pred_file.stem

            # Base masked view: generic roots / exclude_terms / labelspace subset
            preds_view, gts_view = self._masked_views(preds, self.ground_truth)
            
            # Determine file prefix for multiple models
            file_prefix = model_name if len(self.predictions) > 1 else ""

            # No term slicing requested
            if not term_filters:
                # Add "Total" key to trigger aggregation in metrics_calculator
                preds_with_total = {**preds_view, "Total": None}  # None value, just key presence matters
                gts_with_total = {**gts_view, "Total": None}
                
                # Evaluate all aspects including Total (aggregated)
                results_struct, _ = self.metrics_calculator.evaluate(
                    preds_with_total, gts_with_total, self.go, pred_file.name, save_dir=save_path, file_prefix=file_prefix
                )
                
                out[pred_file] = results_struct
                continue
                # Add "Total" key to trigger aggregation in metrics_calculator
                preds_with_total = {**preds_view, "Total": None}  # None value, just key presence matters
                gts_with_total = {**gts_view, "Total": None}
                
                # Evaluate all aspects including Total (aggregated)
                results_struct, _ = self.metrics_calculator.evaluate(
                    preds_with_total, gts_with_total, self.go, pred_file.name, save_dir=save_path, file_prefix=file_prefix
                )
                
                out[pred_file] = results_struct
                continue

            # Term slicing requested: we need df_terms once

            # Save "All" (unfiltered) to proper location
            all_dir = None
            if save_path is not None:
                all_dir = save_path / "term_filtered" / "All"
                all_dir.mkdir(parents=True, exist_ok=True)

            full_results, df_terms = self.metrics_calculator.evaluate(
                preds_view, gts_view, self.go, pred_file.name, save_dir=all_dir, file_prefix=file_prefix
            )

            # If metric calc didn't return term table, degrade gracefully
            if df_terms is None or getattr(df_terms, "empty", True):
                logger.warning("No per-term dataframe returned; skipping term slicing.")
                out[pred_file] = full_results
                continue

            # Build slices: each chunk in spec -> one TermSlice (no cartesian product)
            try:
                slices = build_slices_from_df_terms(df_terms, spec=term_filters)
            except Exception as e:
                logger.warning("Failed to build term slices (%s). Returning full results only.", e)
                out[pred_file] = full_results
                continue

            file_results: Dict[str, object] = {"All": full_results}

            # Re-evaluate per slice by masking columns (no idx_topo changes)
            for s in slices:
                slice_name = s.name
                logger.info("Term slice: %s", slice_name)

                keep_mask_by_aspect: Dict[str, np.ndarray] = {}

                for aspect, gt in gts_view.items():
                    keep_terms = s.keep_terms.get(aspect, set())
                    
                    # Use labelspace subset if defined, otherwise use full terms
                    full_terms = self._label_space_terms.get(aspect) or self._terms_full.get(aspect, [])
                    
                    if not keep_terms:
                        # No terms for this aspect in this slice -> keep nothing
                        # (mask all columns)
                        keep_mask_by_aspect[aspect] = np.zeros(len(full_terms), dtype=bool)
                        continue

                    if not full_terms:
                        continue

                    keep_mask_by_aspect[aspect] = build_keep_mask_from_terms(
                        idx_topo=gt.idx_topo,
                        full_terms_in_order=full_terms,
                        keep_terms=keep_terms,
                    )

                sliced_preds, sliced_gts = apply_column_mask_views(
                    preds=preds_view,
                    gts=gts_view,
                    keep_mask_by_aspect=keep_mask_by_aspect,
                )

                slice_dir = None
                if save_path is not None:
                    # safe-ish folder name
                    safe = "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in slice_name)
                    slice_dir = save_path / "term_filtered" / safe
                    slice_dir.mkdir(parents=True, exist_ok=True)

                res, _ = self.metrics_calculator.evaluate(
                    sliced_preds, sliced_gts, self.go, pred_file.name, save_dir=slice_dir, file_prefix=file_prefix
                )
                file_results[slice_name] = res

            out[pred_file] = file_results

        # Generate plots if requested
        if plot and save_path is not None:
            logger.info("Generating plots...")
            generate_all_plots(save_path)

        return out
