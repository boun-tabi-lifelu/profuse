import logging
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from profuse.data.goontology import GOOntology, OntologyAspect
from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.evaluation.metrics_calculator import MetricsCalculator
from profuse.evaluation.schema import GroundTruth, Prediction
from profuse.evaluation.schema import Prediction, GroundTruth
from profuse.evaluation.plotting import generate_all_plots
from profuse.evaluation.test_subsets import TestSubsetManifest, sanitize_view_name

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
        test_subset_manifest: Optional[Union[str, Path]] = None,
        test_subsets: Optional[Sequence[str]] = None,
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
        self.test_subset_manifest = (
            TestSubsetManifest.from_csv(test_subset_manifest)
            if test_subset_manifest is not None
            else None
        )
        self.requested_test_subsets = [str(name).strip() for name in (test_subsets or []) if str(name).strip()]
        if self.requested_test_subsets and self.test_subset_manifest is None:
            raise ValueError(
                "Requested test subsets but no test subset manifest was provided. "
                "Pass --test-subset-manifest <test.csv>."
            )
        self.selected_test_subsets = (
            self.test_subset_manifest.selected_subset_names(self.requested_test_subsets)
            if self.test_subset_manifest is not None
            else []
        )
        if self.test_subset_manifest is not None:
            logger.info(
                "Loaded test subset manifest %s with subset columns: %s",
                self.test_subset_manifest.path,
                ", ".join(self.test_subset_manifest.subset_names),
            )
            logger.info(
                "Evaluating protein subset views: %s",
                ", ".join(self.selected_test_subsets) if self.selected_test_subsets else "none",
            )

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

    @staticmethod
    def _ordered_protein_ids(ids_map: Mapping[str, int]) -> List[str]:
        return [uid for uid, _ in sorted(ids_map.items(), key=lambda item: item[1])]

    @staticmethod
    def _copy_ground_truth_rows(gt: GroundTruth, protein_ids: Sequence[str]) -> GroundTruth:
        row_idx = np.array([gt.ids[uid] for uid in protein_ids], dtype=int)
        ids = {uid: idx for idx, uid in enumerate(protein_ids)}
        gt_copy = GroundTruth(
            ids=ids,
            matrix=gt.matrix[row_idx].copy(),
            namespace=gt.namespace,
            idx_topo=gt.idx_topo,
        )
        if gt.propagated_matrix is not None:
            gt_copy.propagated_matrix = gt.propagated_matrix[row_idx].copy()
        return gt_copy

    @staticmethod
    def _copy_prediction_rows(pred: Prediction, protein_ids: Sequence[str]) -> Prediction:
        row_idx = np.array([pred.ids[uid] for uid in protein_ids], dtype=int)
        ids = {uid: idx for idx, uid in enumerate(protein_ids)}
        pred_copy = Prediction(
            ids=ids,
            matrix=pred.matrix[row_idx].copy(),
            namespace=pred.namespace,
            idx_topo=pred.idx_topo,
        )
        if pred.propagated_matrix is not None:
            pred_copy.propagated_matrix = pred.propagated_matrix[row_idx].copy()
        return pred_copy

    def _apply_protein_subset_view(
        self,
        preds: Dict[OntologyAspect, Prediction],
        gts: Dict[OntologyAspect, GroundTruth],
        protein_ids: Optional[Set[str]],
        *,
        view_name: str,
    ) -> tuple[Dict[OntologyAspect, Prediction], Dict[OntologyAspect, GroundTruth]]:
        if protein_ids is None:
            return preds, gts

        out_preds: Dict[OntologyAspect, Prediction] = {}
        out_gts: Dict[OntologyAspect, GroundTruth] = {}
        matched_counts: Dict[str, int] = {}

        for aspect, gt in gts.items():
            matching_ids = [
                uid for uid in self._ordered_protein_ids(gt.ids)
                if uid in protein_ids
            ]
            if not matching_ids:
                continue

            out_gts[aspect] = self._copy_ground_truth_rows(gt, matching_ids)
            matched_counts[aspect] = len(matching_ids)

            pred = preds.get(aspect)
            if pred is not None:
                pred_matching_ids = [uid for uid in matching_ids if uid in pred.ids]
                if pred_matching_ids:
                    out_preds[aspect] = self._copy_prediction_rows(pred, pred_matching_ids)

        logger.info(
            "Protein subset view %s matched GT proteins: %s",
            view_name,
            ", ".join(f"{aspect}={count}" for aspect, count in sorted(matched_counts.items())) or "none",
        )
        return out_preds, out_gts

    @staticmethod
    def _normalize_term_view_name(slice_name: str) -> str:
        match = re.fullmatch(r"([^:]+):([^-]+)-(.+)", slice_name)
        if not match:
            return sanitize_view_name(slice_name)

        prop, lo_raw, hi_raw = match.groups()

        def _normalize_number(raw: str) -> str:
            raw = raw.strip().lower()
            if raw == "max":
                return "max"
            try:
                value = float(raw)
            except ValueError:
                return sanitize_view_name(raw)
            if value.is_integer():
                return str(int(value))
            return str(value).rstrip("0").rstrip(".").replace(".", "p")

        return f"{sanitize_view_name(prop)}_{_normalize_number(lo_raw)}_{_normalize_number(hi_raw)}"

    def _compose_view_name(
        self,
        *,
        subset_name: Optional[str] = None,
        term_slice_name: Optional[str] = None,
    ) -> str:
        base = "All" if subset_name is None else f"subset:{subset_name}"
        if term_slice_name is None:
            return base
        return f"{base}|terms:{self._normalize_term_view_name(term_slice_name)}"

    def _resolve_view_save_dir(
        self,
        save_path: Optional[Path],
        *,
        view_name: str,
        use_view_dirs: bool,
    ) -> Optional[Path]:
        if save_path is None:
            return None
        if not use_view_dirs and view_name == "All":
            save_path.mkdir(parents=True, exist_ok=True)
            return save_path
        view_dir = save_path / sanitize_view_name(view_name)
        view_dir.mkdir(parents=True, exist_ok=True)
        return view_dir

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

        # if ground_truth is not a file path, treat it as a dataset name and load via manager
        # if it's a directory, give source as dir, otherwise None to use default manager behavior
        if gt_path and gt_path.is_dir():
            source = str(gt_path)
            dataset_name = gt_path.name
        else:
            source = None
            dataset_name = str(ground_truth)

        return self._get_ground_truth_from_manager(
            dataset_name=dataset_name,
            split=split,
            filter_protein_ids=filter_protein_ids,
            source=source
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
        source: Optional[str] = None,
    ) -> Dict[OntologyAspect, GroundTruth]:
        pid2gos: Dict[OntologyAspect, Dict[str, List[str]]] = {a: {} for a in _ASPECTS}
        replaced: Dict[OntologyAspect, int] = {a: 0 for a in _ASPECTS}

        mgr = ProteinDatasetManager(source=source, dataset_name=dataset_name, transform_labels=False, go_obo_path=str(self.obo_file))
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

            protein_views: List[Tuple[str, Dict[OntologyAspect, Prediction], Dict[OntologyAspect, GroundTruth]]] = [
                ("All", preds_view, gts_view)
            ]
            if self.test_subset_manifest is not None:
                for subset_name, subset_ids in self.test_subset_manifest.selected_subset_members(
                    self.selected_test_subsets
                ).items():
                    view_name = self._compose_view_name(subset_name=subset_name)
                    subset_preds, subset_gts = self._apply_protein_subset_view(
                        preds_view,
                        gts_view,
                        subset_ids,
                        view_name=view_name,
                    )
                    protein_views.append((view_name, subset_preds, subset_gts))

            use_view_dirs = save_path is not None and (
                len(protein_views) > 1 or bool(term_filters)
            )
            file_results: Dict[str, object] = {}

            for view_name, view_preds, view_gts in protein_views:
                logger.info("Evaluating protein view %s for %s", view_name, pred_file.name)
                base_view_dir = self._resolve_view_save_dir(
                    save_path,
                    view_name=view_name,
                    use_view_dirs=use_view_dirs,
                )

                if not term_filters:
                    results_struct, _ = self.metrics_calculator.evaluate(
                        view_preds,
                        view_gts,
                        self.go,
                        pred_file.name,
                        save_dir=base_view_dir,
                        file_prefix=file_prefix,
                    )
                    file_results[view_name] = results_struct
                    continue

                full_results, df_terms = self.metrics_calculator.evaluate(
                    view_preds,
                    view_gts,
                    self.go,
                    pred_file.name,
                    save_dir=base_view_dir,
                    file_prefix=file_prefix,
                )
                file_results[view_name] = full_results

                if df_terms is None or getattr(df_terms, "empty", True):
                    logger.warning(
                        "No per-term dataframe returned for %s; skipping term slices.",
                        view_name,
                    )
                    continue

                try:
                    slices = build_slices_from_df_terms(df_terms, spec=term_filters)
                except Exception as exc:
                    logger.warning(
                        "Failed to build term slices for %s (%s). Returning base view only.",
                        view_name,
                        exc,
                    )
                    continue

                for term_slice in slices:
                    keep_mask_by_aspect: Dict[str, np.ndarray] = {}
                    logger.info("Term slice for %s: %s", view_name, term_slice.name)

                    for aspect, gt in view_gts.items():
                        keep_terms = term_slice.keep_terms.get(aspect, set())
                        full_terms = self._label_space_terms.get(aspect) or self._terms_full.get(aspect, [])

                        if not keep_terms:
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
                        preds=view_preds,
                        gts=view_gts,
                        keep_mask_by_aspect=keep_mask_by_aspect,
                    )

                    slice_view_name = self._compose_view_name(
                        subset_name=None if view_name == "All" else view_name.split(":", 1)[1],
                        term_slice_name=term_slice.name,
                    )
                    slice_dir = self._resolve_view_save_dir(
                        save_path,
                        view_name=slice_view_name,
                        use_view_dirs=True,
                    )
                    res, _ = self.metrics_calculator.evaluate(
                        sliced_preds,
                        sliced_gts,
                        self.go,
                        pred_file.name,
                        save_dir=slice_dir,
                        file_prefix=file_prefix,
                    )
                    file_results[slice_view_name] = res

            if len(file_results) == 1 and "All" in file_results and not term_filters:
                out[pred_file] = file_results["All"]
            else:
                out[pred_file] = file_results

        # Generate plots if requested
        if plot and save_path is not None:
            logger.info("Generating plots...")
            generate_all_plots(save_path)

        return out
