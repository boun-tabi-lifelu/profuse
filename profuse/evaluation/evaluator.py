import logging
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from profuse.data.goontology import GOOntology, OntologyAspect
from profuse.data.dataset_manager import ProteinDatasetManager
from profuse.evaluation.metrics_calculator import MetricsCalculator
from profuse.evaluation.schema import GroundTruth, Prediction
from profuse.evaluation.plotting import generate_all_plots
from profuse.evaluation.test_subsets import TestSubsetManifest, sanitize_view_name
import pandas as pd
from profuse.label_space import load_prediction_label_map

logger = logging.getLogger(__name__)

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
    spec_requires_train_frequency,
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


def _sample_skip_counts(items: Mapping[str, int], limit: int = 5) -> str:
    """Render a stable small sample from a skip counter for logging."""
    sample = sorted(items.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return ", ".join(f"{key}({count})" for key, count in sample)


def _matrix_summary(items: Mapping[OntologyAspect, Union[GroundTruth, Prediction]]) -> Dict[str, str]:
    """Summarize per-aspect matrix shapes for concise evaluator logs."""
    summary: Dict[str, str] = {}
    for aspect, item in items.items():
        summary[str(aspect)] = f"proteins={len(item.ids)} labels={item.matrix.shape[1]}"
    return summary


class Evaluator:
    """
    Evaluate GO predictions against ground truth with optional threshold and term slicing.

    Design principles:
    1) Label space is always built in full ontology topological order.
    2) Ground truth and predictions are aligned to that full label space.
    3) Exclusions/slices are implemented as masks, not by rebuilding indices.

    This keeps matrix alignment stable and allows threshold and term-slice evaluations
    to share a single orchestration path.
    """

    @staticmethod
    def _collect_prediction_files(
        predictions: Union[str, Path, Sequence[Union[str, Path]]]
    ) -> List[Path]:
        """Normalize prediction input into an explicit file list."""
        if isinstance(predictions, (str, Path)):
            p = Path(predictions)
            if p.is_dir():
                files = sorted(
                    file
                    for pattern in ("*.tsv", "*.csv")
                    for file in p.rglob(pattern)
                    if file.is_file()
                )
                if not files:
                    raise ValueError(
                        f"prediction directory does not contain any *.tsv or *.csv files: {p}"
                    )
                return files
            if p.is_file():
                return [p]
            raise ValueError(f"predictions path does not exist: {p}")
        # Sequence[str|Path]
        return [Path(x) for x in predictions]

    @staticmethod
    def _pair_threshold_prediction_files(
        pred_files: Sequence[Path],
        threshold_predictions: Optional[Union[str, Path, Sequence[Union[str, Path]]]],
    ) -> Dict[Path, Path]:
        """
        Map each main prediction file to the file used for threshold selection.

        Rules:
        - no threshold predictions provided: reuse the main prediction files
        - single main prediction file: require exactly one threshold file
        - multiple main prediction files: require filename-based matching
        """
        if threshold_predictions is None:
            return {pred_file: pred_file for pred_file in pred_files}

        threshold_files = Evaluator._collect_prediction_files(threshold_predictions)
        if not threshold_files:
            raise ValueError("threshold_predictions did not resolve to any prediction files")

        if len(pred_files) == 1:
            if len(threshold_files) != 1:
                raise ValueError(
                    "A single evaluation prediction file requires exactly one "
                    "threshold prediction file."
                )
            return {pred_files[0]: threshold_files[0]}

        pred_by_name: Dict[str, Path] = {}
        for pred_file in pred_files:
            if pred_file.name in pred_by_name:
                raise ValueError(
                    "Cannot pair multiple prediction files by name because at least two "
                    f"evaluation files share the same basename: {pred_file.name}"
                )
            pred_by_name[pred_file.name] = pred_file

        threshold_by_name: Dict[str, Path] = {}
        for threshold_file in threshold_files:
            if threshold_file.name in threshold_by_name:
                raise ValueError(
                    "Cannot pair threshold prediction files by name because at least two "
                    f"threshold files share the same basename: {threshold_file.name}"
                )
            threshold_by_name[threshold_file.name] = threshold_file

        missing = sorted(set(pred_by_name) - set(threshold_by_name))
        extra = sorted(set(threshold_by_name) - set(pred_by_name))
        if missing or extra:
            parts: List[str] = [
                "When evaluating multiple prediction files, threshold prediction files "
                "must use the same filenames as the main prediction files."
            ]
            if missing:
                parts.append(f"Missing matches for: {', '.join(missing)}.")
            if extra:
                parts.append(f"Unmatched threshold files: {', '.join(extra)}.")
            raise ValueError(" ".join(parts))

        return {
            pred_file: threshold_by_name[pred_file.name]
            for pred_file in pred_files
        }

    @staticmethod
    def _prescan_prediction_files(pred_files: List[Path]) -> set[str]:
        """Read prediction files once to collect unique protein ids."""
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
        threshold_split: Optional[str] = None,
        threshold_predictions: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        # optional future: labelspace_terms_by_aspect to enforce evaluation subset
        labelspace_terms: Optional[Dict[OntologyAspect, List[str]]] = None,
        train_annotations: Union[str, Path, None] = None,
    ):
        """
        Build evaluator state, parse files, and prepare optional threshold split data.

        Args:
            obo_file: GO ontology file.
            predictions: Prediction file, directory, or list of files.
            ground_truth: GT file or dataset name/path loadable by dataset manager.
            ia_file: Optional IA file used by ontology/weighted metrics.
            valid_rel: GO edge types used in ontology propagation.
            allow_orphans: Keep orphan nodes in ontology graph.
            max_terms: Optional per-protein cap while reading prediction rows.
            propagate_mode: Propagation mode passed to ontology.
            th_step: Threshold grid step used by metrics calculator.
            norm: Normalization mode for CAFA-like metrics.
            n_cpu: Worker count hint for metrics computation.
            exclude_generic: Drop ontology root terms via masking.
            exclude_terms: Explicit GO terms to mask out.
            split: Main evaluation split.
            filter_by_predictions: Restrict GT proteins to predicted proteins.
            test_subset_manifest: Optional `test.csv` manifest for protein subset views.
            test_subsets: Optional subset column names to evaluate from the manifest.
            threshold_split: Optional split used to choose best taus.
            threshold_predictions: Optional prediction file(s) used only for threshold selection.
            labelspace_terms: Optional per-aspect term subset mask.
            train_annotations: Source of training annotations for `frequency` term filters:
                a `<protein> <go_term>` file or a dataset name/path. Defaults to the train
                split of `ground_truth` when it is a dataset or benchmark.
        """
        self.obo_file = Path(obo_file)
        self.pred_files = self._collect_prediction_files(predictions)
        self.threshold_prediction_files = self._pair_threshold_prediction_files(
            self.pred_files,
            threshold_predictions,
        )

        self.th_step = float(th_step)
        self.norm = str(norm)
        self.n_cpu = int(n_cpu)

        self.max_terms = max_terms
        self.propagate_mode = propagate_mode or "fill"

        self.exclude_generic = bool(exclude_generic)
        self.exclude_terms = set(exclude_terms or [])
        self.split = split
        self._ground_truth_source = ground_truth
        self._train_annotations_source = train_annotations
        self._train_frequency: Optional[Dict[OntologyAspect, Dict[str, int]]] = None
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
        self.threshold_split = threshold_split
        logger.info(
            "Initializing evaluator: prediction_files=%d split=%s threshold_split=%s "
            "filter_by_predictions=%s max_terms=%s",
            len(self.pred_files),
            self.split,
            self.threshold_split or "none",
            self.filter_by_predictions,
            self.max_terms if self.max_terms is not None else "none",
        )
        logger.info(
            "Evaluator resources: go_obo=%s ia_file=%s",
            self.obo_file,
            ia_file if ia_file else "none",
        )

        self.go = GOOntology(valid_rel=tuple(valid_rel), allow_orphans=allow_orphans).load(
            obo_file=self.obo_file,
            ia_file=Path(ia_file) if ia_file else None,
        )

        self._terms_full: Dict[OntologyAspect, List[str]] = {}
        self._idx_full: Dict[OntologyAspect, Dict[str, int]] = {}
        for a in _ASPECTS:
            if not self.go.has_aspect(a):
                continue
            ids_topo, idx_topo = self.go.to_label_space(a, order="topo")
            self._terms_full[a] = ids_topo
            self._idx_full[a] = idx_topo
        self._term_aspect_from_label_space: Dict[str, OntologyAspect] = {}
        for aspect, idx_topo in self._idx_full.items():
            for term_id in idx_topo:
                existing = self._term_aspect_from_label_space.get(term_id)
                if existing is not None and existing != aspect:
                    raise ValueError(
                        f"GO term {term_id} appears in multiple evaluator label spaces: "
                        f"{existing} and {aspect}."
                    )
                self._term_aspect_from_label_space[term_id] = aspect
        logger.info(
            "Loaded evaluation label spaces: %s",
            {aspect: len(terms) for aspect, terms in self._terms_full.items()},
        )

        self._label_space_terms: Dict[OntologyAspect, List[str]] = labelspace_terms or {}

        self._keep_mask: Dict[OntologyAspect, np.ndarray] = {
            a: self._build_keep_mask(a) for a in self._terms_full.keys()
        }

        predicted_protein_ids: Optional[set[str]] = None
        if self.filter_by_predictions:
            logger.info("Pre-scanning predictions (filter_by_predictions=True)...")
            predicted_protein_ids = self._prescan_prediction_files(self.pred_files)
            logger.info("Found %d unique proteins in predictions", len(predicted_protein_ids))
            logger.warning(
                "filter_by_predictions=True: GT restricted to predicted proteins. "
                "This can bias metrics if predictions are incomplete."
            )

        self.ground_truth = self._load_ground_truth(
            ground_truth=ground_truth,
            split=self.split,
            filter_protein_ids=predicted_protein_ids,
        )
        logger.info(
            "Loaded ground truth for split '%s': %s",
            self.split,
            _matrix_summary(self.ground_truth),
        )

        self.predictions: Dict[Path, Dict[OntologyAspect, Prediction]] = {
            p: self._parse_prediction_file(p, self.ground_truth) for p in self.pred_files
        }
        logger.info(
            "Parsed prediction files: %s",
            {pred_file.name: list(preds.keys()) for pred_file, preds in self.predictions.items()},
        )

        self.threshold_ground_truth: Optional[Dict[OntologyAspect, GroundTruth]] = None
        self.threshold_predictions: Optional[Dict[Path, Dict[OntologyAspect, Prediction]]] = None
        if self.threshold_split:
            if self.threshold_split == self.split:
                logger.info(
                    "threshold_split '%s' equals evaluation split '%s'; using evaluation split thresholds",
                    self.threshold_split,
                    self.split,
                )
                self.threshold_split = None
            else:
                try:
                    threshold_predicted_protein_ids = predicted_protein_ids
                    threshold_pred_files = list(dict.fromkeys(self.threshold_prediction_files.values()))
                    if self.filter_by_predictions and threshold_pred_files != self.pred_files:
                        logger.info(
                            "Pre-scanning threshold prediction files for split '%s' "
                            "(filter_by_predictions=True)...",
                            self.threshold_split,
                        )
                        threshold_predicted_protein_ids = self._prescan_prediction_files(threshold_pred_files)
                        logger.info(
                            "Found %d unique proteins in threshold predictions",
                            len(threshold_predicted_protein_ids),
                        )

                    self.threshold_ground_truth = self._load_ground_truth(
                        ground_truth=ground_truth,
                        split=self.threshold_split,
                        filter_protein_ids=threshold_predicted_protein_ids,
                    )
                    self.threshold_predictions = {
                        pred_file: self._parse_prediction_file(threshold_pred_file, self.threshold_ground_truth)
                        for pred_file, threshold_pred_file in self.threshold_prediction_files.items()
                    }
                    separate_threshold_files = {
                        pred_file.name: threshold_pred_file.name
                        for pred_file, threshold_pred_file in self.threshold_prediction_files.items()
                        if pred_file != threshold_pred_file
                    }
                    if separate_threshold_files:
                        logger.info(
                            "Using separate threshold prediction files: %s",
                            separate_threshold_files,
                        )
                    logger.info(
                        "Loaded threshold split '%s' for threshold selection: %s",
                        self.threshold_split,
                        _matrix_summary(self.threshold_ground_truth),
                    )
                except Exception as e:
                    logger.warning(
                        "Could not load threshold split '%s': %s. Falling back to evaluation split thresholds.",
                        self.threshold_split,
                        e,
                    )
                    self.threshold_split = None
                    self.threshold_ground_truth = None
                    self.threshold_predictions = None

        self.metrics_calculator = MetricsCalculator(
            tau_step=self.th_step, normalization=self.norm, n_cpu=self.n_cpu
        )

    def _resolve_primary_and_aspect(
        self,
        go_id: str,
    ) -> tuple[str, Optional[OntologyAspect], bool]:
        """
        Resolve a GO term to its primary ID and evaluation aspect.

        When ontology namespace lookup fails, fall back to the evaluator label-space
        mapping so valid terms in the benchmark head are still assigned correctly.
        """
        primary = self.go.primary_id(go_id)
        aspect = self.go.aspect_of(primary)

        if aspect in self._idx_full and primary in self._idx_full[aspect]:
            return primary, aspect, False

        fallback = self._term_aspect_from_label_space.get(primary)
        if fallback is not None:
            return primary, fallback, aspect != fallback

        if aspect in self._idx_full:
            return primary, aspect, False

        return primary, None, False

    # -----------------------------
    # Masks (the main fix)
    # -----------------------------
    def _build_keep_mask(self, aspect: OntologyAspect) -> np.ndarray:
        """Build a per-aspect boolean mask after exclusions and optional label subset."""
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

    def _build_protein_views(
        self,
        preds: Dict[OntologyAspect, Prediction],
        gts: Dict[OntologyAspect, GroundTruth],
    ) -> List[Tuple[Optional[str], str, Dict[OntologyAspect, Prediction], Dict[OntologyAspect, GroundTruth]]]:
        protein_views: List[
            Tuple[Optional[str], str, Dict[OntologyAspect, Prediction], Dict[OntologyAspect, GroundTruth]]
        ] = [(None, "All", preds, gts)]

        if self.test_subset_manifest is None:
            return protein_views

        for subset_name, subset_ids in self.test_subset_manifest.selected_subset_members(
            self.selected_test_subsets
        ).items():
            view_name = self._compose_view_name(subset_name=subset_name)
            subset_preds, subset_gts = self._apply_protein_subset_view(
                preds,
                gts,
                subset_ids,
                view_name=view_name,
            )
            protein_views.append((subset_name, view_name, subset_preds, subset_gts))

        return protein_views

    # -----------------------------
    # Ground truth loading (full space)
    # -----------------------------
    def _load_ground_truth(
        self,
        ground_truth: Union[str, Path, None],
        split: str,
        filter_protein_ids: Optional[set[str]],
    ) -> Dict[OntologyAspect, GroundTruth]:
        """Load ground truth from a flat file or a dataset-manager source."""
        if ground_truth is None:
            raise ValueError("ground_truth must be a dataset name or a file path.")

        gt_path = Path(ground_truth) if isinstance(ground_truth, (str, Path)) else None
        if gt_path and gt_path.exists() and gt_path.suffix.lower() in {".tsv", ".csv", ".txt"}:
            if split != self.split:
                raise ValueError(
                    f"Ground truth file {gt_path} is a single flat annotation file and "
                    f"cannot provide a separate '{split}' split. Use a dataset or benchmark "
                    "source with explicit train/val/test splits for --threshold-split."
                )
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
        """Convert `{aspect -> {protein -> [terms]}}` into aligned GT matrices."""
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
        """Load GT records from `ProteinDatasetManager` and build per-aspect matrices."""
        pid2gos: Dict[OntologyAspect, Dict[str, List[str]]] = {a: {} for a in _ASPECTS}
        replaced: Dict[OntologyAspect, int] = {a: 0 for a in _ASPECTS}
        recovered_aspects = 0

        mgr = ProteinDatasetManager(source=source, dataset_name=dataset_name, transform_labels=False, go_obo_path=str(self.obo_file))
        records = mgr.get_split_records(split)
        if not records:
            available_split_counts = {
                candidate_split: len(mgr.get_split_records(candidate_split))
                for candidate_split in ("train", "val", "test")
            }
            del mgr
            raise ValueError(
                f"Dataset '{dataset_name}' does not expose split '{split}'. "
                f"Available split counts: {available_split_counts}. "
                "If you want validation metrics, use a benchmark with an explicit train/val split "
                "(for example a '*_tv' variant) or evaluate an existing persisted split."
            )
        del mgr

        if filter_protein_ids is not None:
            before = len(records)
            records = [r for r in records if r.uid in filter_protein_ids]
            logger.info("Filtered GT proteins: %d/%d kept", len(records), before)

        for rec in records:
            for ann in rec.go_annotations:
                primary, a, recovered = self._resolve_primary_and_aspect(ann.term_id)
                if recovered:
                    recovered_aspects += 1
                if a is None or a not in self._idx_full:
                    continue
                if primary not in self._idx_full[a]:
                    if primary != ann.term_id:
                        replaced[a] += 1
                    continue
                pid2gos[a].setdefault(rec.uid, []).append(primary)
                if primary != ann.term_id:
                    replaced[a] += 1

        if recovered_aspects:
            logger.info(
                "Recovered %d GT annotations via evaluator label-space aspect fallback",
                recovered_aspects,
            )

        return self._build_ground_truth_from_pid2gos(pid2gos, replaced)

    def _parse_ground_truth_file(
        self,
        gt_file: Path,
        filter_protein_ids: Optional[set[str]],
    ) -> Dict[OntologyAspect, GroundTruth]:
        """Parse `<protein> <go_term>` GT lines and return per-aspect GT matrices."""
        pid2gos: Dict[OntologyAspect, Dict[str, List[str]]] = {a: {} for a in _ASPECTS}
        replaced: Dict[OntologyAspect, int] = {a: 0 for a in _ASPECTS}
        recovered_aspects = 0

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

                primary, a, recovered = self._resolve_primary_and_aspect(term_in)
                if recovered:
                    recovered_aspects += 1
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
        if recovered_aspects:
            logger.info(
                "Recovered %d GT file annotations via evaluator label-space aspect fallback",
                recovered_aspects,
            )

        return self._build_ground_truth_from_pid2gos(pid2gos, replaced)

    def _load_train_term_frequency(self) -> Dict[OntologyAspect, Dict[str, int]]:
        """
        Count training proteins annotated with each term, after true-path propagation.

        Reads `train_annotations` when given, otherwise the train split of the evaluated
        dataset/benchmark. Flat ground-truth files have no train split and need
        `train_annotations`.
        """
        if self._train_frequency is not None:
            return self._train_frequency

        explicit = self._train_annotations_source is not None
        source = self._train_annotations_source if explicit else self._ground_truth_source
        src_path = Path(source) if isinstance(source, (str, Path)) else None
        pid2gos: Dict[OntologyAspect, Dict[str, Set[str]]] = {a: {} for a in _ASPECTS}

        def add(pid: str, term_in: str) -> None:
            primary, a, _ = self._resolve_primary_and_aspect(term_in)
            if a is None or primary not in self._idx_full.get(a, {}):
                return
            pid2gos[a].setdefault(pid, set()).add(primary)

        if src_path and src_path.is_file():
            if not explicit:
                raise ValueError(
                    f"'frequency' term filters count training annotations, but ground truth "
                    f"{src_path} is a flat file without a train split. Pass train_annotations "
                    "(--train-annotations), or use 'support:' to bin by ground-truth positives."
                )
            with src_path.open("r", encoding="utf-8") as f:
                for raw in f:
                    parts = raw.strip().split()
                    if len(parts) >= 2:
                        add(parts[0], parts[1])
        else:
            if src_path and src_path.is_dir():
                mgr_source, dataset_name = str(src_path), src_path.name
            else:
                mgr_source, dataset_name = None, str(source)
            mgr = ProteinDatasetManager(
                source=mgr_source,
                dataset_name=dataset_name,
                transform_labels=False,
                go_obo_path=str(self.obo_file),
            )
            records = mgr.get_split_records("train")
            del mgr
            if not records:
                raise ValueError(
                    f"'frequency' term filters need training annotations, but dataset "
                    f"'{dataset_name}' has no train split. Pass train_annotations (--train-annotations)."
                )
            for rec in records:
                for ann in rec.go_annotations:
                    add(rec.uid, ann.term_id)

        freq: Dict[OntologyAspect, Dict[str, int]] = {}
        for a, per_protein in pid2gos.items():
            counts: Counter = Counter()
            for gos in per_protein.values():
                counts.update(self.go.propagate_set(a, gos))
            freq[a] = dict(counts)
        logger.info(
            "Training term frequency from %s: proteins per aspect=%s",
            source,
            {a: len(per_protein) for a, per_protein in pid2gos.items()},
        )
        self._train_frequency = freq
        return freq

    def _add_train_frequency_column(self, metrics_terms_df: Optional[pd.DataFrame]) -> None:
        """Attach `train_frequency` to the per-term dataframe when it has been loaded."""
        if self._train_frequency is None or metrics_terms_df is None or metrics_terms_df.empty:
            return
        metrics_terms_df["train_frequency"] = [
            self._train_frequency.get(ns, {}).get(term_id, 0)
            for ns, term_id in zip(metrics_terms_df["ns"], metrics_terms_df["term_id"])
        ]

    # -----------------------------
    # Predictions parsing (full space, aligned to GT proteins)
    # -----------------------------
    def _parse_prediction_file(
        self,
        pred_file: Path,
        gts: Mapping[OntologyAspect, GroundTruth],
    ) -> Dict[OntologyAspect, Prediction]:
        """
        Parse one prediction file into GT-aligned matrices in full label space.

        Invalid rows, proteins outside GT, and terms outside label space are skipped
        and summarized in logs.
        """
        logger.info("Parsing predictions from %s", pred_file)

        matrices: Dict[OntologyAspect, np.ndarray] = {}
        ids_map: Dict[OntologyAspect, Dict[str, int]] = {}
        idx_topo = self._idx_full
        used_terms: Dict[OntologyAspect, set[str]] = {a: set() for a in _ASPECTS}
        recovered_declared_aspects = 0

        declared_label2id = load_prediction_label_map(pred_file)
        declared_terms_by_aspect: Optional[Dict[OntologyAspect, set[str]]] = None
        if declared_label2id:
            declared_terms_by_aspect = {a: set() for a in _ASPECTS}
            for term in declared_label2id:
                primary, aspect, recovered = self._resolve_primary_and_aspect(term)
                if recovered:
                    recovered_declared_aspects += 1
                if aspect is None or aspect not in self._idx_full:
                    continue
                if primary in self._idx_full[aspect]:
                    declared_terms_by_aspect[aspect].add(primary)

        for a, gt in gts.items():
            ids_map[a] = dict(gt.ids)
            matrices[a] = np.zeros_like(gt.matrix, dtype=float)
            logger.info("Pred init [%s]: proteins=%d labels(full)=%d", a, len(ids_map[a]), matrices[a].shape[1])

        replaced: Dict[OntologyAspect, int] = {a: 0 for a in _ASPECTS}
        skipped_unknown_proteins: Dict[str, int] = {}
        skipped_unknown_terms: Dict[str, int] = {}
        skipped_unknown_aspects: Dict[str, int] = {}
        recovered_prediction_aspects = 0

        with pred_file.open("r", encoding="utf-8") as f:
            for raw in f:
                parsed = _split_pred_line(raw)
                if parsed is None:
                    continue
                pid, term_in, prob = parsed

                primary, a, recovered = self._resolve_primary_and_aspect(term_in)
                if recovered:
                    recovered_prediction_aspects += 1
                if a is None or a not in gts:
                    skipped_unknown_aspects[term_in] = skipped_unknown_aspects.get(term_in, 0) + 1
                    continue

                row_map = ids_map[a]
                i = row_map.get(pid)
                if i is None:
                    skipped_unknown_proteins[pid] = skipped_unknown_proteins.get(pid, 0) + 1
                    continue

                j = idx_topo[a].get(primary)
                if j is None:
                    if primary != term_in:
                        replaced[a] += 1
                    skipped_unknown_terms[term_in] = skipped_unknown_terms.get(term_in, 0) + 1
                    continue

                if self.max_terms is not None:
                    if np.count_nonzero(matrices[a][i]) >= self.max_terms:
                        continue

                if primary != term_in:
                    replaced[a] += 1
                matrices[a][i, j] = max(matrices[a][i, j], prob)
                used_terms[a].add(primary)

        if skipped_unknown_proteins:
            logger.warning(
                "Skipped %d predictions with proteins missing from GT rows",
                sum(skipped_unknown_proteins.values()),
            )
        if skipped_unknown_terms:
            logger.warning(
                "Skipped %d predictions with GO terms outside evaluation label space",
                sum(skipped_unknown_terms.values()),
            )
        if skipped_unknown_aspects:
            logger.warning(
                "Skipped %d predictions with unknown or unsupported GO aspects",
                sum(skipped_unknown_aspects.values()),
            )
        if recovered_declared_aspects:
            logger.info(
                "Recovered %d declared prediction terms via evaluator label-space aspect fallback",
                recovered_declared_aspects,
            )
        if recovered_prediction_aspects:
            logger.info(
                "Recovered %d prediction rows via evaluator label-space aspect fallback",
                recovered_prediction_aspects,
            )

        logger.info("Replaced alternative GO IDs in predictions: %s", replaced)

        if declared_terms_by_aspect is not None:
            for a in _ASPECTS:
                declared_terms = declared_terms_by_aspect.get(a, set())
                emitted_terms = used_terms.get(a, set())
                if emitted_terms and not emitted_terms.issubset(declared_terms):
                    unexpected = sorted(emitted_terms - declared_terms)
                    sample = ", ".join(unexpected[:5])
                    raise ValueError(
                        f"Prediction file {pred_file} contains {len(unexpected)} GO terms in aspect {a} "
                        f"that are absent from its label-map sidecar. Sample: {sample}"
                    )
                if declared_terms:
                    logger.info(
                        "Prediction label space [%s:%s]: declared=%d evaluation_space=%d emitted=%d",
                        a,
                        pred_file.name,
                        len(declared_terms),
                        len(self._terms_full.get(a, [])),
                        len(emitted_terms),
                    )
                    if len(declared_terms) != len(self._terms_full.get(a, [])):
                        logger.warning(
                            "Prediction label space for %s in %s is smaller than the evaluation space "
                            "(declared=%d, evaluation=%d). Terms outside the model head will remain unpredicted.",
                            a,
                            pred_file.name,
                            len(declared_terms),
                            len(self._terms_full.get(a, [])),
                        )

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
            logger.warning(
                "No usable predictions for %s; skipped_unknown_aspects=%d "
                "skipped_unknown_proteins=%d skipped_unknown_terms=%d",
                pred_file,
                sum(skipped_unknown_aspects.values()),
                sum(skipped_unknown_proteins.values()),
                sum(skipped_unknown_terms.values()),
            )
            if skipped_unknown_aspects:
                logger.warning(
                    "Sample unsupported GO terms in %s: %s",
                    pred_file.name,
                    _sample_skip_counts(skipped_unknown_aspects),
                )
            if skipped_unknown_proteins:
                logger.warning(
                    "Sample proteins missing from GT rows in %s: %s",
                    pred_file.name,
                    _sample_skip_counts(skipped_unknown_proteins),
                )
            if skipped_unknown_terms:
                logger.warning(
                    "Sample GO terms outside evaluation label space in %s: %s",
                    pred_file.name,
                    _sample_skip_counts(skipped_unknown_terms),
                )
        return preds

    def _format_metrics_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Format numeric metrics for CSV readability while keeping column layout."""
        if df is None or df.empty:
            return df

        out = df.copy()
        integer_columns = ["n", "n_w", "tp", "fp", "fn", "tn", "selected_n", "selected_tn"]
        exclude_columns = {"ns", "best_metric", "term_id"}

        for col in integer_columns:
            if col in out.columns:
                out[col] = out[col].round().astype("Int64")

        for col in out.columns:
            if col in exclude_columns:
                continue
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = out[col].apply(lambda x: f"{x:.4f}" if pd.notna(x) else x)

        return out

    @staticmethod
    def _annotate_best_metric_row(row: pd.DataFrame, metric: str) -> pd.DataFrame:
        """Add metric-specific selected_* columns so weighted best rows are easy to read."""
        out = row.copy()
        out["best_metric"] = metric
        if metric in out.columns:
            out["selected_score"] = out[metric]

        weighted = metric.endswith("_w")
        base_columns = (
            "n",
            "tp",
            "fp",
            "fn",
            "pr",
            "rc",
            "cov",
            "mi",
            "ru",
            "f",
            "s",
            "pr_micro",
            "rc_micro",
            "f_micro",
            "tpr",
            "fpr",
            "tn",
        )
        for base in base_columns:
            preferred = f"{base}_w" if weighted else base
            fallback = base
            if preferred in out.columns:
                out[f"selected_{base}"] = out[preferred]
            elif fallback in out.columns:
                out[f"selected_{base}"] = out[fallback]

        return out

    @staticmethod
    def _prediction_key(pred_file: Path) -> str:
        """Return a stable prediction identifier for cross-pass tau lookup."""
        return str(pred_file.resolve())

    @staticmethod
    def _model_name(pred_file: Path) -> str:
        """Derive model label from prediction filename stem."""
        return pred_file.stem

    def _output_paths(
        self,
        save_dir: Path,
        structured: bool,
        model_name: str,
        threshold_tag: Optional[str] = None,
    ) -> Dict[str, Optional[Path]]:
        """Plan canonical output paths for full/best/threshold metrics artifacts."""
        save_dir = Path(save_dir)
        if structured:
            all_dir = save_dir / "all"
            best_dir = save_dir / "best"
            return {
                "all_dir": all_dir,
                "best_dir": best_dir,
                "metrics_full": all_dir / f"{model_name}_metrics_full.csv",
                "metrics_best": best_dir / f"{model_name}_metrics_best.csv",
                "metrics_summary": best_dir / f"{model_name}_metrics_summary.csv",
                "metrics_terms_best": all_dir / f"{model_name}_metrics_terms_best.csv",
                "metrics_best_tau": (
                    best_dir / f"{model_name}_metrics_best_tau_{threshold_tag}.csv" if threshold_tag else None
                ),
                "metrics_full_threshold": (
                    all_dir / f"{model_name}_metrics_full_{threshold_tag}.csv" if threshold_tag else None
                ),
            }

        prefix = f"{model_name}_" if model_name else ""
        return {
            "all_dir": save_dir,
            "best_dir": save_dir,
            "metrics_full": save_dir / f"{prefix}metrics_full.csv",
            "metrics_best": save_dir / f"{prefix}metrics_best.csv",
            "metrics_summary": save_dir / f"{prefix}metrics_summary.csv",
            "metrics_terms_best": save_dir / f"{prefix}metrics_terms_best.csv",
            "metrics_best_tau": save_dir / f"{prefix}metrics_best_tau_{threshold_tag}.csv" if threshold_tag else None,
            "metrics_full_threshold": (
                save_dir / f"{prefix}metrics_full_{threshold_tag}.csv" if threshold_tag else None
            ),
        }

    def _save_formatted_metrics(self, df: Optional[pd.DataFrame], output_path: Optional[Path]) -> None:
        """Write a dataframe to CSV using evaluator formatting conventions."""
        if df is None or output_path is None:
            return
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._format_metrics_dataframe(df).to_csv(output_path, index=False)

    def _build_metrics_best_dataframe(
        self,
        metrics_full_df: pd.DataFrame,
        results_struct,
    ) -> pd.DataFrame:
        """
        Build `metrics_best` rows using structured best scores and taus.

        Threshold-based metrics are pulled from `metrics_full_df` by tau.
        Non-threshold metrics (e.g. calibration/coherence) are emitted directly.
        """
        if metrics_full_df is None or metrics_full_df.empty:
            return pd.DataFrame()

        rows: List[pd.DataFrame] = []
        metrics = set()

        for ns_eval in results_struct.items:
            ns_metrics = metrics_full_df[metrics_full_df["ns"] == ns_eval.ns]
            for metric, best_score in ns_eval.best_scores.items():
                metrics.add(metric)
                best_tau = ns_eval.best_taus.get(metric)

                if metric in metrics_full_df.columns and best_tau is not None and not np.isnan(best_tau):
                    by_tau = ns_metrics[ns_metrics["tau"] == best_tau]
                    if by_tau.empty:
                        by_tau = ns_metrics[np.isclose(ns_metrics["tau"], best_tau, atol=1e-12)]
                    if not by_tau.empty:
                        rows.append(self._annotate_best_metric_row(by_tau.iloc[[0]], metric))
                        continue

                rows.append(pd.DataFrame([{"ns": ns_eval.ns, metric: best_score, "best_metric": metric}]))

        for metric in sorted(metrics):
            vals = []
            for ns_eval in results_struct.items:
                val = ns_eval.best_scores.get(metric)
                if val is not None and not np.isnan(val):
                    vals.append(float(val))
            if len(vals) >= 2:
                rows.append(pd.DataFrame([{"ns": "Total", metric: float(np.mean(vals)), "best_metric": metric}]))

        if not rows:
            return pd.DataFrame()

        best_df = pd.concat(rows, ignore_index=True)
        cols = best_df.columns.tolist()
        cols.remove("best_metric")
        return best_df[["best_metric"] + cols]

    def _build_metrics_summary_dataframe(self, results_struct) -> pd.DataFrame:
        """Build scalar metric rows that are not selected from a tau threshold."""
        rows: List[Dict[str, object]] = []
        metrics = set()

        for ns_eval in results_struct.items:
            for metric, best_score in ns_eval.best_scores.items():
                best_tau = ns_eval.best_taus.get(metric)
                if best_tau is not None and not np.isnan(best_tau):
                    continue
                metrics.add(metric)
                rows.append({"metric": metric, "ns": ns_eval.ns, "score": best_score})

        for metric in sorted(metrics):
            vals = []
            for ns_eval in results_struct.items:
                best_tau = ns_eval.best_taus.get(metric)
                val = ns_eval.best_scores.get(metric)
                if best_tau is not None and not np.isnan(best_tau):
                    continue
                if val is not None and not np.isnan(val):
                    vals.append(float(val))
            if len(vals) >= 2:
                rows.append({"metric": metric, "ns": "Total", "score": float(np.mean(vals))})

        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows)

    def _persist_metrics(
        self,
        metrics_full_df: pd.DataFrame,
        results_struct,
        metrics_terms_df: Optional[pd.DataFrame],
        out_paths: Dict[str, Optional[Path]],
        model_name: str,
    ) -> None:
        """Persist full/best/term metrics files for one model evaluation run."""
        metrics_best_df = self._build_metrics_best_dataframe(metrics_full_df, results_struct)
        metrics_summary_df = self._build_metrics_summary_dataframe(results_struct)
        self._save_formatted_metrics(metrics_full_df, out_paths.get("metrics_full"))
        self._save_formatted_metrics(metrics_best_df, out_paths.get("metrics_best"))
        self._save_formatted_metrics(metrics_summary_df, out_paths.get("metrics_summary"))
        if metrics_terms_df is not None:
            self._save_formatted_metrics(metrics_terms_df, out_paths.get("metrics_terms_best"))

        logger.info("Persisted metrics for %s", model_name)

    def _write_best_tau_metrics(
        self,
        metrics_full_df: pd.DataFrame,
        taus_for_file: Dict[str, Dict[str, float]],
        out_path: Optional[Path],
    ) -> None:
        """
        Write `metrics_best_tau_<split>.csv` by selecting rows from in-memory metrics.

        This avoids CSV roundtrips and preserves numeric tau matching behavior.
        """
        if out_path is None or not taus_for_file or metrics_full_df is None or metrics_full_df.empty:
            return

        all_best_rows: List[pd.DataFrame] = []
        for ns, ns_taus in taus_for_file.items():
            ns_data = metrics_full_df[metrics_full_df["ns"] == ns]
            for metric, best_tau in ns_taus.items():
                if metric not in metrics_full_df.columns:
                    continue
                if best_tau is None or np.isnan(best_tau):
                    continue

                by_tau = ns_data[ns_data["tau"] == best_tau]
                if by_tau.empty:
                    by_tau = ns_data[np.isclose(ns_data["tau"], best_tau, atol=1e-12)]
                if by_tau.empty:
                    continue

                all_best_rows.append(self._annotate_best_metric_row(by_tau.iloc[[0]], metric))

        if not all_best_rows:
            return

        best_df = pd.concat(all_best_rows, ignore_index=True)
        cols = best_df.columns.tolist()
        cols.remove("best_metric")
        best_df = best_df[["best_metric"] + cols]
        self._save_formatted_metrics(best_df, out_path)
        logger.info("Saved threshold-derived best metrics to %s", out_path.name)

    @staticmethod
    def _apply_threshold_taus_to_results(results_struct, taus_for_file: Dict[str, Dict[str, float]]) -> None:
        """Inject externally selected taus into namespace result objects."""
        if not taus_for_file:
            return
        for ns_eval in results_struct.items:
            if ns_eval.ns in taus_for_file:
                ns_eval.best_taus = taus_for_file[ns_eval.ns]

    def _run_metrics(
        self,
        pred_file: Path,
        preds: Dict[OntologyAspect, Prediction],
        gts: Dict[OntologyAspect, GroundTruth],
        compute_term_metrics: bool,
    ):
        """Delegate one metrics-calculator call with evaluator defaults."""
        result = self.metrics_calculator.evaluate(
            predictions=preds,
            ground_truth=gts,
            go_ontology=self.go,
            filename=pred_file.name,
            save_dir=None,
            file_prefix="",
            compute_term_metrics=compute_term_metrics,
        )
        if isinstance(result, tuple) and len(result) == 2:
            results_struct, metrics_terms_df = result
            return results_struct, pd.DataFrame(), metrics_terms_df
        return result

    def _compute_threshold_taus(
        self,
        save_root: Optional[Path],
        structured: bool,
    ) -> Dict[str, Dict[str, Dict[str, float]]]:
        """
        Evaluate threshold split once per prediction file and extract best taus.

        Returns:
            `{prediction_key: {namespace: {metric: tau}}}`.
        """
        if not self.threshold_predictions or not self.threshold_ground_truth:
            return {}

        logger.info(
            "Computing threshold taus from split '%s' for %d prediction file(s)",
            self.threshold_split,
            len(self.threshold_predictions),
        )
        threshold_taus: Dict[str, Dict[str, Dict[str, float]]] = {}

        for pred_file, threshold_preds in self.threshold_predictions.items():
            key = self._prediction_key(pred_file)
            model_name = self._model_name(pred_file)
            threshold_pred_file = self.threshold_prediction_files.get(pred_file, pred_file)
            logger.info(
                "Selecting taus for %s using threshold predictions from %s",
                pred_file.name,
                threshold_pred_file.name,
            )
            thresh_results, thresh_metrics_full, _ = self._run_metrics(
                pred_file=threshold_pred_file,
                preds=threshold_preds,
                gts=self.threshold_ground_truth,
                compute_term_metrics=False,
            )

            threshold_taus[key] = {
                ns_eval.ns: dict(ns_eval.best_taus) for ns_eval in thresh_results.items
            }

            if save_root is not None:
                paths = self._output_paths(
                    save_dir=save_root,
                    structured=structured,
                    model_name=model_name,
                    threshold_tag=self.threshold_split,
                )
                self._save_formatted_metrics(thresh_metrics_full, paths.get("metrics_full_threshold"))

        return threshold_taus

    def _evaluate_model(
        self,
        pred_file: Path,
        preds: Dict[OntologyAspect, Prediction],
        save_root: Path,
        structured: bool,
        term_filters: Optional[str],
        taus_for_file: Optional[Dict[str, Dict[str, float]]],
    ):
        """
        Evaluate a single prediction file, persist artifacts, and optionally run slices.

        Returns either:
        - `EvaluationResults` when `term_filters` is not set.
        - `dict[str, EvaluationResults]` with protein-view and term-slice entries otherwise.
        """
        model_name = self._model_name(pred_file)
        logger.info("Evaluating prediction file %s", pred_file.name)
        preds_view, gts_view = self._masked_views(preds, self.ground_truth)
        protein_views = self._build_protein_views(preds_view, gts_view)
        use_view_dirs = len(protein_views) > 1 or bool(term_filters)
        model_prefix = model_name if len(self.predictions) > 1 else ""
        logger.info(
            "Prepared masked views for %s: prediction_aspects=%s ground_truth_aspects=%s",
            pred_file.name,
            list(preds_view.keys()),
            list(gts_view.keys()),
        )

        file_results: Dict[str, object] = {}
        for subset_name, view_name, view_preds, view_gts in protein_views:
            logger.info("Evaluating protein view %s for %s", view_name, pred_file.name)

            view_root = self._resolve_view_save_dir(
                save_root,
                view_name=view_name,
                use_view_dirs=use_view_dirs,
            )
            if view_root is None:
                view_root = save_root

            paths = self._output_paths(
                save_dir=view_root,
                structured=structured and not use_view_dirs,
                model_name=model_name if (structured and not use_view_dirs) else model_prefix,
                threshold_tag=self.threshold_split,
            )

            results_struct, metrics_full_df, metrics_terms_df = self._run_metrics(
                pred_file=pred_file,
                preds=view_preds,
                gts=view_gts,
                compute_term_metrics=bool(term_filters),
            )
            self._add_train_frequency_column(metrics_terms_df)
            self._persist_metrics(metrics_full_df, results_struct, metrics_terms_df, paths, model_name)

            if taus_for_file:
                self._apply_threshold_taus_to_results(results_struct, taus_for_file)
                self._write_best_tau_metrics(metrics_full_df, taus_for_file, paths.get("metrics_best_tau"))

            file_results[view_name] = results_struct

            if not term_filters:
                continue

            if metrics_terms_df is None or metrics_terms_df.empty:
                logger.warning("No per-term dataframe returned; skipping term slicing for %s", view_name)
                continue

            try:
                slices = build_slices_from_df_terms(metrics_terms_df, spec=term_filters)
            except Exception as e:
                logger.warning("Failed to build term slices for %s (%s). Returning base view only.", view_name, e)
                continue

            for term_slice in slices:
                keep_mask_by_aspect: Dict[str, np.ndarray] = {}
                for aspect, gt in view_gts.items():
                    keep_terms = term_slice.keep_terms.get(aspect, set())
                    full_terms = self._label_space_terms.get(aspect) or self._terms_full.get(aspect, [])
                    if not full_terms:
                        continue
                    if not keep_terms:
                        keep_mask_by_aspect[aspect] = np.zeros(len(full_terms), dtype=bool)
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

                sliced_results, sliced_full_df, _ = self._run_metrics(
                    pred_file=pred_file,
                    preds=sliced_preds,
                    gts=sliced_gts,
                    compute_term_metrics=False,
                )

                slice_view_name = self._compose_view_name(
                    subset_name=subset_name,
                    term_slice_name=term_slice.name,
                )
                slice_root = self._resolve_view_save_dir(
                    save_root,
                    view_name=slice_view_name,
                    use_view_dirs=True,
                )
                if slice_root is None:
                    slice_root = save_root
                slice_paths = self._output_paths(
                    save_dir=slice_root,
                    structured=False,
                    model_name=model_prefix,
                    threshold_tag=self.threshold_split,
                )
                self._persist_metrics(
                    sliced_full_df,
                    sliced_results,
                    None,
                    slice_paths,
                    f"{model_name}:{term_slice.name}",
                )
                if taus_for_file:
                    self._apply_threshold_taus_to_results(sliced_results, taus_for_file)
                    self._write_best_tau_metrics(
                        sliced_full_df,
                        taus_for_file,
                        slice_paths.get("metrics_best_tau"),
                    )

                file_results[slice_view_name] = sliced_results

        if len(file_results) == 1 and "All" in file_results and not term_filters:
            return file_results["All"]
        return file_results

    def evaluate(
        self,
        save_dir: Optional[Union[str, Path]] = None,
        term_filters: Optional[str] = None,
        plot: bool = False,
    ) -> Dict[Path, object]:
        """
        Run end-to-end evaluation for all prediction files.

        Phases:
        1) Optional threshold-split pass to compute best taus.
        2) Main evaluation pass per prediction file.
        3) Optional plot generation.
        """
        save_path = Path(save_dir) if save_dir is not None else None
        is_structured = len(self.predictions) > 1 or plot
        logger.info(
            "Starting evaluator run: prediction_files=%d save_dir=%s term_filters=%s "
            "threshold_split=%s plot=%s",
            len(self.predictions),
            save_path if save_path is not None else "prediction directories",
            term_filters or "none",
            self.threshold_split or "none",
            plot,
        )

        if spec_requires_train_frequency(term_filters):
            self._load_train_term_frequency()

        threshold_taus: Dict[str, Dict[str, Dict[str, float]]] = {}
        if self.threshold_split and self.threshold_ground_truth and self.threshold_predictions:
            threshold_taus = self._compute_threshold_taus(save_path, is_structured)

        out: Dict[Path, object] = {}
        for pred_file, preds in self.predictions.items():
            key = self._prediction_key(pred_file)
            save_root = save_path if save_path is not None else pred_file.parent
            out[pred_file] = self._evaluate_model(
                pred_file=pred_file,
                preds=preds,
                save_root=save_root,
                structured=is_structured,
                term_filters=term_filters,
                taus_for_file=threshold_taus.get(key),
            )
        if plot and save_path is not None:
            logger.info("Generating evaluation plots in %s", save_path)
            generate_all_plots(save_path)

        logger.info("Finished evaluator run for %d prediction file(s)", len(out))
        return out