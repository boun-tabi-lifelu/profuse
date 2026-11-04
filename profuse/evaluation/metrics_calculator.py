import numpy as np
import pandas as pd
import multiprocessing as mp
from typing import Dict, List, Optional
from pathlib import Path
import logging
from profuse.data.goontology import GOOntology
from profuse.data.goontology import OntologyAspect
from profuse.data.goontology import _OntologyNS
from profuse.evaluation.schema import Prediction, GroundTruth, ThresholdMetrics, NamespaceEvaluation, EvaluationResults

logger = logging.getLogger(__name__)


BEST_METRICS = ["f", "f_w", "s", "s_w", "aupr", "aupr_term_macro", "aupr_w", "auc_roc" , "auc_roc_w", "f_micro", "f_micro_w", "brier", "brier_w", "ece", "ece_w", "go_coherence", "hierarchy_violation"]

class MetricsCalculator:
    """
    Computes evaluation metrics (Fmax, Smin, coverage, etc.)
    """

    def __init__(self, tau_step=0.01, normalization='cafa', n_cpu=1):
        self.tau_arr = np.arange(tau_step, 1, tau_step)
        self.normalization = normalization
        self.n_cpu = n_cpu or mp.cpu_count()

    @staticmethod
    def _solidify_prediction(pred_matrix: np.ndarray, tau: float) -> np.ndarray:
        """Return a binary mask for predictions >= tau."""
        return pred_matrix >= tau

    @staticmethod
    def _compute_f(pr: np.ndarray, rc: np.ndarray) -> np.ndarray:
        """F1 score."""
        denom = pr + rc
        return np.divide(2 * pr * rc, denom, out=np.zeros_like(pr, dtype=float), where=denom != 0)

    @staticmethod
    def _compute_s(ru: np.ndarray, mi: np.ndarray) -> np.ndarray:
        """Smin score."""
        return np.sqrt(ru**2 + mi**2)
    
    @staticmethod
    def _compute_aupr(pr: np.ndarray, rc: np.ndarray) -> float:
        """
        Area Under the Precision-Recall Curve using trapezoidal rule.
        
        Args:
            pr: Precision values at different thresholds (sorted by increasing recall)
            rc: Recall values at different thresholds (sorted in increasing order)
            
        Returns:
            AUPR score (scalar value between 0 and 1)
        """
        if len(pr) == 0 or len(rc) == 0:
            return 0.0
        
        # Sort by recall to ensure monotonic x-axis
        sorted_indices = np.argsort(rc)
        rc_sorted = rc[sorted_indices]
        pr_sorted = pr[sorted_indices]
        
        # Use trapezoidal rule: sum of (width * average_height)
        # AUPR = sum((rc[i+1] - rc[i]) * (pr[i+1] + pr[i]) / 2)
        aupr = np.trapz(pr_sorted, rc_sorted)
        
        return float(aupr)
    
    @staticmethod
    def _compute_auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
        """
        Area Under the Receiver Operating Characteristic Curve using trapezoidal rule.
        
        Args:
            fpr: False Positive Rate values at different thresholds (sorted in increasing order)
            tpr: True Positive Rate (recall) values at different thresholds (sorted by increasing fpr)
            
        Returns:
            AUC-ROC score (scalar value between 0 and 1)
            
        Note:
            AUC-ROC is the same as TPR vs FPR curve.
            Perfect classifier has AUC = 1.0, random classifier has AUC = 0.5
        """
        if len(fpr) == 0 or len(tpr) == 0:
            return 0.0
        
        # Sort by FPR to ensure monotonic x-axis
        sorted_indices = np.argsort(fpr)
        fpr_sorted = fpr[sorted_indices]
        tpr_sorted = tpr[sorted_indices]
        
        # Use trapezoidal rule: sum of (width * average_height)
        # AUC = sum((fpr[i+1] - fpr[i]) * (tpr[i+1] + tpr[i]) / 2)
        auc = np.trapz(tpr_sorted, fpr_sorted)
        
        return float(auc)

    @staticmethod
    def _compute_rank_auc(ground_truth: np.ndarray, predictions: np.ndarray) -> float:
        """
        Compute micro-AUROC over flattened protein-term pairs.

        This is equivalent to sklearn.metrics.roc_auc_score on
        ``ground_truth.ravel()`` and ``predictions.ravel()``, with average ranks
        for tied scores. It is independent of the threshold sweep grid.
        """
        if ground_truth.size == 0 or predictions.size == 0:
            return 0.0

        y_true = np.asarray(ground_truth, dtype=bool).ravel()
        y_score = np.asarray(predictions, dtype=np.float64).ravel()
        if y_true.shape != y_score.shape:
            raise ValueError("ground_truth and predictions must have the same shape")

        n = y_true.size
        n_pos = int(y_true.sum())
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            return 0.0

        order = np.argsort(y_score, kind="mergesort")
        sorted_scores = y_score[order]
        ranks = np.empty(n, dtype=np.float64)

        start = 0
        while start < n:
            end = start + 1
            while end < n and sorted_scores[end] == sorted_scores[start]:
                end += 1
            # Average 1-based ranks for ties in [start, end).
            ranks[order[start:end]] = 0.5 * (start + 1 + end)
            start = end

        pos_rank_sum = ranks[y_true].sum(dtype=np.float64)
        auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        return float(auc)

    @staticmethod
    def _compute_term_macro_aupr(
        ground_truth: np.ndarray,
        predictions: np.ndarray,
        chunk_size: int = 1024,
    ) -> float:
        """
        Compute GO-term macro AUPR as the mean of exact per-term average precision.

        For each term with at least one positive, proteins are ranked by score and
        AP = sum_k (R_k - R_{k-1}) * P_k over the distinct score values, so tied
        scores form one threshold. This is the definition used by
        ``sklearn.metrics.average_precision_score``. No threshold grid is used:
        scores below the grid's first threshold still count, and the value does
        not change under any order-preserving rescaling of a term's scores.
        Terms with no positive are skipped. ``chunk_size`` terms are ranked at a
        time to bound memory.
        """
        if ground_truth.size == 0 or predictions.size == 0:
            return 0.0

        gt = np.asarray(ground_truth, dtype=bool)
        pred = np.asarray(predictions, dtype=np.float64)
        if gt.shape != pred.shape:
            raise ValueError("ground_truth and predictions must have the same shape")

        valid_terms = gt.any(axis=0)
        n_valid = int(valid_terms.sum())
        if n_valid == 0:
            return 0.0
        gt = gt[:, valid_terms]
        pred = pred[:, valid_terms]

        n = gt.shape[0]
        n_predicted = np.arange(1, n + 1, dtype=np.float64)[:, None]
        row = np.arange(n)[:, None]
        ap_sum = 0.0
        for start in range(0, gt.shape[1], chunk_size):
            p = pred[:, start:start + chunk_size]
            order = np.argsort(-p, axis=0, kind="stable")
            scores = np.take_along_axis(p, order, axis=0)
            labels = np.take_along_axis(gt[:, start:start + chunk_size], order, axis=0)
            precision = np.cumsum(labels, axis=0, dtype=np.float64) / n_predicted

            # Each positive contributes 1/P times the precision at its own score
            # threshold, i.e. at the last row of its block of tied scores.
            block_end = np.ones(scores.shape, dtype=bool)
            block_end[:-1] = scores[1:] != scores[:-1]
            end_row = np.where(block_end, row, n)
            end_row = np.minimum.accumulate(end_row[::-1], axis=0)[::-1]
            precision_at_threshold = np.take_along_axis(precision, end_row, axis=0)

            ap = (precision_at_threshold * labels).sum(axis=0) / labels.sum(axis=0)
            ap_sum += float(ap.sum())
        return ap_sum / n_valid

    @staticmethod
    def _compute_term_macro_aupr_grid(
        ground_truth: np.ndarray,
        predictions: np.ndarray,
        tau_arr: np.ndarray,
    ) -> float:
        """
        Previous GO-term macro AUPR: per-term precision and recall on the threshold
        grid, integrated with the trapezoid rule (``_compute_aupr``).

        Kept only to compare with results computed before the evaluator switched
        to exact average precision (``_compute_term_macro_aupr``); the evaluator
        no longer calls it. It underestimates per-term AUPR, most for terms with
        few test positives:
          - scores below ``tau_arr[0]`` (0.001 by default) never count as
            predicted, so a term whose positives score lower gets 0;
          - thresholds where a term has no prediction, or only negatives, add a
            point at precision 0, recall 0, and the curve is integrated from it;
          - with one test positive, recall jumps from 0 to 1 in one step, and the
            trapezoid pairs a recall-0 precision with whichever recall-1
            precision ``np.argsort`` places next, so the value depends on the
            order of tied recalls.
        """
        if ground_truth.size == 0 or predictions.size == 0 or tau_arr.size == 0:
            return 0.0

        gt = np.asarray(ground_truth, dtype=bool)
        pred = np.asarray(predictions, dtype=float)
        if gt.shape != pred.shape:
            raise ValueError("ground_truth and predictions must have the same shape")

        term_support = gt.sum(axis=0).astype(float)
        valid_terms = term_support > 0
        if not np.any(valid_terms):
            return 0.0

        gt = gt[:, valid_terms]
        pred = pred[:, valid_terms]
        term_support = term_support[valid_terms]

        n_tau = len(tau_arr)
        n_terms = gt.shape[1]
        precision_curve = np.zeros((n_tau, n_terms), dtype=float)
        recall_curve = np.zeros((n_tau, n_terms), dtype=float)

        for i, tau in enumerate(tau_arr):
            p = pred >= tau
            tp = np.logical_and(p, gt).sum(axis=0)
            fp = np.logical_and(p, np.logical_not(gt)).sum(axis=0)

            denom_pr = tp + fp
            precision_curve[i] = np.divide(
                tp,
                denom_pr,
                out=np.zeros_like(tp, dtype=float),
                where=denom_pr > 0,
            )
            recall_curve[i] = np.divide(
                tp,
                term_support,
                out=np.zeros_like(tp, dtype=float),
                where=term_support > 0,
            )

        aupr_per_term = [
            MetricsCalculator._compute_aupr(precision_curve[:, t], recall_curve[:, t])
            for t in range(n_terms)
        ]
        return float(np.mean(aupr_per_term)) if aupr_per_term else 0.0

    @staticmethod
    def _compute_brier(
        ground_truth: np.ndarray,
        predictions: np.ndarray,
        ic_arr: Optional[np.ndarray] = None
    ) -> float:
        """
        Compute (possibly weighted) Brier score for multi-label predictions.

        Args:
            ground_truth: shape (n_proteins, n_terms), binary {0,1}
            predictions: shape (n_proteins, n_terms), probs in [0,1]
            ic_arr: optional per-term weights (len = n_terms). If provided,
                    Brier is weighted by IC across terms.

        Returns:
            Scalar Brier score (lower is better, 0 is perfect).
        """
        gt = ground_truth.astype(float)
        pred = predictions.astype(float)
        diff2 = (pred - gt) ** 2  # shape (N, T)

        if ic_arr is not None:
            # Broadcast weights to match (N, T)
            w = ic_arr.astype(float).reshape(1, -1)
            w_mat = np.broadcast_to(w, diff2.shape)
            num = np.sum(diff2 * w_mat)
            den = np.sum(w_mat)
            if den == 0:
                return 0.0
            return float(num / den)
        else:
            return float(diff2.mean())

    @staticmethod
    def _compute_ece(
        ground_truth: np.ndarray,
        predictions: np.ndarray,
        n_bins: int = 15,
        ic_arr: Optional[np.ndarray] = None
    ) -> float:
        """
        Expected Calibration Error (ECE) for multi-label predictions.

        Args:
            ground_truth: shape (n_proteins, n_terms), binary {0,1}
            predictions: shape (n_proteins, n_terms), probs in [0,1]
            n_bins: number of confidence bins
            ic_arr: optional per-term weights (len = n_terms). If provided,
                    ECE is weighted by IC across terms.

        Returns:
            Scalar ECE (0 = perfectly calibrated).
        """
        gt = ground_truth.astype(float).ravel()
        pred = predictions.astype(float).ravel()

        if ic_arr is not None:
            # Broadcast per-term weights across proteins, then flatten
            w = ic_arr.astype(float).reshape(1, -1)
            w_mat = np.broadcast_to(w, ground_truth.shape)
            w_flat = w_mat.ravel()
        else:
            w_flat = None

        # Remove NaNs if present
        valid = ~np.isnan(pred) & ~np.isnan(gt)
        pred = pred[valid]
        gt = gt[valid]
        if w_flat is not None:
            w_flat = w_flat[valid]

        if pred.size == 0:
            return 0.0

        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0

        if w_flat is not None:
            total_weight = float(w_flat.sum())
        else:
            total_weight = float(len(pred))

        for i in range(n_bins):
            lo = bin_edges[i]
            hi = bin_edges[i + 1]
            if i < n_bins - 1:
                mask = (pred >= lo) & (pred < hi)
            else:
                # last bin is inclusive of hi
                mask = (pred >= lo) & (pred <= hi)

            if not np.any(mask):
                continue

            if w_flat is not None:
                w_bin = w_flat[mask]
                p_bin = pred[mask]
                g_bin = gt[mask]
                w_sum = float(w_bin.sum())
                if w_sum == 0:
                    continue
                conf = float((p_bin * w_bin).sum() / w_sum)
                acc = float((g_bin * w_bin).sum() / w_sum)
                bin_weight = w_sum / total_weight
            else:
                p_bin = pred[mask]
                g_bin = gt[mask]
                conf = float(p_bin.mean())
                acc = float(g_bin.mean())
                bin_weight = float(len(p_bin)) / total_weight

            ece += bin_weight * abs(acc - conf)

        return float(ece)

    @staticmethod
    def _compute_go_coherence_for_matrix(
        bin_matrix: np.ndarray,
        term_ids: List[str],
        ontology: _OntologyNS
    ) -> float:
        """
        Compute GO coherence for a binary protein × term matrix.

        Coherence per protein = mean pairwise Jaccard similarity
        between ancestor sets of its predicted terms.
        Global coherence = mean of per-protein coherences.

        Args:
            bin_matrix: (n_proteins, n_terms) boolean, True if protein has term.
            term_ids: ordered list of GO term IDs matching columns of bin_matrix.
            ontology: ontology namespace, must expose ancestor retrieval.

        Returns:
            Scalar coherence in [0, 1]. Higher = more coherent (terms closer in GO).
        """
        n_proteins, n_terms = bin_matrix.shape
        if n_terms == 0:
            return 0.0

        # Precompute ancestor sets per term (including the term itself)
        ancestors: Dict[str, set] = {}
        for tid in term_ids:
            anc = set(ontology.get_ancestor_ids(tid))  
            anc.add(tid)
            ancestors[tid] = anc

        per_protein_coh: List[float] = []

        for i in range(n_proteins):
            cols = np.flatnonzero(bin_matrix[i])
            n = len(cols)
            if n <= 1:
                # With 0 or 1 term, there is no pairwise structure; we skip.
                # It is also possible to treat as coherence=1.0 if desired.
                continue

            sims: List[float] = []
            for a in range(n):
                tid_a = term_ids[cols[a]]
                A = ancestors[tid_a]
                for b in range(a + 1, n):
                    tid_b = term_ids[cols[b]]
                    B = ancestors[tid_b]
                    inter = len(A & B)
                    if inter == 0:
                        sims.append(0.0)
                    else:
                        union = len(A) + len(B) - inter
                        sims.append(inter / union)

            if sims:
                per_protein_coh.append(float(np.mean(sims)))

        if not per_protein_coh:
            return 0.0

        return float(np.mean(per_protein_coh))

    @staticmethod
    def _hierarchy_violation_rate(
        prob_matrix: np.ndarray,
        term_ids: List[str],
        ontology: _OntologyNS,
        eps: float = 1e-6
    ) -> float:
        """
        Compute probabilistic hierarchy violation rate.

        A violation occurs when p(child) > p(parent) + eps for an is_a edge.

        Args:
            prob_matrix: (n_proteins, n_terms) probabilities for each GO term.
            term_ids: ordered list of GO term IDs matching columns of prob_matrix.
            ontology: ontology namespace, must expose parent/child relationships.
            eps: small tolerance for numerical noise.

        Returns:
            Scalar violation rate in [0, 1]; 0 = fully consistent, 1 = maximal violations.
        """
        n_proteins, n_terms = prob_matrix.shape
        if n_terms == 0:
            return 0.0

        idx_map = {tid: i for i, tid in enumerate(term_ids)}
        parent_child_pairs: List[tuple] = []

        # restricted to is_a 
        for child_tid in term_ids:
            parents = ontology.get_parent_ids(child_tid) 
            for parent_tid in parents:
                if parent_tid in idx_map:
                    parent_child_pairs.append((idx_map[parent_tid], idx_map[child_tid]))

        if not parent_child_pairs:
            return 0.0

        parent_idx = np.array([p for p, c in parent_child_pairs], dtype=int)
        child_idx = np.array([c for p, c in parent_child_pairs], dtype=int)

        parent_probs = prob_matrix[:, parent_idx]  # (N, E)
        child_probs = prob_matrix[:, child_idx]    # (N, E)

        violations = (child_probs > parent_probs + eps).sum()
        total = parent_probs.size
        if total == 0:
            return 0.0

        return float(violations / total)

    @staticmethod
    def _compute_term_depths(go_ontology) -> Dict[str, int]:
        """
        Compute depth of each GO term using BFS from root terms.
        Depth is defined as the shortest path from any root term.
        
        Args:
            go_ontology: GOOntology instance
            
        Returns:
            Dictionary mapping term_id -> depth (int)
        """
        depths = {}
        for aspect in ["MFO", "BPO", "CCO"]:
            if not go_ontology.has_aspect(aspect):
                continue

            ont_ns = go_ontology.get_ontology(aspect)
            ns_depths = {term_id: float('inf') for term_id in ont_ns.ids}
            
            # Find root terms (terms with no parents)
            roots = []
            for i, parents in enumerate(ont_ns.parents):
                if not parents:
                    term_id = ont_ns.ids[i]
                    ns_depths[term_id] = 0
                    roots.append(term_id)
            
            # BFS to compute depths
            queue = roots[:]
            while queue:
                current_id = queue.pop(0)
                current_depth = ns_depths[current_id]
                current_idx = ont_ns.id_to_index[current_id]
                
                for child_idx in ont_ns.children[current_idx]:
                    child_id = ont_ns.ids[child_idx]
                    if ns_depths[child_id] > current_depth + 1:
                        ns_depths[child_id] = current_depth + 1
                        queue.append(child_id)
            
            # Convert to int and add to depths dict
            for term_id, depth in ns_depths.items():
                if depth != float('inf'):
                    depths[term_id] = int(depth)
        
        return depths

    @staticmethod
    def _confusion_for_tau(tau: float, ground_truth: np.ndarray, predictions: np.ndarray, num_ground_truth: int, ic_arr: Optional[np.ndarray] = None, toi: Optional[List[int]] = None) -> np.ndarray:
        """
        Compute confusion matrix entries for a single tau.
        Args:
        tau: threshold value
        ground_truth: ground truth matrix (binary or weighted) (proteins X number of terms)
        predictions: prediction matrix (binary or weighted) (proteins X number of terms)
        num_ground_truth: per-protein ground truth count (binary or weighted) (proteins)
        ic_arr: optional IA array (len = all terms) (number of terms)
        toi: term indices to consider Optional (number of terms)
        """
        if toi is not None:
            # TODO: decide if we want to apply toi to the predictions and ground truths in some cases
            # toi (terms of interest) is not applied to the predictions and ground truths in cafaeval, 
            # p = predictions[:, toi] >= tau
            # ground_truth = ground_truth[:, toi]
            p = predictions >= tau
            if ic_arr is not None:
                ic_arr = ic_arr[toi]
        else:
            p = predictions >= tau
        
        # True positives / false positives / false negatives
        intersection = np.logical_and(p, ground_truth)                      # TP
        mis = np.logical_and(p, np.logical_not(ground_truth))               # FP
        remaining = np.logical_and(np.logical_not(p), ground_truth)         # FN

        if ic_arr is not None:   
            weights = ic_arr
            p = p * weights 
            intersection = intersection * weights
            mis = mis * weights
            remaining = remaining * weights

        n_pred = p.sum(axis=1)  # TP + FP per protein
        n_intersection = intersection.sum(axis=1)
        # Row metrics
        n = (p.sum(axis=1) > 0).sum()
        tp = n_intersection.sum()
        fp = mis.sum(axis=1).sum()
        fn = remaining.sum(axis=1).sum()
        pr = np.divide(n_intersection, n_pred, out=np.zeros_like(n_intersection, dtype=float), where=n_pred > 0).sum()
        rc = np.divide(n_intersection, num_ground_truth, out=np.zeros_like(n_intersection, dtype=float), where=num_ground_truth > 0).sum()
        return np.array([n, tp, fp, fn, pr, rc], dtype=float)


    def _compute_metrics(self, pred: Prediction, gt: GroundTruth, ontology: _OntologyNS, use_weighted: bool = False) -> pd.DataFrame:
        """
        Compute metrics over all tau thresholds for one namespace.
        
        Args:
            pred: Prediction object
            gt: GroundTruth object
            ontology: Ontology namespace
            use_weighted: If True, use only terms with IA > 0 (for weighted metrics).
                         If False, use all terms (for unweighted metrics).
        """
        metric_type = "weighted" if use_weighted else "unweighted"
        logger.info(f"  Computing {metric_type} metrics over {len(self.tau_arr)} thresholds")
        
        terms_of_interest = [ontology.ids[idx] for idx in self._term_indices(ontology, use_weighted)]

        logger.info(f"  Using {len(terms_of_interest)} terms for {metric_type} evaluation")
        
        # Align by term IDs
        gt_toi = [gt.idx_topo[tid] for tid in terms_of_interest]
        pred_toi = [pred.idx_topo[tid] for tid in terms_of_interest]
        assert gt_toi == pred_toi, "Ground truth and prediction indices must match"

        # Extract matrices in aligned order
        ground_truth_matrix = gt.propagated_matrix[:, gt_toi]
        pred_matrix = pred.propagated_matrix[:, pred_toi]

        # Get IC values in the same order as columns (only for weighted metrics)
        if use_weighted and ontology.ic_arr is not None:
            ic_arr = np.array([ontology.get_ic(tid) for tid in terms_of_interest])
        else:
            ic_arr = None

        if ic_arr is None:
            num_ground_truth = ground_truth_matrix.sum(axis=1)
        else:
            num_ground_truth = (ground_truth_matrix * ic_arr).sum(axis=1)
      
        
        n_workers = min(self.n_cpu, len(self.tau_arr)) or 1
        pool_args = [
            (tau, ground_truth_matrix, pred_matrix, num_ground_truth, ic_arr)
            for tau in self.tau_arr
        ]
        # optional: tune chunksize for large tau_arr
        chunksize = max(1, len(pool_args) // (4 * n_workers))
        with mp.Pool(processes=n_workers) as pool:
            results = pool.starmap(self._confusion_for_tau, pool_args, chunksize=chunksize)
        metrics = np.vstack(results)

        columns = ["n", "tp", "fp", "fn", "pr", "rc"]
       
       
        return pd.DataFrame(metrics, columns=columns)

    def _compute_metrics_fast(self, pred: Prediction, gt: GroundTruth, ontology: _OntologyNS, use_weighted: bool = False) -> pd.DataFrame:
        """
        Fast version (drop-in) of metrics over all tau thresholds for one namespace.

        Returns same columns as before: ["n","tp","fp","fn","pr","rc"]
        and matches the same definitions used in _confusion_for_tau.
        """
        metric_type = "weighted" if use_weighted else "unweighted"
        logger.info(f"  Computing {metric_type} metrics over {len(self.tau_arr)} thresholds (FAST)")

        terms_of_interest = [ontology.ids[idx] for idx in self._term_indices(ontology, use_weighted)]

        logger.info(f"  Using {len(terms_of_interest)} terms for {metric_type} evaluation")

        # Align by term IDs
        gt_toi = [gt.idx_topo[tid] for tid in terms_of_interest]
        pred_toi = [pred.idx_topo[tid] for tid in terms_of_interest]
        assert gt_toi == pred_toi, "Ground truth and prediction indices must match"

        # Extract matrices in aligned order
        ground_truth_matrix = gt.propagated_matrix[:, gt_toi]
        pred_matrix = pred.propagated_matrix[:, pred_toi]

        # IC values in same order (weighted only)
        if use_weighted and ontology.ic_arr is not None:
            ic_arr = np.array([ontology.get_ic(tid) for tid in terms_of_interest], dtype=np.float32)
        else:
            ic_arr = None

        # ---- FAST CORE ----
        # Keep float precision aligned with the reference implementation.
        # Downcasting self.tau_arr / predictions to float32 changes inclusive
        # boundary behavior for values like 0.6 versus arange-generated taus
        # such as 0.6000000000000001, which breaks parity with _compute_metrics.
        pred = np.asarray(pred_matrix, dtype=np.float64)
        gt_bool = np.asarray(ground_truth_matrix, dtype=bool)

        P, T = pred.shape
        tau = np.asarray(self.tau_arr, dtype=np.float64)
        K = tau.shape[0]

        # weights per term
        if ic_arr is None:
            # unweighted
            gt_w = gt_bool.astype(np.float64)                # (P,T)
            gt_total = gt_w.sum(axis=1)                      # (P,)
            pred_total = float(T)                            # scalar
        else:
            w = np.asarray(ic_arr, dtype=np.float64)         # (T,)
            gt_w = gt_bool.astype(np.float64) * w[None, :]   # (P,T)
            gt_total = gt_w.sum(axis=1)                      # (P,)

        # Sort predictions ascending per protein
        order = np.argsort(pred, axis=1)                     # (P,T)
        pred_sorted = np.take_along_axis(pred, order, axis=1)

        # Prefix sums for predicted-weight and TP-weight in sorted order
        tp_sorted = np.take_along_axis(gt_w, order, axis=1)  # (P,T)

        if ic_arr is None:
            # predicted weight is just count -> prefix is [0..T] for every row
            # we avoid building a huge (P,T+1) array for pred_prefix in the unweighted case
            tp_prefix = np.concatenate(
                [np.zeros((P, 1), dtype=np.float64),
                np.cumsum(tp_sorted, axis=1, dtype=np.float64)],
                axis=1
            )                                                # (P, T+1)
            tp_total = gt_total                               # (P,)
        else:
            w = np.asarray(ic_arr, dtype=np.float64)
            w_sorted = w[order]                               # (P,T)
            pred_prefix = np.concatenate(
                [np.zeros((P, 1), dtype=np.float64),
                np.cumsum(w_sorted, axis=1, dtype=np.float64)],
                axis=1
            )                                                # (P, T+1)
            tp_prefix = np.concatenate(
                [np.zeros((P, 1), dtype=np.float64),
                np.cumsum(tp_sorted, axis=1, dtype=np.float64)],
                axis=1
            )                                                # (P, T+1)
            pred_total = pred_prefix[:, -1]                  # (P,)
            tp_total = tp_prefix[:, -1]                      # (P,)

        # Outputs
        n_out  = np.empty(K, dtype=np.float64)
        tp_out = np.empty(K, dtype=np.float64)
        fp_out = np.empty(K, dtype=np.float64)
        fn_out = np.empty(K, dtype=np.float64)
        pr_out = np.empty(K, dtype=np.float64)
        rc_out = np.empty(K, dtype=np.float64)

        # Main loop over tau: O(K*P*logT) for searchsorted + O(K*P) arithmetic
        for k, tval in enumerate(tau):
            idx = np.sum(pred_sorted < tval, axis=1)


            # suffix TP weight per protein:
            # tp_w = tp_total - tp_prefix[idx]
            tp_w = tp_total - np.take_along_axis(tp_prefix, idx[:, None], axis=1).ravel()

            if ic_arr is None:
                # suffix predicted weight per protein is count
                pred_w = (T - idx).astype(np.float64)
            else:
                pred_w = pred_total - np.take_along_axis(pred_prefix, idx[:, None], axis=1).ravel()

            fp_w = pred_w - tp_w
            fn_w = gt_total - tp_w

            n_out[k]  = (pred_w > 0).sum(dtype=np.float64)
            tp_out[k] = tp_w.sum(dtype=np.float64)
            fp_out[k] = fp_w.sum(dtype=np.float64)
            fn_out[k] = fn_w.sum(dtype=np.float64)

            pr_out[k] = np.divide(tp_w, pred_w, out=np.zeros_like(tp_w), where=pred_w > 0).sum(dtype=np.float64)
            rc_out[k] = np.divide(tp_w, gt_total, out=np.zeros_like(tp_w), where=gt_total > 0).sum(dtype=np.float64)

        metrics = np.stack([n_out, tp_out, fp_out, fn_out, pr_out, rc_out], axis=1)
        return pd.DataFrame(metrics, columns=["n", "tp", "fp", "fn", "pr", "rc"])


    def _normalize(self, metrics: pd.DataFrame, namespace: str, ne: np.ndarray, n_proteins: int = None, n_terms: int = None, compute_tn: bool = True) -> pd.DataFrame:
        """Normalize metrics per CAFA convention and compute additional metrics like TN and FPR."""
        raw_tp = metrics["tp"].to_numpy(dtype=float, copy=True)
        raw_fp = metrics["fp"].to_numpy(dtype=float, copy=True)
        raw_fn = metrics["fn"].to_numpy(dtype=float, copy=True)

        for column in metrics.columns:
            if column != "n":
                denominator = ne
                if self.normalization == 'pred' or (self.normalization == 'cafa' and column == "pr"):
                    denominator = metrics["n"]
                metrics[column] = np.divide(metrics[column], denominator,
                                            out=np.zeros_like(metrics[column], dtype=float),
                                            where=denominator > 0)

        metrics['ns'] = namespace
        metrics['tau'] = self.tau_arr
        metrics['cov'] = metrics['n'] / ne
        metrics['mi'] = metrics['fp']
        metrics['ru'] = metrics['fn']
        metrics['f'] = self._compute_f(metrics['pr'], metrics['rc'])
        metrics['s'] = self._compute_s(metrics['ru'], metrics['mi'])

        # Micro-average and ROC rates must use raw confusion counts. The CAFA
        # normalization above rescales tp/fp/fn for ru/mi reporting.
        metrics['pr_micro'] = np.divide(raw_tp, raw_tp + raw_fp,
                                        out=np.zeros_like(raw_tp, dtype=float),
                                        where=(raw_tp + raw_fp) > 0)
        metrics['rc_micro'] = np.divide(raw_tp, raw_tp + raw_fn,
                                        out=np.zeros_like(raw_tp, dtype=float),
                                        where=(raw_tp + raw_fn) > 0)
        metrics['f_micro'] = self._compute_f(metrics['pr_micro'], metrics['rc_micro'])
        
        # TPR (True Positive Rate) = recall = TP / (TP + FN)
        # Stored separately for AUC-ROC computation which requires both TPR and FPR curves
        metrics['tpr'] = metrics['rc_micro']
        
        # Compute TN (True Negatives) and FPR (False Positive Rate) for AUC-ROC
        # Note: Only computed for unweighted metrics as weighted TN is not well-defined
        if compute_tn and n_proteins is not None and n_terms is not None:
            # Total possible cases = N_proteins × N_terms
            T = n_proteins * n_terms
            # TN = Total - TP - FP - FN (only valid for unweighted counts)
            raw_tn = T - raw_tp - raw_fp - raw_fn
            metrics['tn'] = raw_tn
            # FPR (False Positive Rate) = FP / (FP + TN)
            metrics['fpr'] = np.divide(raw_fp, raw_fp + raw_tn,
                                      out=np.zeros_like(raw_fp, dtype=float),
                                      where=(raw_fp + raw_tn) > 0)

        return metrics

    def _best_scores(self, metrics_df: pd.DataFrame) -> Dict[str, Dict]:
        """Return best score, tau, and cov_max per metric for each namespace."""
        grade_metrics = {
            "brier",
            "brier_w",
            "ece",
            "ece_w",
            "go_coherence",
            "hierarchy_violation",
            "aupr_term_macro",
            "aupr",
            "aupr_w",
            "auc_roc",
            "auc_roc_w",
        }
        minimize_metrics = {"s", "s_w", "brier", "brier_w", "ece", "ece_w", "hierarchy_violation"}

        results: Dict[str, Dict] = {}
        for ns, group in metrics_df.groupby("ns"):
            ns_results: Dict[str, Dict[str, float]] = {}
            for metric in BEST_METRICS:
                if metric not in group.columns:
                    continue

                metric_series = group[metric]
                if metric_series.isna().all():
                    continue

                if metric in grade_metrics:
                    ns_results[metric] = {
                        "best_score": float(metric_series.dropna().iloc[0]),
                        "best_tau": np.nan,
                        "cov_max": np.nan,
                    }
                    continue

                metric_non_null = group.dropna(subset=[metric])
                if metric_non_null.empty:
                    continue

                if metric in minimize_metrics:
                    idx = metric_non_null[metric].idxmin()
                else:
                    idx = metric_non_null[metric].idxmax()

                row = group.loc[idx]
                cov_col = "cov_w" if metric.endswith("_w") else "cov"
                cov_max = float(group[cov_col].max()) if cov_col in group.columns else np.nan
                ns_results[metric] = {
                    "best_score": float(row[metric]),
                    "best_tau": float(row["tau"]),
                    "cov_max": cov_max,
                }

            results[ns] = ns_results

        return results

    @staticmethod
    def _term_indices(ontology, use_weighted: bool) -> List[int]:
        """Indices into `ontology.ids` scored by the threshold metrics: the ontology's terms of interest (all terms, or
        only terms with a parent when orphans are not allowed, i.e. without the roots, as CAFA-evaluator -no_orphans),
        restricted to IA > 0 terms for the weighted metrics."""
        toi = getattr(ontology, "toi", None)
        idx = np.asarray(toi, dtype=int) if isinstance(toi, (np.ndarray, list, tuple)) else np.arange(len(ontology.ids))
        if use_weighted and ontology.toi_ia is not None:
            idx = np.intersect1d(idx, np.asarray(ontology.toi_ia, dtype=int))
        return idx.tolist()

    @staticmethod
    def _restrict_to_rows(gt: GroundTruth, pred: Prediction, gt_rows: np.ndarray) -> tuple[GroundTruth, Prediction]:
        """Copies of `gt` and `pred` holding only the proteins at ground-truth rows `gt_rows`, matched by protein id."""
        row_to_uid = {row: uid for uid, row in gt.ids.items()}
        uids = [row_to_uid[int(r)] for r in gt_rows]
        pred_rows = gt_rows if pred.ids == gt.ids else np.array([pred.ids[uid] for uid in uids], dtype=int)
        ids = {uid: i for i, uid in enumerate(uids)}

        def take(m, rows):
            return None if m is None else m[rows]

        gt_sub = GroundTruth(ids=ids, matrix=take(gt.matrix, gt_rows), namespace=gt.namespace, idx_topo=gt.idx_topo)
        gt_sub.propagated_matrix = take(gt.propagated_matrix, gt_rows)
        pred_sub = Prediction(ids=dict(ids), matrix=take(pred.matrix, pred_rows), namespace=pred.namespace,
                              idx_topo=pred.idx_topo)
        pred_sub.propagated_matrix = take(pred.propagated_matrix, pred_rows)
        return gt_sub, pred_sub

    def _annotated_view(self, gt: GroundTruth, pred: Prediction, keep: np.ndarray, namespace: str,
                        kind: str) -> tuple[GroundTruth, Prediction, int]:
        """(gt, pred, n) restricted to the proteins in `keep` (proteins with ground truth among the evaluated terms)."""
        n = int(keep.sum())
        if 0 < n < len(keep):
            logger.info("%s %s metrics: %d of %d proteins have no ground-truth term among the evaluated terms and are "
                        "left out of the protein-centric metrics", namespace, kind, len(keep) - n, len(keep))
            gt, pred = self._restrict_to_rows(gt, pred, np.flatnonzero(keep))
        return gt, pred, n

    def evaluate(
        self,
        predictions: Dict[OntologyAspect, Prediction],
        ground_truth: Dict[OntologyAspect, GroundTruth],
        go_ontology: GOOntology,
        filename: str,
        save_dir: Optional[Path] = None,
        file_prefix: str = "",
        compute_term_metrics: bool = True,
    ) -> tuple[EvaluationResults, pd.DataFrame, Optional[pd.DataFrame]]:
        logger.info(f"Starting evaluation with {len(predictions)} aspect(s): {list(predictions.keys())}")
        logger.info(
            "Threshold sweep: %d thresholds from %.3f to %.3f",
            len(self.tau_arr),
            self.tau_arr[0],
            self.tau_arr[-1],
        )

        dfs = []
        dfs_w = []

        for idx_ns, namespace in enumerate(predictions, 1):
            if namespace not in ground_truth:
                continue

            logger.info("[%d/%d] Evaluating aspect: %s", idx_ns, len(predictions), namespace)
            ont = go_ontology.get_ontology(namespace)

            gt_ns, pred_ns = ground_truth[namespace], predictions[namespace]
            gt_ns_ids = [gt_ns.idx_topo[i] for i in ont.ids]
            gt_matrix = np.asarray(gt_ns.propagated_matrix[:, gt_ns_ids])

            # Threshold metrics score the ontology's terms of interest (no roots when orphans are not allowed) and
            # average over the proteins with at least one ground-truth term among them (positive-IA terms for the
            # weighted metrics), as the CAFA 5 evaluator does (CAFA-evaluator-PK: toi, proteins_has_gt). Otherwise a
            # protein whose ground truth is entirely masked (excluded terms, a label-space restriction, a root-only
            # annotation) stays in the recall and coverage denominators as a zero-recall protein. The term-centric
            # metrics below keep all proteins and terms.
            unweighted_terms = self._term_indices(ont, use_weighted=False)
            n_terms = len(unweighted_terms)
            if n_terms == 0:
                continue
            gt_unw, pred_unw, n_proteins = self._annotated_view(
                gt_ns, pred_ns, gt_matrix[:, unweighted_terms].any(axis=1), namespace, "unweighted")
            if n_proteins == 0:
                logger.warning("[%d/%d] No protein has a ground-truth term for %s - skipping", idx_ns,
                               len(predictions), namespace)
                continue

            ne = np.full(len(self.tau_arr), n_proteins)

            df_unw = self._compute_metrics_fast(pred_unw, gt_unw, ont, use_weighted=False)
            df_unw = self._normalize(df_unw, namespace, ne, n_proteins, n_terms)
            dfs.append(df_unw)

            if ont.ic_arr is not None and ont.toi_ia is not None and len(ont.toi_ia) > 0:
                logger.info(
                    "[%d/%d] Weighted metrics enabled for %s with %d positive-IA terms",
                    idx_ns,
                    len(predictions),
                    namespace,
                    len(ont.toi_ia),
                )
                gt_w, pred_w, n_proteins_w = self._annotated_view(
                    gt_ns, pred_ns, gt_matrix[:, self._term_indices(ont, use_weighted=True)].any(axis=1), namespace,
                    "weighted")
                ne_w = np.full(len(self.tau_arr), n_proteins_w)
                df_w = self._compute_metrics_fast(pred_w, gt_w, ont, use_weighted=True)
                df_w = self._normalize(df_w, namespace, ne_w, n_proteins_w, n_terms, compute_tn=False)
                dfs_w.append(df_w)
            elif ont.ic_arr is None:
                logger.info("[%d/%d] Weighted metrics disabled for %s (no IA loaded)", idx_ns, len(predictions), namespace)
            else:
                logger.warning(
                    "[%d/%d] Weighted metrics disabled for %s (IA loaded but no positive-IA terms found)",
                    idx_ns,
                    len(predictions),
                    namespace,
                )

        if not dfs:
            logger.warning("No terms found in any aspect after filtering - skipping evaluation")
            return EvaluationResults(items=[]), pd.DataFrame(), None

        dfs = pd.concat(dfs)

        if dfs_w:
            dfs_w = pd.concat(dfs_w)
            dfs = pd.merge(dfs, dfs_w, on=["ns", "tau"], suffixes=("", "_w"))

        dfs = dfs[dfs["cov"] > 0].reset_index(drop=True)
        if dfs.empty:
            logger.warning("No rows with coverage > 0 after filtering - skipping evaluation")
            return EvaluationResults(items=[]), pd.DataFrame(), None

        results_struct = EvaluationResults()
        best_per_ns = self._best_scores(dfs)
        grade_metrics_by_ns: Dict[str, Dict[str, float]] = {}

        for namespace in dfs["ns"].unique():
            ns_eval = NamespaceEvaluation(filename=filename, ns=namespace)

            ns_data = dfs[dfs["ns"] == namespace].copy()
            for _, row in ns_data.iterrows():
                ns_eval.curves.append(ThresholdMetrics(**{k: row.get(k) for k in ThresholdMetrics.__dataclass_fields__}))

            for metric, data in best_per_ns.get(namespace, {}).items():
                ns_eval.best_scores[metric] = data["best_score"]
                ns_eval.best_taus[metric] = data["best_tau"]
                ns_eval.cov_max[metric] = data["cov_max"]

            if "pr" in ns_data.columns and "rc" in ns_data.columns:
                pr_vals = ns_data["pr"].values
                rc_vals = ns_data["rc"].values
                valid_mask = ~(np.isnan(pr_vals) | np.isnan(rc_vals))
                if valid_mask.sum() > 1:
                    ns_eval.aupr = self._compute_aupr(pr_vals[valid_mask], rc_vals[valid_mask])

            if "pr_w" in ns_data.columns and "rc_w" in ns_data.columns:
                pr_w_vals = ns_data["pr_w"].values
                rc_w_vals = ns_data["rc_w"].values
                valid_mask_w = ~(np.isnan(pr_w_vals) | np.isnan(rc_w_vals))
                if valid_mask_w.sum() > 1:
                    ns_eval.aupr_w = self._compute_aupr(pr_w_vals[valid_mask_w], rc_w_vals[valid_mask_w])

            try:
                ont = go_ontology.get_ontology(namespace)
                gt_ns = ground_truth[namespace]
                pred_ns = predictions[namespace]

                term_ids = ont.ids
                gt_idx = [gt_ns.idx_topo[tid] for tid in term_ids]
                pred_idx = [pred_ns.idx_topo[tid] for tid in term_ids]

                gt_matrix_raw = gt_ns.matrix[:, gt_idx]
                pred_matrix_raw = pred_ns.matrix[:, pred_idx]
                gt_matrix_prop = gt_ns.propagated_matrix[:, gt_idx] > 0
                pred_matrix_prop = pred_ns.propagated_matrix[:, pred_idx]

                grade_metrics: Dict[str, float] = {}
                ns_eval.auc_roc = self._compute_rank_auc(gt_matrix_prop, pred_matrix_prop)
                grade_metrics["auc_roc"] = ns_eval.auc_roc

                if ns_eval.aupr is not None:
                    grade_metrics["aupr"] = ns_eval.aupr
                if ns_eval.aupr_w is not None:
                    grade_metrics["aupr_w"] = ns_eval.aupr_w

                ns_eval.aupr_term_macro = self._compute_term_macro_aupr(
                    gt_matrix_prop,
                    pred_matrix_prop,
                )
                grade_metrics["aupr_term_macro"] = ns_eval.aupr_term_macro

                ns_eval.brier = self._compute_brier(gt_matrix_raw, pred_matrix_raw, ic_arr=None)
                ns_eval.ece = self._compute_ece(gt_matrix_raw, pred_matrix_raw, ic_arr=None)
                grade_metrics["brier"] = ns_eval.brier
                grade_metrics["ece"] = ns_eval.ece

                if ont.ic_arr is not None:
                    ic_arr_aligned = np.array([ont.get_ic(tid) for tid in term_ids])
                    ns_eval.brier_w = self._compute_brier(gt_matrix_raw, pred_matrix_raw, ic_arr=ic_arr_aligned)
                    ns_eval.ece_w = self._compute_ece(gt_matrix_raw, pred_matrix_raw, ic_arr=ic_arr_aligned)
                    grade_metrics["brier_w"] = ns_eval.brier_w
                    grade_metrics["ece_w"] = ns_eval.ece_w

                f_tau = ns_eval.best_taus.get("f")
                if f_tau is not None and not np.isnan(f_tau):
                    try:
                        ns_eval.go_coherence = self._compute_go_coherence_for_matrix(
                            pred_matrix_prop >= f_tau, term_ids, ont
                        )
                        grade_metrics["go_coherence"] = ns_eval.go_coherence
                    except Exception as e:
                        logger.warning("Could not compute GO coherence for %s: %s", namespace, e)
                        ns_eval.go_coherence = None

                try:
                    ns_eval.hierarchy_violation = self._hierarchy_violation_rate(
                        pred_matrix_raw, term_ids, ont
                    )
                    grade_metrics["hierarchy_violation"] = ns_eval.hierarchy_violation
                except Exception as e:
                    logger.warning("Could not compute hierarchy violation for %s: %s", namespace, e)
                    ns_eval.hierarchy_violation = None

                for metric_name, metric_value in grade_metrics.items():
                    ns_eval.best_scores[metric_name] = metric_value
                    ns_eval.best_taus[metric_name] = np.nan
                    ns_eval.cov_max[metric_name] = np.nan

                grade_metrics_by_ns[namespace] = grade_metrics
            except Exception as e:
                logger.warning("Could not compute additional metrics for %s: %s", namespace, e)
                grade_metrics_by_ns[namespace] = {}

            results_struct.items.append(ns_eval)

        for ns, metrics in grade_metrics_by_ns.items():
            ns_mask = dfs["ns"] == ns
            for metric_name, metric_value in metrics.items():
                if metric_name not in dfs.columns:
                    dfs[metric_name] = np.nan
                dfs.loc[ns_mask, metric_name] = metric_value

        best_per_ns = self._best_scores(dfs)

        all_best_rows: list[pd.DataFrame] = []
        grade_metrics = {
            "brier",
            "brier_w",
            "ece",
            "ece_w",
            "go_coherence",
            "hierarchy_violation",
            "aupr_term_macro",
            "aupr",
            "aupr_w",
            "auc_roc",
            "auc_roc_w",
        }
        minimize_metrics = {"s", "s_w", "brier", "brier_w", "ece", "ece_w", "hierarchy_violation"}

        for metric in BEST_METRICS:
            if metric not in dfs.columns:
                continue

            metric_non_null = dfs.dropna(subset=[metric])
            if metric_non_null.empty:
                continue

            if metric in minimize_metrics:
                idx = metric_non_null.groupby("ns")[metric].idxmin()
            else:
                idx = metric_non_null.groupby("ns")[metric].idxmax()

            best_rows = dfs.loc[idx].reset_index(drop=True)
            if metric in grade_metrics:
                best_rows = pd.DataFrame(
                    {"ns": best_rows["ns"].values, metric: best_rows[metric].values, "best_metric": metric}
                )
            else:
                best_rows = best_rows.copy()
                best_rows["best_metric"] = metric

            all_best_rows.append(best_rows)

            available_scores = []
            for ns in ("BPO", "MFO", "CCO"):
                ns_score = best_per_ns.get(ns, {}).get(metric, {}).get("best_score")
                if ns_score is not None and not np.isnan(ns_score):
                    available_scores.append(float(ns_score))

            if len(available_scores) >= 2:
                all_best_rows.append(
                    pd.DataFrame([{"ns": "Total", metric: float(np.mean(available_scores)), "best_metric": metric}])
                )

        combined_best = None
        if all_best_rows:
            combined_best = pd.concat(all_best_rows, ignore_index=True)
            cols = combined_best.columns.tolist()
            cols.remove("best_metric")
            combined_best = combined_best[["best_metric"] + cols]

        df_terms: Optional[pd.DataFrame] = None
        if compute_term_metrics:
            term_depths = self._compute_term_depths(go_ontology)
            per_term_rows = []

            for namespace, ns_best in best_per_ns.items():
                if namespace not in predictions or namespace not in ground_truth:
                    continue

                ont = go_ontology.get_ontology(namespace)
                gt_ns = ground_truth[namespace]
                pred_ns = predictions[namespace]

                term_ids = ont.ids
                gt_idx = [gt_ns.idx_topo[tid] for tid in term_ids]
                pred_idx = [pred_ns.idx_topo[tid] for tid in term_ids]

                gt_matrix = gt_ns.propagated_matrix[:, gt_idx] > 0
                pred_matrix = pred_ns.propagated_matrix[:, pred_idx]

                for metric_name, data in ns_best.items():
                    tau = data["best_tau"]
                    if np.isnan(tau):
                        continue

                    p = pred_matrix >= tau
                    tp = np.logical_and(p, gt_matrix).sum(axis=0).astype(int)
                    fp = np.logical_and(p, np.logical_not(gt_matrix)).sum(axis=0).astype(int)
                    fn = np.logical_and(np.logical_not(p), gt_matrix).sum(axis=0).astype(int)
                    support = gt_matrix.sum(axis=0).astype(int)
                    predicted = p.sum(axis=0).astype(int)

                    denom_pr = tp + fp
                    denom_rc = tp + fn

                    precision = np.divide(tp, denom_pr, out=np.zeros_like(tp, dtype=float), where=denom_pr > 0)
                    recall = np.divide(tp, denom_rc, out=np.zeros_like(tp, dtype=float), where=denom_rc > 0)
                    f1 = np.divide(
                        2 * precision * recall,
                        precision + recall,
                        out=np.zeros_like(precision, dtype=float),
                        where=(precision + recall) > 0,
                    )

                    for i, tid in enumerate(term_ids):
                        row = {
                            "ns": namespace,
                            "term_id": tid,
                            "best_metric": metric_name,
                            "tau": tau,
                            "tp": int(tp[i]),
                            "fp": int(fp[i]),
                            "fn": int(fn[i]),
                            "support": int(support[i]),
                            "predicted": int(predicted[i]),
                            "precision": float(precision[i]),
                            "recall": float(recall[i]),
                            "f1": float(f1[i]),
                            "depth": term_depths.get(tid, np.nan),
                        }
                        if ont.ic_arr is not None:
                            try:
                                row["ia"] = float(ont.get_ic(tid))
                            except Exception:
                                row["ia"] = np.nan
                        else:
                            row["ia"] = np.nan
                        per_term_rows.append(row)

            if per_term_rows:
                df_terms = pd.DataFrame(per_term_rows)

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"{file_prefix}_" if file_prefix else ""

            dfs.to_csv(save_dir / f"{prefix}metrics_full.csv", index=False, float_format="%.4f")
            if combined_best is not None:
                combined_best.to_csv(save_dir / f"{prefix}metrics_best.csv", index=False, float_format="%.4f")
            if df_terms is not None:
                df_terms.to_csv(save_dir / f"{prefix}metrics_terms_best.csv", index=False, float_format="%.4f")

        logger.info("Evaluation complete")
        return results_struct, dfs, df_terms