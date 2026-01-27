import numpy as np
import pandas as pd
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
import json
import logging
from tqdm import tqdm
import logging
from tqdm import tqdm
from profuse.data.goontology import GOOntology
from profuse.data.goontology import OntologyAspect
from profuse.data.goontology import _OntologyNS
from profuse.evaluation.schema import Prediction, GroundTruth, ThresholdMetrics, NamespaceEvaluation, EvaluationResults

logger = logging.getLogger(__name__)


BEST_METRICS = ["f", "f_w", "s", "s_w", "aupr", "aupr_w", "auc_roc" , "auc_roc_w", "f_micro", "f_micro_w", "brier", "brier_w", "ece", "ece_w", "go_coherence", "hierarchy_violation"]

logger = logging.getLogger(__name__)


BEST_METRICS = ["f", "f_w", "s", "s_w", "aupr", "aupr_w", "auc_roc" , "auc_roc_w", "f_micro", "f_micro_w", "brier", "brier_w", "ece", "ece_w", "go_coherence", "hierarchy_violation"]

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
        
        metric_type = "weighted" if use_weighted else "unweighted"
        logger.info(f"  Computing {metric_type} metrics over {len(self.tau_arr)} thresholds")
        
        # Select terms based on metric type
        if use_weighted and ontology.toi_ia is not None:
            # Weighted: use only terms with IA > 0
            terms_of_interest = [ontology.ids[idx] for idx in ontology.toi_ia]
        else:
            # Unweighted: use all terms
            terms_of_interest = ontology.ids
        
        logger.info(f"  Using {len(terms_of_interest)} terms for {metric_type} evaluation")
        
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

        # Select terms based on metric type
        if use_weighted and ontology.toi_ia is not None:
            terms_of_interest = [ontology.ids[idx] for idx in ontology.toi_ia]
        else:
            terms_of_interest = ontology.ids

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
        # Use float32 to reduce memory bandwidth and speed up cumsums
        pred = np.asarray(pred_matrix, dtype=np.float32)
        gt_bool = np.asarray(ground_truth_matrix, dtype=bool)

        P, T = pred.shape
        tau = np.asarray(self.tau_arr, dtype=np.float32)
        K = tau.shape[0]

        # weights per term
        if ic_arr is None:
            # unweighted
            gt_w = gt_bool.astype(np.float32)                # (P,T)
            gt_total = gt_w.sum(axis=1)                      # (P,)
            pred_total = np.float32(T)                       # scalar
        else:
            w = np.asarray(ic_arr, dtype=np.float32)         # (T,)
            gt_w = gt_bool.astype(np.float32) * w[None, :]   # (P,T)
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
                [np.zeros((P, 1), dtype=np.float32),
                np.cumsum(tp_sorted, axis=1, dtype=np.float32)],
                axis=1
            )                                                # (P, T+1)
            tp_total = gt_total                               # (P,)
        else:
            w = np.asarray(ic_arr, dtype=np.float32)
            w_sorted = w[order]                               # (P,T)
            pred_prefix = np.concatenate(
                [np.zeros((P, 1), dtype=np.float32),
                np.cumsum(w_sorted, axis=1, dtype=np.float32)],
                axis=1
            )                                                # (P, T+1)
            tp_prefix = np.concatenate(
                [np.zeros((P, 1), dtype=np.float32),
                np.cumsum(tp_sorted, axis=1, dtype=np.float32)],
                axis=1
            )                                                # (P, T+1)
            pred_total = pred_prefix[:, -1]                  # (P,)
            tp_total = tp_prefix[:, -1]                      # (P,)

        # Outputs
        n_out  = np.empty(K, dtype=np.float32)
        tp_out = np.empty(K, dtype=np.float32)
        fp_out = np.empty(K, dtype=np.float32)
        fn_out = np.empty(K, dtype=np.float32)
        pr_out = np.empty(K, dtype=np.float32)
        rc_out = np.empty(K, dtype=np.float32)

        # Main loop over tau: O(K*P*logT) for searchsorted + O(K*P) arithmetic
        for k, tval in enumerate(tau):
            idx = np.sum(pred_sorted < tval, axis=1)


            # suffix TP weight per protein:
            # tp_w = tp_total - tp_prefix[idx]
            tp_w = tp_total - np.take_along_axis(tp_prefix, idx[:, None], axis=1).ravel()

            if ic_arr is None:
                # suffix predicted weight per protein is count
                pred_w = (T - idx).astype(np.float32)
            else:
                pred_w = pred_total - np.take_along_axis(pred_prefix, idx[:, None], axis=1).ravel()

            fp_w = pred_w - tp_w
            fn_w = gt_total - tp_w

            n_out[k]  = (pred_w > 0).sum(dtype=np.float32)
            tp_out[k] = tp_w.sum(dtype=np.float32)
            fp_out[k] = fp_w.sum(dtype=np.float32)
            fn_out[k] = fn_w.sum(dtype=np.float32)

            pr_out[k] = np.divide(tp_w, pred_w, out=np.zeros_like(tp_w), where=pred_w > 0).sum(dtype=np.float32)
            rc_out[k] = np.divide(tp_w, gt_total, out=np.zeros_like(tp_w), where=gt_total > 0).sum(dtype=np.float32)

        metrics = np.stack([n_out, tp_out, fp_out, fn_out, pr_out, rc_out], axis=1)
        return pd.DataFrame(metrics, columns=["n", "tp", "fp", "fn", "pr", "rc"])


    def _compute_metrics_fast(self, pred: Prediction, gt: GroundTruth, ontology: _OntologyNS, use_weighted: bool = False) -> pd.DataFrame:
        """
        Fast version (drop-in) of metrics over all tau thresholds for one namespace.

        Returns same columns as before: ["n","tp","fp","fn","pr","rc"]
        and matches the same definitions used in _confusion_for_tau.
        """
        metric_type = "weighted" if use_weighted else "unweighted"
        logger.info(f"  Computing {metric_type} metrics over {len(self.tau_arr)} thresholds (FAST)")

        # Select terms based on metric type
        if use_weighted and ontology.toi_ia is not None:
            terms_of_interest = [ontology.ids[idx] for idx in ontology.toi_ia]
        else:
            terms_of_interest = ontology.ids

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
        # Use float32 to reduce memory bandwidth and speed up cumsums
        pred = np.asarray(pred_matrix, dtype=np.float32)
        gt_bool = np.asarray(ground_truth_matrix, dtype=bool)

        P, T = pred.shape
        tau = np.asarray(self.tau_arr, dtype=np.float32)
        K = tau.shape[0]

        # weights per term
        if ic_arr is None:
            # unweighted
            gt_w = gt_bool.astype(np.float32)                # (P,T)
            gt_total = gt_w.sum(axis=1)                      # (P,)
            pred_total = np.float32(T)                       # scalar
        else:
            w = np.asarray(ic_arr, dtype=np.float32)         # (T,)
            gt_w = gt_bool.astype(np.float32) * w[None, :]   # (P,T)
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
                [np.zeros((P, 1), dtype=np.float32),
                np.cumsum(tp_sorted, axis=1, dtype=np.float32)],
                axis=1
            )                                                # (P, T+1)
            tp_total = gt_total                               # (P,)
        else:
            w = np.asarray(ic_arr, dtype=np.float32)
            w_sorted = w[order]                               # (P,T)
            pred_prefix = np.concatenate(
                [np.zeros((P, 1), dtype=np.float32),
                np.cumsum(w_sorted, axis=1, dtype=np.float32)],
                axis=1
            )                                                # (P, T+1)
            tp_prefix = np.concatenate(
                [np.zeros((P, 1), dtype=np.float32),
                np.cumsum(tp_sorted, axis=1, dtype=np.float32)],
                axis=1
            )                                                # (P, T+1)
            pred_total = pred_prefix[:, -1]                  # (P,)
            tp_total = tp_prefix[:, -1]                      # (P,)

        # Outputs
        n_out  = np.empty(K, dtype=np.float32)
        tp_out = np.empty(K, dtype=np.float32)
        fp_out = np.empty(K, dtype=np.float32)
        fn_out = np.empty(K, dtype=np.float32)
        pr_out = np.empty(K, dtype=np.float32)
        rc_out = np.empty(K, dtype=np.float32)

        # Main loop over tau: O(K*P*logT) for searchsorted + O(K*P) arithmetic
        for k, tval in enumerate(tau):
            idx = np.sum(pred_sorted < tval, axis=1)


            # suffix TP weight per protein:
            # tp_w = tp_total - tp_prefix[idx]
            tp_w = tp_total - np.take_along_axis(tp_prefix, idx[:, None], axis=1).ravel()

            if ic_arr is None:
                # suffix predicted weight per protein is count
                pred_w = (T - idx).astype(np.float32)
            else:
                pred_w = pred_total - np.take_along_axis(pred_prefix, idx[:, None], axis=1).ravel()

            fp_w = pred_w - tp_w
            fn_w = gt_total - tp_w

            n_out[k]  = (pred_w > 0).sum(dtype=np.float32)
            tp_out[k] = tp_w.sum(dtype=np.float32)
            fp_out[k] = fp_w.sum(dtype=np.float32)
            fn_out[k] = fn_w.sum(dtype=np.float32)

            pr_out[k] = np.divide(tp_w, pred_w, out=np.zeros_like(tp_w), where=pred_w > 0).sum(dtype=np.float32)
            rc_out[k] = np.divide(tp_w, gt_total, out=np.zeros_like(tp_w), where=gt_total > 0).sum(dtype=np.float32)

        metrics = np.stack([n_out, tp_out, fp_out, fn_out, pr_out, rc_out], axis=1)
        return pd.DataFrame(metrics, columns=["n", "tp", "fp", "fn", "pr", "rc"])


    def _normalize(self, metrics: pd.DataFrame, namespace: str, ne: np.ndarray, n_proteins: int = None, n_terms: int = None, compute_tn: bool = True) -> pd.DataFrame:
        """Normalize metrics per CAFA convention and compute additional metrics like TN and FPR."""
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

        # Micro-average
        metrics['pr_micro'] = np.divide(metrics['tp'], metrics['tp'] + metrics['fp'],
                                        out=np.zeros_like(metrics['tp'], dtype=float),
                                        where=(metrics['tp'] + metrics['fp']) > 0)
        metrics['rc_micro'] = np.divide(metrics['tp'], metrics['tp'] + metrics['fn'],
                                        out=np.zeros_like(metrics['tp'], dtype=float),
                                        where=(metrics['tp'] + metrics['fn']) > 0)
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
            metrics['tn'] = T - metrics['tp'] - metrics['fp'] - metrics['fn']
            # FPR (False Positive Rate) = FP / (FP + TN)
            metrics['fpr'] = np.divide(metrics['fp'], metrics['fp'] + metrics['tn'],
                                      out=np.zeros_like(metrics['fp'], dtype=float),
                                      where=(metrics['fp'] + metrics['tn']) > 0)

        return metrics

    def _best_scores(self, metrics_df: pd.DataFrame) -> Dict[str, Dict]:
        """Return best score, tau, and cov_max per metric for each namespace."""
        results = {}
        for ns, group in metrics_df.groupby("ns"):
            results[ns] = {}
            for metric in BEST_METRICS:
                if metric not in group.columns:
                    continue
                # Grade metrics are global (not threshold-dependent), so just use first value
                if metric in ["brier", "brier_w", "ece", "ece_w", "go_coherence", "hierarchy_violation"]:
                    # These are computed once per namespace, not per threshold
                    non_nan = group[metric].dropna()
                    if len(non_nan) > 0:
                        results[ns][metric] = {
                            "best_score": non_nan.iloc[0],
                            "best_tau": np.nan,  # N/A for global metrics
                            "cov_max": np.nan
                        }
                    continue
                # Threshold-based metrics
                if metric in ["s", "s_w"]:
                # Grade metrics are global (not threshold-dependent), so just use first value
                if metric in ["brier", "brier_w", "ece", "ece_w", "go_coherence", "hierarchy_violation"]:
                    # These are computed once per namespace, not per threshold
                    non_nan = group[metric].dropna()
                    if len(non_nan) > 0:
                        results[ns][metric] = {
                            "best_score": non_nan.iloc[0],
                            "best_tau": np.nan,  # N/A for global metrics
                            "cov_max": np.nan
                        }
                    continue
                # Threshold-based metrics
                if metric in ["s", "s_w"]:
                    idx = group[metric].idxmin()
                else:
                    idx = group[metric].idxmax()
                row = group.loc[idx]
                cov_col = "cov_w" if metric.endswith("_w") else "cov"
                results[ns][metric] = {
                    "best_score": row[metric],
                    "best_tau": row["tau"],
                    "cov_max": group[cov_col].max()
                }
        return results

    def evaluate(
        self,
        predictions: Dict[OntologyAspect, Prediction],
        ground_truth: Dict[OntologyAspect, GroundTruth],
        go_ontology: GOOntology,
        filename: str,
        save_dir: Optional[Path] = None,
        file_prefix: str = ""
        save_dir: Optional[Path] = None,
        file_prefix: str = ""
    ) -> EvaluationResults:
        logger.info(f"Starting evaluation with {len(predictions)} aspect(s): {list(predictions.keys())}")
        logger.info(f"Threshold sweep: {len(self.tau_arr)} thresholds from {self.tau_arr[0]:.3f} to {self.tau_arr[-1]:.3f}")
        
        logger.info(f"Starting evaluation with {len(predictions)} aspect(s): {list(predictions.keys())}")
        logger.info(f"Threshold sweep: {len(self.tau_arr)} thresholds from {self.tau_arr[0]:.3f} to {self.tau_arr[-1]:.3f}")
        
        dfs = []
        dfs_w = []
        results_struct = EvaluationResults()

        for idx_ns, namespace in enumerate(predictions, 1):
            logger.info(f"[{idx_ns}/{len(predictions)}] Evaluating aspect: {namespace}")
            ont = go_ontology.get_ontology(namespace)
            # ontolgoy ids and ground truth ids are different. 
            gt_ns_ids = [ground_truth[namespace].idx_topo[i] for i in ont.ids] 
           
            gt_matrix = ground_truth[namespace].propagated_matrix[:, gt_ns_ids]

            n_proteins, n_terms = gt_matrix.shape
            ne = np.full(len(self.tau_arr), n_proteins)
            
            # Compute UNWEIGHTED metrics (use all terms)
            df_unw = self._compute_metrics_fast(predictions[namespace], ground_truth[namespace], ont, use_weighted=False)
            df_unw = self._normalize(df_unw, namespace, ne, n_proteins, n_terms)
            dfs.append(df_unw)

            # Compute WEIGHTED metrics (use only terms with IA > 0)
            if ont.ic_arr is not None:
                ne_w = np.full(len(self.tau_arr), n_proteins)
                df_w = self._compute_metrics_fast(predictions[namespace], ground_truth[namespace], ont, use_weighted=True)
                df_w = self._normalize(df_w, namespace, ne_w, n_proteins, n_terms, compute_tn=False)
                dfs_w.append(df_w)

        # Handle empty results (no aspects or no terms after filtering)
        if not dfs:
            logger.warning("No terms found in any aspect after filtering - skipping evaluation")
            return EvaluationResults(items=[]), None

        # Handle empty results (no aspects or no terms after filtering)
        if not dfs:
            logger.warning("No terms found in any aspect after filtering - skipping evaluation")
            return EvaluationResults(items=[]), None

        dfs = pd.concat(dfs)
        
        if dfs_w:
            dfs_w = pd.concat(dfs_w)
            dfs = pd.merge(dfs, dfs_w, on=['ns', 'tau'], suffixes=('', '_w'))

        # Remove rows with no coverage
        dfs = dfs[dfs['cov'] > 0].reset_index(drop=True)
       
        # Store grade metrics temporarily to add to dfs later
        grade_metrics_by_ns = {}
        
       
        # Store grade metrics temporarily to add to dfs later
        grade_metrics_by_ns = {}
        
        # Build structured results
        best_per_ns = self._best_scores(dfs)
        for namespace in dfs['ns'].unique():
            ns_eval = NamespaceEvaluation(filename=filename, ns=namespace)
            
            # Get namespace-specific data
            ns_data = dfs[dfs['ns'] == namespace].copy()

            # curves
            for _, row in ns_data.iterrows():
                ns_eval.curves.append(ThresholdMetrics(**{k: row.get(k) for k in ThresholdMetrics.__dataclass_fields__}))

            # best scores/taus
            for metric, data in best_per_ns.get(namespace, {}).items():
                ns_eval.best_scores[metric] = data["best_score"]
                ns_eval.best_taus[metric] = data["best_tau"]
                ns_eval.cov_max[metric] = data["cov_max"]
            
            # Compute AUPR (Area Under Precision-Recall Curve)
            if 'pr' in ns_data.columns and 'rc' in ns_data.columns:
                # Use macro-averaged precision and recall
                pr_vals = ns_data['pr'].values
                rc_vals = ns_data['rc'].values
                # Filter out NaN values
                valid_mask = ~(np.isnan(pr_vals) | np.isnan(rc_vals))
                if valid_mask.sum() > 1:
                    ns_eval.aupr = self._compute_aupr(pr_vals[valid_mask], rc_vals[valid_mask])
            
            # Compute weighted AUPR if available
            if 'pr_w' in ns_data.columns and 'rc_w' in ns_data.columns:
                pr_w_vals = ns_data['pr_w'].values
                rc_w_vals = ns_data['rc_w'].values
                valid_mask_w = ~(np.isnan(pr_w_vals) | np.isnan(rc_w_vals))
                if valid_mask_w.sum() > 1:
                    ns_eval.aupr_w = self._compute_aupr(pr_w_vals[valid_mask_w], rc_w_vals[valid_mask_w])
            
            # Compute AUC-ROC (Area Under ROC Curve)
            if 'fpr' in ns_data.columns and 'tpr' in ns_data.columns:
                fpr_vals = ns_data['fpr'].values
                tpr_vals = ns_data['tpr'].values
                # Filter out NaN values
                valid_mask = ~(np.isnan(fpr_vals) | np.isnan(tpr_vals))
                if valid_mask.sum() > 1:
                    ns_eval.auc_roc = self._compute_auc(fpr_vals[valid_mask], tpr_vals[valid_mask])
            
            # Compute weighted AUC-ROC if available
            if 'fpr_w' in ns_data.columns and 'tpr_w' in ns_data.columns:
                fpr_w_vals = ns_data['fpr_w'].values
                tpr_w_vals = ns_data['tpr_w'].values
                valid_mask_w = ~(np.isnan(fpr_w_vals) | np.isnan(tpr_w_vals))
                if valid_mask_w.sum() > 1:
                    ns_eval.auc_roc_w = self._compute_auc(fpr_w_vals[valid_mask_w], tpr_w_vals[valid_mask_w])
            
            # Compute Brier Score and ECE
            try:
                ont = go_ontology.get_ontology(namespace)
                gt_ns = ground_truth[namespace]
                pred_ns = predictions[namespace]
                
                # Get aligned matrices
                term_ids = ont.ids
                gt_idx = [gt_ns.idx_topo[tid] for tid in term_ids]
                pred_idx = [pred_ns.idx_topo[tid] for tid in term_ids]
                
                # Use RAW (unpropagated) matrices for Brier, ECE, Hierarchy Violation
                gt_matrix_raw = gt_ns.matrix[:, gt_idx]
                pred_matrix_raw = pred_ns.matrix[:, pred_idx]
                
                # Use PROPAGATED matrices for GO Coherence
                pred_matrix_prop = pred_ns.propagated_matrix[:, pred_idx]
                
                # Store grade metrics for this namespace
                grade_metrics_by_ns[namespace] = {}
                
                # Unweighted Brier and ECE (from RAW matrix)
                ns_eval.brier = self._compute_brier(gt_matrix_raw, pred_matrix_raw, ic_arr=None)
                ns_eval.ece = self._compute_ece(gt_matrix_raw, pred_matrix_raw, ic_arr=None)
                grade_metrics_by_ns[namespace]['brier'] = ns_eval.brier
                grade_metrics_by_ns[namespace]['ece'] = ns_eval.ece
                
                # Weighted Brier and ECE if IC available (from RAW matrix)
                if ont.ic_arr is not None:
                    ic_arr_aligned = np.array([ont.get_ic(tid) for tid in term_ids])
                    ns_eval.brier_w = self._compute_brier(gt_matrix_raw, pred_matrix_raw, ic_arr=ic_arr_aligned)
                    ns_eval.ece_w = self._compute_ece(gt_matrix_raw, pred_matrix_raw, ic_arr=ic_arr_aligned)
                    grade_metrics_by_ns[namespace]['brier_w'] = ns_eval.brier_w
                    grade_metrics_by_ns[namespace]['ece_w'] = ns_eval.ece_w
                
                # GO Coherence (use best F-max threshold with PROPAGATED matrix)
                if 'f' in ns_eval.best_taus:
                    best_tau = ns_eval.best_taus['f']
                    bin_pred_matrix = pred_matrix_prop >= best_tau
                    try:
                        ns_eval.go_coherence = self._compute_go_coherence_for_matrix(
                            bin_pred_matrix, term_ids, ont
                        )
                        grade_metrics_by_ns[namespace]['go_coherence'] = ns_eval.go_coherence
                    except Exception as e:
                        logger.warning(f"Could not compute GO coherence for {namespace}: {e}")
                        ns_eval.go_coherence = None
                
                # Hierarchy Violation Rate (on RAW probabilities)
                try:
                    ns_eval.hierarchy_violation = self._hierarchy_violation_rate(
                        pred_matrix_raw, term_ids, ont
                    )
                    grade_metrics_by_ns[namespace]['hierarchy_violation'] = ns_eval.hierarchy_violation
                except Exception as e:
                    logger.warning(f"Could not compute hierarchy violation for {namespace}: {e}")
                    ns_eval.hierarchy_violation = None
                    
            except Exception as e:
                logger.warning(f"Could not compute additional metrics for {namespace}: {e}")
                grade_metrics_by_ns[namespace] = {}
            
            # Compute Brier Score and ECE
            try:
                ont = go_ontology.get_ontology(namespace)
                gt_ns = ground_truth[namespace]
                pred_ns = predictions[namespace]
                
                # Get aligned matrices
                term_ids = ont.ids
                gt_idx = [gt_ns.idx_topo[tid] for tid in term_ids]
                pred_idx = [pred_ns.idx_topo[tid] for tid in term_ids]
                
                # Use RAW (unpropagated) matrices for Brier, ECE, Hierarchy Violation
                gt_matrix_raw = gt_ns.matrix[:, gt_idx]
                pred_matrix_raw = pred_ns.matrix[:, pred_idx]
                
                # Use PROPAGATED matrices for GO Coherence
                pred_matrix_prop = pred_ns.propagated_matrix[:, pred_idx]
                
                # Store grade metrics for this namespace
                grade_metrics_by_ns[namespace] = {}
                
                # Unweighted Brier and ECE (from RAW matrix)
                ns_eval.brier = self._compute_brier(gt_matrix_raw, pred_matrix_raw, ic_arr=None)
                ns_eval.ece = self._compute_ece(gt_matrix_raw, pred_matrix_raw, ic_arr=None)
                grade_metrics_by_ns[namespace]['brier'] = ns_eval.brier
                grade_metrics_by_ns[namespace]['ece'] = ns_eval.ece
                
                # Weighted Brier and ECE if IC available (from RAW matrix)
                if ont.ic_arr is not None:
                    ic_arr_aligned = np.array([ont.get_ic(tid) for tid in term_ids])
                    ns_eval.brier_w = self._compute_brier(gt_matrix_raw, pred_matrix_raw, ic_arr=ic_arr_aligned)
                    ns_eval.ece_w = self._compute_ece(gt_matrix_raw, pred_matrix_raw, ic_arr=ic_arr_aligned)
                    grade_metrics_by_ns[namespace]['brier_w'] = ns_eval.brier_w
                    grade_metrics_by_ns[namespace]['ece_w'] = ns_eval.ece_w
                
                # GO Coherence (use best F-max threshold with PROPAGATED matrix)
                if 'f' in ns_eval.best_taus:
                    best_tau = ns_eval.best_taus['f']
                    bin_pred_matrix = pred_matrix_prop >= best_tau
                    try:
                        ns_eval.go_coherence = self._compute_go_coherence_for_matrix(
                            bin_pred_matrix, term_ids, ont
                        )
                        grade_metrics_by_ns[namespace]['go_coherence'] = ns_eval.go_coherence
                    except Exception as e:
                        logger.warning(f"Could not compute GO coherence for {namespace}: {e}")
                        ns_eval.go_coherence = None
                
                # Hierarchy Violation Rate (on RAW probabilities)
                try:
                    ns_eval.hierarchy_violation = self._hierarchy_violation_rate(
                        pred_matrix_raw, term_ids, ont
                    )
                    grade_metrics_by_ns[namespace]['hierarchy_violation'] = ns_eval.hierarchy_violation
                except Exception as e:
                    logger.warning(f"Could not compute hierarchy violation for {namespace}: {e}")
                    ns_eval.hierarchy_violation = None
                    
            except Exception as e:
                logger.warning(f"Could not compute additional metrics for {namespace}: {e}")
                grade_metrics_by_ns[namespace] = {}
            
            results_struct.items.append(ns_eval)

        df_terms = None  # Initialize before save_dir block
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"{file_prefix}_" if file_prefix else ""
            
            # Add grade metrics columns to dfs (broadcast to all rows of each namespace)
            for ns, metrics in grade_metrics_by_ns.items():
                ns_mask = dfs['ns'] == ns
                for metric_name, metric_value in metrics.items():
                    if metric_name not in dfs.columns:
                        dfs[metric_name] = np.nan
                    dfs.loc[ns_mask, metric_name] = metric_value
            
            dfs.to_csv(save_dir / f"{prefix}metrics_full.csv", index=False, float_format='%.4f')
            prefix = f"{file_prefix}_" if file_prefix else ""
            
            # Add grade metrics columns to dfs (broadcast to all rows of each namespace)
            for ns, metrics in grade_metrics_by_ns.items():
                ns_mask = dfs['ns'] == ns
                for metric_name, metric_value in metrics.items():
                    if metric_name not in dfs.columns:
                        dfs[metric_name] = np.nan
                    dfs.loc[ns_mask, metric_name] = metric_value
            
            dfs.to_csv(save_dir / f"{prefix}metrics_full.csv", index=False, float_format='%.4f')
            
            # Save best rows for all metrics in a single file
            all_best_rows = []
            for metric in BEST_METRICS:
                if metric not in dfs.columns:
                    continue
                try:
                    is_grade_metric = metric in ["brier", "brier_w", "ece", "ece_w", "go_coherence", "hierarchy_violation"]
                    
                    # For S-score, lower is better (min); for F-scores, higher is better (max)
                    if metric in ["s", "s_w", "brier", "brier_w", "ece", "ece_w", "hierarchy_violation"]:
                        best_rows = dfs.loc[dfs.groupby('ns')[metric].idxmin()].reset_index(drop=True)
                    else:
                        best_rows = dfs.loc[dfs.groupby('ns')[metric].idxmax()].reset_index(drop=True)
                    
                    # For grade metrics, create a clean dataframe with only relevant columns
                    if is_grade_metric:
                        # Only keep ns and the metric value itself
                        clean_data = {
                            'ns': best_rows['ns'].values,
                            metric: best_rows[metric].values,
                            'best_metric': metric
                        }
                        best_rows = pd.DataFrame(clean_data)
                    else:
                        # For threshold-based metrics, keep all columns
                        best_rows = best_rows.copy()
                        best_rows['best_metric'] = metric
                    
                    # For grade metrics, create a clean dataframe with only relevant columns
                    if is_grade_metric:
                        # Only keep ns and the metric value itself
                        clean_data = {
                            'ns': best_rows['ns'].values,
                            metric: best_rows[metric].values,
                            'best_metric': metric
                        }
                        best_rows = pd.DataFrame(clean_data)
                    else:
                        # For threshold-based metrics, keep all columns
                        best_rows = best_rows.copy()
                        best_rows['best_metric'] = metric
                    
                    all_best_rows.append(best_rows)
                    
                    # Add Total row for this metric if we have at least 2 ontologies
                    available_ontologies = [ns for ns in ["BPO", "MFO", "CCO"] if ns in best_per_ns and metric in best_per_ns[ns]]
                    
                    if len(available_ontologies) >= 2:
                        # Collect values from available ontologies
                        scores = [best_per_ns[ns][metric]["best_score"] for ns in available_ontologies]
                        
                        # Create Total row - only metric value and ns, no tau/cov/n
                        total_row_data = {
                            'ns': 'Total',
                            metric: np.mean(scores),
                            'best_metric': metric
                        }
                        
                        total_row = pd.DataFrame([total_row_data])
                        all_best_rows.append(total_row)
                    
                except Exception:
                    # Skip this metric if extraction fails
                    pass
            
            # Combine all best rows into a single file
            if all_best_rows:
                combined_best = pd.concat(all_best_rows, ignore_index=True)
                # Reorder columns to put best_metric first
                cols = combined_best.columns.tolist()
                cols.remove('best_metric')
                combined_best = combined_best[['best_metric'] + cols]
                combined_best.to_csv(save_dir / f"{prefix}metrics_best.csv", index=False, float_format='%.4f')

            # ------------------------------------------------------------------
            # per-GO-term metrics at the best thresholds (per namespace).
            # This gives term-level performance: tp, fp, fn, precision, recall, f1.
            # ------------------------------------------------------------------
            per_term_rows = []
            
            # Compute depths for all GO terms once (using BFS from roots)
            term_depths = self._compute_term_depths(go_ontology)

            for idx_ns, (namespace, ns_best) in enumerate(best_per_ns.items(), 1):
                ont = go_ontology.get_ontology(namespace)
                gt_ns = ground_truth[namespace]
                pred_ns = predictions[namespace]

                # Align matrices to ontology.ids
                term_ids = ont.ids
                gt_idx = [gt_ns.idx_topo[tid] for tid in term_ids]
                pred_idx = [pred_ns.idx_topo[tid] for tid in term_ids]
                assert gt_idx == pred_idx, "Per-term: GT and pred indices must match"

                gt_matrix = gt_ns.propagated_matrix[:, gt_idx] > 0  # bool
                pred_matrix = pred_ns.propagated_matrix[:, pred_idx]

                # For each metric, use its best tau and compute per-term metrics
                total_metrics = len(ns_best)
                total_terms = len(term_ids)
                
                # Progress bar for per-term metrics computation
                with tqdm(total=total_metrics * total_terms, desc=f"{namespace} per-term metrics", unit="term") as pbar:
                    for idx_metric, (metric_name, data) in enumerate(ns_best.items(), 1):
                        tau = data["best_tau"]

                        p = pred_matrix >= tau  # binary predictions

                        # term-wise counts along protein axis
                        tp = np.logical_and(p, gt_matrix).sum(axis=0).astype(int)
                        fp = np.logical_and(p, np.logical_not(gt_matrix)).sum(axis=0).astype(int)
                        fn = np.logical_and(np.logical_not(p), gt_matrix).sum(axis=0).astype(int)
                        support = gt_matrix.sum(axis=0).astype(int)      # positives in GT
                        predicted = p.sum(axis=0).astype(int)            # positives predicted

                        # precision / recall / F1 per term
                        denom_pr = tp + fp
                        denom_rc = tp + fn

                        precision = np.divide(
                            tp, denom_pr,
                            out=np.zeros_like(tp, dtype=float),
                            where=denom_pr > 0
                        )
                        recall = np.divide(
                            tp, denom_rc,
                            out=np.zeros_like(tp, dtype=float),
                            where=denom_rc > 0
                        )
                        f1 = np.divide(
                            2 * precision * recall,
                            precision + recall,
                            out=np.zeros_like(precision, dtype=float),
                            where=(precision + recall) > 0
                        )

                        for i, tid in enumerate(term_ids):
                            pbar.update(1)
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
                            }
                            # Add IA (Information Accretion/Content) if available
                            # Note: Column named 'ia' to match term_slices expectations
                            if ont.ic_arr is not None:
                                try:
                                    row["ia"] = float(ont.get_ic(tid))
                                except Exception:
                                    row["ia"] = np.nan
                            else:
                                row["ia"] = np.nan
                            
                            # Add depth (ontology depth from root)
                            row["depth"] = term_depths.get(tid, np.nan)
                            
                            # Add frequency (number of proteins annotated with this term)
                            row["frequency"] = int(support[i])
                            
                            per_term_rows.append(row)

            if per_term_rows:
                df_terms = pd.DataFrame(per_term_rows)
                logger.info(f"  Saving per-term metrics: {len(df_terms)} rows across {df_terms['ns'].nunique()} aspects")
                df_terms.to_csv(save_dir / f"{prefix}metrics_terms_best.csv", index=False, float_format='%.4f')
            else:
                df_terms = None
                logger.warning("  No per-term metrics generated")

        logger.info("Evaluation complete")
        return results_struct, df_terms
            # ------------------------------------------------------------------
            # per-GO-term metrics at the best thresholds (per namespace).
            # This gives term-level performance: tp, fp, fn, precision, recall, f1.
            # ------------------------------------------------------------------
            per_term_rows = []
            
            # Compute depths for all GO terms once (using BFS from roots)
            term_depths = self._compute_term_depths(go_ontology)

            for idx_ns, (namespace, ns_best) in enumerate(best_per_ns.items(), 1):
                ont = go_ontology.get_ontology(namespace)
                gt_ns = ground_truth[namespace]
                pred_ns = predictions[namespace]

                # Align matrices to ontology.ids
                term_ids = ont.ids
                gt_idx = [gt_ns.idx_topo[tid] for tid in term_ids]
                pred_idx = [pred_ns.idx_topo[tid] for tid in term_ids]
                assert gt_idx == pred_idx, "Per-term: GT and pred indices must match"

                gt_matrix = gt_ns.propagated_matrix[:, gt_idx] > 0  # bool
                pred_matrix = pred_ns.propagated_matrix[:, pred_idx]

                # For each metric, use its best tau and compute per-term metrics
                total_metrics = len(ns_best)
                total_terms = len(term_ids)
                
                # Progress bar for per-term metrics computation
                with tqdm(total=total_metrics * total_terms, desc=f"{namespace} per-term metrics", unit="term") as pbar:
                    for idx_metric, (metric_name, data) in enumerate(ns_best.items(), 1):
                        tau = data["best_tau"]

                        p = pred_matrix >= tau  # binary predictions

                        # term-wise counts along protein axis
                        tp = np.logical_and(p, gt_matrix).sum(axis=0).astype(int)
                        fp = np.logical_and(p, np.logical_not(gt_matrix)).sum(axis=0).astype(int)
                        fn = np.logical_and(np.logical_not(p), gt_matrix).sum(axis=0).astype(int)
                        support = gt_matrix.sum(axis=0).astype(int)      # positives in GT
                        predicted = p.sum(axis=0).astype(int)            # positives predicted

                        # precision / recall / F1 per term
                        denom_pr = tp + fp
                        denom_rc = tp + fn

                        precision = np.divide(
                            tp, denom_pr,
                            out=np.zeros_like(tp, dtype=float),
                            where=denom_pr > 0
                        )
                        recall = np.divide(
                            tp, denom_rc,
                            out=np.zeros_like(tp, dtype=float),
                            where=denom_rc > 0
                        )
                        f1 = np.divide(
                            2 * precision * recall,
                            precision + recall,
                            out=np.zeros_like(precision, dtype=float),
                            where=(precision + recall) > 0
                        )

                        for i, tid in enumerate(term_ids):
                            pbar.update(1)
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
                            }
                            # Add IA (Information Accretion/Content) if available
                            # Note: Column named 'ia' to match term_slices expectations
                            if ont.ic_arr is not None:
                                try:
                                    row["ia"] = float(ont.get_ic(tid))
                                except Exception:
                                    row["ia"] = np.nan
                            else:
                                row["ia"] = np.nan
                            
                            # Add depth (ontology depth from root)
                            row["depth"] = term_depths.get(tid, np.nan)
                            
                            # Add frequency (number of proteins annotated with this term)
                            row["frequency"] = int(support[i])
                            
                            per_term_rows.append(row)

            if per_term_rows:
                df_terms = pd.DataFrame(per_term_rows)
                logger.info(f"  Saving per-term metrics: {len(df_terms)} rows across {df_terms['ns'].nunique()} aspects")
                df_terms.to_csv(save_dir / f"{prefix}metrics_terms_best.csv", index=False, float_format='%.4f')
            else:
                df_terms = None
                logger.warning("  No per-term metrics generated")

        logger.info("Evaluation complete")
        return results_struct, df_terms
