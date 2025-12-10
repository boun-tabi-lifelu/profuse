import numpy as np
import pandas as pd
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
import json
from profuse.data.goontology import GOOntology
from profuse.data.goontology import OntologyAspect
from profuse.data.goontology import _OntologyNS
from profuse.evaluation.schema import Prediction, GroundTruth, ThresholdMetrics, NamespaceEvaluation, EvaluationResults


BEST_METRICS = ["f", "f_w", "s", "s_w", "aupr", "aupr_w", "auc_roc" , "auc_roc_w", "f_micro", "f_micro_w"]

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
        # Select terms based on metric type
        if use_weighted and ontology.toi_ia is not None:
            # Weighted: use only terms with IA > 0
            terms_of_interest = [ontology.ids[idx] for idx in ontology.toi_ia]
        else:
            # Unweighted: use all terms
            terms_of_interest = ontology.ids
        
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
                if metric == "s":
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
        save_dir: Optional[Path] = None
    ) -> EvaluationResults:
        dfs = []
        dfs_w = []
        results_struct = EvaluationResults()

        for namespace in predictions:
            ont = go_ontology.get_ontology(namespace)
            # ontolgoy ids and ground truth ids are different. 
            gt_ns_ids = [ground_truth[namespace].idx_topo[i] for i in ont.ids] 
           
            gt_matrix = ground_truth[namespace].propagated_matrix[:, gt_ns_ids]
            n_proteins, n_terms = gt_matrix.shape
            ne = np.full(len(self.tau_arr), n_proteins)
            
            # Compute UNWEIGHTED metrics (use all terms)
            df_unw = self._compute_metrics(predictions[namespace], ground_truth[namespace], ont, use_weighted=False)
            df_unw = self._normalize(df_unw, namespace, ne, n_proteins, n_terms)
            dfs.append(df_unw)

            # Compute WEIGHTED metrics (use only terms with IA > 0)
            if ont.ic_arr is not None:
                ne_w = np.full(len(self.tau_arr), n_proteins)
                df_w = self._compute_metrics(predictions[namespace], ground_truth[namespace], ont, use_weighted=True)
                df_w = self._normalize(df_w, namespace, ne_w, n_proteins, n_terms, compute_tn=False)
                dfs_w.append(df_w)

        dfs = pd.concat(dfs)
        
        if dfs_w:
            dfs_w = pd.concat(dfs_w)
            dfs = pd.merge(dfs, dfs_w, on=['ns', 'tau'], suffixes=('', '_w'))

        # Remove rows with no coverage
        dfs = dfs[dfs['cov'] > 0].reset_index(drop=True)
       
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
            
            results_struct.items.append(ns_eval)

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            dfs.to_csv(save_dir / "metrics_full.csv", index=False)
            
            # Save best rows for all metrics in a single file
            all_best_rows = []
            for metric in BEST_METRICS:
                if metric not in dfs.columns:
                    continue
                try:
                    # For S-score, lower is better (min); for F-scores, higher is better (max)
                    if metric in ["s", "s_w"]:
                        best_rows = dfs.loc[dfs.groupby('ns')[metric].idxmin()].reset_index(drop=True)
                    else:
                        best_rows = dfs.loc[dfs.groupby('ns')[metric].idxmax()].reset_index(drop=True)
                    
                    # Add a column to indicate which metric this is the best for
                    best_rows = best_rows.copy()
                    best_rows['best_metric'] = metric
                    all_best_rows.append(best_rows)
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
                combined_best.to_csv(save_dir / "metrics_best.csv", index=False)

            # ------------------------------------------------------------------
            # per-GO-term metrics at the best thresholds (per namespace).
            # This gives term-level performance: tp, fp, fn, precision, recall, f1.
            # ------------------------------------------------------------------
            per_term_rows = []

            for namespace, ns_best in best_per_ns.items():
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
                for metric_name, data in ns_best.items():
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
                        # Add IC if available
                        if ont.ic_arr is not None:
                            try:
                                row["ic"] = float(ont.get_ic(tid))
                            except Exception:
                                row["ic"] = np.nan
                        per_term_rows.append(row)

            if per_term_rows:
                df_terms = pd.DataFrame(per_term_rows)
                df_terms.to_csv(save_dir / "metrics_terms_best.csv", index=False)

        return results_struct
