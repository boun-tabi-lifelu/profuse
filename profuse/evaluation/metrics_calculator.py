import numpy as np
import pandas as pd
import multiprocessing as mp
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
import json
from profuse.evaluation.goaontology import GOOntology
from profuse.evaluation.goaontology import OntologyAspect
from profuse.evaluation.goaontology import _OntologyNS
from profuse.evaluation.schema import Prediction, GroundTruth, ThresholdMetrics, NamespaceEvaluation, EvaluationResults

class MetricsCalculator:
    """
    Computes evaluation metrics (Fmax, Smin, coverage, etc.)
    """

    def __init__(self, tau_step=0.01, normalization='cafa', n_cpu=0):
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
    def _compute_aupr(pr: np.ndarray, rc: np.ndarray) -> np.ndarray:
        """Area Under the Precision-Recall Curve."""
        raise NotImplementedError("AUPR is not implemented yet")
    
    @staticmethod
    def _compute_auc(pr: np.ndarray, rc: np.ndarray) -> np.ndarray:
        """Area Under the Receiver Operating Characteristic Curve."""
        raise NotImplementedError("AUC is not implemented yet")
    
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
        rows, cols = np.where(p)              # tuple of arrays
        pairs = list(zip(rows, cols))
        #print('pred pairs', pairs)
        rows, cols = np.where(ground_truth)              # tuple of arrays
        pairs = list(zip(rows, cols))
        #print('gt pairs', pairs)
        print('profuseeval p', p.shape)
        print('profuseeval g', ground_truth.shape)
     
        # True positives / false positives / false negatives
        intersection = np.logical_and(p, ground_truth)       # TP , shape: [B, N] B is batch size, N is number of terms 
        mis = np.logical_and(p, np.logical_not(ground_truth))               # FP, shape: [B, N]
        remaining = np.logical_and(np.logical_not(p), ground_truth)         # FN, shape: [B, N]

        print('profuseeval tau', tau)
        if ic_arr is not None:   
            print('profuseeval ic_arr is not None')
            weights = ic_arr
            p = p * weights 
            intersection = intersection * weights
            mis = mis * weights
            remaining = remaining * weights
        # rows, cols = np.where(p)              # tuple of arrays
        # pairs = list(zip(rows, cols))
        # print('pred pairs', pairs)
        n_pred = p.sum(axis=1)  # TP + FP per protein
        #print('n_pred', n_pred.shape)
        print(f'profuseeval {tau} tau n_pred', n_pred)
        n_intersection = intersection.sum(axis=1)
        print(f'profuseeval {tau} tau n_intersection', n_intersection)
        # Row metrics
        n = (p.sum(axis=1) > 0).sum()
        tp = n_intersection.sum()
        fp = mis.sum(axis=1).sum()
        fn = remaining.sum(axis=1).sum()
        pr = np.divide(n_intersection, n_pred, out=np.zeros_like(n_intersection, dtype=float), where=n_pred > 0).sum()
        rc = np.divide(n_intersection, num_ground_truth, out=np.zeros_like(n_intersection, dtype=float), where=num_ground_truth > 0).sum()
        print(f'profuseeval {tau} tau n', n)
        print(f'profuseeval {tau} tau n_intersection/tp', tp)
        print(f'profuseeval {tau} tau mis/fp', fp)
        print(f'profuseeval {tau} tau remaining/fn', fn)
        print(f'profuseeval {tau} tau precision', pr)
        print(f'profuseeval {tau} tau recall', rc)
        return np.array([n, tp, fp, fn, pr, rc], dtype=float)


    def _compute_metrics(self, pred: Prediction, gt: GroundTruth, ontology: _OntologyNS) -> pd.DataFrame:
        """Compute metrics over all tau thresholds for one namespace."""
        
        terms_of_interest = ontology.ids
        
        # Align by term IDs
        gt_toi = [gt.idx_topo[tid] for tid in terms_of_interest]
        pred_toi = [pred.idx_topo[tid] for tid in terms_of_interest]
        assert gt_toi == pred_toi, "Ground truth and prediction indices must match"

        # Extract matrices in aligned order
        ground_truth_matrix = gt.propagated_matrix[:, gt_toi]
        # TODO: check if this is correct
        pred_matrix = pred.propagated_matrix[:, pred_toi]

        # Get IC values in the same order as columns
        ic_arr = np.array([ontology.get_ic(tid) for tid in terms_of_interest]) if ontology.ic_arr is not None else None
        print('profuseeval g', ground_truth_matrix.shape)

        if ontology.ic_arr is None:
            print('profuseeval ic is None')
            num_ground_truth = ground_truth_matrix.sum(axis=1)
        else:
            print('profuseeval ic is not None')
            # num_ground_truth = (ground_truth_matrix * ontology.ia[terms_of_interest]).sum(axis=1)
            num_ground_truth = (ground_truth_matrix * ic_arr).sum(axis=1)
        print('profuseeval ground truth num', num_ground_truth)
        # Parallel compute over tau splits
        # tau_chunks = np.array_split(self.tau_arr, self.n_cpu)
        metrics = []
        for tau in self.tau_arr:
            metrics.append(self._confusion_for_tau(tau, ground_truth_matrix, pred_matrix, num_ground_truth, ic_arr))
        metrics = np.vstack(metrics)
        # print('metrics', metrics)
        # with mp.Pool(processes=self.n_cpu) as pool:
        #     print(ground_truth_matrix.shape)
        #     print(pred_matrix.shape)
        #     print(num_ground_truth.shape)
        #     print(ic_arr.shape)
        #     pool_args = [(tau, ground_truth_matrix, pred_matrix, num_ground_truth, ic_arr) for tau in tau_chunks]
        #     results = pool.starmap(self._confusion_for_tau, pool_args)
        #     # flatten
        #     metrics = np.vstack(results)

        columns = ["n", "tp", "fp", "fn", "pr", "rc"]
        return pd.DataFrame(metrics, columns=columns)

    def _normalize(self, metrics: pd.DataFrame, namespace: str, ne: np.ndarray) -> pd.DataFrame:
        """Normalize metrics per CAFA convention."""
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

        return metrics

    def _best_scores(self, metrics_df: pd.DataFrame) -> Dict[str, Dict]:
        """Return best score, tau, and cov_max per metric for each namespace."""
        results = {}
        for ns, group in metrics_df.groupby("ns"):
            results[ns] = {}
            for metric in ["f", "f_w", "s", "f_micro", "f_micro_w"]:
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
            print('namespace', namespace)
            ont = go_ontology.get_ontology(namespace)
            # ontolgoy ids and ground truth ids are different. 
            gt_ns_ids = [ground_truth[namespace].idx_topo[i] for i in ont.ids] 
           
            ne = np.full(len(self.tau_arr), ground_truth[namespace].propagated_matrix[:, gt_ns_ids].shape[0])
            df_unw = self._compute_metrics(predictions[namespace], ground_truth[namespace], ont)
            df_unw = self._normalize(df_unw, namespace, ne)
            dfs.append(df_unw)

            if getattr(ont, 'ia', None) is not None:
                ne_w = np.full(len(self.tau_arr), ground_truth[namespace].propagated_matrix[:, gt_ns_ids].shape[0])
                df_w = self._compute_metrics(predictions[namespace], ground_truth[namespace], ont)
                df_w = self._normalize(df_w, namespace, ne_w)
                dfs_w.append(df_w)

        dfs = pd.concat(dfs)
        
        if dfs_w:
            dfs_w = pd.concat(dfs_w)
            dfs = pd.merge(dfs, dfs_w, on=['ns', 'tau'], suffixes=('', '_w'))

        # build structured results
        best_per_ns = self._best_scores(dfs)
        for namespace in dfs['ns'].unique():
            ns_eval = NamespaceEvaluation(filename=filename, ns=namespace)

            # curves
            for _, row in dfs[dfs['ns'] == namespace].iterrows():
                ns_eval.curves.append(ThresholdMetrics(**{k: row.get(k) for k in ThresholdMetrics.__dataclass_fields__}))

            # best scores/taus
            for metric, data in best_per_ns.get(namespace, {}).items():
                ns_eval.best_scores[metric] = data["best_score"]
                ns_eval.best_taus[metric] = data["best_tau"]
                ns_eval.cov_max[metric] = data["cov_max"]

            results_struct.items.append(ns_eval)

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            dfs.to_csv(save_dir / "metrics_full.csv", index=False)

        return results_struct
