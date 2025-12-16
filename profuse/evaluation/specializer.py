from typing import Dict, List, Tuple, Optional, Set, Any, Callable
import logging
import numpy as np
from profuse.data.goontology import GOOntology, OntologyAspect
from profuse.evaluation.schema import GroundTruth, Prediction

logger = logging.getLogger(__name__)

class Specializer:
    """
    A generic specializer that stratifies evaluation based on a specified method.
    Supports both term-based stratification (e.g. IC, Depth) and protein-based stratification (e.g. Sequence Length).
    """
    
    def __init__(self, method: str, threshold: Optional[float] = None):
        """
        Args:
            method: The specialization method ('ic', 'depth', 'frequency').
            threshold: Optional threshold for splitting.
                       - For 'ic': IC cutoff (Low < T, High >= T). Default: median
                       - For 'depth': Depth cutoff (Shallow < T, Deep >= T). Default: median
                       - For 'frequency': Defines rare (<= T) and frequent (>= 1-T) quantiles. Default: 0.2 (bottom 20% vs top 20%)
        """
        self.method = method
        self.threshold = threshold

    def specialize(self, 
                   ground_truth: Dict[OntologyAspect, GroundTruth], 
                   predictions: Dict[OntologyAspect, Prediction],
                   ontology: Optional[GOOntology] = None,
                   protein_properties: Optional[Dict[str, float]] = None
                   ) -> Dict[str, Tuple[Dict[OntologyAspect, GroundTruth], Dict[OntologyAspect, Prediction]]]:
        """
        Stratify the ground truth and predictions.
        """
        if self.method == "ic":
            if ontology is None:
                raise ValueError("Ontology must be provided for IC specialization")
            return self._specialize_by_ic(ground_truth, predictions, ontology)
        elif self.method == "depth":
            if ontology is None:
                raise ValueError("Ontology must be provided for Depth specialization")
            return self._specialize_by_depth(ground_truth, predictions, ontology)
        elif self.method == "frequency":
            # Frequency can be computed from GT alone, but we pass ontology for consistency in signature
            return self._specialize_by_frequency(ground_truth, predictions, ontology)
        elif self.method == "sequence_property":
             if protein_properties is None:
                raise ValueError("protein_properties must be provided for sequence_property specialization")
             return self._specialize_by_protein(ground_truth, predictions, protein_properties)
        else:
            raise ValueError(f"Unknown specialization method: {self.method}")

    # --- Specific Specialization Logic ---

    def _specialize_by_ic(self, 
                          ground_truth: Dict[OntologyAspect, GroundTruth], 
                          predictions: Dict[OntologyAspect, Prediction],
                          ontology: GOOntology) -> Dict[str, Tuple[Dict[OntologyAspect, GroundTruth], Dict[OntologyAspect, Prediction]]]:
        
        term_ics = self._get_ic_values(ground_truth, ontology)
        if not term_ics:
            return {}
            
        values = list(term_ics.values())
        threshold = self.threshold
        if threshold is None:
            threshold = float(np.median(values))
            logger.info(f"Using median IC as threshold: {threshold:.4f}")
        else:
            logger.info(f"Using specified IC threshold: {threshold:.4f}")
        
        result = {}
        
        # Low IC (< threshold)
        low_terms = {aspect: set() for aspect in ground_truth}
        # High IC (>= threshold)
        high_terms = {aspect: set() for aspect in ground_truth}
        
        for aspect in ground_truth:
            for term in ground_truth[aspect].idx_topo:
                val = term_ics.get(term)
                if val is None:
                    continue
                if val < threshold:
                    low_terms[aspect].add(term)
                else:
                    high_terms[aspect].add(term)
                    
        result["Low IC"] = self._filter_matrices_by_term(ground_truth, predictions, low_terms)
        result["High IC"] = self._filter_matrices_by_term(ground_truth, predictions, high_terms)
        result["All"] = (ground_truth, predictions)
        
        logger.info(f"IC stratification: Low IC ({sum(len(v) for v in low_terms.values())} terms) | High IC ({sum(len(v) for v in high_terms.values())} terms)")
        
        return result

    def _specialize_by_depth(self, 
                             ground_truth: Dict[OntologyAspect, GroundTruth], 
                             predictions: Dict[OntologyAspect, Prediction],
                             ontology: GOOntology) -> Dict[str, Tuple[Dict[OntologyAspect, GroundTruth], Dict[OntologyAspect, Prediction]]]:
        
        term_depths = self._get_depth_values(ground_truth, ontology)
        if not term_depths:
            return {}
            
        values = list(term_depths.values())
        threshold = self.threshold
        if threshold is None:
            threshold = int(np.median(values))
            logger.info(f"Using median Depth as threshold: {threshold}")
        else:
            logger.info(f"Using specified Depth threshold: {threshold}")
        
        result = {}
        
        # Shallow (< threshold)
        shallow_terms = {aspect: set() for aspect in ground_truth}
        # Deep (>= threshold)
        deep_terms = {aspect: set() for aspect in ground_truth}
        
        for aspect in ground_truth:
            for term in ground_truth[aspect].idx_topo:
                val = term_depths.get(term)
                if val is None:
                    continue
                if val < threshold:
                    shallow_terms[aspect].add(term)
                else:
                    deep_terms[aspect].add(term)
                    
        result["Shallow"] = self._filter_matrices_by_term(ground_truth, predictions, shallow_terms)
        result["Deep"] = self._filter_matrices_by_term(ground_truth, predictions, deep_terms)
        result["All"] = (ground_truth, predictions)
        
        logger.info(f"Depth stratification: Shallow ({sum(len(v) for v in shallow_terms.values())} terms) | Deep ({sum(len(v) for v in deep_terms.values())} terms)")
        
        return result

    def _specialize_by_frequency(self, 
                                 ground_truth: Dict[OntologyAspect, GroundTruth], 
                                 predictions: Dict[OntologyAspect, Prediction],
                                 ontology: Optional[GOOntology]) -> Dict[str, Tuple[Dict[OntologyAspect, GroundTruth], Dict[OntologyAspect, Prediction]]]:
        
        term_freqs = self._get_frequency_values(ground_truth, ontology)
        if not term_freqs:
            return {}
            
        values = list(term_freqs.values())
        
        # Use threshold as quantile cutoff (default 0.2 for bottom 20% rare, top 20% frequent)
        q_low = self.threshold if self.threshold is not None else 0.2
        q_high = 1.0 - q_low
        
        q_low_val = np.percentile(values, q_low * 100)
        q_high_val = np.percentile(values, q_high * 100)
        
        logger.info(f"Frequency thresholds: Rare (<= {q_low*100:.0f}%) <= {q_low_val:.1f}, Frequent (>= {q_high*100:.0f}%) >= {q_high_val:.1f}")
        
        result = {}
        
        rare_terms = {aspect: set() for aspect in ground_truth}
        frequent_terms = {aspect: set() for aspect in ground_truth}
        
        for aspect in ground_truth:
            for term in ground_truth[aspect].idx_topo:
                val = term_freqs.get(term)
                if val is None:
                    continue
                if val <= q_low_val:
                    rare_terms[aspect].add(term)
                elif val >= q_high_val:
                    frequent_terms[aspect].add(term)
                    
        result["Rare"] = self._filter_matrices_by_term(ground_truth, predictions, rare_terms)
        result["Frequent"] = self._filter_matrices_by_term(ground_truth, predictions, frequent_terms)
        result["All"] = (ground_truth, predictions)
        
        logger.info(f"Frequency stratification: Rare ({sum(len(v) for v in rare_terms.values())} terms) | Frequent ({sum(len(v) for v in frequent_terms.values())} terms)")
        
        return result

    # --- Helper Methods ---

    def _filter_matrices_by_term(self, 
                       ground_truth: Dict[OntologyAspect, GroundTruth], 
                       predictions: Dict[OntologyAspect, Prediction],
                       terms_to_keep: Dict[OntologyAspect, Set[str]]) -> Tuple[Dict[OntologyAspect, GroundTruth], Dict[OntologyAspect, Prediction]]:
        
        new_gts = {}
        new_preds = {}
        
        for aspect in ground_truth:
            if aspect not in terms_to_keep:
                continue
                
            gt = ground_truth[aspect]
            keep_set = terms_to_keep[aspect]
            
            # Instead of slicing the matrix (which breaks idx_topo alignment with MetricsCalculator),
            # we mask (zero out) the terms that are not in the stratum.
            
            indices_to_drop = []
            for term, idx in gt.idx_topo.items():
                if term not in keep_set:
                    indices_to_drop.append(idx)
            
            # Create new GT with SAME structure but masked values
            new_gt = GroundTruth(
                ids=gt.ids,
                matrix=gt.matrix.copy(),
                namespace=gt.namespace,
                idx_topo=gt.idx_topo # Keep original mapping to satisfy MetricsCalculator
            )
            
            if indices_to_drop:
                new_gt.matrix[:, indices_to_drop] = False
                
            if gt.propagated_matrix is not None:
                new_gt.propagated_matrix = gt.propagated_matrix.copy()
                if indices_to_drop:
                    new_gt.propagated_matrix[:, indices_to_drop] = 0
            
            new_gts[aspect] = new_gt
            
            if aspect in predictions:
                pred = predictions[aspect]
                new_pred = Prediction(
                    ids=pred.ids,
                    matrix=pred.matrix.copy(),
                    namespace=pred.namespace,
                    idx_topo=pred.idx_topo # Keep original mapping
                )
                
                if indices_to_drop:
                    new_pred.matrix[:, indices_to_drop] = 0.0
                
                if pred.propagated_matrix is not None:
                    new_pred.propagated_matrix = pred.propagated_matrix.copy()
                    if indices_to_drop:
                        new_pred.propagated_matrix[:, indices_to_drop] = 0.0
                
                new_preds[aspect] = new_pred
                
        return new_gts, new_preds

    def _get_ic_values(self, ground_truth, ontology):
        term_ics = {}
        for aspect in ground_truth:
            if not ontology.has_aspect(aspect):
                continue
            ont_ns = ontology.get_ontology(aspect)
            for term in ground_truth[aspect].idx_topo:
                term_ics[term] = ont_ns.get_ic(term)
        return term_ics

    def _get_depth_values(self, ground_truth, ontology):
        depths = self._compute_depths(ontology)
        relevant_depths = {}
        for aspect in ground_truth:
            for term in ground_truth[aspect].idx_topo:
                if term in depths:
                    relevant_depths[term] = depths[term]
        return relevant_depths

    def _compute_depths(self, ontology: GOOntology) -> Dict[str, int]:
        depths = {}
        for aspect in ["MFO", "BPO", "CCO"]:
            if not ontology.has_aspect(aspect):
                continue
            
            ont_ns = ontology.get_ontology(aspect)
            ns_depths = {term_id: float('inf') for term_id in ont_ns.ids}
            
            roots = []
            for i, parents in enumerate(ont_ns.parents):
                if not parents:
                    term_id = ont_ns.ids[i]
                    ns_depths[term_id] = 0
                    roots.append(term_id)
            
            queue = roots
            while queue:
                current_id = queue.pop(0)
                current_depth = ns_depths[current_id]
                current_idx = ont_ns.id_to_index[current_id]
                
                for child_idx in ont_ns.children[current_idx]:
                    child_id = ont_ns.ids[child_idx]
                    if ns_depths[child_id] > current_depth + 1:
                        ns_depths[child_id] = current_depth + 1
                        queue.append(child_id)
            depths.update(ns_depths)
        return depths

    def _get_frequency_values(self, ground_truth, ontology):
        term_counts = {}
        for aspect, gt in ground_truth.items():
            counts = gt.matrix.sum(axis=0)
            for term, idx in gt.idx_topo.items():
                term_counts[term] = float(counts[idx])
        return term_counts

    # --- Protein-based Specialization ---

    def _specialize_by_protein(self, 
                               ground_truth: Dict[OntologyAspect, GroundTruth], 
                               predictions: Dict[OntologyAspect, Prediction],
                               protein_properties: Dict[str, float]) -> Dict[str, Tuple[Dict[OntologyAspect, GroundTruth], Dict[OntologyAspect, Prediction]]]:
        
        # Collect all protein IDs involved
        all_proteins = set()
        for gt in ground_truth.values():
            all_proteins.update(gt.ids.keys())
            
        # Filter properties to only relevant proteins
        relevant_props = {pid: val for pid, val in protein_properties.items() if pid in all_proteins}
        
        if not relevant_props:
            return {}
            
        values = list(relevant_props.values())
        
        # Default to median split for protein properties if no threshold
        threshold = self.threshold
        if threshold is None:
            threshold = float(np.median(values))
            
        result = {}
        
        # Low (< threshold)
        low_proteins = set()
        # High (>= threshold)
        high_proteins = set()
        
        for pid, val in relevant_props.items():
            if val < threshold:
                low_proteins.add(pid)
            else:
                high_proteins.add(pid)
                
        result["Low"] = self._filter_matrices_by_protein(ground_truth, predictions, low_proteins)
        result["High"] = self._filter_matrices_by_protein(ground_truth, predictions, high_proteins)
        result["All"] = (ground_truth, predictions)
        
        logger.info(f"Protein property stratification: Low ({len(low_proteins)} proteins) | High ({len(high_proteins)} proteins)")
            
        return result

    def _filter_matrices_by_protein(self,
                                    ground_truth: Dict[OntologyAspect, GroundTruth],
                                    predictions: Dict[OntologyAspect, Prediction],
                                    proteins_to_keep: Set[str]) -> Tuple[Dict[OntologyAspect, GroundTruth], Dict[OntologyAspect, Prediction]]:
        
        new_gts = {}
        new_preds = {}
        
        for aspect in ground_truth:
            gt = ground_truth[aspect]
            
            # Find indices of proteins to keep
            indices_to_keep = []
            new_ids = {}
            new_idx = 0
            
            for pid, idx in gt.ids.items():
                if pid in proteins_to_keep:
                    indices_to_keep.append(idx)
                    new_ids[pid] = new_idx
                    new_idx += 1
            
            if not indices_to_keep:
                continue
                
            new_gt = GroundTruth(
                ids=new_ids,
                matrix=gt.matrix[indices_to_keep, :].copy(),
                namespace=gt.namespace,
                idx_topo=gt.idx_topo
            )
            
            if gt.propagated_matrix is not None:
                new_gt.propagated_matrix = gt.propagated_matrix[indices_to_keep, :].copy()
                
            new_gts[aspect] = new_gt
            
            if aspect in predictions:
                pred = predictions[aspect]
                
                # Align prediction proteins with GT proteins (intersection)
                # Note: Prediction object might have different protein set/order than GT
                # But here we assume we want to keep the same subset
                
                pred_indices_to_keep = []
                pred_new_ids = {}
                pred_new_idx = 0
                
                for pid, idx in pred.ids.items():
                    if pid in proteins_to_keep:
                        pred_indices_to_keep.append(idx)
                        pred_new_ids[pid] = pred_new_idx
                        pred_new_idx += 1
                
                if pred_indices_to_keep:
                    new_pred = Prediction(
                        ids=pred_new_ids,
                        matrix=pred.matrix[pred_indices_to_keep, :].copy(),
                        namespace=pred.namespace,
                        idx_topo=pred.idx_topo
                    )
                    if pred.propagated_matrix is not None:
                        new_pred.propagated_matrix = pred.propagated_matrix[pred_indices_to_keep, :].copy()
                    
                    new_preds[aspect] = new_pred
                    
        return new_gts, new_preds
