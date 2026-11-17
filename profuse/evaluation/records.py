# profuse/evaluation/records.py
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np

from profuse.data.dataset import GOAnnotation, ProteinRecord  

# Temporary file to convert between CAFAeval and profuse format. 
# TODO: remove/move this file after the conversion is done, decide if we could keep and integrate converter


def records_from_profuse(
    gts: Mapping[str, object],                 # {aspect -> GroundTruth}
    preds: Optional[Mapping[str, object]],     # {aspect -> Prediction} or None
    label_terms: Mapping[str, List[str]],      # {aspect -> [GO terms in column order]}
    which_matrix: str = "propagated",
) -> List[ProteinRecord]:
    """
    Convert profuse (GOOntology/Evaluator) matrices into ProteinRecord objects.
    - Ground truths -> GOAnnotation(term_id, aspect) appended to go_annotations.
    - Predictions   -> metadata["pred:<GO>"] = score (float) for nonzero entries.
    """
    by_uid: Dict[str, ProteinRecord] = {}

    # Ground truth annotations
    for aspect, gt in gts.items():
        terms = label_terms.get(aspect, [])
        # Build per-row positives
        for uid, row_idx in gt.ids.items():
            rec = by_uid.setdefault(uid, ProteinRecord(uid=uid))
            if which_matrix == "propagated":
                nz = np.where(gt.propagated_matrix[row_idx] > 0)[0]
            else:
                nz = np.where(gt.matrix[row_idx] > 0)[0]
            for j in nz:
                term = terms[j]
                rec.go_annotations.append(GOAnnotation(term_id=term, aspect=aspect))

    # Predictions (optional)
    if preds is not None:
        for aspect, pr in preds.items():
            if aspect not in label_terms:
                continue
            terms = label_terms[aspect]
            for uid, row_idx in pr.ids.items():
                rec = by_uid.setdefault(uid, ProteinRecord(uid=uid))
                if which_matrix == "propagated":
                    nz = np.where(pr.propagated_matrix[row_idx] != 0)[0]
                else:
                    nz = np.where(pr.matrix[row_idx] != 0)[0]
                for j in nz:
                    term = terms[j]
                    score = float(pr.matrix[row_idx, j])
                    rec.metadata[f"pred:{term}"] = score

    # Return stable order
    return [by_uid[uid] for uid in sorted(by_uid.keys())]


# ---------- CAFAEval path ----------

def _idx_to_term_from_cafa_graph(old_graph) -> List[str]:
    """Reconstruct index->GO term list from CAFA Graph. Index is in old_graph.terms_dict['index']."""
    terms_by_idx = [None] * len(old_graph.terms_dict)
    for go_id, meta in old_graph.terms_dict.items():
        terms_by_idx[meta["index"]] = go_id
    return terms_by_idx  # type: ignore[return-value]


def records_from_cafaeval(
    graphs_by_ns: Mapping[str, object],        # {namespace -> Graph}
    gts_by_ns: Mapping[str, object],           # {namespace -> GroundTruth}
    preds_by_ns: Optional[Mapping[str, object]] = None,  # {namespace -> Prediction}
) -> List[ProteinRecord]:
    """
    Convert CAFAEval matrices into ProteinRecord objects.
    - Ground truths -> GOAnnotation(term_id, aspect) appended to go_annotations.
    - Predictions   -> metadata["pred:<GO>"] = score (float) for nonzero entries.
    """
    # ns -> aspect mapping
    ns2aspect = {
        "biological_process": "BPO",
        "molecular_function": "MFO",
        "cellular_component": "CCO",
    }

    by_uid: Dict[str, ProteinRecord] = {}

    # GT annotations
    for ns, gt in gts_by_ns.items():
        aspect = ns2aspect.get(ns)
        if aspect is None:
            continue
        idx2term = _idx_to_term_from_cafa_graph(graphs_by_ns[ns])
        for uid, row_idx in gt.ids.items():
            rec = by_uid.setdefault(uid, ProteinRecord(uid=uid))
            nz = np.where(gt.matrix[row_idx] > 0)[0]
            for j in nz:
                term = idx2term[j]
                rec.go_annotations.append(GOAnnotation(term_id=term, aspect=aspect))

    # Predictions
    if preds_by_ns is not None:
        for ns, pr in preds_by_ns.items():
            aspect = ns2aspect.get(ns)
            if aspect is None:
                continue
            idx2term = _idx_to_term_from_cafa_graph(graphs_by_ns[ns])
            for uid, row_idx in pr.ids.items():
                rec = by_uid.setdefault(uid, ProteinRecord(uid=uid))
                nz = np.where(pr.matrix[row_idx] != 0)[0]
                for j in nz:
                    term = idx2term[j]
                    score = float(pr.matrix[row_idx, j])
                    rec.metadata[f"pred:{term}"] = score

    return [by_uid[uid] for uid in sorted(by_uid.keys())]
