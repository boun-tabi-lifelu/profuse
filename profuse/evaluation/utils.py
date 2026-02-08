# profuse/utils.py

import json
import torch
import pandas as pd
from pathlib import Path
from typing import List, Dict, Union, Optional
import logging

from profuse.models.schema.outputs import BatchAnnotationOutput
logger = logging.getLogger(__name__)

def save_predictions_to_csv(
    predictions: List[BatchAnnotationOutput],
    output_dir: Union[str, Path],
    go_terms_to_ids: Optional[Dict[str, int]] = None,
    go_terms_to_ids_path: Optional[Union[str, Path]] = None,
    filename: str = "predictions.csv",
) -> Path:
    """
    Save model predictions to CSV with columns:
        protein_id, go_term_id, probability

    Args:
    ----------
    predictions : list of dict
        Output from `trainer.predict()`. Each element should contain the following fields:
                "protein_ids": list[str] or list[int],
                "logits": torch.Tensor [B, C]
            
    output_dir : str or Path
        Directory to save the CSV.
    go_terms_to_ids : dict, optional
        Mapping of GO term -> class index. If not provided, will attempt to load from `go_terms_to_ids_path`.
    go_terms_to_ids_path : str or Path, optional
        JSON mapping of GO term -> class index.
    filename : str, default "predictions.csv"
        Name of output CSV file.

    Returns:
    -------
    Path
        Path to the saved CSV.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if go_terms_to_ids is not None:
        idx_to_go = {v: k for k, v in go_terms_to_ids.items()}
        logger.info(f"Using provided GO term mappings with {len(idx_to_go)} terms")
    else:   
        # Load GO mapping if provided
        if go_terms_to_ids_path and Path(go_terms_to_ids_path).exists():
            with open(go_terms_to_ids_path, "r") as f:
                go_to_idx = json.load(f)
            idx_to_go = {int(v): k for k, v in go_to_idx.items()}
            logger.info(f"Loaded {len(idx_to_go)} GO term mappings from {go_terms_to_ids_path}")
        else:
            raise ValueError("GO term mapping not found. Provide `go_terms_to_ids` or valid `go_terms_to_ids_path`.")

    # Collect predictions
    protein_ids, logits_list = [], []
    needs_sigmoid = False

    for batch in predictions:
        pids = batch.protein_ids
        logits = batch.logits.detach().cpu()

        # Check if logits seem to be unbounded → require sigmoid
        if logits.min() < 0 or logits.max() > 1:
            needs_sigmoid = True

        protein_ids.extend([str(pid) for pid in pids])
        logits_list.append(logits)

    # Concatenate first
    logits = torch.cat(logits_list, dim=0)  # [N, C]

    # Apply sigmoid to ALL or NONE
    if needs_sigmoid:
        probs = torch.sigmoid(logits)
    else:
        probs = logits

    N, C = probs.shape

    # Convert to rows
    rows = []
    probs_np = probs.numpy()
    for i, pid in enumerate(protein_ids):
        for c in range(C):
            rows.append((pid, idx_to_go[c], float(probs_np[i, c])))

    df = pd.DataFrame(rows, columns=["protein_id", "go_term_id", "score"])

    # Save
    out_path = output_dir / filename
    df.to_csv(out_path, index=False)
    logger.info(f"Saved predictions to {out_path} ({len(df)} rows, {N} proteins, {C} classes)")

    with open(output_dir / "go_terms_to_ids.json", "w") as f:
        json.dump(go_terms_to_ids, f)

    return out_path