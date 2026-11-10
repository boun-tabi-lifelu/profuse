#!/usr/bin/env python
"""Run a profuse checkpoint on every sequence of a FASTA file (profuse env).

Mirrors the ``source=fasta`` branch of ``profuse/inference.py`` using profuse's own
model loading, featuriser, ``SequenceDataset`` and ``predict_loader``. That branch
currently fails (``ProteinDataset.load_sequences`` returns a dict, not a dataset).

The released ProteinCNN checkpoints carry no label map, so the label index -> GO
term mapping is recovered by matching score columns against the stored
prediction CSV of the same checkpoint (proteins with ground truth). The match
also checks that the current code reproduces the stored scores.

Used for the paper's ProteinCNN runs of the DeepGOCNN comparison (all 3,328
CAFA3 test proteins); copied from experiments/deepgocnn_comparison/
proteincnn_infer_fasta.py of the run checkout. For a run trained here pass
--label-map <run dir>/go_terms_to_ids.json:

    python experiments/scripts/paper/predict_fasta.py --run-dir <run dir> \
        --model-filename checkpoints/best_model.ckpt \
        --label-map <run dir>/go_terms_to_ids.json \
        --fasta data/benchmarks/profuse-cafa3-l-min50/test_sequences.fasta \
        --out-csv <out>/predictions_<ASPECT>.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from profuse.data.dataset import ProteinDataset, ProteinRecord
from profuse.data.modules.base_dataset import SequenceDataset
from profuse.inference import _resolve_cfg_paths
from profuse.models.base_model import BaseModel


def _label_idx(x):
    return int(str(x).rsplit("_", 1)[-1])


def recover_label_map(scores, prots, ref_csv):
    ref = pd.read_csv(ref_csv)
    ref.columns = ["protein_id", "go_term_id", "score"]
    ref_mat = ref.pivot(index="protein_id", columns="go_term_id", values="score")
    idx = {p: i for i, p in enumerate(prots)}
    common = [p for p in ref_mat.index if p in idx]
    S = scores[[idx[p] for p in common]]            # (n, C) by label index
    T = ref_mat.loc[common].to_numpy(np.float64)    # (n, C) by term
    terms = np.array(ref_mat.columns)

    # Match columns in logit space (near-zero probabilities are indistinguishable
    # in probability space): mean L1 distance between every (index, term) pair.
    def logit(x):
        x = np.clip(x, 1e-30, 1 - 1e-7)
        return torch.from_numpy(np.log(x) - np.log1p(-x)).float().cuda()

    d = torch.cdist(logit(S).T.contiguous(), logit(T).T.contiguous(), p=1) / len(common)
    top2 = d.topk(2, dim=1, largest=False)
    best = top2.indices[:, 0].cpu().numpy()
    best_d = top2.values[:, 0].cpu().numpy()
    second = top2.values[:, 1].cpu().numpy()
    assert len(set(best)) == len(best), "label mapping is not a bijection"
    stats = dict(n_common=len(common), n_labels=len(best),
                 max_match_logit_mad=float(best_d.max()),
                 min_second_logit_mad=float(second.min()),
                 max_abs_diff_prob=float(np.abs(S - T[:, best]).max()),
                 mean_abs_diff_prob=float(np.abs(S - T[:, best]).mean()))
    return {int(j): str(terms[t]) for j, t in enumerate(best)}, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--ref-csv", default=None,
                    help="stored predictions of this checkpoint (recovers + checks label map)")
    ap.add_argument("--label-map", default=None, help="known go_terms_to_ids.json {term: idx}")
    ap.add_argument("--model-filename", default="best_model.ckpt")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    train_cfg = OmegaConf.load(BaseModel.resolve_config_path(str(run_dir), args.model_filename))
    model = BaseModel.load_from_dir(
        load_dir=str(run_dir), filename=args.model_filename, map_location=args.device,
        strict=True, config_override=_resolve_cfg_paths(train_cfg.model))
    model.to(args.device)
    model.eval()

    seqs = ProteinDataset.load_sequences(args.fasta)
    records = [ProteinRecord(uid=uid, sequence=s) for uid, s in seqs.items()]
    seq_ds = SequenceDataset(records=records, device=args.device, external_sequences=None)
    loader = DataLoader(seq_ds, batch_size=args.batch_size, shuffle=False, num_workers=4,
                        collate_fn=seq_ds.collate_fn)
    with torch.no_grad():
        rows = model.predict_loader(loader, device=args.device, threshold=0.0, id_to_go=None,
                                    apply_sigmoid=True)
    df = pd.DataFrame(rows, columns=["protein_id", "label", "score"])
    prots = list(dict.fromkeys(df.protein_id.values))
    n_labels = int(df.label.map(_label_idx).max()) + 1
    scores = np.zeros((len(prots), n_labels), dtype=np.float64)
    pi = {p: i for i, p in enumerate(prots)}
    scores[df.protein_id.map(pi).values, df.label.map(_label_idx).values] = df.score.values

    if args.label_map:
        id2go = {int(v): k for k, v in json.load(open(args.label_map)).items()}
        stats = dict(label_map=args.label_map)
        if args.ref_csv:
            rec, chk = recover_label_map(scores, prots, args.ref_csv)
            stats.update(chk, ref_map_agrees=rec == id2go)
    else:
        id2go, stats = recover_label_map(scores, prots, args.ref_csv)
    stats.update(n_proteins=len(prots))
    print(json.dumps(stats))
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df["go_term_id"] = df.label.map(_label_idx).map(id2go)
    df[["protein_id", "go_term_id", "score"]].to_csv(out, index=False)
    (out.with_suffix(".go_terms_to_ids.json")).write_text(
        json.dumps({t: j for j, t in id2go.items()}))
    (out.with_suffix(".inference_check.json")).write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
