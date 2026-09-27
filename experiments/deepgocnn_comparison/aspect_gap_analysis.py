#!/usr/bin/env python
"""Where does the Fmax gap between two models come from? (one aspect)

Both models are scored on the same GT proteins and the same vocabulary. The
script reports:
  * protein-centric Fmax (no prediction propagation, tau = 0.01..0.99) with
    precision, recall, coverage and mean predicted terms per protein at Fmax;
  * the share of GT proteins whose best score in the aspect is below tau;
  * per train-frequency bin: term-centric macro AUROC / AUPR, calibration
    (mean score vs prevalence over all (protein, term) pairs), Fmax computed
    within the bin, and each bin's share of true positives at the model's
    overall Fmax threshold.
"""

import json
from pathlib import Path

import click as ck
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from compare_datasets import NS2ASPECT, by_aspect, load_obo

BINS = [(50, 100), (100, 300), (300, 1000), (1000, 5000), (5000, 10 ** 9)]


def fmax_curve(S, Y, n_gt, ths=np.arange(0.01, 1.0, 0.01)):
    best = None
    for t in ths:
        P = S >= t
        npred = P.sum(1)
        tp = (P & Y).sum(1)
        has = npred > 0
        prec = (tp[has] / npred[has]).mean() if has.any() else 0.0
        rec = (tp / np.maximum(n_gt, 1)).mean()
        f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        if best is None or f > best["fmax"]:
            best = dict(fmax=f, tau=float(t), precision=float(prec), recall=float(rec),
                        coverage=float(has.mean()), mean_pred_terms=float(npred.mean()))
    return best


def load_model(pkl, terms_pkl, prots, vocab):
    df = pd.read_pickle(pkl)
    terms = list(pd.read_pickle(terms_pkl).terms.values)
    ti = {t: j for j, t in enumerate(terms)}
    cols = [ti[t] for t in vocab]
    P = np.stack(df.preds.values)
    pi = {p: i for i, p in enumerate(df.proteins.values)}
    return P[[pi[p] for p in prots]][:, cols].astype(np.float32)


@ck.command()
@ck.option("--aspect", default="BPO")
@ck.option("--model", "models", multiple=True, required=True, help="NAME=PREDS_PKL:TERMS_PKL")
@ck.option("--gt-test-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--train-pkl", required=True, type=ck.Path(path_type=Path),
           help="train pickle for term frequencies (the models' training labels)")
@ck.option("--go-obo", required=True, type=ck.Path(path_type=Path))
@ck.option("--out-json", required=True, type=ck.Path(path_type=Path))
def main(aspect, models, gt_test_pkl, train_pkl, go_obo, out_json):
    ont, alt = load_obo(go_obo)
    tr = pd.read_pickle(train_pkl)
    tr_a = by_aspect(dict(zip(tr.proteins, tr.annotations)), ont)[aspect]
    freq = pd.Series([t for s in tr_a.values() for t in s]).value_counts()
    te = pd.read_pickle(gt_test_pkl)
    gt = by_aspect(dict(zip(te.proteins, te.annotations)), ont)[aspect]
    prots = sorted(gt)
    vocab = sorted(freq.index)          # the models' shared aspect vocabulary
    vi = {t: j for j, t in enumerate(vocab)}
    Y = np.zeros((len(prots), len(vocab)), dtype=bool)
    for i, p in enumerate(prots):
        for t in gt[p]:
            if t in vi:
                Y[i, vi[t]] = True
    n_gt = np.array([len(gt[p]) for p in prots])       # includes out-of-vocabulary terms
    f_arr = freq[vocab].values
    res = {"aspect": aspect, "n_gt_proteins": len(prots), "n_vocab": len(vocab),
           "gt_pairs_in_vocab": int(Y.sum()), "gt_pairs_total": int(n_gt.sum()), "models": {}}
    res["bins"] = []
    for lo, hi in BINS:
        m = (f_arr >= lo) & (f_arr < hi)
        res["bins"].append(dict(bin=f"{lo}-{hi if hi < 10**9 else 'max'}", terms=int(m.sum()),
                                gt_pairs=int(Y[:, m].sum()),
                                gt_pair_share=float(Y[:, m].sum() / max(n_gt.sum(), 1))))
    for spec in models:
        name, paths = spec.split("=", 1)
        pkl, tpk = paths.split(":")
        S = load_model(pkl, tpk, prots, vocab)
        overall = fmax_curve(S, Y, n_gt)
        tau = overall["tau"]
        overall["share_proteins_max_below_tau"] = float((S.max(1) < tau).mean())
        overall["median_max_score"] = float(np.median(S.max(1)))
        per_bin = []
        tp_all = ((S >= tau) & Y).sum()
        for lo, hi in BINS:
            m = (f_arr >= lo) & (f_arr < hi)
            Sb, Yb = S[:, m], Y[:, m]
            ok = (Yb.sum(0) > 0) & (Yb.sum(0) < len(prots))
            aucs = [roc_auc_score(Yb[:, j], Sb[:, j]) for j in np.where(ok)[0]]
            aps = [average_precision_score(Yb[:, j], Sb[:, j]) for j in np.where(ok)[0]]
            rows = Yb.sum(1) > 0
            fb = fmax_curve(Sb[rows], Yb[rows], Yb[rows].sum(1)) if rows.any() else None
            per_bin.append(dict(
                bin=f"{lo}-{hi if hi < 10**9 else 'max'}", terms_evaluable=int(ok.sum()),
                macro_auroc=float(np.mean(aucs)) if aucs else None,
                macro_aupr=float(np.mean(aps)) if aps else None,
                mean_score=float(Sb.mean()) if Sb.size else None,
                prevalence=float(Yb.mean()) if Yb.size else None,
                mean_score_on_positives=float(Sb[Yb].mean()) if Yb.any() else None,
                fmax_within_bin=fb["fmax"] if fb else None,
                tp_share_at_tau=float(((Sb >= tau) & Yb).sum() / max(tp_all, 1)),
                tp_per_protein_at_tau=float(((Sb >= tau) & Yb).sum() / len(prots)),
                fp_per_protein_at_tau=float(((Sb >= tau) & ~Yb).sum() / len(prots))))
        res["models"][name] = dict(overall=overall, bins=per_bin)
        print(name, json.dumps(overall))
        for b in per_bin:
            print("   ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in b.items()})
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["bins"]))


if __name__ == "__main__":
    main()
