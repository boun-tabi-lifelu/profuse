#!/usr/bin/env python
"""DeepGOPlus evaluator, paper version (commit 7fb4af4, 2019-08-26).

Faithful re-packaging of ``evaluate_deepgoplus.py`` from
https://github.com/bio-ontology-research-group/deepgoplus at 7fb4af4 so it can be
pointed at arbitrary pickles. Metric logic is unchanged:

* ``Ontology(go.obo, with_rels=True)``: every ``relationship:`` line is an edge.
* IC = log2(min parent count / count) over train + test ``annotations``.
* GT = test ``annotations`` (already propagated in the pickle) restricted to the
  aspect namespace minus its root. GT is *not* restricted to the model vocabulary.
* thresholds t/100 for t in 0..100; predictions >= t get all ancestors added,
  then are restricted to the namespace minus root.
* recall averaged over proteins with >=1 GT term, precision over proteins with
  >=1 predicted term; Smin over the same thresholds; AUPR by trapezoid.

Deviations from the original script (none change the numbers):

* paths are CLI options instead of hard-coded ``data-cafa/...``;
* ``--alpha`` is honoured for every namespace (the 2019 script hard-codes
  0.55/0.59/0.46 and ignores the option); alpha=0 gives DeepGOCNN;
* diamond scores are optional when alpha=0;
* ``--preds-csv`` scores an arbitrary long CSV (protein_id, go_term_id, score), e.g. a
  profuse ensemble output, in place of preds (+ DIAMOND); each protein's scores are the
  dict the 2019 script builds, so the metric code is unchanged;
* ancestor sets are memoised and thresholds are evaluated in parallel;
* results are written as JSON instead of printed / plotted;
* IC is computed on the all-relation closure of the annotation sets (a no-op for
  DeepGOPlus pickles; needed for ground truths built with other propagation).
"""

import json
import math
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import click as ck
import numpy as np
import pandas as pd

DEEPGOPLUS_2019 = Path.home() / "deepgo" / "deepgoplus-2019"
sys.path.insert(0, str(DEEPGOPLUS_2019))
from utils import FUNC_DICT, NAMESPACES, Ontology  # noqa: E402

_STATE = {}


def evaluate_annotations(go, real_annots, pred_annots):
    """Verbatim from evaluate_deepgoplus.py@7fb4af4."""
    total = 0
    p = 0.0
    r = 0.0
    p_total = 0
    ru = 0.0
    mi = 0.0
    fps = []
    fns = []
    for i in range(len(real_annots)):
        if len(real_annots[i]) == 0:
            continue
        tp = set(real_annots[i]).intersection(set(pred_annots[i]))
        fp = pred_annots[i] - tp
        fn = real_annots[i] - tp
        for go_id in fp:
            mi += go.get_ic(go_id)
        for go_id in fn:
            ru += go.get_ic(go_id)
        fps.append(fp)
        fns.append(fn)
        tpn = len(tp)
        fpn = len(fp)
        fnn = len(fn)
        total += 1
        recall = tpn / (1.0 * (tpn + fnn))
        r += recall
        if len(pred_annots[i]) > 0:
            p_total += 1
            precision = tpn / (1.0 * (tpn + fpn))
            p += precision
    ru /= total
    mi /= total
    r /= total
    if p_total > 0:
        p /= p_total
    f = 0.0
    if p + r > 0:
        f = 2 * p * r / (p + r)
    s = math.sqrt(ru * ru + mi * mi)
    return f, p, r, s, ru, mi, fps, fns, total, p_total


def _eval_threshold(t):
    go_rels = _STATE["go"]
    deep_preds = _STATE["deep_preds"]
    labels = _STATE["labels"]
    go_set = _STATE["go_set"]
    anc = _STATE["anc"]
    threshold = t / 100.0
    preds = []
    for scores in deep_preds:
        new_annots = set()
        for go_id, score in scores.items():
            if score >= threshold:
                new_annots |= anc(go_id)
        preds.append(new_annots)
    preds = [set(filter(lambda y: y in go_set, x)) for x in preds]
    f, p, r, s, ru, mi, _, _, total, p_total = evaluate_annotations(go_rels, labels, preds)
    return dict(threshold=threshold, f=f, p=p, r=r, s=s, ru=ru, mi=mi,
                n_gt=total, n_pred=p_total)


@ck.command()
@ck.option("--go-file", required=True)
@ck.option("--train-data-file", required=True)
@ck.option("--test-data-file", required=True, help="pickle with proteins, annotations, preds")
@ck.option("--terms-file", default=None, help="required unless --preds-csv is given")
@ck.option("--ont", type=ck.Choice(["mf", "bp", "cc"]), required=True)
@ck.option("--alpha", default=0.0, help="weight of DiamondScore; 0 = DeepGOCNN only")
@ck.option("--diamond-scores-file", default=None)
@ck.option("--preds-csv", default=None,
           help="long CSV protein_id,go_term_id,score to evaluate instead of preds/DIAMOND")
@ck.option("--annotations-column", default="annotations")
@ck.option("--workers", default=16)
@ck.option("--out-json", required=True)
def main(go_file, train_data_file, test_data_file, terms_file, ont, alpha,
         diamond_scores_file, preds_csv, annotations_column, workers, out_json):
    go_rels = Ontology(go_file, with_rels=True)
    if preds_csv is None and terms_file is None:
        raise ck.UsageError("--terms-file is required unless --preds-csv is given")
    terms = pd.read_pickle(terms_file)["terms"].values.flatten() if terms_file else np.array([])

    train_df = pd.read_pickle(train_data_file)
    test_df = pd.read_pickle(test_data_file)
    annotations = [set(x) for x in train_df[annotations_column].values]
    test_annotations = [set(x) for x in test_df[annotations_column].values]
    # IC needs annotation sets closed under the evaluator's (all-relation) parents;
    # DeepGOPlus pickles already are, so this is a no-op for them. Other ground
    # truths (is_a+part_of, roots removed) would otherwise hit log2(0).
    anc = lru_cache(maxsize=None)(go_rels.get_anchestors)

    def close(s):
        out = set()
        for t in s:
            out |= anc(t) or {t}
        return out

    go_rels.calculate_ic([close(x) for x in annotations] + [close(x) for x in test_annotations])

    blast_preds = [{} for _ in range(len(test_df))]
    if alpha > 0:
        prot_index = {row.proteins: i for i, row in enumerate(train_df.itertuples())}
        diamond_scores = {}
        with open(diamond_scores_file) as f:
            for line in f:
                it = line.strip().split()
                diamond_scores.setdefault(it[0], {})[it[1]] = float(it[2])
        for i, row in enumerate(test_df.itertuples()):
            annots = {}
            if row.proteins in diamond_scores:
                sim_prots = diamond_scores[row.proteins]
                allgos = set()
                total_score = 0.0
                for p_id, score in sim_prots.items():
                    allgos |= annotations[prot_index[p_id]]
                    total_score += score
                for go_id in sorted(allgos):
                    s = 0.0
                    for p_id, score in sim_prots.items():
                        if go_id in annotations[prot_index[p_id]]:
                            s += score
                    annots[go_id] = s / total_score
            blast_preds[i] = annots

    go_set = go_rels.get_namespace_terms(NAMESPACES[ont])
    go_set.remove(FUNC_DICT[ont])
    labels = [set(filter(lambda y: y in go_set, x)) for x in test_annotations]

    deep_preds = []
    if preds_csv is not None:
        csv = pd.read_csv(preds_csv, dtype={"protein_id": str, "go_term_id": str})
        by_protein = {
            pid: dict(zip(g.go_term_id.values, g.score.values.astype(float)))
            for pid, g in csv.groupby("protein_id", sort=False)
        }
        deep_preds = [by_protein.get(row.proteins, {}) for row in test_df.itertuples()]
    else:
        for i, row in enumerate(test_df.itertuples()):
            annots_dict = {k: v * alpha for k, v in blast_preds[i].items()}
            for j, score in enumerate(row.preds):
                go_id = terms[j]
                score *= 1 - alpha
                annots_dict[go_id] = annots_dict.get(go_id, 0.0) + score
            deep_preds.append(annots_dict)

    _STATE.update(go=go_rels, deep_preds=deep_preds, labels=labels, go_set=go_set, anc=anc)
    with Pool(workers) as pool:
        curve = pool.map(_eval_threshold, range(0, 101))

    fmax, tmax, smin = 0.0, 0.0, 1e6
    best = None
    for row in curve:
        if fmax < row["f"]:
            fmax, tmax, best = row["f"], row["threshold"], row
        smin = min(smin, row["s"])
    precisions = np.array([row["p"] for row in curve])
    recalls = np.array([row["r"] for row in curve])
    order = np.argsort(recalls)
    aupr = float(np.trapz(precisions[order], recalls[order]))

    result = dict(ont=ont, alpha=alpha, fmax=fmax, tmax=tmax, smin=smin, aupr=aupr,
                  precision_at_fmax=best["p"] if best else None,
                  recall_at_fmax=best["r"] if best else None,
                  n_test_proteins=len(test_df), n_gt_proteins=curve[0]["n_gt"],
                  n_pred_proteins_at_fmax=best["n_pred"] if best else None,
                  n_terms=len(terms), test_data_file=str(test_data_file), curve=curve)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(result, indent=1))
    print(f"{ont}: Fmax={fmax:.3f} (t={tmax:.2f}) Smin={smin:.3f} AUPR={aupr:.3f} "
          f"n_gt={curve[0]['n_gt']}")


if __name__ == "__main__":
    main()
