from cgi import print_form
from math import tau
import pandas as pd
from pathlib import Path
import os
import pytest

from profuse.evaluation.evaluator import Evaluator
from profuse.evaluation.metrics_calculator import MetricsCalculator
import os
import numpy as np
import pandas as pd
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from cafaeval.parser import obo_parser, gt_parser, pred_parser
import logging
logging.getLogger(__name__).addHandler(logging.NullHandler())

# Return a mask for all the predictions (matrix) >= tau
def solidify_prediction(pred, tau):
    return pred >= tau


# computes the f metric for each precision and recall in the input arrays
def compute_f(pr, rc):
    n = 2 * pr * rc
    d = pr + rc
    return np.divide(n, d, out=np.zeros_like(n, dtype=float), where=d != 0)


def compute_s(ru, mi):
    return np.sqrt(ru**2 + mi**2)
    # return np.where(np.isnan(ru), mi, np.sqrt(ru + np.nan_to_num(mi)))


def compute_confusion_matrix(tau_arr, g, pred, toi, n_gt, ic_arr=None):
    """
    Perform the evaluation at the matrix level for all tau thresholds
    The calculation is
    """
    # n, tp, fp, fn, pr, rc (fp = misinformation, fn = remaining uncertainty)
    metrics = np.zeros((len(tau_arr), 6), dtype='float')

    for i, tau in enumerate(tau_arr):

        # Filter predictions based on tau threshold
        p = solidify_prediction(pred, tau)
        print('cafaeval p shape', p.shape)
        print('cafaeval g shape', g.shape)
        print(f'cafaeval {tau} tau', tau)
        print('cafaeval ground truth num', n_gt)
        # Terms subsets
        intersection = np.logical_and(p, g)  # TP
        mis = np.logical_and(p, np.logical_not(g))  # FP, predicted but not in the ground truth
        remaining = np.logical_and(np.logical_not(p), g)  # FN, not predicted but in the ground truth
   
        # Weighted evaluation
        if ic_arr is not None:
            p = p * ic_arr[toi]
            intersection = intersection * ic_arr[toi]  # TP
            mis = mis * ic_arr[toi]  # FP, predicted but not in the ground truth
            remaining = remaining * ic_arr[toi]  # FN, not predicted but in the ground truth

        n_pred = p.sum(axis=1)  # TP + FP
        n_intersection = intersection.sum(axis=1)  # TP

        # Number of proteins with at least one term predicted with score >= tau
        metrics[i, 0] = (p.sum(axis=1) > 0).sum()

        # Sum of confusion matrices
        metrics[i, 1] = n_intersection.sum()  # TP
        metrics[i, 2] = mis.sum(axis=1).sum()  # FP
        metrics[i, 3] = remaining.sum(axis=1).sum()  # FN

        print(f'cafaeval {tau} tau n_pred', n_pred)
        print(f'cafaeval {tau} tau n_intersection', n_intersection)
        print(f'cafaeval {tau} tau n_intersection/tp', metrics[i, 1])
        print(f'cafaeval {tau} tau mis/fp', metrics[i, 2])
        print(f'cafaeval {tau} tau remaining/fn', metrics[i, 3])

        # Macro-averaging
        metrics[i, 4] = np.divide(n_intersection, n_pred, out=np.zeros_like(n_intersection, dtype='float'), where=n_pred > 0).sum()  # Precision
        metrics[i, 5] = np.divide(n_intersection, n_gt, out=np.zeros_like(n_gt, dtype='float'), where=n_gt > 0).sum()  # Recall

    return metrics


def compute_metrics(pred, gt, tau_arr, toi, ic_arr=None, n_cpu=0):
    """
    Takes the prediction and the ground truth and for each threshold in tau_arr
    calculates the confusion matrix and returns the coverage,
    precision, recall, remaining uncertainty and misinformation.
    Toi is the list of terms (indexes) to be considered
    """
    if n_cpu == 0:
        n_cpu = mp.cpu_count()

    columns = ["n", "tp", "fp", "fn", "pr", "rc"]
    print('cafaeval gt', gt.matrix.shape)
    print('cafaeval pred', pred.matrix.shape)
    print('cafaeval ic_arr is None?', ic_arr is None)
    # Slice once and reuse (shared by all threads)
    g = gt.matrix[:, toi]
    pred_sub = pred.matrix[:, toi]
    w = None if ic_arr is None else ic_arr[toi]
    print('cafaeval g sliced', g.shape)
    print('cafaeval pred_sub sliced', pred_sub.shape)


    # Precompute n_gt once
    n_gt = g.sum(axis=1) if w is None else (g * w).sum(axis=1)

    # Don’t start more workers than chunks
    n_workers = min(n_cpu, len(tau_arr))
    tau_chunks = np.array_split(tau_arr, n_workers)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(
            compute_confusion_matrix,
            tau_chunks,
            repeat(g),
            repeat(pred_sub),
            repeat(toi),
            repeat(n_gt),
            repeat(w)
        ))

    metrics = np.concatenate(parts, axis=0)
    return pd.DataFrame(metrics, columns=columns)


def normalize(metrics, ns, tau_arr, ne, normalization):

    # Normalize columns
    for column in metrics.columns:
        if column != "n":
            # By default normalize by gt
            denominator = ne
            # Otherwise normalize by pred
            if normalization == 'pred' or (normalization == 'cafa' and column == "pr"):
                denominator = metrics["n"]
            metrics[column] = np.divide(metrics[column], denominator,
                                        out=np.zeros_like(metrics[column], dtype='float'),
                                        where=denominator > 0)

    metrics['ns'] = [ns] * len(tau_arr)
    metrics['tau'] = tau_arr
    metrics['cov'] = metrics['n'] / ne
    metrics['mi'] = metrics['fp']
    metrics['ru'] = metrics['fn']

    metrics['f'] = compute_f(metrics['pr'], metrics['rc'])
    metrics['s'] = compute_s(metrics['ru'], metrics['mi'])

    # Micro-average, calculation is based on the average of the confusion matrices
    metrics['pr_micro'] = np.divide(metrics['tp'], metrics['tp'] + metrics['fp'],
                                    out=np.zeros_like(metrics['tp'], dtype='float'),
                                    where=(metrics['tp'] + metrics['fp']) > 0)
    metrics['rc_micro'] = np.divide(metrics['tp'], metrics['tp'] + metrics['fn'],
                                    out=np.zeros_like(metrics['tp'], dtype='float'),
                                    where=(metrics['tp'] + metrics['fn']) > 0)
    metrics['f_micro'] = compute_f(metrics['pr_micro'], metrics['rc_micro'])

    return metrics


def evaluate_prediction(prediction, gt, ontologies, tau_arr, normalization='cafa', n_cpu=0):

    dfs = []
    dfs_w = []
    for ns in prediction:
        ne = np.full(len(tau_arr), gt[ns].matrix[:, ontologies[ns].toi].shape[0])
        dfs.append(normalize(compute_metrics(prediction[ns], gt[ns], tau_arr, ontologies[ns].toi, None, n_cpu), ns, tau_arr, ne, normalization))

        if ontologies[ns].ia is not None:
            ne = np.full(len(tau_arr), gt[ns].matrix[:, ontologies[ns].toi_ia].shape[0])
            dfs_w.append(normalize(compute_metrics(prediction[ns], gt[ns], tau_arr, ontologies[ns].toi_ia, ontologies[ns].ia, n_cpu), ns, tau_arr, ne, normalization))

    dfs = pd.concat(dfs)

    # Merge weighted and unweighted dataframes
    if dfs_w:
        dfs_w = pd.concat(dfs_w)
        dfs = pd.merge(dfs, dfs_w, on=['ns', 'tau'], suffixes=('', '_w'))

    return dfs


def cafa_eval(obo_file, pred_dir, gt_file, ia=None, no_orphans=False, norm='cafa', prop='max', max_terms=None, th_step=0.01, n_cpu=1):

    # Tau array, used to compute metrics at different score thresholds
    tau_arr = np.arange(th_step, 1, th_step)

    # Parse the OBO file and creates a different graphs for each namespace
    ontologies = obo_parser(obo_file, ("is_a", "part_of"), ia, not no_orphans)

    # Parse ground truth file
    gt = gt_parser(gt_file, ontologies)

    # Set prediction files looking recursively in the prediction folder
    pred_folder = os.path.normpath(pred_dir) + "/"  # add the tailing "/"
    pred_files = []
    for root, dirs, files in os.walk(pred_folder):
        for file in files:
            pred_files.append(os.path.join(root, file))
    logging.debug("Prediction paths {}".format(pred_files))

    # Parse prediction files and perform evaluation
    dfs = []
    for file_name in pred_files:
        prediction = pred_parser(file_name, ontologies, gt, prop, max_terms)
        if not prediction:
            logging.warning("Prediction: {}, not evaluated".format(file_name))
        else:
            df_pred = evaluate_prediction(prediction, gt, ontologies, tau_arr, normalization=norm, n_cpu=n_cpu)
            df_pred['filename'] = file_name.replace(pred_folder, '').replace('/', '_')
            dfs.append(df_pred)
            logging.info("Prediction: {}, evaluated".format(file_name))

    # Concatenate all dataframes and save them
    df = None
    dfs_best = {}
    if dfs:
        df = pd.concat(dfs)

        # Remove rows with no coverage
        df = df[df['cov'] > 0].reset_index(drop=True)
        df.set_index(['filename', 'ns', 'tau'], inplace=True)

        # Calculate the best index for each namespace and each evaluation metric
        for metric, cols in [('f', ['rc', 'pr']), ('f_w', ['rc_w', 'pr_w']), ('s', ['ru', 'mi']), ('f_micro', ['rc_micro', 'pr_micro']), ('f_micro_w', ['rc_micro_w', 'pr_micro_w'])]:
            if metric in df.columns:
                index_best = df.groupby(level=['filename', 'ns'])[metric].idxmax() if metric in ['f', 'f_w', 'f_micro', 'f_micro_w'] else df.groupby(['filename', 'ns'])[metric].idxmin()
                df_best = df.loc[index_best]
                if metric[-2:] != '_w':
                    df_best['cov_max'] = df.reset_index('tau').loc[[ele[:-1] for ele in index_best]].groupby(level=['filename', 'ns'])['cov'].max()
                else:
                    df_best['cov_max'] = df.reset_index('tau').loc[[ele[:-1] for ele in index_best]].groupby(level=['filename', 'ns'])['cov_w'].max()
                dfs_best[metric] = df_best
    else:
        logging.info("No predictions evaluated")

    return df, dfs_best


def write_results(df, dfs_best, out_dir='results', th_step=0.01):

    # Create output folder here in order to store the log file
    out_folder = os.path.normpath(out_dir) + "/"
    if not os.path.isdir(out_folder):
        os.makedirs(out_folder)

    # Set the number of decimals to write in the output files based on the threshold step size
    decimals = int(np.ceil(-np.log10(th_step))) + 1

    df.to_csv('{}/evaluation_all.tsv'.format(out_folder), float_format="%.{}f".format(decimals), sep="\t")

    for metric in dfs_best:
        dfs_best[metric].to_csv('{}/evaluation_best_{}.tsv'.format(out_folder, metric), float_format="%.{}f".format(decimals), sep="\t")

import random 
@pytest.fixture(scope="session")
def go_obo_path():
    p = "data/benchmarks/cafa5/Train/go-basic.obo"
    return Path(p)

@pytest.fixture(scope="session")
def go_ia_path():
    p = os.environ.get("GO_IA")
    return Path(p) if p and Path(p).exists() else None


@pytest.fixture
def sample_cafa5(tmp_path):
    """
    Create CAFA5-like samples in a temp folder:
      ground_truth.tsv: id \t go_id \t aspect
      preds/*.tsv:      id \t go_id \t prob
    """
    base = tmp_path / "data" / "benchmarks" / "cafa5" / "Train"
    pred_dir = base / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Small, stable GO sets; present in standard go-basic.obo
    BP =  ["GO:0009987", "GO:0006810", "GO:0006355", "GO:0006950"]
    MF =  ["GO:0005515", "GO:0003824", "GO:0016787", "GO:0000166"]
    CC =  ["GO:0005737", "GO:0005634", "GO:0005886", "GO:0005783"]

    proteins = [f"P{i:05d}" for i in range(1, 4)]

    # Ground truth (3 cols)
    gt_path = base / "ground_truth.tsv"
    rng = random.Random(42)
    with gt_path.open("w", encoding="utf-8") as f:
        for pid in proteins:
            for aspect, terms in (("BPO", BP), ("MFO", MF), ("CCO", CC)):
                #aspect = "BPO"
                #terms = BP
                k = rng.choice([1, 2])
                for go_id in rng.sample(terms, k):
                    f.write(f"{pid}\t{go_id}\t{aspect}\n")
                    print(f"{pid}\t{go_id}\t{aspect}")
    # Predictions (3 files, 3 cols)
    rng = random.Random(123)
    pred_files = []
    for m in range(1, 2): # 4 
        pf = pred_dir / f"model_{m}.tsv"
        pred_files.append(pf)
        with pf.open("w", encoding="utf-8") as f:
            for pid in proteins:
                for aspect_terms in (BP, MF, CC):
                    # aspect_terms = BP
                    for go_id in rng.sample(aspect_terms, rng.randint(2, 4)):
                        prob = rng.uniform(0.2, 0.99)
                        f.write(f"{pid}\t{go_id}\t{prob:.4f}\n")
                        print(f"{pid}\t{go_id}\t{prob:.4f}")

    return {
        "base": base,
        "gt_file": gt_path,
        "pred_dir": pred_dir,
        "pred_glob": str(pred_dir / "*.tsv"),
        "pred_files": pred_files,
    }
def _round_df(df, decimals=6):
    """Round floats for safe comparison."""
    return df.round(decimals).sort_values(["ns", "tau"]).reset_index(drop=True)

@pytest.mark.parametrize("th_step", [0.4])
def test_metrics_match_cafaeval(sample_cafa5: Path, th_step, go_obo_path, go_ia_path):
    # Prepare test files (obo, ia, gt, preds) from small fixture data
    obo_file = go_obo_path
    ia_file = go_ia_path
    gt_file = sample_cafa5["gt_file"]
    pred_file = sample_cafa5["pred_files"][0]
    print(gt_file)
    # --- Run via Evaluator + MetricsCalculator ---
    evalr = Evaluator(
        ground_truth=gt_file,
        predictions=pred_file,
        obo_file=go_obo_path,
       # ia_file=go_ia_path,
        th_step=th_step,
        propagate_mode="fill",
        norm="cafa",
        n_cpu=1,
        exclude_generic=False,
    )
   
   


    import numpy as np
    gt_matrix = evalr.ground_truth["BPO"].matrix
    rows, cols = np.where(gt_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    print('profuseeval gt pairs', pairs)
    gt_matrix = evalr.ground_truth["BPO"].propagated_matrix
    rows, cols = np.where(gt_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    print('profuseeval gt propagated pairs', pairs)
    pred_obj = evalr.predictions[sample_cafa5["pred_files"][0]]["BPO"]
    ix_to_pid = {order: protein_id for order, protein_id in enumerate(pred_obj.ids.keys())}
    ix_to_term = {order: protein_id for order, protein_id in enumerate(pred_obj.idx_topo.keys())}
    pred_matrix = pred_obj.matrix
    rows, cols = np.where(pred_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    pairs = [(ix_to_pid[row], ix_to_term[col]) for row, col in pairs]
    print('profuseeval pred pairs', pairs)

    pred_matrix = pred_obj.propagated_matrix
    rows, cols = np.where(pred_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    pairs = [(ix_to_pid[row], ix_to_term[col]) for row, col in pairs]

    print('profuseeval pred propagated pairs', pairs)
    results_mc = MetricsCalculator(tau_step=th_step).evaluate(evalr.predictions[sample_cafa5["pred_files"][0]], evalr.ground_truth, evalr.go, filename=sample_cafa5["pred_files"][0].name)
    
 
  
    # Flatten curves into a DataFrame for comparison
    rows = []
    for ns_eval in results_mc.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_mc = pd.DataFrame(rows)
    df_mc.to_csv("mc.csv", index=False)


    # The Evaluator already calls MetricsCalculator internally,
    # but we can re-run directly for clarity:
    results_evalr = evalr.metrics_calculator.evaluate(
        evalr.predictions[sample_cafa5["pred_files"][0]],
        evalr.ground_truth,
        evalr.go,
        filename=sample_cafa5["pred_files"][0].name
    )
    rows = []
    for ns_eval in results_evalr.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_evalr = pd.DataFrame(rows)
    df_evalr.to_csv("evalr.csv", index=False)
    
    # --- Run via cafaeval ---
    df_cafa, _best = cafa_eval(
        obo_file=obo_file,
        pred_dir=pred_file.parent,
        gt_file=gt_file,
        #ia=ia_file,
        norm="cafa",
        prop="fill",
        th_step=th_step,
        n_cpu=1,
    )

    # cafaeval df has filename, ns, tau index — reset to columns
    df_cafa = df_cafa.reset_index().rename(columns={"filename": "file"})
    df_cafa.to_csv("cafaeval.csv", index=False)
  
    # --- Compare ---
    # We only check overlapping metric columns

    common_cols = sorted(set(df_mc.columns) & set(df_cafa.columns))

    print(common_cols)
    mc_common = _round_df(df_mc[common_cols].sort_values(["ns", "tau"]))
    cafa_common = _round_df(df_cafa[common_cols].sort_values(["ns", "tau"]))
    evalr_common = _round_df(df_evalr[common_cols].sort_values(["ns", "tau"])) 
    print('mc_common')
    print(mc_common)
    print('evalr_common')
    print(evalr_common)
    print('cafa_common')
    print(cafa_common)

    common_cols.remove('ns')
    pd.testing.assert_frame_equal(mc_common[common_cols], cafa_common[common_cols], check_dtype=False)
   
    pd.testing.assert_frame_equal(mc_common[common_cols], evalr_common[common_cols], check_dtype=False)


@pytest.mark.parametrize("th_step", [0.4])
def test_metrics_match_cafaeval_weighted(sample_cafa5: Path, th_step, go_obo_path, go_ia_path):
    # Prepare test files (obo, ia, gt, preds) from small fixture data
    obo_file = go_obo_path
    ia_file = go_ia_path
    gt_file = sample_cafa5["gt_file"]
    pred_file = sample_cafa5["pred_files"][0]
    print(gt_file)
    # --- Run via Evaluator + MetricsCalculator ---
    evalr = Evaluator(
        ground_truth=gt_file,
        predictions=pred_file,
        obo_file=go_obo_path,
        ia_file=go_ia_path,
        th_step=th_step,
        propagate_mode="fill",
        norm="cafa",
        n_cpu=1,
        exclude_generic=False,
    )
   
   


    import numpy as np
    gt_matrix = evalr.ground_truth["BPO"].matrix
    rows, cols = np.where(gt_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    print('profuseeval gt pairs', pairs)
    gt_matrix = evalr.ground_truth["BPO"].propagated_matrix
    rows, cols = np.where(gt_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    print('profuseeval gt propagated pairs', pairs)
    pred_obj = evalr.predictions[sample_cafa5["pred_files"][0]]["BPO"]
    ix_to_pid = {order: protein_id for order, protein_id in enumerate(pred_obj.ids.keys())}
    ix_to_term = {order: protein_id for order, protein_id in enumerate(pred_obj.idx_topo.keys())}
    pred_matrix = pred_obj.matrix
    rows, cols = np.where(pred_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    pairs = [(ix_to_pid[row], ix_to_term[col]) for row, col in pairs]
    print('profuseeval pred pairs', pairs)

    pred_matrix = pred_obj.propagated_matrix
    rows, cols = np.where(pred_matrix)              # tuple of arrays
    pairs = list(zip(rows, cols))
    pairs = [(ix_to_pid[row], ix_to_term[col]) for row, col in pairs]

    print('profuseeval pred propagated pairs', pairs)
    results_mc = MetricsCalculator(tau_step=th_step).evaluate(evalr.predictions[sample_cafa5["pred_files"][0]], evalr.ground_truth, evalr.go, filename=sample_cafa5["pred_files"][0].name)
    
 
  
    # Flatten curves into a DataFrame for comparison
    rows = []
    for ns_eval in results_mc.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_mc = pd.DataFrame(rows)
    df_mc.to_csv("mc_weighted.csv", index=False)


    # The Evaluator already calls MetricsCalculator internally,
    # but we can re-run directly for clarity:
    results_evalr = evalr.metrics_calculator.evaluate(
        evalr.predictions[sample_cafa5["pred_files"][0]],
        evalr.ground_truth,
        evalr.go,
        filename=sample_cafa5["pred_files"][0].name
    )
    rows = []
    for ns_eval in results_evalr.items:
        for curve in ns_eval.curves:
            d = vars(curve)
            d["ns"] = ns_eval.ns
            rows.append(d)
    df_evalr = pd.DataFrame(rows)
    df_evalr.to_csv("evalr_weighted.csv", index=False)
    
    # --- Run via cafaeval ---
    df_cafa, _best = cafa_eval(
        obo_file=obo_file,
        pred_dir=pred_file.parent,
        gt_file=gt_file,
        ia=ia_file,
        norm="cafa",
        prop="fill",
        th_step=th_step,
        n_cpu=1,
    )

    # cafaeval df has filename, ns, tau index — reset to columns
    df_cafa = df_cafa.reset_index().rename(columns={"filename": "file"})
    df_cafa.to_csv("cafaeval_weighted.csv", index=False)
  
    # --- Compare ---
    # We only check overlapping metric columns

    common_cols = sorted(set(df_mc.columns) & set(df_cafa.columns))

    print(common_cols)
    mc_common = _round_df(df_mc[common_cols].sort_values(["ns", "tau"]))
    cafa_common = _round_df(df_cafa[common_cols].sort_values(["ns", "tau"]))
    evalr_common = _round_df(df_evalr[common_cols].sort_values(["ns", "tau"])) 
    print('mc_common')
    print(mc_common)
    print('evalr_common')
    print(evalr_common)
    print('cafa_common')
    print(cafa_common)

    common_cols.remove('ns')
    pd.testing.assert_frame_equal(mc_common[common_cols], cafa_common[common_cols], check_dtype=False)
   
    pd.testing.assert_frame_equal(mc_common[common_cols], evalr_common[common_cols], check_dtype=False)
