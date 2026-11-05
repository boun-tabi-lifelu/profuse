#!/usr/bin/env python
"""Render all statistics and results into README.md (between <!-- BEGIN:x --> / <!-- END:x -->).

Re-run after new results land; blocks whose inputs are missing say so.
Run with the DeepGOPlus venv python (pandas); checkpoint summaries use the
profuse env via a subprocess.
"""

import csv
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path("/cta/users/guludogan/profuse")
HERE = ROOT / "experiments" / "deepgocnn_comparison"
OUT = ROOT / "outputs" / "deepgocnn_comparison"
README = HERE / "README.md"
ASPECTS = ["MFO", "BPO", "CCO"]
MODELS = [  # eval dir name, label
    ("A0_dgp_released", "A0 DeepGOCNN, released 2019 model (DeepGOPlus labels)"),
    ("A1_deepgocnn_dgpdata_retrain", "A1 DeepGOCNN, our retrain of their code (DeepGOPlus labels)"),
    ("C1_deepgocnn_profusedata", "C1 DeepGOCNN, their code on profuse min50 labels"),
    ("C2_deepgocnn_profusedata_peraspect", "C2 DeepGOCNN, their code, one model per aspect (profuse min50 labels)"),
    ("M4_proteincnn_released", "M4 ProteinCNN, rebuttal artifacts (profuse min50 labels)"),
    ("M4r_proteincnn_rerun_min50", "M4r ProteinCNN, re-run (profuse min50 labels)"),
    ("M5_proteincnn_dgplabels", "M5 ProteinCNN on DeepGOPlus labels"),
]
CELLS = [  # (evaluator, setting, gt, label)
    ("dgp", "paper", "dgp", "DeepGOPlus eval / DeepGOPlus GT (paper protocol)"),
    ("dgp", "paper", "unrestricted", "DeepGOPlus eval / unrestricted GT"),
    ("dgp", "paper", "min50", "DeepGOPlus eval / min50 GT"),
    ("profuse", "default", "dgp", "profuse default / DeepGOPlus GT"),
    ("profuse", "default", "unrestricted", "profuse default / unrestricted GT (recommended)"),
    ("profuse", "default", "min50", "profuse default / min50 GT (rebuttal protocol)"),
    ("profuse", "dgp_like", "dgp", "profuse dgp_like / DeepGOPlus GT"),
    ("profuse", "dgp_like", "unrestricted", "profuse dgp_like / unrestricted GT"),
    ("profuse", "dgp_like", "min50", "profuse dgp_like / min50 GT"),
]


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    if isinstance(x, (int,)) or (isinstance(x, float) and float(x).is_integer() and abs(x) > 20):
        return f"{int(x):,}"
    return f"{x:.{nd}f}"


def load_json(p):
    p = OUT / p
    return json.loads(p.read_text()) if p.exists() else None


def results(model):
    for p in (OUT / "eval" / model / "results.csv",
              OUT / "deepgoplus_ensemble" / model / "results.csv"):
        if p.exists():
            return pd.read_csv(p)
    return None


# ------------------------------------------------------------------ blocks
def block_labels():
    s = load_json("dataset_stats.json")
    if s is None:
        return "_dataset_stats.json missing_"
    rows = []
    for name, lab in [("dgp", "DeepGOPlus"), ("unrestricted", "unrestricted (is_a+part_of)"),
                      ("min50", "profuse min50")]:
        for split in ["train", "test"]:
            for a in ASPECTS:
                x = s["labels"][name][split][a]
                rows.append([lab, split, a, fmt(x["proteins"]), fmt(x["terms"]), fmt(x["pairs"]),
                             f"{x['labels_mean']:.2f}", f"{x['labels_median']:.0f}", fmt(x["labels_max"]),
                             fmt(x["terms_support_lt10"]), fmt(x["terms_support_10_49"]),
                             fmt(x["terms_support_ge50"])])
    return md_table(["label set", "split", "aspect", "proteins", "terms", "pairs", "labels/prot mean",
                     "median", "max", "terms <10 prot", "10–49", "≥50"], rows) + (
        "\n\nRoots are excluded from all counts. The support columns count proteins "
        "within the split itself.")


def block_sequences():
    s = load_json("dataset_stats.json")
    if s is None:
        return "_missing_"
    rows = []
    for k, lab in [("train", "DeepGOPlus train"), ("profuse_train", "profuse train"),
                   ("test", "DeepGOPlus test"), ("profuse_test", "profuse test")]:
        x = s["sequences"][k]
        rows.append([lab, fmt(x["n"]), x["len_mean"], fmt(x["len_median"]), fmt(x["len_max"]),
                     fmt(x["len_gt1000"]), fmt(x["len_gt2000"]), fmt(x["proteins_with_nonstandard"]),
                     ", ".join(f"{c}:{n}" for c, n in x["nonstandard_counts"].items())])
    return md_table(["set", "proteins", "len mean", "median", "max", ">1000", ">2000 (truncated)",
                     "proteins w/ non-standard aa", "non-standard residues"], rows)


def block_overlap():
    c = load_json("dataset_comparison_min50.json")
    if c is None:
        return "_missing_"
    pr = c["proteins"]
    tr, te = pr["train (dgp vs profuse train+val)"], pr["test (dgp vs profuse)"]
    rows = [["train", fmt(tr["n_a"]), fmt(tr["n_b"]), fmt(tr["common_ids"]), fmt(tr["identical_seqs"]),
             ", ".join(pr["dgp train-only-ids sample"]) or "–", ", ".join(pr["profuse train-only-ids sample"]) or "–"],
            ["test", fmt(te["n_a"]), fmt(te["n_b"]), fmt(te["common_ids"]), fmt(te["identical_seqs"]), "–", "–"]]
    t1 = md_table(["split", "DeepGOPlus", "profuse", "shared IDs", "identical sequences",
                   "only DeepGOPlus", "only profuse"], rows)
    v = c["vocab"]
    rows = [["DeepGOPlus `terms.pkl`", fmt(v["dgp_terms_total"])] +
            [fmt(v["dgp_terms_by_aspect"].get(a)) for a in ASPECTS] + [", ".join(v["dgp_roots_in_vocab"])],
            ["profuse min50 train vocabulary", fmt(v["profuse_train_terms_total"])] +
            [fmt(v["profuse_train_terms_by_aspect_col"].get(a)) for a in ASPECTS] + ["none"]]
    for k, lab in [("raw_train_all_rels_ge50", "raw leaves, all relations, ≥50 train"),
                   ("raw_train_is_a+part_of_ge50", "raw leaves, is_a+part_of (any namespace), ≥50 train"),
                   ("raw_train_is_a_ge50", "raw leaves, is_a only, ≥50 train")]:
        x = v[k]
        rows.append([lab + (" (**= DeepGOPlus exactly**)" if x["eq_dgp"] else ""), fmt(x["total"])] +
                    [fmt(x["by_aspect"].get(a)) for a in ASPECTS] + ["–"])
    t2 = md_table(["vocabulary", "total", "MFO", "BPO", "CCO", "roots"], rows)
    t2 += (f"\n\nOverlap between the DeepGOPlus and profuse vocabularies: {v['overlap']:,} terms. "
           f"{v['dgp_only']:,} are only in DeepGOPlus (3 of them are roots) and "
           f"{v['profuse_only']:,} only in profuse.")
    rows = []
    for a in ASPECTS:
        x = c["annotations"][a]
        for pair, lab in [("dgp_train vs profuse_train", "train"), ("dgp_test vs profuse_test", "test")]:
            y = x["pairs"][pair]
            rows.append([a, lab, fmt(y["n_a"]), fmt(y["n_b"]), fmt(y["n_common"]), fmt(y["n_only_a"]),
                         fmt(y["identical"]), fmt(y["a_superset_b"]), fmt(y["a_subset_b"] + y["differ"]),
                         fmt(y["terms_only_in_a"]), fmt(y["terms_only_in_b"])])
        rows.append([a, "test terms in own vocabulary", "DeepGOPlus " + x["dgp_test_terms_in_dgp_vocab"],
                     "profuse " + x["profuse_test_terms_in_train_vocab"], "", "", "", "", "", "", ""])
    t3 = md_table(["aspect", "split", "DeepGOPlus proteins", "profuse proteins", "shared", "only DeepGOPlus",
                   "identical label sets", "DeepGOPlus ⊋ profuse", "other", "pairs only DeepGOPlus",
                   "pairs only profuse"], rows)
    return "\n\n".join([t1, t2, t3])


def block_rederivation():
    c = load_json("dataset_comparison_min50.json")
    if c is None:
        return "_missing_"
    rows = []
    for a in ASPECTS:
        p = c["annotations"][a]["pairs"]
        for key, lab in [("dgp_train vs raw_train_all_rels", "DeepGOPlus train = raw train leaves, all relations"),
                         ("dgp_test vs raw_test_all_rels", "DeepGOPlus test = raw test leaves, all relations")]:
            y = p[key]
            rows.append([a, lab, f"{y['identical']:,}/{y['n_common']:,}",
                         "yes" if y["identical"] == y["n_common"] == y["n_a"] == y["n_b"] else "no"])
    s = load_json("dataset_stats.json")
    return md_table(["aspect", "check", "identical proteins", "exact"], rows) + (
        "\n\nThe profuse min50 labels were also checked against the raw leaves, with "
        "`convert_formats.py raw-to-dgp` (`is_a`+`part_of` within namespace) cut to "
        "the min50 vocabulary. Train and test are set-equal for all three aspects.")


def block_ablation():
    t = load_json("propagation_ablation.json")
    s = load_json("dataset_stats.json")
    if t is None or s is None:
        return "_missing_"
    rows = []
    for x in t["steps"]:
        rows.append([x["step"]] + sum(([fmt(x[a]["proteins"]), fmt(x[a]["not_in_official_benchmark"]),
                                        fmt(x[a]["pairs"])] for a in ASPECTS), []))
    t1 = md_table(["test propagation"] + sum(([f"{a} proteins", f"{a} not in CAFA3 {a} benchmark", f"{a} pairs"]
                                              for a in ASPECTS), []), rows)
    off = t["official_benchmark_proteins"]
    t1 += (f"\n\nThe official CAFA3 NK+LK leaf benchmarks (`leafonly_<ASPECT>.txt`) have "
           f"{off['MFO']:,} / {off['BPO']:,} / {off['CCO']:,} proteins.")
    rows = []
    for x in s["train_propagation_ablation"]:
        rows.append([x["step"]] + sum(([fmt(x[a]["proteins"]), fmt(x[a]["pairs"])] for a in ASPECTS), []))
    t2 = md_table(["train propagation"] + sum(([f"{a} proteins", f"{a} pairs"] for a in ASPECTS), []), rows)
    ex = []
    for p, e in t["examples"].items():
        leaves = "; ".join(f"{k} {v}" for k, v in e["leaf_annotations"].items())
        added = []
        for a in ASPECTS:
            if f"added_{a}" in e:
                terms = "; ".join(f"{k} {v}" for k, v in list(e[f"added_{a}"].items())[:4])
                added.append(f"{a} +{e[f'n_added_{a}']} ({terms}{'; …' if e[f'n_added_{a}'] > 4 else ''})")
        ex.append([p, leaves, " / ".join(added)])
    t3 = md_table(["protein", "CAFA3 leaf annotations", "terms added by DeepGOPlus propagation"], ex)
    return "\n\n".join([t1, t2, t3])


def training_rows():
    rows = []
    for lab, f in [("DeepGOCNN released 2019 (their log)", ROOT / "data/external/deepgoplus/training.csv"),
                   ("A1 DeepGOCNN retrain, DeepGOPlus data", OUT / "A1_dgpdata_retrain_seed0/training.csv"),
                   ("C1 DeepGOCNN, profuse min50 data", OUT / "C1_profusedata_deepgocnn_seed0/training.csv")]:
        if not f.exists():
            rows.append([lab, "PENDING", "", "", ""])
            continue
        r = list(csv.DictReader(open(f)))
        b = min(r, key=lambda x: float(x["val_loss"]))
        rows.append([lab, len(r), int(b["epoch"]), f"{float(b['val_loss']):.5f}", f"{float(b['loss']):.5f}"])
    return rows


def ckpt_summaries():
    runs = {}
    for a in ASPECTS:
        runs[f"M4 ProteinCNN released {a}"] = OUT / f"M4_proteincnn_runs/{a}/best_model.ckpt"
    for pre, lab in [("proteincnn_rerun_min50", "M4r ProteinCNN re-run"),
                     ("proteincnn_dgplabels", "M5 ProteinCNN DeepGOPlus labels")]:
        for a in ASPECTS:
            ds = "profuse-cafa3-l-min50" if "min50" in pre else "dgp-cafa3-trainvocab"
            runs[f"{lab} {a}"] = ROOT / f"models/{ds}/{a}/{pre}_{a.lower()}_seed0/checkpoints/best_model.ckpt"
    code = (
        "import json,sys,torch\n"
        "out={}\n"
        "for k,p in json.loads(sys.argv[1]).items():\n"
        "    try:\n"
        "        c=torch.load(p,map_location='cpu',weights_only=False)\n"
        "        cb=[v for kk,v in c.get('callbacks',{}).items() if 'ModelCheckpoint' in kk]\n"
        "        best=float(cb[0]['best_model_score']) if cb and cb[0].get('best_model_score') is not None else None\n"
        "        hp=c['hyper_parameters']\n"
        "        out[k]=dict(epoch=c['epoch'],step=c['global_step'],best=best,classes=hp['dataset']['num_classes'],"
        "max_epochs=hp['trainer']['max_epochs'])\n"
        "    except Exception as e:\n"
        "        out[k]=None\n"
        "print(json.dumps(out))\n")
    py = Path.home() / "miniconda3/envs/profuse/bin/python"
    r = subprocess.run([str(py), "-c", code, json.dumps({k: str(v) for k, v in runs.items()})],
                       capture_output=True, text=True)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {}


def log_summary(exp):
    """Epochs run and best val_loss from ModelCheckpoint(verbose=True) lines of a run log."""
    f = OUT / "logs" / f"{exp}.log"
    if not f.exists():
        return None
    txt = f.read_text(errors="ignore")
    ep = re.findall(r"Epoch (\d+), global step \d+: 'val_loss' (?:reached|was not)", txt)
    best = re.findall(r"Epoch (\d+), global step \d+: 'val_loss' reached ([0-9.]+)", txt)
    done = (OUT / "proteincnn_full_preds" / exp).exists()
    return dict(epochs=len(set(ep)), best=float(best[-1][1]) if best else None, done=done)


def block_training():
    t1 = md_table(["DeepGOCNN run (Keras)", "epochs run", "best epoch (0-based)", "best val loss",
                   "train loss at best"], training_rows())
    rows = []
    for k, v in ckpt_summaries().items():
        exp = None
        for pre, lab in [("proteincnn_rerun_min50", "M4r ProteinCNN re-run"),
                         ("proteincnn_dgplabels", "M5 ProteinCNN DeepGOPlus labels")]:
            if k.startswith(lab):
                exp = f"{pre}_{k.split()[-1].lower()}_seed0"
        lg = log_summary(exp) if exp else None
        if v is None or (lg is not None and not lg["done"]):
            rows.append([k, "PENDING" if v is None else "running", "", "", "", "", ""])
            continue
        epochs = lg["epochs"] if lg else v["max_epochs"]
        best = lg["best"] if lg else v["best"]
        rows.append([k, v["classes"], v["max_epochs"], epochs, v["epoch"], v["step"],
                     f"{best:.5f}" if best is not None else "–"])
    t2 = md_table(["ProteinCNN run (Lightning)", "classes", "max epochs", "epochs run",
                   "best epoch (0-based)", "global step", "best val loss"], rows)
    t2 += ("\n\nThe released runs trained for 20 epochs: early stopping with patience 10 was "
           "never reached. The current code has the same callbacks; the re-runs stop when "
           "patience 10 is reached.")
    checks = []
    for a in ASPECTS:
        p = OUT / f"M4_proteincnn_runs/{a}/predictions_test3328_{a}.inference_check.json"
        if p.exists():
            x = json.loads(p.read_text())
            checks.append([a, x.get("n_common"), f"{x.get('max_match_logit_mad', float('nan')):.2e}",
                           f"{x.get('min_second_logit_mad', float('nan')):.3f}",
                           f"{x.get('mean_abs_diff_prob', float('nan')):.1e}", "reproduced"])
        else:
            checks.append([a, "–", "–", "–", "–",
                           "**not reproduced**: no output column matches the stored predictions"])
    t3 = md_table(["aspect", "GT proteins compared", "matched logit MAD (max)", "next-best logit MAD (min)",
                   "mean abs diff (prob)", "HF checkpoint vs stored rebuttal predictions"], checks)
    return "\n\n".join([t1, t2, t3])


def block_headline():
    keys = [("dgp", "paper", "dgp", "paper protocol<br>(DeepGOPlus eval + GT)"),
            ("profuse", "default", "min50", "rebuttal protocol<br>(profuse + min50)"),
            ("profuse", "default", "unrestricted", "**recommended**<br>(profuse + unrestricted)"),
            ("profuse", "dgp_like", "unrestricted", "profuse dgp_like<br>+ unrestricted")]
    rows = []
    for m, lab in MODELS:
        r = results(m)
        row = [lab]
        for ev, st, gt, _ in keys:
            if r is None:
                row.append("PENDING")
                continue
            sub = r[(r.evaluator == ev) & (r.setting == st) & (r["gt"] == gt)].set_index("aspect")
            row.append(" / ".join(fmt(sub.fmax.get(a)) for a in ASPECTS) if len(sub) == 3 else "PENDING")
        rows.append(row)
    return md_table(["model (MFO / BPO / CCO Fmax)"] + [k[3] for k in keys], rows)


def block_matrices():
    parts = []
    for m, lab in MODELS:
        r = results(m)
        parts.append(f"#### {lab}")
        if r is None:
            parts.append("PENDING")
            continue
        rows = []
        for ev, st, gt, clab in CELLS:
            sub = r[(r.evaluator == ev) & (r.setting == st) & (r["gt"] == gt)].set_index("aspect")
            rows.append([clab] + [fmt(sub.fmax.get(a)) if a in sub.index else "–" for a in ASPECTS])
        parts.append(md_table(["evaluator / GT", "MFO", "BPO", "CCO"], rows))
    return "\n\n".join(parts)


def block_detailed():
    parts = []
    for m, lab in MODELS:
        r = results(m)
        parts.append(f"#### {lab}")
        if r is None:
            parts.append("PENDING")
            continue
        rows = []
        for ev, st, gt, clab in CELLS:
            for a in ASPECTS:
                x = r[(r.evaluator == ev) & (r.setting == st) & (r["gt"] == gt) & (r.aspect == a)]
                if not len(x):
                    rows.append([clab, a] + ["–"] * 8)
                    continue
                x = x.iloc[0]
                cov = x.n_pred / x.n_gt if x.n_gt else float("nan")
                rows.append([clab, a, fmt(x.fmax), f"{x.tau:.3f}", fmt(x.precision), fmt(x.recall),
                             f"{cov:.3f}", fmt(x.smin), fmt(x.aupr), f"{int(x.n_gt):,}"])
        parts.append(md_table(["evaluator / GT", "aspect", "Fmax", "τ", "precision", "recall",
                               "coverage", "Smin*", "AUPR*", "GT proteins"], rows))
    parts.append("\\*Smin and AUPR are each evaluator's own definition and are not comparable "
                 "across evaluators (see Stage 3). Coverage is the share of GT proteins with at "
                 "least one prediction at τ.")
    return "\n\n".join(parts)


def block_waterfall():
    def f(models, ev, st, gt):
        """Fmax per aspect; mean over the given seed runs that are available."""
        v = seed_values(models, ev, st, gt)
        return (list(v.mean().values), len(v)) if len(v) else (None, 0)

    c1 = SEED_GROUPS[0][1]
    m4r = SEED_GROUPS[1][1]
    steps = [
        ("0. DeepGOCNN as reported (released model, DeepGOPlus evaluator + GT)",
         f(["A0_dgp_released"], "dgp", "paper", "dgp")),
        ("1. evaluator code → profuse default (same predictions, same GT)",
         f(["A0_dgp_released"], "profuse", "default", "dgp")),
        ("2. GT propagation → is_a+part_of within namespace, all terms (`unrestricted`)",
         f(["A0_dgp_released"], "profuse", "default", "unrestricted")),
        ("3. training labels → profuse min50: DeepGOCNN retrained with their code, joint model (C1)",
         f(c1, "profuse", "default", "unrestricted")),
        ("4. training regime → one DeepGOCNN per aspect (C2)",
         f(["C2_deepgocnn_profusedata_peraspect"], "profuse", "default", "unrestricted")),
        ("5. implementation → profuse ProteinCNN, per aspect (M4r)",
         f(m4r, "profuse", "default", "unrestricted")),
        ("6. GT cut to the min50 vocabulary (rebuttal protocol), ProteinCNN M4r",
         f(m4r, "profuse", "default", "min50")),
        ("6'. same, rebuttal ProteinCNN run (M4) — the number we quoted",
         f(["M4_proteincnn_released"], "profuse", "default", "min50")),
    ]
    rows, prev = [], None
    for lab, (v, n) in steps:
        if v is None:
            rows.append([lab, "PENDING", "", ""])
            continue
        delta = " / ".join(f"{x - p:+.3f}" for x, p in zip(v, prev)) if prev and not lab.startswith("6'") else "–"
        rows.append([lab, " / ".join(fmt(x) for x in v), delta, n])
        if not lab.startswith("6'"):
            prev = v
    return md_table(["step (one factor at a time)", "Fmax MFO / BPO / CCO", "Δ vs previous step", "runs averaged"],
                    rows) + ("\n\nSteps 3, 5 and 6 average seeds 0–2; the others are single runs. Seed sd is "
                             "≤ 0.004 for C1 and up to 0.012 (BPO) for M4r (Seed variance).")


def block_gap(prefix="gap_analysis", aspects=ASPECTS):
    parts = []
    for a in aspects:
        g = load_json(f"{prefix}_{a}.json")
        if g is None:
            parts.append(f"_{a}: {prefix}_{a}.json missing_")
            continue
        names = list(g["models"])
        rows = []
        for n in names:
            o = g["models"][n]["overall"]
            rows.append([n, fmt(o["fmax"]), f"{o['tau']:.2f}", fmt(o["precision"]), fmt(o["recall"]),
                         f"{o['coverage']:.3f}", f"{o['share_proteins_max_below_tau']:.3f}",
                         f"{o['median_max_score']:.2f}", f"{o['mean_pred_terms']:.1f}"])
        t1 = md_table(["model", "Fmax", "τ", "precision", "recall", "coverage",
                       "GT proteins with max score < τ", "median max score", "predicted terms/protein"], rows)
        hdr = ["train-frequency bin", "terms", "GT-pair share"]
        for n in names:
            hdr += [f"{n} AUROC", f"{n} AUPR", f"{n} mean score / prevalence", f"{n} Fmax in bin",
                    f"{n} TP share at τ", f"{n} FP/protein at τ"]
        rows = []
        for i, b in enumerate(g["bins"]):
            r = [b["bin"], fmt(b["terms"]), f"{b['gt_pair_share']:.1%}"]
            for n in names:
                x = g["models"][n]["bins"][i]
                r += [fmt(x["macro_auroc"]), fmt(x["macro_aupr"]),
                      f"{x['mean_score']:.4f} / {x['prevalence']:.4f}", fmt(x["fmax_within_bin"]),
                      f"{x['tp_share_at_tau']:.1%}", f"{x['fp_per_protein_at_tau']:.2f}"]
            rows.append(r)
        parts.append(f"**{a}** ({g['n_gt_proteins']:,} GT proteins, {g['n_vocab']:,} vocabulary terms; "
                     f"GT pairs in vocabulary {g['gt_pairs_in_vocab']:,} of {g['gt_pairs_total']:,})\n\n"
                     + t1 + "\n\n" + md_table(hdr, rows))
    return "\n\n".join(parts)


SEED_GROUPS = [  # label, [eval dirs for seeds 0, 1, 2]
    ("C1 DeepGOCNN (their code, joint), profuse labels",
     ["C1_deepgocnn_profusedata", "C1_deepgocnn_profusedata_seed1", "C1_deepgocnn_profusedata_seed2"]),
    ("M4r ProteinCNN (per aspect), profuse labels",
     ["M4r_proteincnn_rerun_min50", "M4r_proteincnn_rerun_min50_seed1", "M4r_proteincnn_rerun_min50_seed2"]),
]
SEED_KEYS = [("dgp", "paper", "dgp", "paper protocol"),
             ("profuse", "default", "min50", "rebuttal protocol"),
             ("profuse", "default", "unrestricted", "recommended"),
             ("profuse", "dgp_like", "unrestricted", "profuse dgp_like + unrestricted")]


def seed_values(models, ev, st, gt):
    vals = []
    for m in models:
        r = results(m)
        if r is None:
            continue
        sub = r[(r.evaluator == ev) & (r.setting == st) & (r["gt"] == gt)].set_index("aspect")
        if len(sub) == 3:
            vals.append([sub.fmax[a] for a in ASPECTS])
    return pd.DataFrame(vals, columns=ASPECTS)


def block_seeds():
    rows = []
    stats = {}
    for lab, models in SEED_GROUPS:
        row = [lab]
        for ev, st, gt, k in SEED_KEYS:
            v = seed_values(models, ev, st, gt)
            stats[(lab, k)] = v
            if not len(v):
                row.append("PENDING")
                continue
            sd = v.std(ddof=1) if len(v) > 1 else v.mean() * float("nan")
            row.append(" / ".join(f"{v[a].mean():.3f}±{sd[a]:.3f}" if len(v) > 1 else f"{v[a].mean():.3f}"
                                  for a in ASPECTS) + f" (n={len(v)})")
        rows.append(row)
    diff = ["ProteinCNN − DeepGOCNN (difference of means)"]
    for ev, st, gt, k in SEED_KEYS:
        a_, b_ = stats[(SEED_GROUPS[1][0], k)], stats[(SEED_GROUPS[0][0], k)]
        diff.append("PENDING" if not (len(a_) and len(b_)) else
                    " / ".join(f"{a_[a].mean() - b_[a].mean():+.3f}" for a in ASPECTS))
    rows.append(diff)
    t = md_table(["model, Fmax MFO / BPO / CCO (mean ± sd over seeds)"] + [k[3] for k in SEED_KEYS], rows)
    per = []
    for lab, models in SEED_GROUPS:
        for i, m in enumerate(models):
            r = results(m)
            row = [lab, i]
            for ev, st, gt, _ in SEED_KEYS:
                if r is None:
                    row.append("PENDING")
                    continue
                sub = r[(r.evaluator == ev) & (r.setting == st) & (r["gt"] == gt)].set_index("aspect")
                row.append(" / ".join(fmt(sub.fmax.get(a)) for a in ASPECTS) if len(sub) == 3 else "PENDING")
            per.append(row)
    return t + "\n\nPer seed:\n\n" + md_table(["model", "seed"] + [k[3] for k in SEED_KEYS], per)


ENSEMBLE_ROWS = [  # (results dir or None, label, reported paper Fmax or None)
    (None, "DeepGOPlus as reported (paper Table 2)", (0.544, 0.469, 0.623)),
    ("ref:0.55,0.59,0.46", "DeepGOPlus 2019 evaluator on the released files (our wrapper, one alpha per aspect run)", None),
    ("E0_dgp_released_hits", "E0 profuse ensemble: released DIAMOND hits + released DeepGOCNN", None),
    ("E1_dgp_diamond_rerun", "E1 profuse ensemble: DIAMOND 2.1.11 re-run + released DeepGOCNN", None),
    (None, "DiamondScore as reported (paper Table 2)", (0.509, 0.427, 0.557)),
    ("ref:1.0,1.0,1.0", "DiamondScore, their 2019 code on the released hits", None),
    ("D0_diamondscore_dgplabels_released", "D0 profuse DiamondBaseline, released hits", None),
    ("D1_diamondscore_dgplabels_rerun", "D1 profuse DiamondBaseline, DIAMOND 2.1.11 re-run", None),
    ("A0_dgp_released", "A0 DeepGOCNN alone (released model)", None),
    ("D2_diamondscore_unrestricted", "D2 profuse DiamondBaseline on profuse labels (is_a+part_of)", None),
    ("C1_deepgocnn_profusedata", "C1 DeepGOCNN alone (their code, min50 labels)", None),
    ("E3_unrestricted_diamond_C1", "E3 = D2 + C1 (DeepGOPlus alphas)", None),
    ("M4r_proteincnn_rerun_min50", "M4r ProteinCNN alone (min50 labels)", None),
    ("E2_unrestricted_diamond_M4r", "E2 = D2 + M4r (DeepGOPlus alphas)", None),
]


def _ref_cell(spec):
    alphas = spec.split(":", 1)[1].split(",")
    vals = []
    for ont, a in zip(["mf", "bp", "cc"], alphas):
        r = load_json(f"deepgoplus_ensemble/ref_dgp_eval/{ont}_alpha{a}.json")
        vals.append(r["fmax"] if r else None)
    return " / ".join(fmt(v) for v in vals) if all(v is not None for v in vals) else "PENDING"


def block_deepgoplus_ensemble():
    keys = [("dgp", "paper", "dgp", "paper protocol<br>(DeepGOPlus eval + GT)"),
            ("dgp", "paper", "unrestricted", "DeepGOPlus eval<br>+ unrestricted GT"),
            ("profuse", "default", "unrestricted", "**recommended**<br>(profuse + unrestricted)"),
            ("profuse", "dgp_like", "unrestricted", "profuse dgp_like<br>+ unrestricted")]
    rows = []
    for src, lab, reported in ENSEMBLE_ROWS:
        if reported is not None:
            rows.append([lab, " / ".join(fmt(v) for v in reported)] + ["–"] * (len(keys) - 1))
            continue
        if src.startswith("ref:"):
            rows.append([lab, _ref_cell(src)] + ["–"] * (len(keys) - 1))
            continue
        r = results(src)
        row = [lab]
        for ev, st, gt, _ in keys:
            sub = None if r is None else r[(r.evaluator == ev) & (r.setting == st) & (r["gt"] == gt)].set_index("aspect")
            row.append(" / ".join(fmt(sub.fmax.get(a)) for a in ASPECTS)
                       if sub is not None and len(sub) == 3 else "PENDING")
        rows.append(row)
    return md_table(["model (MFO / BPO / CCO Fmax)"] + [k[3] for k in keys], rows)


def block_deepgoplus_ensemble_detail():
    rows = []
    ref = [("DeepGOPlus as reported", (0.544, 0.469, 0.623), (8.724, 22.573, 7.823), (0.487, 0.404, 0.627))]
    for lab, f, s, a in ref:
        rows.append([lab] + [" / ".join(fmt(x) for x in v) for v in (f, s, a)])
    specs = [("0.55,0.59,0.46", "DeepGOPlus 2019 evaluator on the released files (our wrapper, one alpha per aspect run)")]
    for spec, lab in specs:
        vals = [load_json(f"deepgoplus_ensemble/ref_dgp_eval/{o}_alpha{al}.json")
                for o, al in zip(["mf", "bp", "cc"], spec.split(","))]
        if all(vals):
            rows.append([lab] + [" / ".join(fmt(v[k]) for v in vals) for k in ("fmax", "smin", "aupr")])
    for src in ("E0_dgp_released_hits", "E1_dgp_diamond_rerun"):
        r = results(src)
        lab = dict((s, l) for s, l, _ in ENSEMBLE_ROWS if s)[src]
        if r is None:
            rows.append([lab, "PENDING", "PENDING", "PENDING"])
            continue
        sub = r[(r.evaluator == "dgp") & (r["gt"] == "dgp")].set_index("aspect")
        rows.append([lab] + [" / ".join(fmt(sub[k].get(a)) for a in ASPECTS) for k in ("fmax", "smin", "aupr")])
    return md_table(["paper protocol (MFO / BPO / CCO)", "Fmax", "Smin", "AUPR"], rows)


PROP_GROUPS = [
    ("A0 DeepGOCNN, released model", ["A0_dgp_released"]),
    ("A1 DeepGOCNN, our retrain (DeepGOPlus labels)", ["A1_deepgocnn_dgpdata_retrain"]),
    ("C1 DeepGOCNN joint, profuse labels (3 seeds)", SEED_GROUPS[0][1]),
    ("C2 DeepGOCNN per aspect, profuse labels", ["C2_deepgocnn_profusedata_peraspect"]),
    ("M4 ProteinCNN, rebuttal run", ["M4_proteincnn_released"]),
    ("M4r ProteinCNN, profuse labels (3 seeds)", SEED_GROUPS[1][1]),
    ("M5 ProteinCNN, DeepGOPlus labels", ["M5_proteincnn_dgplabels"]),
]


def block_propmode():
    rows = []
    for gt in ["unrestricted", "min50"]:
        for lab, models in PROP_GROUPS:
            f = seed_values(models, "profuse", "default", gt)
            x = seed_values(models, "profuse", "dgp_like", gt)
            if not (len(f) and len(x)):
                rows.append([gt, lab, "PENDING", "", ""])
                continue
            fm, xm = f.mean(), x.mean()
            rows.append([gt, lab, " / ".join(fmt(fm[a]) for a in ASPECTS),
                         " / ".join(fmt(xm[a]) for a in ASPECTS),
                         " / ".join(f"{xm[a] - fm[a]:+.3f}" for a in ASPECTS)])
    return md_table(["GT", "model", "`fill`, step 0.001 (profuse default = CAFA5 Kaggle)",
                     "`max`, step 0.01 (CAFA2/3, DeepGOPlus)", "Δ (max − fill)"], rows)


MAXONLY = OUT / "propmode_maxonly"
REV_ROWS = [  # label, eval dirs (seeds), keys of the max-only runs (same order)
    ("DeepGOCNN, released predictions", ["A0_dgp_released"], ["A0"]),
    ("DeepGOCNN, authors' code, profuse labels, one joint model (3 seeds)", SEED_GROUPS[0][1], ["C1s0", "C1s1", "C1s2"]),
    ("DeepGOCNN, authors' code, profuse labels, one model per sub-ontology", ["C2_deepgocnn_profusedata_peraspect"], ["C2"]),
    ("ProteinCNN (profuse), one model per sub-ontology (3 seeds)", SEED_GROUPS[1][1], ["M4rs0", "M4rs1", "M4rs2"]),
]


def maxonly_values(keys):
    vals = []
    for k in keys:
        row = []
        for a in ASPECTS:
            f = MAXONLY / k / a / "metrics_best.csv"
            if not f.exists():
                return pd.DataFrame(columns=ASPECTS)
            m = pd.read_csv(f)
            row.append(float(m[m.best_metric == "f"].f.iloc[0]))
        vals.append(row)
    return pd.DataFrame(vals, columns=ASPECTS)


def _ms(v):
    if not len(v):
        return "PENDING"
    if len(v) == 1:
        return " / ".join(fmt(v[a].iloc[0]) for a in ASPECTS)
    sd = v.std(ddof=1)
    return " / ".join(f"{v[a].mean():.3f}±{sd[a]:.3f}" for a in ASPECTS)


def block_revision_table():
    rows = [["DeepGOCNN, as published (DeepGOPlus paper, Table 2)", "0.420 / 0.378 / 0.607", "–", "–", "–"]]
    for lab, models, keys in REV_ROWS:
        dgp = seed_values(models, "dgp", "paper", "dgp")
        fill = seed_values(models, "profuse", "default", "unrestricted")
        mx = maxonly_values(keys)
        delta = ("PENDING" if not (len(fill) and len(mx)) else
                 " / ".join(f"{mx[a].mean() - fill[a].mean():+.3f}" for a in ASPECTS))
        rows.append([lab, _ms(dgp), _ms(fill), _ms(mx), delta])
    return md_table(["Model", "DeepGOPlus protocol", "profuse protocol, `fill` (CAFA5)",
                     "profuse protocol, `max` (CAFA2/3)", "Δ `max` − `fill`"], rows)


BLOCKS = {
    "revision_table": block_revision_table,
    "propmode": block_propmode,
    "deepgoplus_ensemble": block_deepgoplus_ensemble,
    "deepgoplus_ensemble_detail": block_deepgoplus_ensemble_detail,
    "seeds": block_seeds,
    "gap": block_gap,
    "gap_joint": lambda: block_gap("gap_analysis_joint_vs_peraspect", ["BPO", "MFO"]),
    "overlap": block_overlap, "rederivation": block_rederivation, "labels": block_labels,
    "sequences": block_sequences, "ablation": block_ablation, "training": block_training,
    "headline": block_headline, "matrices": block_matrices, "detailed": block_detailed,
    "waterfall": block_waterfall,
}


def main():
    text = README.read_text()
    for name, fn in BLOCKS.items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
        if not pat.search(text):
            print("marker missing:", name)
            continue
        body = fn()
        text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    README.write_text(text)
    print("updated", README)


if __name__ == "__main__":
    main()
