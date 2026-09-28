"""Render the GO-representation term-slice tables (AUPR_t per bin) from results_go-style outputs.

Reads ``<results-root>/<run>/test/<aspect>/All_terms_<prop>_<lo>_<hi>/metrics_best.csv`` for the
runs ``go_protein_go_fusion_{anc2vec|precomputed|sbert}_{bce|bceclass}_{aspect}`` and writes,
per property (training frequency, IA, depth):

- ``go_<prop>_auprt.csv``: long table (representation, objective, aspect, bin, aupr_t)
- ``go_<prop>_auprt_table.tex``: complete booktabs table (columns BPO, CCO, MFO; best per column bold)
- ``go_<prop>_auprt_rows.tex``: the same body rows only, for pasting into an existing table
- ``go_<prop>_terms.csv``: evaluable terms per bin (terms with >=1 test positive), i.e. the
  terms that AUPR_t averages over

Optionally compares the frequency table with an older results root whose ``frequency`` bins
were test-set support (``--old-results-root results_go2``).

Example:
    python experiments/scripts/render_go_term_slice_tables.py \
        --results-root results_go_trainfreq --old-results-root results_go2 \
        --out-dir results_go_trainfreq/tables
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

REPRESENTATIONS = [("anc2vec", "anc2vec"), ("precomputed", "Index"), ("sbert", "SBERT")]
OBJECTIVES = [("bce", "BCE"), ("bceclass", "BCEClass")]
ASPECTS = ["BPO", "CCO", "MFO"]

# (slice property in dir names, per-term column, bins as (lo, hi, label)); hi=inf means "max".
TABLES = {
    "frequency": ("train_frequency", [(10, 20, "10–20"), (20, 50, "20–50"), (50, 100, "50–100"), (100, math.inf, "100+")]),
    "ia": ("ia", [(0, 1, "0–1"), (1, 2, "1–2"), (2, 4, "2–4"), (4, math.inf, "4+")]),
    "depth": ("depth", [(0, 4, "0–4"), (4, 7, "4–7"), (7, 10, "7–10")]),
}
# Evaluated and written to the CSVs, but not shown in the LaTeX tables.
EXTRA_BINS = {"frequency": [(0, 10, "<10")], "ia": [(0, 0, "=0")], "depth": [(10, math.inf, "10+")]}


def _num(x: float) -> str:
    return "max" if math.isinf(x) else f"{x:g}"


def slice_dir(run_dir: Path, prop: str, lo: float, hi: float) -> Path:
    return run_dir / f"All_terms_{prop}_{_num(lo)}_{_num(hi)}".replace(".", "p")


def read_auprt(metrics_best: Path) -> float:
    """AUPR_t of a slice; NaN when the slice has no terms (the evaluator writes an empty file)."""
    if metrics_best.stat().st_size < 2:
        return float("nan")
    df = pd.read_csv(metrics_best)
    row = df[df["best_metric"] == "aupr_term_macro"]
    if row.empty:
        raise ValueError(f"no aupr_term_macro row in {metrics_best}")
    return float(row["aupr_term_macro"].iloc[0])


def in_bin(values: pd.Series, lo: float, hi: float) -> pd.Series:
    if math.isinf(hi):
        return values >= lo
    if lo == hi:
        return values == lo
    return (values >= lo) & (values < hi)


def collect(results_root: Path, prop: str, bins, suffix: str = "") -> pd.DataFrame:
    rows = []
    for rep, rep_label in REPRESENTATIONS:
        for obj, obj_label in OBJECTIVES:
            for aspect in ASPECTS:
                run = f"go_protein_go_fusion_{rep}_{obj}_{aspect.lower()}{suffix}"
                run_dir = results_root / run / "test" / aspect.lower()
                for lo, hi, label in bins:
                    path = slice_dir(run_dir, prop, lo, hi) / "metrics_best.csv"
                    if not path.exists():
                        raise SystemExit(f"missing slice result: {path}")
                    rows.append(dict(representation=rep_label, objective=obj_label, aspect=aspect, bin=label,
                                     aupr_t=read_auprt(path)))
    return pd.DataFrame(rows)


def term_counts(results_root: Path, column: str, bins, suffix: str = "") -> pd.DataFrame:
    """Evaluable terms per bin, from the per-term table of one run per aspect (same GT for all runs)."""
    rows = []
    for aspect in ASPECTS:
        run = f"go_protein_go_fusion_anc2vec_bce_{aspect.lower()}{suffix}"
        terms_csv = results_root / run / "test" / aspect.lower() / "All" / "metrics_terms_best.csv"
        terms = pd.read_csv(terms_csv).drop_duplicates("term_id")
        if column not in terms.columns:
            raise ValueError(f"{terms_csv} has no {column!r} column; rerun the evaluation with this checkout")
        evaluable = terms[terms["support"] > 0]
        for lo, hi, label in bins:
            rows.append(dict(aspect=aspect, bin=label, terms=int(in_bin(evaluable[column].astype(float), lo, hi).sum())))
    return pd.DataFrame(rows)


def body_rows(long: pd.DataFrame, counts: pd.DataFrame, bins) -> list[str]:
    """Table body: one row per representation/objective (best per column in bold), then #terms."""
    labels = [label for _, _, label in bins]
    cols = [(a, b) for a in ASPECTS for b in labels]
    value = {(r.representation, r.objective, r.aspect, r.bin): r.aupr_t for r in long.itertuples()}
    spread = ({(r.representation, r.objective, r.aspect, r.bin): r.aupr_t_sd for r in long.itertuples()}
              if "aupr_t_sd" in long.columns else {})
    best = {}
    for a, b in cols:
        vals = [round(value[(rep, obj, a, b)], 3) for _, rep in REPRESENTATIONS for _, obj in OBJECTIVES
                if not math.isnan(value[(rep, obj, a, b)])]
        best[(a, b)] = max(vals) if vals else None

    lines = []
    for i, (_, rep) in enumerate(REPRESENTATIONS):
        if i:
            lines.append(r"\midrule")
        for j, (_, obj) in enumerate(OBJECTIVES):
            cells = []
            for a, b in cols:
                v = value[(rep, obj, a, b)]
                if math.isnan(v):
                    cells.append("--")
                else:
                    sd = spread.get((rep, obj, a, b))
                    # mean$\pm$sd in the Table 2 style (no leading zero) when several runs are pooled
                    cell = (f"{v:.3f}" if sd is None or math.isnan(sd)
                            else f"{v:.3f}".lstrip("0") + r"$\pm$" + f"{sd:.3f}".lstrip("0"))
                    cells.append(rf"\textbf{{{cell}}}" if round(v, 3) == best[(a, b)] else cell)
            first = rf"\multirow{{{len(OBJECTIVES)}}}{{*}}{{{rep}}}" if j == 0 else ""
            lines.append(f"{first} & {obj} & " + " & ".join(cells) + r" \\")
    n = [str(counts[(counts.aspect == a) & (counts.bin == b)].terms.iloc[0]) for a, b in cols]
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{2}{l}{\#terms} & " + " & ".join(n) + r" \\")
    return lines


def _tex_label(label: str) -> str:
    return label.replace("–", "--")


def latex_rows(long: pd.DataFrame, counts: pd.DataFrame, bins) -> str:
    labels = [label for _, _, label in bins]
    header = "% columns: " + " | ".join(f"{a}: " + ", ".join(labels) for a in ASPECTS)
    return "\n".join([header, *body_rows(long, counts, bins)]) + "\n"


def latex_table(long: pd.DataFrame, counts: pd.DataFrame, bins, *, caption: str, label: str, source: Path) -> str:
    k = len(bins)
    groups = " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{a}}}" for a in ASPECTS)
    rules = " ".join(rf"\cmidrule(lr){{{3 + i * k}-{2 + (i + 1) * k}}}" for i in range(len(ASPECTS)))
    bin_header = " & ".join(_tex_label(b) for _ in ASPECTS for *_, b in bins)
    return "\n".join([
        f"% Generated by experiments/scripts/render_go_term_slice_tables.py from {source}",
        "% Requires booktabs and multirow.",
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        rf"\begin{{tabular}}{{ll*{{{k * len(ASPECTS)}}}{{c}}}}",
        r"\toprule",
        rf" & & {groups} \\",
        rules,
        rf"GO emb. & Obj. & {bin_header} \\",
        r"\midrule",
        *body_rows(long, counts, bins),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]) + "\n"


_COMMON = (r"AUPR$_t$ is averaged over terms with at least one positive in the test set; \#terms gives "
           r"their number per bin. Bold marks the best value in each column.")
CAPTIONS = {
    "frequency": (r"AUPR$_t$ across training-frequency bins for each GO-label representation and objective on "
                  r"\texttt{profuse-cafa5-min10}. Training frequency is the number of training proteins annotated "
                  r"with the term after propagation. " + _COMMON, "tab:go_train_frequency_auprt"),
    "ia": (r"AUPR$_t$ across information accretion (IA) bins for each GO-label representation and objective on "
           r"\texttt{profuse-cafa5-min10}. IA values are those used for the weighted metrics (CAFA5 IA file). "
           + _COMMON, "tab:go_ia_auprt"),
    "depth": (r"AUPR$_t$ across GO depth bins for each GO-label representation and objective on "
              r"\texttt{profuse-cafa5-min10}. Depth is the shortest path from the sub-ontology root; terms at "
              r"depth $\geq$10 are omitted ({omitted}). " + _COMMON, "tab:go_depth_auprt"),
}


def omitted_note(counts: pd.DataFrame, label: str) -> str:
    sub = counts[counts.bin == label].set_index("aspect").terms
    return ", ".join(f"{int(sub[a])} {a}" for a in ASPECTS) + " evaluable terms"


def parse_run(spec: str) -> tuple[Path, str]:
    root, _, suffix = spec.partition(":")
    return Path(root), suffix


def all_view_metrics(root: Path, suffix: str) -> pd.DataFrame:
    """Headline metrics (whole test set) per cell for one run."""
    rows = []
    for rep, rep_label in REPRESENTATIONS:
        for obj, obj_label in OBJECTIVES:
            for aspect in ASPECTS:
                run = f"go_protein_go_fusion_{rep}_{obj}_{aspect.lower()}{suffix}"
                best = pd.read_csv(root / run / "test" / aspect.lower() / "All" / "metrics_best.csv").set_index("best_metric")
                for metric in ("f_w", "s_w", "aupr_w", "aupr_term_macro"):
                    rows.append(dict(representation=rep_label, objective=obj_label, aspect=aspect,
                                     metric=metric, value=float(best.loc[metric, metric])))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=None, help="Single run (unsuffixed run names).")
    ap.add_argument("--run", action="append", default=[], metavar="ROOT[:SUFFIX]",
                    help="Pool several runs, e.g. results_go_trainfreq and results_go_seeds:_seed1; tables then "
                         "show mean±sd and the first run is compared against the others.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--old-results-root", type=Path, default=None,
                    help="Results whose 'frequency' slices were test-set support, for a before/after table.")
    args = ap.parse_args()
    runs = [parse_run(s) for s in args.run] or [(args.results_root, "")]
    if runs[0][0] is None:
        ap.error("pass --results-root or at least one --run")
    args.results_root = runs[0][0]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["representation", "objective", "aspect", "bin"]

    for prop, (column, bins) in TABLES.items():
        all_bins = bins + EXTRA_BINS.get(prop, [])
        per_run = pd.concat([collect(root, prop, all_bins, suffix).assign(run=f"{root.name}{suffix}")
                             for root, suffix in runs], ignore_index=True)
        if len(runs) > 1:
            per_run.to_csv(args.out_dir / f"go_{prop}_auprt_runs.csv", index=False, float_format="%.4f")
            long = (per_run.groupby(keys, sort=False).aupr_t.agg(aupr_t="mean", aupr_t_sd="std", n_runs="count")
                    .reset_index())
        else:
            long = per_run.drop(columns="run")
        counts = term_counts(runs[0][0], column, all_bins, runs[0][1])
        long.to_csv(args.out_dir / f"go_{prop}_auprt.csv", index=False, float_format="%.4f")
        counts.to_csv(args.out_dir / f"go_{prop}_terms.csv", index=False)
        (args.out_dir / f"go_{prop}_auprt_rows.tex").write_text(latex_rows(long, counts, bins))
        caption, label = CAPTIONS[prop]
        if "{omitted}" in caption:
            caption = caption.replace("{omitted}", omitted_note(counts, EXTRA_BINS[prop][0][2]))
        if len(runs) > 1:
            caption = caption.replace("AUPR$_t$ across", rf"AUPR$_t$ (mean$\pm$SD over {len(runs)} training runs) across", 1)
        (args.out_dir / f"go_{prop}_auprt_table.tex").write_text(
            latex_table(long, counts, bins, caption=caption, label=label,
                        source=", ".join(f"{root}{':' + s if s else ''}" for root, s in runs)))
        wide = long.pivot_table(index=["representation", "objective"], columns=["aspect", "bin"], values="aupr_t", sort=False)
        print(f"\n== AUPR_t by {prop} ({column}) ==\n{wide.round(3).to_string()}")
        print("evaluable terms:\n" + counts.pivot(index="bin", columns="aspect", values="terms").loc[[b for *_, b in all_bins]].to_string())

    if len(runs) > 1:
        # Is the first run (e.g. the published one) inside the spread of the other runs?
        first = all_view_metrics(*runs[0]).rename(columns={"value": "first_run"})
        rest = pd.concat([all_view_metrics(root, s) for root, s in runs[1:]])
        cell = ["representation", "objective", "aspect", "metric"]
        spread = rest.groupby(cell, sort=False).value.agg(others_mean="mean", others_sd="std",
                                                          others_min="min", others_max="max").reset_index()
        check = first.merge(spread, on=cell)
        check["within_range"] = (check.first_run >= check.others_min) & (check.first_run <= check.others_max)
        check["z"] = (check.first_run - check.others_mean) / check.others_sd
        check.to_csv(args.out_dir / "go_first_run_vs_others.csv", index=False, float_format="%.4f")
        print(f"\n== first run ({runs[0][0].name}) vs the other {len(runs) - 1} runs, whole test set ==")
        print(check.groupby("metric", sort=False).agg(cells=("z", "size"), within_range=("within_range", "sum"),
                                                        mean_abs_z=("z", lambda z: z.abs().mean()),
                                                        max_abs_z=("z", lambda z: z.abs().max())).round(2).to_string())

    if args.old_results_root:
        _, bins = TABLES["frequency"]
        old = collect(args.old_results_root, "frequency", bins).rename(columns={"aupr_t": "aupr_t_test_support_bins"})
        new = collect(args.results_root, "frequency", bins).rename(columns={"aupr_t": "aupr_t_train_frequency_bins"})
        keys = ["representation", "objective", "aspect", "bin"]
        both = old.merge(new, on=keys)
        both.to_csv(args.out_dir / "go_frequency_auprt_old_vs_new.csv", index=False, float_format="%.4f")
        old_counts = term_counts(args.results_root, "support", bins)
        old_counts.to_csv(args.out_dir / "go_frequency_terms_test_support_bins.csv", index=False)
        print("evaluable terms under the old (test-support) bins:\n"
              + old_counts.pivot(index="bin", columns="aspect", values="terms").loc[[b for *_, b in bins]].to_string())
        print("\n== Table 5 before (test-support bins) vs after (training-frequency bins), mean over rows ==")
        print(both.groupby(["aspect", "bin"], sort=False)[["aupr_t_test_support_bins", "aupr_t_train_frequency_bins"]]
              .mean().round(3).to_string())


if __name__ == "__main__":
    main()
