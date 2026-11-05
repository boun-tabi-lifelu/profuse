#!/usr/bin/env python3
"""Same propagation-artifact analysis for the CAFA5 evaluation data (Zenodo 20186533).

    python analyze_cafa5_pk.py DATA_DIR OUT_DIR

DATA_DIR holds full_evaluation/ from the Zenodo record and go_releases/go-basic.<date>.obo for
2023-07-27 (t0), 2025-03-16, 2025-06-01 and 2025-07-22 (release.geneontology.org).
Standard library only; reuses the ontology code of reproduce_cafa6_pk_artifact.py.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_cafa6_pk_artifact import ROOTS, Ontology, md_table, write_tsv  # noqa: E402

ASP = {"MFO": "F", "BPO": "P", "CCO": "C"}


def read_terms(path, keep=None):
    out = defaultdict(set)
    with open(path) as fh:
        rd = csv.reader(fh, delimiter="\t")
        next(rd)
        for pid, term, asp in rd:
            if keep is None or (pid, asp) in keep:
                out[(pid, asp)].add(term)
    return out


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fe = data / "full_evaluation"
    frozen = Ontology(fe / "go-basic.obo")
    graphs = {"2023-01-01 (frozen)": frozen}
    for v in ["2023-07-27", "2025-03-16", "2025-06-01", "2025-07-22"]:
        graphs[v] = Ontology(data / "go_releases" / f"go-basic.{v}.obo")
    toi = set(open(fe / "toi_2025_03.tsv").read().split())
    ia = {}
    for line in open(fe / "IA_t0.tsv"):
        t, v = line.split()
        ia[t] = float(v)
    gt = {s: read_terms(fe / f"eval_terms_{f}_2025_03.tsv")
          for s, f in [("NK", "no_knowledge"), ("LK", "limited"), ("PK", "partial")]}
    known = read_terms(fe / "known_t0.tsv", keep=set(gt["PK"]))
    md = [f"# CAFA5 PK propagation-artifact analysis\n\nFrozen graph `{frozen.version}`; toi {len(toi):,} terms; "
          f"PK protein-aspects {len(gt['PK']):,}, with known terms for {len(known):,}.\n"]

    # 1. which graph built the terms of interest, and which graphs each set is closed under
    rows = []
    for v, g in graphs.items():
        row = [v, len(toi ^ (frozen.active & g.active))]
        for name, ann in [("NK", gt["NK"]), ("LK", gt["LK"]), ("PK known", known)]:
            miss = pa = 0
            for ts in ann.values():
                m = (g.closure(ts) & toi) - ts
                miss += len(m)
                pa += bool(m)
            row.append(f"{miss:,} / {pa:,} of {len(ann):,}")
        rows.append(row)
    h = ["GO release", "toi vs (frozen ∩ release): terms differing", "NK GT missing ancestors / prot-aspects",
         "LK GT", "PK known (t0)"]
    write_tsv(out / "closure_test.tsv", h, rows)
    md += ["## Terms of interest and closure test\n", md_table(h, rows)]

    # 2. PK gains implied by the t0-known terms under the evaluation-time graph
    te = graphs["2025-06-01"]
    res, top, clean = [], Counter(), []
    for a in ["MFO", "BPO", "CCO"]:
        n_prot = n_ann = n_art = lost = 0
        w_all = w_art = 0.0
        for (pid, asp), ts in gt["PK"].items():
            if asp != a:
                continue
            ts = ts - ROOTS
            art = ts & te.closure(known.get((pid, asp), set()))
            n_prot += 1
            n_ann += len(ts)
            n_art += len(art)
            w_all += sum(ia.get(t, 0.0) for t in ts)
            w_art += sum(ia.get(t, 0.0) for t in art)
            lost += not (ts - art)
            top.update((a, t) for t in art)
            clean += [(pid, t, asp) for t in sorted(ts - art)]
        res.append([a, n_prot, n_ann, n_art, f"{100 * n_art / n_ann:.1f}%", f"{100 * w_art / w_all:.1f}%",
                    lost, f"{100 * lost / n_prot:.1f}%"])
    tot_ann = sum(r[2] for r in res)
    tot_art = sum(r[3] for r in res)
    h = ["aspect", "PK proteins", "annotations", "artifact annotations", "share", "IA share",
         "proteins with only artifact gains", "share of proteins"]
    write_tsv(out / "artifacts_pk.tsv", h, res)
    n_pk = len({p for p, _ in gt["PK"]})
    n_clean = len({p for p, _, _ in clean})
    md += ["\n## PK gains implied by t0-known terms under GO 2025-06-01\n", md_table(h, res),
           f"\nAll aspects: {tot_art:,} of {tot_ann:,} PK annotations ({100 * tot_art / tot_ann:.1f}%). "
           f"PK proteins: {n_pk:,} official, {n_clean:,} after removing artifact terms.\n"]
    top_rows = [[a, t, frozen.name.get(t, ""), c, round(ia.get(t, 0.0), 2)] for (a, t), c in top.most_common(15)]
    write_tsv(out / "artifact_top_terms.tsv", ["aspect", "term", "name", "proteins", "IA"], top_rows)
    md += [md_table(["aspect", "term", "name", "proteins", "IA"], top_rows)]
    write_tsv(out / "eval_terms_partial_2025_03_no_te_propagation_artifacts.tsv", ["EntryID", "term", "aspect"], clean)

    # 3. the no-biology predictor: re-propagate known terms with the evaluation-time graph
    n_pred = 0
    (out / "predictions").mkdir(exist_ok=True)
    with open(out / "predictions" / "repropagate_t0_known_with_te_graph.tsv", "w") as fh:
        for (pid, asp), ts in sorted(known.items()):
            for t in sorted((te.closure(ts) & toi) - ts - ROOTS):
                fh.write(f"{pid}\t{t}\t1.0\n")
                n_pred += 1
    md += [f"\nRe-propagation predictor: {n_pred:,} predictions.\n"]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
