"""Characterise the CAFA6 (May 2026) evaluation data and relate it to ProFuSE benchmarks.

Inputs are the figshare release in data/benchmarks/cafa6 plus the local
profuse-cafa3 / profuse-cafa5 benchmarks. Writes CSV/Markdown tables to
outputs/cafa6_analysis/.

    python experiments/scripts/analyze_cafa6_data.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data" / "benchmarks"
C6 = BENCH / "cafa6"
ASPECTS = {"F": "MFO", "P": "BPO", "C": "CCO"}
NAMESPACE = {"molecular_function": "F", "biological_process": "P", "cellular_component": "C"}
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}
SETTINGS = ["NK", "LK", "PK"]


# --------------------------------------------------------------------------- ontology
class Ontology:
    """Minimal OBO reader: is_a + part_of edges within a namespace (as cafaeval)."""

    def __init__(self, path: Path):
        self.version = None
        self.name, self.ns, self.parents = {}, {}, defaultdict(set)
        self.obsolete, self.alt = set(), {}
        term = None
        with open(path) as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith("data-version:"):
                    self.version = line.split(":", 1)[1].strip()
                if line.startswith("["):
                    term = {} if line == "[Term]" else None
                    continue
                if term is None or ": " not in line:
                    if term is not None and not line and "id" in term:
                        self._add(term)
                        term = {}
                    continue
                key, val = line.split(": ", 1)
                if key in ("is_a", "alt_id"):
                    term.setdefault(key, []).append(val.split(" ! ")[0].strip())
                elif key == "relationship" and val.startswith("part_of "):
                    term.setdefault("part_of", []).append(val.split()[1])
                elif key in ("id", "name", "namespace", "is_obsolete"):
                    term[key] = val
            if term and "id" in term:
                self._add(term)
        # drop cross-namespace edges
        for t in list(self.parents):
            self.parents[t] = {p for p in self.parents[t] if self.ns.get(p) == self.ns.get(t)}
        self._anc = {}

    def _add(self, term):
        tid = term["id"]
        self.name[tid] = term.get("name", "")
        self.ns[tid] = NAMESPACE.get(term.get("namespace"), "?")
        if term.get("is_obsolete") == "true":
            self.obsolete.add(tid)
            return
        self.parents[tid] |= set(term.get("is_a", [])) | set(term.get("part_of", []))
        for a in term.get("alt_id", []):
            self.alt[a] = tid

    @property
    def active(self):
        return set(self.ns) - self.obsolete

    def canon(self, t):
        return self.alt.get(t, t)

    def ancestors(self, t):
        if t not in self._anc:
            out, stack = set(), [t]
            while stack:
                for p in self.parents.get(stack.pop(), ()):
                    if p not in out:
                        out.add(p)
                        stack.append(p)
            self._anc[t] = out
        return self._anc[t]

    def closure(self, terms):
        out = set(terms)
        for t in terms:
            out |= self.ancestors(t)
        return out


# --------------------------------------------------------------------------- io helpers
def read_gt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str)
    df.columns = ["EntryID", "term", "aspect"]
    return df


def read_ann(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, usecols=[0, 1, 2])
    df.columns = ["EntryID", "term", "aspect"]
    df["aspect"] = df["aspect"].map(lambda a: {"MFO": "F", "BPO": "P", "CCO": "C"}.get(a, a))
    return df


def read_fasta_headers(path: Path) -> pd.DataFrame:
    rows, uid, mnem, length = [], None, None, 0
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if uid:
                    rows.append((uid, mnem, length))
                parts = line[1:].split()[0].split("|")
                uid = parts[1] if len(parts) > 1 else parts[0]
                mnem = parts[2].split("_", 1)[1] if len(parts) > 2 and "_" in parts[2] else ""
                length = 0
            else:
                length += len(line.strip())
    if uid:
        rows.append((uid, mnem, length))
    return pd.DataFrame(rows, columns=["EntryID", "species", "length"])


def md(df: pd.DataFrame, floatfmt=".3f") -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else (f"{v:,.0f}" if float(v).is_integer() and abs(v) >= 1000 else format(v, floatfmt))
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# --------------------------------------------------------------------------- analyses
def gt_overview(gt, go6, ia, toi, seqs):
    rows, closure_rows = [], []
    for s in SETTINGS:
        df = gt[s]
        for a in ["F", "P", "C", "all"]:
            d = df if a == "all" else df[df.aspect == a]
            per = d.groupby("EntryID").size()
            ia_per = d.assign(ia=d.term.map(ia).fillna(0)).groupby("EntryID").ia.sum()
            rows.append({
                "setting": s, "aspect": ASPECTS.get(a, "all"),
                "proteins": d.EntryID.nunique(), "annotations": len(d),
                "terms": d.term.nunique(),
                "ann/prot mean": per.mean(), "ann/prot median": per.median(),
                "IA/prot mean": ia_per.mean(), "IA/prot median": ia_per.median(),
                "frac prot IA=0": float((ia_per == 0).mean()) if len(ia_per) else np.nan,
            })
        # sanity: propagated? inside toi? known to IA?
        miss_anc = 0
        for _, g in df.groupby(["EntryID", "aspect"]):
            ts = set(g.term)
            miss_anc += len((go6.closure(ts) & toi) - ts)
        closure_rows.append({
            "setting": s, "annotations": len(df),
            "missing ancestors within toi": miss_anc,
            "terms not in toi": int((~df.term.isin(toi)).sum()),
            "obsolete in go-basic": int(df.term.isin(go6.obsolete).sum()),
            "terms without IA": int((~df.term.isin(ia.index)).sum()),
            "root rows": int(df.term.isin(ROOTS).sum()),
            "proteins not in test_sequences": int((~df.EntryID.drop_duplicates().isin(seqs.EntryID)).sum()),
        })
    return pd.DataFrame(rows), pd.DataFrame(closure_rows)


def protein_membership(gt):
    """How proteins are distributed across settings/aspects (LK and PK can co-occur)."""
    memb = defaultdict(set)
    for s in SETTINGS:
        for pid, a in gt[s][["EntryID", "aspect"]].drop_duplicates().itertuples(index=False):
            memb[pid].add(f"{s}-{ASPECTS[a]}")
    combos = Counter(" + ".join(sorted({x.split("-")[0] for x in v})) for v in memb.values())
    return pd.DataFrame(sorted(combos.items(), key=lambda x: -x[1]), columns=["settings", "proteins"]), len(memb)


def specific_terms(df, go6):
    """Most-specific (leaf within the protein's own annotation set) terms."""
    leaves = []
    for (pid, a), g in df.groupby(["EntryID", "aspect"]):
        ts = set(g.term)
        anc = set().union(*(go6.ancestors(t) for t in ts)) if ts else set()
        leaves += [(pid, a, t) for t in ts - anc]
    return pd.DataFrame(leaves, columns=["EntryID", "aspect", "term"])


def top_terms(gt, go6, ia, k=10):
    out = []
    for s in SETTINGS:
        leaves = specific_terms(gt[s], go6)
        for a in "FPC":
            vc = leaves[leaves.aspect == a].term.value_counts().head(k)
            n = gt[s][gt[s].aspect == a].EntryID.nunique()
            for t, c in vc.items():
                out.append({"setting": s, "aspect": ASPECTS[a], "term": t, "name": go6.name.get(t, ""),
                            "proteins (as leaf)": c, "frac of aspect proteins": c / max(n, 1),
                            "IA": ia.get(t, np.nan)})
    return pd.DataFrame(out)


def species_table(gt, seqs, k=12):
    sp = seqs.set_index("EntryID").species
    out = {}
    for s in SETTINGS + ["all"]:
        ids = pd.Index(pd.concat([gt[x].EntryID for x in SETTINGS]).unique() if s == "all" else gt[s].EntryID.unique())
        vc = sp.reindex(ids).value_counts()
        out[s] = vc
    top = out["all"].head(k).index
    tab = pd.DataFrame({s: out[s].reindex(top).fillna(0).astype(int) for s in out})
    tab.loc["(other)"] = [out[s].sum() - tab[s].sum() for s in out]
    tab.loc["(n species)"] = [out[s].size for s in out]
    return tab.reset_index().rename(columns={"index": "species"})


def ontology_drift(go6, olds):
    rows = []
    for label, go in olds.items():
        for a in "FPC":
            new_act = {t for t in go6.active if go6.ns[t] == a}
            old_act = {t for t in go.active if go.ns.get(t) == a}
            old_known = set(go.ns) | set(go.alt)
            rows.append({
                "old obo": f"{label} ({go.version})", "aspect": ASPECTS[a],
                "CAFA6 active terms": len(new_act), "old active terms": len(old_act),
                "CAFA6 terms absent from old obo": len(new_act - old_known),
                "old active terms obsolete in CAFA6": len({t for t in old_act if t in go6.obsolete}),
            })
    return pd.DataFrame(rows)


def vocab_coverage(gt, go6, ia, vocabs):
    """Share of CAFA6 GT reachable by a model whose output space is `vocab`.

    Oracle = predicts exactly GT ∩ vocab with score 1 (propagated with 'fill').
    Weighted recall is averaged over all GT proteins of the aspect (cafa norm);
    precision of the oracle is 1, so Fmax ceiling = 2R / (1 + R).
    """
    rows = []
    for vname, voc in vocabs.items():
        for s in SETTINGS:
            for a in "FPC":
                d = gt[s][(gt[s].aspect == a) & ~gt[s].term.isin(ROOTS)]
                if d.empty:
                    continue
                v = voc.get(a, set())
                rec, wrec, n_zero = [], [], 0
                for _, g in d.groupby("EntryID"):
                    ts = set(g.term)
                    hit = go6.closure(ts & v) & ts - ROOTS
                    w_all = sum(ia.get(t, 0.0) for t in ts)
                    rec.append(len(hit) / len(ts))
                    wrec.append(sum(ia.get(t, 0.0) for t in hit) / w_all if w_all > 0 else np.nan)
                    n_zero += not hit
                R, wR = np.mean(rec), np.nanmean(wrec)
                rows.append({
                    "vocab": vname, "setting": s, "aspect": ASPECTS[a], "vocab size": len(v),
                    "GT terms in vocab": d.term.drop_duplicates().isin(v).mean(),
                    "GT annots in vocab": d.term.isin(v).mean(),
                    "IA mass in vocab": d.term.map(ia).fillna(0).where(d.term.isin(v), 0).sum() / d.term.map(ia).fillna(0).sum(),
                    "recall ceiling": R, "F ceiling": 2 * R / (1 + R),
                    "wrecall ceiling": wR, "wF ceiling": 2 * wR / (1 + wR),
                    "proteins with nothing reachable": n_zero / d.EntryID.nunique(),
                })
    return pd.DataFrame(rows)


def build_vocabs(go6):
    """Output spaces of the ProFuSE label spaces (training-split terms, mapped to CAFA6 ids)."""
    spec = {
        "profuse-cafa3 (full)": [BENCH / "cafa3/train_annotations.tsv", BENCH / "cafa3/val_annotations.tsv"],
        "profuse-cafa3-l-min10": [BENCH / "profuse-cafa3-l-min10/train_annotations.tsv"],
        "profuse-cafa3-l-min50": [BENCH / "profuse-cafa3-l-min50/train_annotations.tsv"],
        "profuse-cafa5 (full)": [BENCH / "profuse-cafa5/train_annotations.tsv", BENCH / "profuse-cafa5/val_annotations.tsv"],
        "profuse-cafa5-l-min10": [BENCH / "profuse-cafa5-l-min10_random_tv/train_annotations.tsv",
                                  BENCH / "profuse-cafa5-l-min10_random_tv/val_annotations.tsv"],
        "profuse-cafa5-l-min50": [BENCH / "profuse-cafa5-l-min50/train_annotations.tsv",
                                  BENCH / "profuse-cafa5-l-min50/val_annotations.tsv"],
    }
    vocabs, raw_sizes, ann = {}, [], {}
    for name, paths in spec.items():
        df = pd.concat([read_ann(p) for p in paths if p.exists()])
        ann[name] = df
        voc = {}
        for a in "FPC":
            terms = set(df[df.aspect == a].term)
            raw_sizes.append({"vocab": name, "aspect": ASPECTS[a], "terms": len(terms)})
            voc[a] = {go6.canon(t) for t in terms}
        vocabs[name] = voc
    return vocabs, pd.DataFrame(raw_sizes), ann


def protein_overlap(gt, ann):
    rows = []
    splits = {
        "profuse-cafa5 train": BENCH / "profuse-cafa5/train.txt",
        "profuse-cafa5 val": BENCH / "profuse-cafa5/val.txt",
        "profuse-cafa5 test": BENCH / "profuse-cafa5/test.txt",
        "profuse-cafa3 train": BENCH / "cafa3/train.txt",
        "profuse-cafa3 val": BENCH / "cafa3/val.txt",
        "profuse-cafa3 test": BENCH / "cafa3/test.txt",
    }
    ids = {k: set(pd.read_csv(p, dtype=str, usecols=["uid"]).uid) for k, p in splits.items() if p.exists()}
    for s in SETTINGS:
        for a in "FPC":
            prots = set(gt[s][gt[s].aspect == a].EntryID)
            row = {"setting": s, "aspect": ASPECTS[a], "proteins": len(prots)}
            for k, v in ids.items():
                row[k] = len(prots & v)
            rows.append(row)
    # annotation-level: CAFA6 GT pairs already present in ProFuSE training annotations
    leak = []
    for name in ["profuse-cafa5 (full)", "profuse-cafa3 (full)"]:
        pairs = set(zip(ann[name].EntryID, ann[name].term, ann[name].aspect))
        for s in SETTINGS:
            d = gt[s][~gt[s].term.isin(ROOTS)]
            hit = [p in pairs for p in zip(d.EntryID, d.term, d.aspect)]
            leak.append({"train annotations": name, "setting": s, "GT pairs": len(d),
                         "GT pairs already in train": int(np.sum(hit)),
                         "proteins affected": d[np.array(hit)].EntryID.nunique() if len(d) else 0})
    return pd.DataFrame(rows), pd.DataFrame(leak)


def pk_known_stats(gt, known):
    rows = []
    for a in "FPC":
        new = gt["PK"][gt["PK"].aspect == a]
        kn = known[(known.aspect == a) & known.EntryID.isin(new.EntryID)]
        n_new = new.groupby("EntryID").size()
        n_kn = kn.groupby("EntryID").size().reindex(n_new.index).fillna(0)
        rows.append({"aspect": ASPECTS[a], "PK proteins": len(n_new),
                     "known ann/prot median": n_kn.median(), "new ann/prot median": n_new.median(),
                     "new/known ratio median": (n_new / n_kn.replace(0, np.nan)).median(),
                     "proteins with 1 new term": float((n_new == 1).mean())})
    return pd.DataFrame(rows)


def propagation_artifacts(gt, known, go6, go_t1, ia, out):
    """GT gains that exist only because t1 was propagated with a newer GO graph.

    PK: a new term is an artifact when the t1 graph already implies it from the
    protein's t0-known terms in that aspect (the t0 graphs did not). NK/LK have no
    known terms, so we count GT terms that are leaves in the frozen graph but are
    implied by other GT terms under the t1 graph.
    """
    rows, art_terms, keep = [], Counter(), []
    kn = {k: set(g.term) for k, g in known.groupby(["EntryID", "aspect"])}
    for s in SETTINGS:
        for a in "FPC":
            d = gt[s][gt[s].aspect == a]
            n_art, w_art, w_all, lost = 0, 0.0, 0.0, 0
            for pid, g in d.groupby("EntryID"):
                ts = set(g.term)
                if s == "PK":
                    art = ts & go_t1.closure(kn.get((pid, a), set()))
                else:
                    leaves6 = ts - set().union(*(go6.ancestors(t) for t in ts)) - ROOTS
                    art = {t for t in leaves6 if any(t in go_t1.ancestors(u) for u in ts - {t})}
                n_art += len(art)
                w_art += sum(ia.get(t, 0.0) for t in art)
                w_all += sum(ia.get(t, 0.0) for t in ts)
                lost += not (ts - art - ROOTS)
                art_terms.update((s, ASPECTS[a], t) for t in art)
                if s == "PK":
                    keep += [(pid, t, a) for t in sorted(ts - art)]
            rows.append({"setting": s, "aspect": ASPECTS[a], "proteins": d.EntryID.nunique(),
                         "annotations": len(d), "artifact annotations": n_art,
                         "artifact share": n_art / max(len(d), 1), "artifact IA share": w_art / w_all if w_all else np.nan,
                         "proteins left with no real gain": lost})
    top = pd.DataFrame([(s, a, t, go6.name.get(t, ""), c, ia.get(t, np.nan)) for (s, a, t), c in art_terms.most_common(15)],
                       columns=["setting", "aspect", "term", "name", "proteins", "IA"])
    clean = pd.DataFrame(keep, columns=["EntryID", "term", "aspect"])
    clean.to_csv(out / "May2026_groundtruth_PK_no_t1_propagation_artifacts.tsv", sep="\t", index=False)
    return pd.DataFrame(rows), top, clean


def similarity_bins(gt, hits_path: Path, ref_ann: pd.DataFrame):
    """Max identity of each GT protein to same-aspect reference proteins (self hits excluded).

    hits: mmseqs easy-search GT.fasta ref.fasta hits.m8 tmp -s 7.5 --max-seqs 1000 -e 1e-3
          --format-output query,target,pident,evalue,bits,qcov,tcov
    """
    hits = pd.read_csv(hits_path, sep="\t", header=None, usecols=[0, 1, 2], names=["q", "t", "pident"])
    hits = hits[hits.q != hits.t]
    bins = [-1, 30, 40, 50, 70, 95, 101]
    labels = ["<30 (incl. no hit)", "30-40", "40-50", "50-70", "70-95", ">=95"]
    rows = []
    for a in "FPC":
        ref = set(ref_ann[ref_ann.aspect == a].EntryID)
        best = hits[hits.t.isin(ref)].groupby("q").pident.max()
        for s in SETTINGS:
            prots = gt[s][gt[s].aspect == a].EntryID.unique()
            ident = best.reindex(prots).fillna(0)
            vc = pd.cut(ident, bins=bins, labels=labels, right=False).value_counts().reindex(labels).fillna(0).astype(int)
            rows.append({"setting": s, "aspect": ASPECTS[a], "proteins": len(prots), "median max-id": ident.median(),
                         "no hit": int((ident == 0).sum()), **vc.to_dict()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "cafa6_analysis"))
    ap.add_argument("--hits", default=None, help="MMseqs2 m8 of GT proteins vs profuse-cafa5 train+val")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    go6 = Ontology(C6 / "go-basic.obo")
    olds = {"CAFA5": Ontology(BENCH / "profuse-cafa5/go-basic.obo"),
            "CAFA3": Ontology(BENCH / "cafa3/go.obo")}
    ia = pd.read_csv(C6 / "IA.tsv", sep="\t", header=None, index_col=0)[1]
    toi = set(pd.read_csv(C6 / "May2026_groundtruth_terms_of_interest.txt", header=None)[0])
    gt = {s: read_gt(C6 / f"May2026_groundtruth_{s}.tsv") for s in SETTINGS}
    known = read_gt(C6 / "May2026_groundtruth_PK_known.tsv")
    seqs = read_fasta_headers(C6 / "test_sequences.fasta")
    seqs.to_csv(out / "test_sequences_meta.tsv", sep="\t", index=False)

    sections = [f"# CAFA6 evaluation data analysis\n\nOntology: `{go6.version}`; "
                f"{len(go6.active):,} active terms; toi = {len(toi):,} terms; IA for {len(ia):,} terms; "
                f"{len(seqs):,} test sequences.\n"]

    overview, checks = gt_overview(gt, go6, ia, toi, seqs)
    memb, n_unique = protein_membership(gt)
    sections += ["## Ground truth overview\n", md(overview, ".2f"),
                 f"\nUnique GT proteins: {n_unique:,}\n", md(memb),
                 "\n## Sanity checks\n", md(checks)]

    pk = pk_known_stats(gt, known)
    sections += ["\n## PK: new vs already-known annotations (same aspect)\n", md(pk, ".2f")]

    go_t1 = Ontology(C6 / "go_releases" / "go-basic.2026-03-25.obo")
    art, art_top, clean_pk = propagation_artifacts(gt, known, go6, go_t1, ia, out)
    art.to_csv(out / "propagation_artifacts.csv", index=False)
    sections += [f"\n## Gains created by propagating t1 with GO {go_t1.version}\n",
                 "PK: new terms already implied by the protein's t0-known terms under the t1 graph. "
                 "NK/LK: frozen-graph leaves implied by other GT terms under the t1 graph.\n",
                 md(art), "\n", md(art_top, ".2f"),
                 f"\nArtifact-free PK GT: {len(clean_pk):,} annotations, {clean_pk.EntryID.nunique():,} proteins "
                 f"({', '.join(f'{ASPECTS[a]} {n:,}' for a, n in clean_pk.groupby('aspect').EntryID.nunique().items())}).\n"]

    gt_ids = pd.concat([gt[s][["EntryID"]].assign(setting=s) for s in SETTINGS]).drop_duplicates()
    lens = gt_ids.merge(seqs, on="EntryID").groupby("setting").length.describe(percentiles=[.5])
    sections += ["\n## Sequence length of GT proteins\n", md(lens.reset_index(), ".0f"),
                 f"\nAll test sequences: median {seqs.length.median():.0f}, max {seqs.length.max():,}; "
                 f"GT proteins > 1022 aa: {(gt_ids.drop_duplicates('EntryID').merge(seqs, on='EntryID').length > 1022).sum():,}\n"]

    sp = species_table(gt, seqs)
    sections += ["\n## Species (UniProt mnemonic)\n", md(sp)]

    tt = top_terms(gt, go6, ia)
    tt.to_csv(out / "top_specific_terms.csv", index=False)
    for s in SETTINGS:
        sections += [f"\n## Most frequent most-specific GT terms — {s}\n",
                     md(tt[tt.setting == s].drop(columns="setting"), ".2f")]

    drift = ontology_drift(go6, olds)
    sections += ["\n## Ontology drift into the CAFA6 graph\n", md(drift)]

    vocabs, vsizes, ann = build_vocabs(go6)
    cov = vocab_coverage(gt, go6, ia, vocabs)
    cov.to_csv(out / "vocab_coverage.csv", index=False)
    vs = vsizes.pivot(index="vocab", columns="aspect", values="terms").reset_index()
    sections += ["\n## ProFuSE label spaces vs CAFA6 GT (oracle ceilings)\n",
                 "Oracle predicts GT ∩ vocab at score 1; recall averaged over all GT proteins; "
                 "precision = 1 so F ceiling = 2R/(1+R). Roots excluded.\n",
                 md(vs), "\n", md(cov, ".3f")]

    ov, leak = protein_overlap(gt, ann)
    sections += ["\n## Protein overlap with ProFuSE splits\n", md(ov),
                 "\n## CAFA6 GT pairs already present in ProFuSE training annotations\n", md(leak)]

    if args.hits:
        sim = similarity_bins(gt, Path(args.hits), ann["profuse-cafa5 (full)"])
        sim.to_csv(out / "seqsim_to_profuse_cafa5.csv", index=False)
        sections += ["\n## Max sequence identity to profuse-cafa5 train+val (same aspect, self excluded)\n",
                     md(sim, ".1f")]

    for name, df in {"gt_overview": overview, "gt_checks": checks, "membership": memb, "pk_known": pk,
                     "species": sp, "ontology_drift": drift, "protein_overlap": ov, "gt_in_train": leak}.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "report.md").write_text("\n".join(sections) + "\n")
    print("\n".join(sections))


if __name__ == "__main__":
    main()
