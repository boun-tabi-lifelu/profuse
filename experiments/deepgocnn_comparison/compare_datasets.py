#!/usr/bin/env python
"""Compare the DeepGOPlus CAFA3 dataset (data-cafa.tar.gz) with a profuse CAFA3 release.

Reports protein/sequence overlap per split, label vocabularies per aspect, and
per-protein annotation agreement. To attribute annotation differences, the raw
CAFA3 leaf annotations shipped with DeepGOPlus are re-propagated under several
relation sets and compared with both datasets.

Usage:
    python compare_datasets.py --dgp-dir data/external/deepgoplus \
        --profuse-dir data/benchmarks/profuse-cafa3-l-min50 --out-json out.json
"""

import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import click as ck
import pandas as pd

ROOTS = {"MFO": "GO:0003674", "BPO": "GO:0008150", "CCO": "GO:0005575"}
NS2ASPECT = {"molecular_function": "MFO", "biological_process": "BPO",
             "cellular_component": "CCO"}
LETTER2ASPECT = {"F": "MFO", "P": "BPO", "C": "CCO"}


def load_obo(path):
    """Return {term: {"ns", "parents": {rel: set}}} with alt_ids mapped, obsoletes dropped."""
    terms, cur = {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "[Term]":
                cur = {"id": None, "ns": None, "alt": [], "obs": False, "parents": defaultdict(set)}
                terms_list = terms.setdefault("__list__", [])
                terms_list.append(cur)
                continue
            if line.startswith("[") and line.endswith("]"):
                cur = None
                continue
            if cur is None or ": " not in line:
                continue
            k, v = line.split(": ", 1)
            if k == "id":
                cur["id"] = v
            elif k == "alt_id":
                cur["alt"].append(v)
            elif k == "namespace":
                cur["ns"] = v
            elif k == "is_a":
                cur["parents"]["is_a"].add(v.split(" ! ")[0].split()[0])
            elif k == "relationship":
                rel, tgt = v.split()[:2]
                cur["parents"][rel].add(tgt)
            elif k == "is_obsolete" and v == "true":
                cur["obs"] = True
    ont, alt = {}, {}
    for t in terms["__list__"]:
        if t["obs"]:
            continue
        ont[t["id"]] = t
        for a in t["alt"]:
            alt[a] = t["id"]
    return ont, alt


class Propagator:
    def __init__(self, ont, alt, rels, same_namespace=False):
        self.ont, self.alt, self.rels = ont, alt, set(rels) if rels != "all" else None
        self.same_namespace = same_namespace
        self.cache = {}

    def canon(self, t):
        return t if t in self.ont else self.alt.get(t)

    def ancestors(self, t):
        t = self.canon(t)
        if t is None:
            return set()
        if t in self.cache:
            return self.cache[t]
        seen, q = set(), deque([t])
        while q:
            x = q.popleft()
            if x in seen or x not in self.ont:
                continue
            seen.add(x)
            for rel, ps in self.ont[x]["parents"].items():
                if self.rels is None or rel in self.rels:
                    q.extend(p for p in ps if not self.same_namespace
                             or (p in self.ont and self.ont[p]["ns"] == self.ont[x]["ns"]))
        self.cache[t] = seen
        return seen

    def propagate(self, leaves):
        out = set()
        for t in leaves:
            out |= self.ancestors(t)
        return out


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


def by_aspect(annots, ont):
    """{protein: set(terms)} -> {aspect: {protein: set(terms)}} (roots dropped, empty dropped)."""
    out = {a: {} for a in ROOTS}
    for p, ts in annots.items():
        for a in ROOTS:
            sub = {t for t in ts if t in ont and NS2ASPECT.get(ont[t]["ns"]) == a and t != ROOTS[a]}
            if sub:
                out[a][p] = sub
    return out


def set_agreement(a, b):
    """Per-protein comparison of two {protein: set} maps over their common proteins."""
    common = sorted(set(a) & set(b))
    eq = sub = sup = other = 0
    only_a = only_b = 0
    for p in common:
        x, y = a[p], b[p]
        if x == y:
            eq += 1
        elif x < y:
            sub += 1
        elif x > y:
            sup += 1
        else:
            other += 1
        only_a += len(x - y)
        only_b += len(y - x)
    return dict(n_a=len(a), n_b=len(b), n_common=len(common), n_only_a=len(set(a) - set(b)),
                n_only_b=len(set(b) - set(a)), identical=eq, a_subset_b=sub, a_superset_b=sup,
                differ=other, terms_only_in_a=only_a, terms_only_in_b=only_b,
                mean_terms_a=sum(len(a[p]) for p in common) / max(len(common), 1),
                mean_terms_b=sum(len(b[p]) for p in common) / max(len(common), 1))


def load_profuse_split(d, split):
    ann = pd.read_csv(d / f"{split}_annotations.tsv", sep="\t")
    annots = defaultdict(set)
    for p, t in zip(ann.EntryID.values, ann.term.values):
        annots[p].add(t)
    seq_file = d / f"{split}_sequences.fasta"
    seqs = read_fasta(seq_file) if seq_file.exists() else {}
    ids_file = d / f"{split}.txt"
    ids = [x.strip() for x in open(ids_file) if x.strip()] if ids_file.exists() else []
    return dict(annots, **{}), seqs, ids, ann


@ck.command()
@ck.option("--dgp-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--profuse-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--min-count", default=50)
@ck.option("--out-json", required=True, type=ck.Path(path_type=Path))
def main(dgp_dir, profuse_dir, min_count, out_json):
    ont, alt = load_obo(dgp_dir / "go.obo")
    prop_all = Propagator(ont, alt, "all")
    prop_ip = Propagator(ont, alt, ["is_a", "part_of"])
    prop_i = Propagator(ont, alt, ["is_a"])
    res = {}

    # ---- DeepGOPlus
    dtr = pd.read_pickle(dgp_dir / "train_data.pkl")
    dte = pd.read_pickle(dgp_dir / "test_data.pkl")
    dterms = list(pd.read_pickle(dgp_dir / "terms.pkl")["terms"].values)
    d_train = {p: set(a) for p, a in zip(dtr.proteins, dtr.annotations)}
    d_test = {p: set(a) for p, a in zip(dte.proteins, dte.annotations)}
    d_train_seq = dict(zip(dtr.proteins, dtr.sequences))
    d_test_seq = dict(zip(dte.proteins, dte.sequences))

    # raw leaves
    raw_train = defaultdict(set)
    for line in open(dgp_dir / "CAFA3_training_data" / "uniprot_sprot_exp.txt"):
        p, t, _ = line.rstrip("\n").split("\t")
        raw_train[p].add(t)
    raw_test = defaultdict(set)
    for line in open(dgp_dir / "benchmark20171115" / "groundtruth" / "leafonly_all.txt"):
        p, t = line.split()[:2]
        raw_test[p].add(t)

    # ---- profuse
    p_train, p_train_seq, p_train_ids, p_train_df = load_profuse_split(profuse_dir, "train")
    p_test, p_test_seq, p_test_ids, p_test_df = load_profuse_split(profuse_dir, "test")
    val_path = profuse_dir / "val_annotations.tsv"
    if val_path.exists() and val_path.stat().st_size > 30:
        p_val, p_val_seq, _, _ = load_profuse_split(profuse_dir, "val")
        p_train = {**p_train, **p_val}
        p_train_seq = {**p_train_seq, **p_val_seq}

    def vocab_by_aspect(terms):
        out = Counter()
        for t in terms:
            c = prop_all.canon(t)
            out[NS2ASPECT.get(ont[c]["ns"], "other") if c else "unknown"] += 1
        return dict(out)

    # ---- proteins and sequences
    def seq_cmp(a, b):
        common = set(a) & set(b)
        same = sum(a[p] == b[p] for p in common)
        return dict(n_a=len(a), n_b=len(b), common_ids=len(common), identical_seqs=same,
                    only_a=len(set(a) - set(b)), only_b=len(set(b) - set(a)))

    res["proteins"] = {
        "train (dgp vs profuse train+val)": seq_cmp(d_train_seq, p_train_seq),
        "test (dgp vs profuse)": seq_cmp(d_test_seq, p_test_seq),
        "dgp train with annotation in raw file": sum(p in raw_train for p in d_train),
        "profuse train-only-ids sample": sorted(set(p_train_seq) - set(d_train_seq))[:10],
        "dgp train-only-ids sample": sorted(set(d_train_seq) - set(p_train_seq))[:10],
    }
    lens = pd.Series([len(s) for s in d_train_seq.values()])
    res["sequence_length"] = {"dgp_train_gt2000": int((lens > 2000).sum()),
                              "dgp_test_gt2000": int(sum(len(s) > 2000 for s in d_test_seq.values())),
                              "dgp_train_median": float(lens.median())}

    # ---- vocabularies
    p_train_terms = set(p_train_df.term)
    p_vocab_aspect = {a: set(p_train_df.term[p_train_df.aspect == a]) for a in ROOTS}
    res["vocab"] = {
        "dgp_terms_total": len(dterms),
        "dgp_terms_by_aspect": vocab_by_aspect(dterms),
        "profuse_train_terms_total": len(p_train_terms),
        "profuse_train_terms_by_aspect_col": {a: len(v) for a, v in p_vocab_aspect.items()},
        "overlap": len(set(dterms) & p_train_terms),
        "dgp_only": len(set(dterms) - p_train_terms),
        "profuse_only": len(p_train_terms - set(dterms)),
        "dgp_roots_in_vocab": [r for r in ROOTS.values() if r in set(dterms)],
        "profuse_roots_in_vocab": [r for r in ROOTS.values() if r in p_train_terms],
    }
    # Re-derive DGP-style vocabulary (>= min_count over all-relation propagation) from
    # profuse and raw leaves, and profuse-style (per-aspect is_a+part_of) from raw leaves.
    for name, prop in [("all_rels", prop_all), ("is_a+part_of", prop_ip), ("is_a", prop_i)]:
        cnt = Counter()
        for p, leaves in raw_train.items():
            if p in d_train_seq:
                cnt.update(prop.propagate(leaves))
        kept = {t for t, n in cnt.items() if n >= min_count}
        res["vocab"][f"raw_train_{name}_ge{min_count}"] = dict(
            total=len(kept), by_aspect=vocab_by_aspect(kept),
            eq_dgp=kept == set(dterms),
            overlap_profuse=len(kept & p_train_terms),
            eq_profuse_minus_roots=(kept - set(ROOTS.values())) == (p_train_terms - set(ROOTS.values())))

    # ---- annotation agreement per aspect
    res["annotations"] = {}
    views = {
        "dgp_train": by_aspect(d_train, ont), "dgp_test": by_aspect(d_test, ont),
        "profuse_train": by_aspect(p_train, ont), "profuse_test": by_aspect(p_test, ont),
    }
    for name, prop in [("all_rels", prop_all), ("is_a+part_of", prop_ip), ("is_a", prop_i)]:
        views[f"raw_train_{name}"] = by_aspect({p: prop.propagate(l) for p, l in raw_train.items()
                                               if p in d_train_seq}, ont)
        views[f"raw_test_{name}"] = by_aspect({p: prop.propagate(l) for p, l in raw_test.items()}, ont)
    # per-aspect raw test built from per-aspect leaf files (as CAFA does)
    raw_test_aspect = {a: defaultdict(set) for a in ROOTS}
    for a in ROOTS:
        for line in open(dgp_dir / "benchmark20171115" / "groundtruth" / f"leafonly_{a}.txt"):
            p, t = line.split()[:2]
            raw_test_aspect[a][p].add(t)
    for name, prop in [("all_rels", prop_all), ("is_a+part_of", prop_ip)]:
        v = {}
        for a in ROOTS:
            v[a] = by_aspect({p: prop.propagate(l) for p, l in raw_test_aspect[a].items()}, ont)[a]
        views[f"raw_test_peraspectfile_{name}"] = v

    pairs = [
        ("dgp_train", "profuse_train"), ("dgp_test", "profuse_test"),
        ("dgp_train", "raw_train_all_rels"), ("dgp_test", "raw_test_all_rels"),
        ("profuse_train", "raw_train_is_a+part_of"), ("profuse_test", "raw_test_is_a+part_of"),
        ("profuse_train", "raw_train_is_a"), ("profuse_test", "raw_test_is_a"),
        ("profuse_test", "raw_test_peraspectfile_is_a+part_of"),
        ("dgp_test", "raw_test_peraspectfile_all_rels"),
    ]
    for a in ROOTS:
        res["annotations"][a] = {
            "n_proteins": {k: len(v[a]) for k, v in views.items()},
            "mean_terms": {k: round(sum(map(len, v[a].values())) / max(len(v[a]), 1), 2)
                           for k, v in views.items()},
            "pairs": {f"{x} vs {y}": set_agreement(views[x][a], views[y][a]) for x, y in pairs},
        }
        # vocabulary coverage of test GT
        te = views["profuse_test"][a]
        te_terms = set().union(*te.values()) if te else set()
        res["annotations"][a]["profuse_test_terms_in_train_vocab"] = (
            f"{len(te_terms & p_vocab_aspect[a])}/{len(te_terms)}")
        dte_a = views["dgp_test"][a]
        dte_terms = set().union(*dte_a.values()) if dte_a else set()
        res["annotations"][a]["dgp_test_terms_in_dgp_vocab"] = (
            f"{len(dte_terms & set(dterms))}/{len(dte_terms)}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
