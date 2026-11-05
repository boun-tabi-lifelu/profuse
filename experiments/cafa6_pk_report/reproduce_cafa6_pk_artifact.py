#!/usr/bin/env python3
"""Reproduce the CAFA6 (May 2026) Partial-Knowledge propagation-artifact analysis.

Standard library only (Python >= 3.8). Downloads the public inputs, then writes
TSV tables and a summary to <work>/results/:

    python reproduce_cafa6_pk_artifact.py --work cafa6_pk_repro
    python reproduce_cafa6_pk_artifact.py --work cafa6_pk_repro --cafaeval cafaeval   # also score

--cafaeval must point to the CAFA-evaluator-PK build (supports -known / -toi):
    pip install git+https://github.com/anphan0828/CAFA-evaluator-PK.git@e386b08

Inputs (~230 MB):
  * CAFA6 Kaggle Evaluation Data, figshare 32861969 (GT, known, toi, IA, frozen go-basic.obo)
  * go-basic.obo releases from release.geneontology.org
  * goa_human.gaf.234.gz (2026-04-30) from the EBI GOA archive
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

FIGSHARE = {  # name: (file id, md5)
    "go-basic.obo": (66194237, "54799f704d1dd94882f4ac18ff3cdb7c"),
    "IA.tsv": (66194243, "368d7288f0d99dfe6aee594a7bc9d9a6"),
    "May2026_groundtruth_terms_of_interest.txt": (66194246, "84ff532f40e85e719f30af68caa89763"),
    "May2026_groundtruth_PK_known.tsv": (66194240, "96deb2067c580e13420c045a6ea1439f"),
    "May2026_groundtruth_PK.tsv": (66194252, "10afc938b08dd62f6b759ec3ccc01c4d"),
    "May2026_groundtruth_NK.tsv": (66194255, "8bb4e48c6afcb457bfece13a5b5f9d88"),
    "May2026_groundtruth_LK.tsv": (66194258, "a8acf3765083760fdd5d6681cd60dd15"),
}
FROZEN = "2025-06-01"
T1_GRAPH = "2026-03-25"  # last GO release before GOA 2026-04-30 (t1)
GO_RELEASES = ["2025-10-10", "2026-01-23", "2026-03-25", "2026-05-19", "2026-06-19", "2026-08-05"]
GOA_HUMAN = ("goa_human.gaf.234.gz", "https://ftp.ebi.ac.uk/pub/databases/GO/goa/old/HUMAN/goa_human.gaf.234.gz")
EXP_CODES = {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP", "TAS", "IC"}
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}
ASPECT = {"F": "MFO", "P": "BPO", "C": "CCO"}
NAMESPACE = {"molecular_function": "F", "biological_process": "P", "cellular_component": "C"}
WATCH = ["GO:0010496", "GO:0005576", "GO:0140104", "GO:0140522"]


# ----------------------------------------------------------------------------- download
def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"  downloading {url}", file=sys.stderr)
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})  # figshare rejects urllib's default UA
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as out:
            shutil.copyfileobj(r, out)
        tmp.rename(dest)
    return dest


def download_all(data: Path) -> dict:
    data.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (fid, digest) in FIGSHARE.items():
        p = fetch(f"https://ndownloader.figshare.com/files/{fid}", data / name)
        if md5(p) != digest:
            sys.exit(f"MD5 mismatch for {p}")
        files[name] = p
    for v in GO_RELEASES:
        files[v] = fetch(f"https://release.geneontology.org/{v}/ontology/go-basic.obo", data / f"go-basic.{v}.obo")
    files[FROZEN] = files["go-basic.obo"]
    files["goa_human"] = fetch(GOA_HUMAN[1], data / GOA_HUMAN[0])
    return files


# ----------------------------------------------------------------------------- ontology
class Ontology:
    """is_a + part_of within one namespace (as CAFA-evaluator)."""

    def __init__(self, path: Path):
        self.version, self.name, self.ns = None, {}, {}
        self.parents, self.obsolete = defaultdict(set), set()
        term = None
        with open(path) as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if line.startswith("data-version:"):
                    self.version = line.split(":", 1)[1].strip()
                if line.startswith("["):
                    self._add(term)
                    term = {"is_a": [], "part_of": []} if line == "[Term]" else None
                    continue
                if term is None or ": " not in line:
                    continue
                key, val = line.split(": ", 1)
                if key == "is_a":
                    term["is_a"].append(val.split()[0])
                elif key == "relationship" and val.startswith("part_of "):
                    term["part_of"].append(val.split()[1])
                elif key in ("id", "name", "namespace", "is_obsolete"):
                    term[key] = val
        self._add(term)
        for t in list(self.parents):
            self.parents[t] = {p for p in self.parents[t] if self.ns.get(p) == self.ns.get(t)}
        self.active = set(self.ns) - self.obsolete
        self._anc = {}

    def _add(self, term):
        if not term or "id" not in term:
            return
        tid = term["id"]
        self.name[tid] = term.get("name", "")
        self.ns[tid] = NAMESPACE.get(term.get("namespace"), "?")
        if term.get("is_obsolete") == "true":
            self.obsolete.add(tid)
        else:
            self.parents[tid] |= set(term["is_a"]) | set(term["part_of"])

    def ancestors(self, t):
        if t not in self._anc:
            out, stack = set(), [t]
            while stack:
                for p in self.parents.get(stack.pop(), ()):
                    if p not in out:
                        out.add(p)
                        stack.append(p)
            self._anc[t] = frozenset(out)
        return self._anc[t]

    def closure(self, terms):
        out = set(terms)
        for t in terms:
            out |= self.ancestors(t)
        return out

    def n_descendants(self, t):
        return sum(t in self.ancestors(u) for u in self.active)


# ----------------------------------------------------------------------------- io
def read_terms(path: Path):
    """EntryID/term/aspect TSV -> {(EntryID, aspect): set(terms)}."""
    out = defaultdict(set)
    with open(path) as fh:
        rd = csv.reader(fh, delimiter="\t")
        next(rd)
        for pid, term, asp in rd:
            out[(pid, asp)].add(term)
    return out


def write_tsv(path: Path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def md_table(header, rows):
    fmt = lambda v: f"{v:,.3f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else str(v))
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows])


# ----------------------------------------------------------------------------- analyses
def graph_versions(graphs, frozen):
    header = ["release", "data-version", "active terms", "new vs frozen", "obsoleted vs frozen",
              "shared terms w/ changed ancestors", "ancestor links gained"] + [f"desc({t})" for t in WATCH]
    rows = []
    for v, g in graphs.items():
        shared = frozen.active & g.active
        changed = gained = 0
        for t in shared:
            a_new, a_old = g.ancestors(t) & shared, frozen.ancestors(t) & shared
            if a_new != a_old:
                changed += 1
                gained += len(a_new - a_old)
        rows.append([v, g.version, len(g.active), len(g.active - frozen.active), len(frozen.active - g.active),
                     changed, gained] + [g.n_descendants(t) for t in WATCH])
    return header, rows


def closure_test(graphs, sets, toi, frozen):
    """Missing ancestors (within toi) of each annotation set under each graph, and
    whether the distributed toi equals frozen ∩ release (how classify_ground_truth builds it)."""
    header = ["release", "|toi △ (frozen ∩ release)|"] + [f"{k}: missing ancestors / protein-aspects" for k in sets]
    rows = []
    for v, g in graphs.items():
        row = [v, len(toi ^ (frozen.active & g.active))]
        for k, ann in sets.items():
            miss = pa = 0
            for ts in ann.values():
                m = (g.closure(ts) & toi) - ts
                miss += len(m)
                pa += bool(m)
            row.append(f"{miss:,} / {pa:,} of {len(ann):,}")
        rows.append(row)
    return header, rows


def artifacts(gt, known, frozen, t1, ia):
    """PK: new terms implied by the t0-known terms under the t1 graph.
    NK/LK: frozen-graph leaves (non-root) implied by other GT terms under the t1 graph."""
    rows, top, clean = [], Counter(), []
    for setting, ann in gt.items():
        for a in "FPC":
            n_prot = n_ann = n_art = lost = 0
            w_art = w_all = 0.0
            for (pid, asp), ts in ann.items():
                if asp != a:
                    continue
                if setting == "PK":
                    art = ts & t1.closure(known.get((pid, a), set()))
                    clean += [(pid, t, a) for t in sorted(ts - art)]
                else:
                    anc = set().union(*(frozen.ancestors(t) for t in ts))
                    art = {t for t in ts - anc - ROOTS if any(t in t1.ancestors(u) for u in ts - {t})}
                n_prot += 1
                n_ann += len(ts)
                n_art += len(art)
                w_art += sum(ia.get(t, 0.0) for t in art)
                w_all += sum(ia.get(t, 0.0) for t in ts)
                lost += not (ts - art - ROOTS)
                top.update((setting, ASPECT[a], t) for t in art)
            rows.append([setting, ASPECT[a], n_prot, n_ann, n_art, n_art / max(n_ann, 1),
                         w_art / w_all if w_all else 0.0, lost])
    header = ["setting", "aspect", "proteins", "annotations", "artifact annotations", "artifact share",
              "artifact IA share", "proteins with only artifact terms"]
    return header, rows, top, clean


def new_edges(frozen, t1, targets):
    """Direct child->parent edges present in the t1 graph but not in the frozen graph."""
    rows = []
    for child in sorted(t1.active):
        for p in sorted(t1.parents.get(child, ()) - frozen.parents.get(child, set())):
            if p in targets:
                rows.append([p, t1.name.get(p, ""), child, t1.name.get(child, ""), child in frozen.active])
    return ["parent", "parent name", "child", "child name", "child exists in frozen graph"], rows


def human_goa_check(goa_path, gt_pk, frozen, t1):
    """Were the GO:0010496 gains curated? Look at the t1-era human GOA file."""
    gainers = {pid for (pid, a), ts in gt_pk.items() if a == "P" and "GO:0010496" in ts}
    direct, exp_bp, human = [], defaultdict(set), set()
    with gzip.open(goa_path, "rt") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            f = line.rstrip("\n").split("\t")
            if f[4] == "GO:0010496":
                direct.append([f[1], f[3], f[4], f[6], f[5], f[14], f[13]])
            if f[1] in gainers:
                human.add(f[1])
                if f[8] == "P" and f[6] in EXP_CODES and "NOT" not in f[3]:
                    exp_bp[f[1]].add(f[4])
    via_t1 = sum(any("GO:0010496" in t1.ancestors(t) for t in exp_bp[p]) for p in human)
    via_frozen = sum(any("GO:0010496" in frozen.ancestors(t) or t == "GO:0010496" for t in exp_bp[p]) for p in human)
    top = Counter(t for p in human for t in exp_bp[p] if "GO:0010496" in t1.ancestors(t)).most_common(10)
    summary = {"PK BPO proteins gaining GO:0010496": len(gainers),
               "of which human (in goa_human 234)": len(human),
               "human gainers with a direct GO:0010496 annotation": len({r[0] for r in direct} & human),
               "human gainers whose exp BP terms imply GO:0010496 under GO 2026-03-25": via_t1,
               "human gainers whose exp BP terms imply GO:0010496 under frozen GO 2025-06-01": via_frozen,
               "all direct GO:0010496 rows in goa_human 234": len(direct)}
    return summary, direct, [[t, t1.name.get(t, ""), c] for t, c in top]


def fmax_score1(gt_map, pred_map, known, frozen, toi, ia, a):
    """CAFA-norm Fmax / weighted Fmax of a score-1 predictor, predictions propagated with the
    frozen graph and known terms excluded per protein (matches CAFA-evaluator-PK -known)."""
    w = lambda s: sum(ia.get(t, 0.0) for t in s)
    rec, wrec, prec, wprec = [], [], [], []
    for (pid, asp), g in gt_map.items():
        if asp != a or not g - ROOTS:
            continue
        g = g - ROOTS
        k = known.get((pid, a), set())
        pr = (frozen.closure(pred_map.get((pid, a), set())) & toi) - k - ROOTS
        tp = pr & g
        rec.append(len(tp) / len(g))
        wrec.append(w(tp) / w(g) if w(g) else 0.0)
        if pr:
            prec.append(len(tp) / len(pr))
            wprec.append(w(tp) / w(pr) if w(pr) else 0.0)
    f = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    mean = lambda x: sum(x) / len(x) if x else 0.0
    return f(mean(prec), mean(rec)), f(mean(wprec), mean(wrec))


def counterfactual(graphs, known, clean, frozen, ia, releases):
    """Estimate the PK GT had t1 been propagated with another release.

    Genuine gains = official PK minus the GO 2026-03-25 artifacts. Spurious gains under release G =
    terms G implies from the t0-known set (re-propagated with the frozen graph, within
    toi_G = frozen ∩ G). Only protein-aspects present in PK_known can be evaluated, so for releases
    whose edits differ from 2026-03-25 the spurious counts are lower bounds.
    """
    w = lambda s: sum(ia.get(t, 0.0) for t in s)
    rows, tops = [], []
    for v in releases:
        g = graphs[v]
        toi = frozen.active & g.active
        spur = {}
        for key, k in known.items():
            k = k & toi
            s = (frozen.closure(g.closure(k) & toi) & toi) - k - ROOTS
            if s:
                spur[key] = s
        est = {}
        for key in set(spur) | set(clean):
            u = (clean.get(key, set()) & toi) | spur.get(key, set())
            if u - ROOTS:
                est[key] = u
        for a in "FPC":
            keys = [k for k in est if k[1] == a]
            only = sum(1 for k in keys if not (clean.get(k, set()) & toi) - ROOTS)
            extra = {k: spur.get(k, set()) - clean.get(k, set()) for k in keys}
            f, wf = fmax_score1(est, spur, known, frozen, toi, ia, a)
            rows.append([v, ASPECT[a], len(keys), only, only / max(len(keys), 1),
                         sum(len(x) for x in extra.values()) / max(sum(len(est[k]) for k in keys), 1),
                         sum(w(x) for x in extra.values()) / max(sum(w(est[k]) for k in keys), 1e-9), f, wf])
        for t, c in Counter(t for s in spur.values() for t in s).most_common(6):
            tops.append([v, ASPECT[frozen.ns[t]], t, frozen.name.get(t, ""), c, round(ia.get(t, 0.0), 2)])
    header = ["t1 graph", "aspect", "est. PK proteins", "spurious-only proteins", "spurious-only share",
              "spurious annotation share", "spurious IA share", "no-biology Fmax", "no-biology wFmax"]
    return header, rows, tops


def run_cafaeval(exe, files, pred_dir, gts, out, threads, threshold_step=0.001):
    rows = []
    for label, gt_path in gts.items():
        res = out / f"cafaeval_{label}"
        cmd = [exe, str(files["go-basic.obo"]), str(pred_dir), str(gt_path), "-ia", str(files["IA.tsv"]),
               "-known", str(files["May2026_groundtruth_PK_known.tsv"]), "-no_orphans", "-norm", "cafa",
               "-prop", "fill", "-toi", str(files["May2026_groundtruth_terms_of_interest.txt"]),
               "-max_terms", "500", "-th_step", str(threshold_step), "-threads", str(threads), "-out_dir", str(res)]
        print("  " + " ".join(cmd), file=sys.stderr)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        best = {k: list(csv.DictReader(open(res / f"evaluation_best_{k}.tsv"), delimiter="\t")) for k in ("f", "f_w")}
        for r, rw in zip(best["f"], best["f_w"]):
            rows.append([label, r["ns"], int(float(r["n"])), float(r["f"]), float(r["pr"]), float(r["rc"]),
                         float(rw["f_w"]), float(rw["pr_w"]), float(rw["rc_w"])])
    return ["GT", "namespace", "n predicted", "Fmax", "precision", "recall", "wFmax", "wprecision", "wrecall"], rows


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="cafa6_pk_repro", type=Path)
    ap.add_argument("--cafaeval", default=None, help="CAFA-evaluator-PK executable (optional)")
    ap.add_argument("--threads", default=8, type=int, help="threads for cafaeval")
    args = ap.parse_args()
    data, out = args.work / "data", args.work / "results"
    out.mkdir(parents=True, exist_ok=True)

    print("[1/7] downloading inputs", file=sys.stderr)
    files = download_all(data)
    graphs = {v: Ontology(files[v]) for v in [FROZEN] + GO_RELEASES}
    frozen, t1 = graphs[FROZEN], graphs[T1_GRAPH]
    toi = set(open(files["May2026_groundtruth_terms_of_interest.txt"]).read().split())
    ia = {}
    for line in open(files["IA.tsv"]):
        t, v = line.split()
        ia[t] = float(v)
    gt = {s: read_terms(files[f"May2026_groundtruth_{s}.tsv"]) for s in ("NK", "LK", "PK")}
    known = read_terms(files["May2026_groundtruth_PK_known.tsv"])
    md = [f"# CAFA6 PK propagation-artifact reproduction\n\nFrozen graph: `{frozen.version}`; t1 graph tested: "
          f"`{t1.version}`; toi: {len(toi):,} terms.\n"]

    print("[2/7] comparing GO releases with the frozen graph", file=sys.stderr)
    h, r = graph_versions(graphs, frozen)
    write_tsv(out / "graph_versions.tsv", h, r)
    md += ["## GO releases vs the frozen CAFA6 graph\n", md_table(h, r)]

    print("[3/7] closure test: which graph were the GT / known sets propagated with?", file=sys.stderr)
    h, r = closure_test(graphs, {"NK GT": gt["NK"], "LK GT": gt["LK"], "PK known (t0)": known}, toi, frozen)
    write_tsv(out / "closure_test.tsv", h, r)
    md += ["\n## Closure test (missing ancestors within toi; 0 = set is closed under that graph)\n", md_table(h, r)]

    print("[4/7] quantifying gains implied by the t1 graph", file=sys.stderr)
    h, r, top, clean = artifacts(gt, known, frozen, t1, ia)
    write_tsv(out / "artifacts_by_setting_aspect.tsv", h, r)
    top_rows = [[s, a, t, frozen.name.get(t, ""), c, round(ia.get(t, 0.0), 2)] for (s, a, t), c in top.most_common(20)]
    write_tsv(out / "artifact_top_terms.tsv", ["setting", "aspect", "term", "name", "proteins", "IA"], top_rows)
    write_tsv(out / "May2026_groundtruth_PK_no_t1_propagation_artifacts.tsv", ["EntryID", "term", "aspect"], clean)
    n_pk = len({p for p, _ in gt["PK"]})
    n_clean = len({p for p, _, _ in clean})
    md += [f"\n## Gains implied by GO {T1_GRAPH}\n", md_table(h, r), "\n", md_table(
        ["setting", "aspect", "term", "name", "proteins", "IA"], top_rows),
        f"\nPK proteins: {n_pk:,} official, {n_clean:,} after removing artifact terms.\n"]

    print("[5/7] listing the new GO edges behind the top artifact terms", file=sys.stderr)
    targets = {t for (_, _, t), _ in top.most_common(10)}
    h, r = new_edges(frozen, t1, targets)
    write_tsv(out / "new_edges_under_top_artifact_terms.tsv", h, r)
    per_parent = Counter(x[0] for x in r)
    md += ["\n## New direct edges (frozen -> t1) under the top artifact terms\n",
           md_table(["parent", "name", "new direct children"], [[p, t1.name[p], c] for p, c in per_parent.most_common()])]

    print("[6/7] checking t1-era human GOA for curated GO:0010496 annotations", file=sys.stderr)
    summary, direct, top_bp = human_goa_check(files["goa_human"], gt["PK"], frozen, t1)
    write_tsv(out / "goa_human_234_direct_GO0010496.tsv",
              ["protein", "qualifier", "term", "evidence", "reference", "assigned_by", "date"], direct)
    md += ["\n## Human GOA 2026-04-30 (goa_human.gaf.234)\n", md_table(["check", "value"], list(summary.items())),
           "\nMost common experimental BP terms of human gainers that imply GO:0010496 only under GO 2026-03-25:\n",
           md_table(["term", "name", "proteins"], top_bp)]

    print("[7/7] writing the re-propagation predictor", file=sys.stderr)
    pred_dir = out / "predictions"
    pred_dir.mkdir(exist_ok=True)
    n_pred = 0
    with open(pred_dir / "repropagate_t0_known_with_t1_graph.tsv", "w") as fh:
        for (pid, a), ts in sorted(known.items()):
            for t in sorted((t1.closure(ts) & toi) - ts):
                fh.write(f"{pid}\t{t}\t1.0\n")
                n_pred += 1
    md += [f"\n## Re-propagation predictor\n\n{n_pred:,} predictions: each PK protein's t0-known terms re-propagated "
           f"with GO {T1_GRAPH}, minus the known terms, score 1.0. No sequence or biological information is used.\n"]
    if args.cafaeval:
        h, r = run_cafaeval(args.cafaeval, files, pred_dir, {
            "official_PK": files["May2026_groundtruth_PK.tsv"],
            "PK_without_artifacts": out / "May2026_groundtruth_PK_no_t1_propagation_artifacts.tsv"}, out, args.threads)
        write_tsv(out / "cafaeval_repropagation_predictor.tsv", h, r)
        md += [md_table(h, r)]
    else:
        md += ["(run with --cafaeval to score it with the official PK command)"]
    pred = {key: (t1.closure(ts) & toi) - ts for key, ts in known.items()}
    check = [[ASPECT[a], *[round(x, 3) for x in fmax_score1(gt["PK"], pred, known, frozen, toi, ia, a)]] for a in "PCF"]
    md += ["\nSame predictor scored in-script on the official PK GT (cross-check of the formula used below):\n",
           md_table(["aspect", "Fmax", "wFmax"], check)]

    print("[+] counterfactual: other GO releases as the t1 graph", file=sys.stderr)
    clean_map = defaultdict(set)
    for pid, t, a in clean:
        clean_map[(pid, a)].add(t)
    h, r, tops = counterfactual(graphs, known, clean_map, frozen, ia,
                                ["2026-01-23", "2026-03-25", "2026-05-19", "2026-06-19", "2026-08-05"])
    write_tsv(out / "counterfactual_t1_graph.tsv", h, r)
    write_tsv(out / "counterfactual_top_spurious_terms.tsv", ["t1 graph", "aspect", "term", "name", "proteins", "IA"], tops)
    md += ["\n## Counterfactual: other GO releases as the t1 graph (lower bounds; PK_known proteins only)\n",
           md_table(h, r), "\n", md_table(["t1 graph", "aspect", "term", "name", "proteins", "IA"], tops)]

    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
