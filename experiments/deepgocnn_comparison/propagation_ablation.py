#!/usr/bin/env python
"""How much does DeepGOPlus's all-relationship propagation change the CAFA3 test set?

Starting from the raw CAFA3 leaf annotations (benchmark20171115/groundtruth/
leafonly_all.txt), propagate with CAFA/profuse rules (is_a + part_of within the
namespace) and then add relation types one at a time until reaching DeepGOPlus's
``Ontology(with_rels=True)`` closure. Reports, per aspect, the number of
proteins with ground truth, how many of those are not in CAFA3's official
per-aspect benchmark (leafonly_<ASPECT>.txt), and the number of (protein, term)
pairs. Also lists example proteins whose labels change.
"""

import json
from collections import defaultdict
from pathlib import Path

import click as ck

from compare_datasets import ROOTS, Propagator, by_aspect, load_obo

REG = ["regulates", "positively_regulates", "negatively_regulates"]
STEPS = [
    ("is_a+part_of, within namespace (CAFA / profuse)", ["is_a", "part_of"], True),
    ("+ part_of across namespaces", ["is_a", "part_of"], False),
    ("+ regulates family", ["is_a", "part_of"] + REG, False),
    ("+ has_part", ["is_a", "part_of", "has_part"] + REG, False),
    ("+ occurs_in", ["is_a", "part_of", "has_part", "occurs_in"] + REG, False),
    ("+ happens_during, ends_during (= DeepGOPlus)", "all", False),
]
EXAMPLES = ["T100900000026", "T100900005054", "T100900005305"]


def term_names(obo):
    names, cur = {}, None
    for line in open(obo):
        if line.startswith("id: "):
            cur = line[4:].strip()
        elif line.startswith("name: ") and cur:
            names[cur] = line[6:].strip()
    return names


@ck.command()
@ck.option("--dgp-dir", required=True, type=ck.Path(path_type=Path))
@ck.option("--out-json", required=True, type=ck.Path(path_type=Path))
def main(dgp_dir, out_json):
    ont, alt = load_obo(dgp_dir / "go.obo")
    names = term_names(dgp_dir / "go.obo")
    gt_dir = dgp_dir / "benchmark20171115" / "groundtruth"
    raw = defaultdict(set)
    for line in open(gt_dir / "leafonly_all.txt"):
        p, t = line.split()[:2]
        raw[p].add(t)
    official = {a: {line.split()[0] for line in open(gt_dir / f"leafonly_{a}.txt")} for a in ROOTS}

    res = {"steps": [], "examples": {}}
    print(f"{'propagation':48s} | " + " | ".join(f"{a} proteins (not in benchmark) pairs" for a in ROOTS))
    views = {}
    for name, rels, same_ns in STEPS:
        prop = Propagator(ont, alt, rels, same_namespace=same_ns)
        v = by_aspect({p: prop.propagate(ls) for p, ls in raw.items()}, ont)
        views[name] = v
        row = {"step": name}
        for a in ROOTS:
            row[a] = dict(proteins=len(v[a]), not_in_official_benchmark=len(set(v[a]) - official[a]),
                          pairs=sum(map(len, v[a].values())))
        res["steps"].append(row)
        print(f"{name:48s} | " + " | ".join(
            f"{row[a]['proteins']:5d} ({row[a]['not_in_official_benchmark']:3d}) {row[a]['pairs']:6d}"
            for a in ROOTS))
    base, full = views[STEPS[0][0]], views[STEPS[-1][0]]
    for p in EXAMPLES:
        ex = {"leaf_annotations": {t: names.get(t, "") for t in sorted(raw[p])}}
        for a in ROOTS:
            extra = sorted(full[a].get(p, set()) - base[a].get(p, set()))
            if extra:
                ex[f"added_{a}"] = {t: names.get(t, "") for t in extra[:8]}
                ex[f"n_added_{a}"] = len(extra)
        res["examples"][p] = ex
    res["official_benchmark_proteins"] = {a: len(v) for a, v in official.items()}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["examples"], indent=1))


if __name__ == "__main__":
    main()
