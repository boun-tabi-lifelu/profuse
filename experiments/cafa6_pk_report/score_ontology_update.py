#!/usr/bin/env python3
"""Score frozen PK-known annotations re-propagated with a specified GO release.

Example:
 python score_ontology_update.py --cafaeval /path/to/cafaeval
Uses the distributed known set (already propagated), not raw direct annotations.
Evaluates against the actual distributed and cleaned PK targets, not counterfactual targets.
"""
import argparse
import csv
import json
from pathlib import Path
from reproduce_cafa6_pk_artifact import Ontology, read_terms, write_tsv, run_cafaeval, fmax_score1, ASPECT, ROOTS, md5


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[2] / 'data/benchmarks/cafa6')
    ap.add_argument('--release', default='2026-01-23')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--cafaeval', required=True)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--threshold-step', type=float, default=0.5,
                    help='Score-1 predictions have identical results at every threshold in (0, 1).')
    args = ap.parse_args()
    d = args.data.resolve()
    out = (args.out or Path(__file__).resolve().parent / 'results' / f'ontology_update_{args.release}').resolve()
    out.mkdir(parents=True, exist_ok=True)
    graph_path = d / 'go_releases' / f'go-basic.{args.release}.obo'
    graph, frozen = Ontology(graph_path), Ontology(d / 'go-basic.obo')
    t1 = Ontology(d / 'go_releases/go-basic.2026-03-25.obo')
    known = read_terms(d / 'May2026_groundtruth_PK_known.tsv')
    gt = read_terms(d / 'May2026_groundtruth_PK.tsv')
    toi = set((d / 'May2026_groundtruth_terms_of_interest.txt').read_text().split())
    ia = {t: float(w) for t, w in (line.split() for line in (d / 'IA.tsv').read_text().splitlines())}
    pred = {k: (graph.closure(ts) & toi) - ts - ROOTS for k, ts in known.items()}
    pred_dir = out / 'predictions'
    pred_dir.mkdir(exist_ok=True)
    with (pred_dir / 'ontology_update.tsv').open('w') as fh:
        for (pid, a), ts in sorted(pred.items()):
            for t in sorted(ts):
                fh.write(f'{pid}\t{t}\t1.0\n')
    clean = out / 'PK_without_t1_artifacts.tsv'
    write_tsv(clean, ['EntryID', 'term', 'aspect'],
              ((pid, t, a) for (pid, a), ts in sorted(gt.items())
               for t in sorted(ts - t1.closure(known.get((pid, a), set())))))
    rows = []
    for a in 'PCF':
        keys = [k for k in gt if k[1] == a]
        # Include the frozen graph's subsequent propagation, as in official evaluation.
        effective = {k: (frozen.closure(pred.get(k, set())) & toi) - known.get(k, set()) - ROOTS for k in keys}
        hits = {k: effective[k] & gt[k] for k in keys}
        rows.append([ASPECT[a], sum(len(ts) for k, ts in pred.items() if k[1] == a),
                     sum(bool(ts) for k, ts in pred.items() if k[1] == a),
                     sum(map(len, hits.values())), sum(len(gt[k]) for k in keys),
                     sum(bool(hits[k]) for k in keys), sum(bool(gt[k]) and gt[k] <= effective[k] for k in keys),
                     *fmax_score1(gt, pred, known, frozen, toi, ia, a)])
    write_tsv(out / 'coverage.tsv', ['aspect', 'predictions', 'predicted protein-aspects', 'GT labels recovered',
              'GT labels', 'GT protein-aspects with hits', 'GT protein-aspects fully recovered', 'Fmax crosscheck', 'wFmax crosscheck'], rows)
    # Exact weighted micro scores. The evaluator rounds output according to
    # threshold spacing; set arithmetic preserves precision for this binary control.
    micro_exact = []
    for a in 'PCF':
        tp_ia = pred_ia = gt_ia = 0.0
        for key, terms in gt.items():
            if key[1] != a:
                continue
            k = known.get(key, set())
            g = (frozen.closure(terms) & toi) - k - ROOTS
            p = (frozen.closure(pred.get(key, set())) & toi) - k - ROOTS
            tp_ia += sum(ia.get(t, 0.0) for t in p & g)
            pred_ia += sum(ia.get(t, 0.0) for t in p)
            gt_ia += sum(ia.get(t, 0.0) for t in g)
        score = 2 * tp_ia / (pred_ia + gt_ia) if pred_ia + gt_ia else 0.0
        micro_exact.append([ASPECT[a], tp_ia, pred_ia, gt_ia, score])
    write_tsv(out / 'weighted_micro_crosscheck.tsv',
              ['aspect', 'TP IA', 'prediction IA', 'GT IA', 'f_micro_w'], micro_exact)
    files = {p.name: p for p in d.iterdir() if p.is_file()}
    h, scores = run_cafaeval(args.cafaeval, files, pred_dir,
                            {'official_PK': d / 'May2026_groundtruth_PK.tsv', 'PK_without_artifacts': clean}, out, args.threads, threshold_step=args.threshold_step)
    write_tsv(out / 'scores.tsv', h, scores)
    micro = []
    for label in ('official_PK', 'PK_without_artifacts'):
        with (out / f'cafaeval_{label}/evaluation_best_f_micro_w.tsv').open() as fh:
            for r in csv.DictReader(fh, delimiter='\t'):
                micro.append([label, r['ns'], r['f_micro_w']])
    write_tsv(out / 'weighted_micro_scores.tsv', ['GT', 'namespace', 'f_micro_w'], micro)
    official_micro = {r[1]: float(r[2]) for r in micro if r[0] == 'official_PK'}
    namespace = {'BPO': 'biological_process', 'CCO': 'cellular_component', 'MFO': 'molecular_function'}
    for aspect, _, _, _, exact in micro_exact:
        assert abs(official_micro[namespace[aspect]] - exact) <= 0.0051, 'Evaluator micro cross-check failed'
    (out / 'provenance.json').write_text(json.dumps({'release': args.release, 'data_version': graph.version,
        'graph_md5': md5(graph_path), 'input_md5': {n: md5(files[n]) for n in
        ('go-basic.obo', 'IA.tsv', 'May2026_groundtruth_PK.tsv', 'May2026_groundtruth_PK_known.tsv', 'May2026_groundtruth_terms_of_interest.txt')},
        'threshold_step': args.threshold_step, 'evaluator_commit': 'e386b08',
        'seeds': 'distributed propagated PK_known; no new protein annotations',
        'cleaned_target': 'official PK minus terms implied by known annotations under GO 2026-03-25'}, indent=2) + '\n')
    print((out / 'coverage.tsv').read_text())
    print((out / 'scores.tsv').read_text())
    print((out / 'weighted_micro_scores.tsv').read_text())

if __name__ == '__main__':
    main()
