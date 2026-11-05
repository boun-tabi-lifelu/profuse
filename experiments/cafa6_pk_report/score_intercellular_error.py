#!/usr/bin/env python3
"""Isolate GO:0010496 error effects on GOAlpha and the ontology-update baseline.
Uses pinned official parsing/propagation, exact weighted micro threshold histograms,
and validates original/all-artifact-cleaned scores against existing evaluator outputs.
"""
import csv
import json
from pathlib import Path
import numpy as np
from cafaeval.parser import obo_parser, update_toi, gt_parser, gt_exclude_parser, pred_parser
from reproduce_cafa6_pk_artifact import Ontology, read_terms, write_tsv, ROOTS, md5
BASE=Path(__file__).resolve().parents[2]
D=BASE/'data/benchmarks/cafa6'
OUT=Path(__file__).resolve().parent/'results/intercellular_error_scores'
NS='biological_process'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    known=read_terms(D/'May2026_groundtruth_PK_known.tsv')
    raw=read_terms(D/'May2026_groundtruth_PK.tsv')
    march=Ontology(D/'go_releases/go-basic.2026-03-25.obo')
    frozen=Ontology(D/'go-basic.obo')
    toi=set((D/'May2026_groundtruth_terms_of_interest.txt').read_text().split())
    bp={k:ts for k,ts in raw.items() if k[1]=='P'}
    error={k:ts & {'GO:0010496'} & march.closure(known.get(k,set())) for k,ts in bp.items()}
    print('error target pairs:',sum(map(len,error.values())),flush=True)
    definitions={'official':bp,'known':{k:ts for k,ts in known.items() if k[1]=='P'},
        'error_removed':{k:ts-error[k] for k,ts in bp.items()},
        'all_artifacts_removed':{k:ts-march.closure(known.get(k,set())) for k,ts in bp.items()}}
    for name,ann in definitions.items():
        write_tsv(OUT/f'{name}.tsv',['EntryID','term','aspect'],((p,t,a) for (p,a),ts in sorted(ann.items()) for t in sorted(ts)))
    source=D/'kaggle/submissions/GOAlpha_final_private0.52430.tsv'
    subset=OUT/'GOAlpha_BPO_cohort.tsv'
    if not subset.exists():
        ids={p for p,a in bp}
        with source.open() as fh, subset.open('w') as out:
            for line in fh:
                if line.split('\t',1)[0] in ids:out.write(line)
    print('Loading official parser and propagation',flush=True)
    ont=update_toi(obo_parser(str(D/'go-basic.obo'),('is_a','part_of'),str(D/'IA.tsv'),False),str(D/'May2026_groundtruth_terms_of_interest.txt'))
    gt=gt_parser(str(OUT/'official.tsv'),ont)
    exclusions=gt_exclude_parser(str(OUT/'known.tsv'),gt,ont)
    targets={'official':gt[NS]}
    targets.update({label:gt_parser(str(OUT/f'{label}.tsv'),ont)[NS] for label in ('error_removed','all_artifacts_removed')})
    print('Loading GOAlpha predictions',flush=True)
    pred=pred_parser(str(subset),ont,gt,'fill',500)[NS]
    o=ont[NS];idx=o.toi_ia;weights=o.ia[idx];terms=[o.terms_list[j]['id'] for j in idx];thresholds=np.arange(.001,1,.001)
    print('Scoring',flush=True)
    def score(model,label,symmetric=False):
        target=targets[label];hp=np.zeros(len(thresholds)+1);ht=hp.copy();total=0.;n=0
        for pid,target_row in target.ids.items():
            row=gt[NS].ids[pid];g=target.matrix[target_row,idx].copy();eligible=~exclusions[NS].matrix[row,idx]
            if model=='GOAlpha':scores=pred.matrix[row,idx]
            else:
                new=(march.closure(known.get((pid,'P'),set()))&toi)-known.get((pid,'P'),set())
                positive=(frozen.closure(new)&toi)-ROOTS
                scores=np.array([float(t in positive) for t in terms])
            if symmetric:
                masked=error.get((pid,'P'),set()) if label=='error_removed' else march.closure(known.get((pid,'P'),set()))
                eligible &= np.array([t not in masked for t in terms])
            g &= eligible;wgt=weights[g].sum()
            if not target.matrix[target_row,idx].any():continue
            n+=int(wgt>0);total+=wgt
            bins=np.searchsorted(thresholds,scores[eligible],side='right')
            hp+=np.bincount(bins,weights=weights[eligible],minlength=len(hp))
            ht+=np.bincount(bins,weights=weights[eligible]*g[eligible],minlength=len(ht))
        p=np.cumsum(hp[::-1])[::-1][1:];tp=np.cumsum(ht[::-1])[::-1][1:];f=2*tp/(p+total);j=int(np.argmax(f))
        return [model,label+('_symmetric_mask' if symmetric else ''),n,float(thresholds[j]),float(f[j]),float(tp[j]/p[j]) if p[j] else 0.,float(tp[j]/total),total]
    rows=[]
    for model in ('GOAlpha','March ontology-update baseline'):
        for label,symmetric in [('official',False),('error_removed',False),('error_removed',True),('all_artifacts_removed',False),('all_artifacts_removed',True)]:
            r=score(model,label,symmetric);rows.append(r);print(r,flush=True)
    references={}
    for label,folder in [('official','res_official'),('all_artifacts_removed','res_clean')]:
        ref=BASE/'outputs/cafa6_analysis/goalpha'/folder/'evaluation_best_f_micro_w.tsv'
        r=next(r for r in csv.DictReader(ref.open(),delimiter='\t') if r['ns']==NS)
        references[label]=float(r['f_micro_w'])
        value=next(r[4] for r in rows if r[:2]==['GOAlpha',label])
        assert abs(value-references[label])<=.000051,(label,value,references[label])
    assert abs(next(r[4] for r in rows if r[:2]==['March ontology-update baseline','official'])-.5524199216198631)<1e-10
    write_tsv(OUT/'scores.tsv',['model','target condition','BPO proteins with positive target IA','best threshold','weighted micro Fmax','weighted micro precision','weighted micro recall','GT IA'],rows)
    (OUT/'provenance.json').write_text(json.dumps({'error_term':'GO:0010496','error_pairs':sum(map(len,error.values())),'GT_md5':md5(D/'May2026_groundtruth_PK.tsv'),'submission':str(source),'filtered_submission_md5':md5(subset),'evaluator_commit':'e386b08','threshold_grid':'numpy.arange(0.001,1,0.001)','reference_scores':references,'eligibility':'positive target IA after known exclusions; absent target proteins dropped','correction':'remove GO:0010496 target pairs implied by March graph from distributed known annotations'},indent=2)+'\n')
if __name__=='__main__':main()
