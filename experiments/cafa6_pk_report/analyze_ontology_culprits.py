#!/usr/bin/env python3
"""Controlled edge ablations and release sensitivity on fixed distributed PK targets.
Uses the set-based weighted micro scorer validated against the pinned PK evaluator.
"""
import copy
import json
from collections import Counter
from pathlib import Path
from reproduce_cafa6_pk_artifact import Ontology, read_terms, write_tsv, ROOTS, ASPECT, GO_RELEASES, md5

BASE = Path(__file__).resolve().parents[2]
D = BASE / 'data/benchmarks/cafa6'
OUT = Path(__file__).resolve().parent / 'results/ontology_culprits'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = Ontology(D / 'go-basic.obo')
    graphs = {v: Ontology(D / 'go_releases' / f'go-basic.{v}.obo') for v in GO_RELEASES}
    march, august = graphs['2026-03-25'], graphs['2026-08-05']
    known = read_terms(D / 'May2026_groundtruth_PK_known.tsv')
    gt = read_terms(D / 'May2026_groundtruth_PK.tsv')
    toi = set((D / 'May2026_groundtruth_terms_of_interest.txt').read_text().split())
    ia = {t:float(w) for t,w in (l.split() for l in (D / 'IA.tsv').read_text().splitlines())}
    targets = {k: (frozen.closure(ts) & toi) - known.get(k,set()) - ROOTS for k,ts in gt.items()}
    leaves = {k: ts - set().union(*(frozen.ancestors(t) for t in ts)) for k,ts in known.items()}
    def predict(g, seeds=known):
        # Always exclude the full distributed known set, including when using reduced seeds.
        return {k:(frozen.closure((g.closure(ts)&toi)-known[k]-ROOTS)&toi)-known[k]-ROOTS for k,ts in seeds.items()}
    def score(pred, label):
        rows=[]
        for a in 'PCF':
            keys=[k for k in targets if k[1]==a]
            tp=sum(sum(ia.get(t,0) for t in pred.get(k,set()) & targets[k]) for k in keys)
            pp=sum(sum(ia.get(t,0) for t in pred.get(k,set())) for k in keys)
            gg=sum(sum(ia.get(t,0) for t in targets[k]) for k in keys)
            hits=sum(len(pred.get(k,set()) & targets[k]) for k in keys)
            rows.append([label,ASPECT[a],2*tp/(pp+gg) if pp+gg else 0,tp/pp if pp else 0,tp/gg if gg else 0,tp,pp,gg,hits])
        return rows
    releases=[]
    for v,g in graphs.items():
        releases += score(predict(g), v+' full-known seeds')
        releases += score(predict(g,leaves), v+' frozen-leaf seeds')
    header=['condition','aspect','weighted micro Fmax','weighted micro precision','weighted micro recall','TP IA','prediction IA','GT IA','recovered target labels']
    write_tsv(OUT/'release_sensitivity.tsv',header,releases)
    full = predict(march)
    aug = predict(august)
    ablations=score(full,'March full')+score(aug,'August full')
    edges=[]
    groups={
        'intercellular_transport':['GO:0010496'],
        'extracellular_region':['GO:0005576'],
        'molecular_carrier':['GO:0140104'],
        'fusogenic_activity':['GO:0140522'],
        'anion_binding':['GO:0043168'],
        'all_five':['GO:0010496','GO:0005576','GO:0140104','GO:0140522','GO:0043168'],
    }
    for label, parents in groups.items():
        changed=copy.deepcopy(march)
        removed=[]
        for child, ps in changed.parents.items():
            for parent in sorted((ps-frozen.parents.get(child,set())) & set(parents)):
                removed.append((child,parent)); edges.append([label,child,march.name.get(child,''),parent,march.name.get(parent,'')])
                ps.remove(parent)
        changed._anc={}
        ablations+=score(predict(changed),'March minus new edges: '+label)
        if label=='intercellular_transport':
            rescued=copy.deepcopy(august)
            for child,parent in removed:
                if child in rescued.active and parent in rescued.active:
                    rescued.parents[child].add(parent)
            rescued._anc={}
            ablations+=score(predict(rescued),'August plus March intercellular edges')
    ablations+=score({k:ts-{'GO:0160108'} for k,ts in aug.items()},'August minus GO:0160108 predictions')
    write_tsv(OUT/'edge_ablations.tsv',header,ablations)
    write_tsv(OUT/'ablated_edges.tsv',['group','child','child name','parent','parent name'],edges)
    term_rows=[]
    for a in 'PCF':
        counts=Counter(t for k,ts in full.items() if k[1]==a for t in ts & targets.get(k,set()))
        total=sum(sum(ia.get(t,0) for t in targets[k]) for k in targets if k[1]==a)
        recovered=sum(n*ia.get(t,0) for t,n in counts.items())
        for t,n in sorted(counts.items(),key=lambda x:x[1]*ia.get(x[0],0),reverse=True)[:12]:
            only=sum(targets[k]=={t} and t in full.get(k,set()) for k in targets if k[1]==a)
            term_rows.append([ASPECT[a],t,march.name.get(t,''),n,ia.get(t,0),n*ia.get(t,0)/total,n*ia.get(t,0)/recovered,only])
    write_tsv(OUT/'top_recovered_terms.tsv',['aspect','term','name','target pairs recovered','IA','fraction of all GT IA','fraction of recovered IA','protein-aspects with this sole target'],term_rows)
    (OUT/'provenance.json').write_text(json.dumps({'graph_md5':{v:md5(D/'go_releases'/f'go-basic.{v}.obo') for v in GO_RELEASES},'target':'fixed distributed PK, frozen evaluation graph, official TOI/IA and known exclusions','ablation':'remove direct parent edges absent in frozen graph; clear ancestor cache; regenerate predictions; retain original targets','leaf_sensitivity':'reduce known seeds to most specific terms under frozen graph; always exclude full known set'},indent=2)+'\n')
    print('ABLATIONS\n'+(OUT/'edge_ablations.tsv').read_text())
    print('RELEASES\n'+(OUT/'release_sensitivity.tsv').read_text())
    print('TOP TERMS\n'+(OUT/'top_recovered_terms.tsv').read_text())

if __name__=='__main__': main()
