#!/usr/bin/env python
"""DeepGOPlus through the profuse ensemble: DiamondScore + CNN, alpha-weighted.

DeepGOPlus scores  alpha * DiamondScore + (1 - alpha) * DeepGOCNN  per GO term, with a
missing DIAMOND score counted as 0 and DIAMOND-only terms kept. Here both members and
the combination run through profuse code:

  DIAMOND member  profuse DiamondBaseline (bitscore scheme = DiamondScore), wrapped in
                  BaselineEnsembleMember. Hits come either from a fresh DIAMOND run
                  (``--hits live``; DIAMOND defaults as in DeepGOPlus' run_diamond.sh:
                  default mode, e-value 1e-3, 25 targets) or from DeepGOPlus' released
                  ``test_diamond.res`` (``--hits released``; isolates scoring from the
                  DIAMOND version).
  CNN member      a prediction CSV (FilePredictionEnsembleMember).
  combination     EnsembleModel + WeightedSumCombiner(normalize_weights=False,
                  ignore_missing=False) + AlphaWeightResolver with per-aspect alphas:
                  each term gets its own aspect's alpha (looked up in go.obo), as in
                  DeepGOPlus, so one pass covers MFO, BPO and CCO
                  (profuse/conf/ensemble_combiner/deepgoplus.yaml with go_obo set).

Subcommands
-----------
diamond-member   DiamondScore triples for every test protein -> CSV
cnn-member       DeepGOPlus-style predictions.pkl -> long CSV (all terms, all aspects)
combine          one-pass ensemble of the member CSVs (all aspects) -> CSV
split-aspects    ensemble CSV -> one profuse CSV per aspect (namespace terms minus root)

Run with the profuse environment python.
"""

import time
from pathlib import Path

import click as ck
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from compare_datasets import ROOTS
from convert_formats import _aspect_of, load_obo

from profuse.data.dataset import GOAnnotation, ProteinDataset, ProteinRecord
from profuse.models.baselines.diamond import DiamondBaseline
from profuse.models.ensemble.base import (
    AlphaWeightResolver,
    BaselineEnsembleMember,
    EnsembleModel,
    FilePredictionEnsembleMember,
    GlobalDynamicLabelSpace,
    WeightedSumCombiner,
)
from profuse.models.schema.inputs import BatchProteinInput

# DeepGOPlus alphas (evaluate_deepgoplus.py@7fb4af4 and predict.py; tuned on their
# validation split by alphas.py).
DGP_ALPHAS = {"MFO": 0.55, "BPO": 0.59, "CCO": 0.46}


HEADER = b"protein_id,go_term_id,score\n"
_ROWS = pacsv.WriteOptions(include_header=False, quoting_style="none")


def _write_rows(f, protein_ids, go_ids, scores):
    """Append rows to an open CSV; scores as float32 (shortest round-trip digits)."""
    pacsv.write_csv(pa.table({
        "protein_id": pa.array(protein_ids, pa.string()),
        "go_term_id": pa.array(go_ids, pa.string()),
        "score": pa.array(np.asarray(scores, dtype=np.float32)),
    }), f, _ROWS)


def _write_triples(triples, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(HEADER)
        _write_rows(f, [t.protein_id for t in triples], [t.go_term_id for t in triples],
                    [t.score for t in triples])
    return dict(triples=len(triples), proteins=len({t.protein_id for t in triples}))


def _train_records(train_pkl: Path, annotations_column: str):
    df = pd.read_pickle(train_pkl)
    return {
        row.proteins: ProteinRecord(
            uid=row.proteins,
            sequence=row.sequences,
            go_annotations=[GOAnnotation(t) for t in sorted(getattr(row, annotations_column))],
        )
        for row in df.itertuples()
    }


def _batches(df, batch_size):
    for start in range(0, len(df), batch_size):
        sub = df.iloc[start:start + batch_size]
        yield BatchProteinInput(protein_ids=list(sub.proteins), sequences=list(sub.sequences))


def _read_released_hits(path: Path):
    """DeepGOPlus hits file: qseqid, sseqid, bitscore (outfmt 6 qseqid sseqid bitscore)."""
    hits = {}
    with open(path) as f:
        for line in f:
            q, s, bits = line.split()[:3]
            # Only bitscore is used by the DiamondScore (bitscore) scheme.
            hits.setdefault(q, []).append(dict(
                qseqid=q, sseqid=s, bitscore=float(bits), evalue=0.0, pident=0.0,
                qcovs=100.0, qlen=1, slen=1, length=1,
            ))
    return hits


@ck.group()
def cli():
    pass


@cli.command("diamond-member")
@ck.option("--train-pkl", required=True, type=ck.Path(path_type=Path),
           help="DeepGOPlus-style train pickle: proteins, sequences, annotations (propagated)")
@ck.option("--test-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--annotations-column", default="annotations")
@ck.option("--hits", type=ck.Choice(["live", "released"]), required=True)
@ck.option("--released-hits-file", type=ck.Path(path_type=Path),
           help="DeepGOPlus test_diamond.res (for --hits released)")
@ck.option("--work-dir", required=True, type=ck.Path(path_type=Path),
           help="DiamondBaseline work dir (database is built here for --hits live)")
@ck.option("--sensitivity", default="default")
@ck.option("--k", default=25)
@ck.option("--evalue", default=1e-3)
@ck.option("--batch-size", default=512)
@ck.option("--out-csv", required=True, type=ck.Path(path_type=Path))
def diamond_member(train_pkl, test_pkl, annotations_column, hits, released_hits_file, work_dir,
                   sensitivity, k, evalue, batch_size, out_csv):
    records = _train_records(train_pkl, annotations_column)
    baseline = DiamondBaseline(
        scoring_scheme="bitscore", k=k, evalue_threshold=evalue, coverage_threshold=None,
        sensitivity=sensitivity, work_dir=str(work_dir),
    )
    test_df = pd.read_pickle(test_pkl)
    t0 = time.time()
    if hits == "live":
        if Path(baseline.db_path + ".dmnd").exists():
            baseline.train_records = records
        else:
            baseline.train(ProteinDataset(records=records))
        member = BaselineEnsembleMember("diamond", baseline)
        triples = []
        for batch in _batches(test_df, batch_size):
            triples.extend(member.predict_triples(batch))
    else:
        from profuse.models.ensemble.base import MemberPrediction

        baseline.train_records = records
        by_query = _read_released_hits(released_hits_file)
        triples = []
        for pid in test_df.proteins:
            converted = baseline._convert_hits(by_query.get(pid, []))
            if converted:
                triples.extend(
                    MemberPrediction(pid, ts.term, ts.score, "diamond") for ts in baseline._score(converted)
                )
    stats = _write_triples(triples, out_csv)
    print(dict(hits=hits, triples=stats["triples"], proteins_with_hits=stats["proteins"],
               n_test=len(test_df), seconds=round(time.time() - t0, 1), out=str(out_csv)))


@cli.command("cnn-member")
@ck.option("--preds-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--terms-pkl", required=True, type=ck.Path(path_type=Path))
@ck.option("--out-csv", required=True, type=ck.Path(path_type=Path))
def cnn_member(preds_pkl, terms_pkl, out_csv):
    df = pd.read_pickle(preds_pkl)
    terms = np.array(pd.read_pickle(terms_pkl)["terms"].values)
    P = np.stack(df.preds.values).astype(np.float32)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w") as f:
        f.write("protein_id,go_term_id,score\n")
        for p, row in zip(df.proteins.values, P):
            f.write("".join(f"{p},{t},{s:.7g}\n" for t, s in zip(terms, row)))
    print(dict(proteins=len(df), terms=len(terms), out=str(out_csv)))


@cli.command("combine")
@ck.option("--diamond-csv", required=True, type=ck.Path(path_type=Path))
@ck.option("--cnn-csv", "cnn_csvs", required=True, multiple=True, type=ck.Path(path_type=Path),
           help="CNN prediction CSV; repeat for per-aspect files (each becomes a 'cnn' member)")
@ck.option("--test-pkl", required=True, type=ck.Path(path_type=Path),
           help="protein order (proteins, sequences)")
@ck.option("--go-obo", required=True, type=ck.Path(path_type=Path),
           help="ontology for each term's aspect (its alpha)")
@ck.option("--alphas", default=",".join(f"{a}={v}" for a, v in DGP_ALPHAS.items()),
           help="DIAMOND weight per aspect; the CNN gets 1 - alpha")
@ck.option("--batch-size", default=256)
@ck.option("--out-csv", required=True, type=ck.Path(path_type=Path))
def combine(diamond_csv, cnn_csvs, test_pkl, go_obo, alphas, batch_size, out_csv):
    alpha = {a: float(v) for a, v in (kv.split("=") for kv in alphas.split(","))}
    ensemble = EnsembleModel(
        members=[FilePredictionEnsembleMember("diamond", str(diamond_csv))]
        + [FilePredictionEnsembleMember("cnn", str(c)) for c in cnn_csvs],
        combiner=WeightedSumCombiner(
            normalize_weights=False,
            ignore_missing=False,
            weight_resolver=AlphaWeightResolver(
                {"diamond": alpha, "cnn": {a: 1.0 - v for a, v in alpha.items()}},
                go_obo=str(go_obo),
            ),
        ),
        # The union of member terms; batch-local would also work, since each batch is
        # decoded back to triples before the next.
        label_space=GlobalDynamicLabelSpace(),
    )
    test_df = pd.read_pickle(test_pkl)
    t0 = time.time()
    n, proteins = 0, set()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "wb") as f:
        f.write(HEADER)
        for batch in _batches(test_df, batch_size):
            # min_score > 0 keeps only terms some member scored (as in DeepGOPlus' dicts).
            triples = ensemble.predict(batch, min_score=1e-12)
            _write_rows(f, [t.protein_id for t in triples], [t.go_term_id for t in triples],
                        [t.score for t in triples])
            n += len(triples)
            proteins.update(t.protein_id for t in triples)
    print(dict(alphas=alpha, triples=n, proteins=len(proteins), labels=ensemble.label_space.num_labels,
               seconds=round(time.time() - t0, 1), out=str(out_csv)))


@cli.command("split-aspects")
@ck.option("--csv", "csv_path", required=True, type=ck.Path(path_type=Path))
@ck.option("--go-obo", required=True, type=ck.Path(path_type=Path))
@ck.option("--aspects", default="MFO,BPO,CCO")
@ck.option("--out-prefix", required=True, help="writes <out-prefix>_<ASPECT>.csv")
def split_aspects(csv_path, go_obo, aspects, out_prefix):
    ont, alt = load_obo(go_obo)
    aspect_of = _aspect_of(ont, alt)
    df = pd.read_csv(csv_path, engine="pyarrow", dtype={"protein_id": str, "go_term_id": str})
    term_aspect = {t: aspect_of(t) for t in df.go_term_id.unique()}
    df["aspect"] = df.go_term_id.map(term_aspect)
    for a in aspects.split(","):
        sub = df[(df.aspect == a) & (df.go_term_id != ROOTS[a])]
        path = Path(f"{out_prefix}_{a}.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(HEADER)
            _write_rows(f, sub.protein_id.values, sub.go_term_id.values, sub.score.values)
        print(a, len(sub), "rows ->", path)


if __name__ == "__main__":
    cli()
