# Foldseek Baseline on PDBch

`FoldseekBaseline` (`baseline=foldseek`) is a structural-homology baseline: it searches the test structures against
the training structures with Foldseek and transfers the GO terms of the structural neighbours, as the sequence
baselines (`diamond`, `mmseqs2`, `blast`) do with sequence hits. For PDBch, the runner stages the training and query
structures from the dataset records (symlinks under `baseline.work_dir`) and builds the Foldseek database on the
training split of the aspect.

## The paper's runs

- **Training and prediction:** [experiments/paper_reproduction.md](paper_reproduction.md) (the "paper guide"), Section 6,
  "Foldseek on PDBch": `k=300`, e-value 1e-3, sensitivity 9.5, `similarity_metric=pident`, with the two transfer
  rules of the paper, `baseline.scoring_scheme=bitscore_identity` (bit score × identity) and
  `baseline.scoring_scheme=tm_score` (TM-score). `experiments/structgnn_pdbch/run_foldseek.sh` runs both for every
  aspect (guide: `experiments/structgnn_pdbch/README.md`).
- **Scoring:** the paper guide, Section 5, PDBch: GO 2019-11-01, IA from the propagated PDBch training annotations,
  every test chain counted, views All, `seq_30` and `struct_tm50`.

The paper's runs read `data/benchmarks_dep/PDBch` (the DeepFRI PDBch release with the chain structures in `pdb/`), a
copy with no `go-basic.obo` beside the data, so labels are not propagated at load time (paper guide, Section 2).
`profuse download-dataset --benchmark pdbch` downloads the release into `data/benchmarks/pdbch`.

Notes on the options:

- `tm_score` weights each hit by Foldseek's `alntmscore`, which the runner reads whatever `similarity_metric` is, so
  the TM-score rule needs no other change; the paper ran both rules with `similarity_metric=pident`. `best_hit` (the
  config default) transfers the terms of the best hit only.
- The staged structure directories are `<work_dir>/foldseek_train_structs` and `<work_dir>/foldseek_query_structs`.
- Foldseek must be on `PATH` (or set `baseline.foldseek_exe`); the paper ran Foldseek `10.941cd33`.

The commands below use the variables of the paper guide's Section 6 command:

```bash
A=MFO; a=mfo
PDBCH=data/benchmarks_dep/PDBch
SCHEME=bitscore_identity                       # bitscore_identity | tm_score
EXP=foldseek_${SCHEME}_pdbch_$a; RUN=models/pdbch/$A/$EXP
FS="baseline.scoring_scheme=$SCHEME baseline.k=300 baseline.e_value=1e-3 baseline.foldseek_sensitivity=9.5 \
  baseline.structure_suffix=.pdb baseline.similarity_metric=pident"
```

## Push the database to the Hugging Face Hub

To reuse a trained database elsewhere, add the Hub options to the train/eval run:

```bash
HF_ORG=your-org; HF_TOKEN=...
python -m profuse.baseline mode=train_eval baseline=foldseek dataset=pdb dataset.source=$PDBCH dataset.aspect=$A \
  exp_name=$EXP $FS baseline.work_dir=$RUN dataset.label_map_path=$RUN/label_map_$A.json hydra.run.dir=$RUN \
  baseline.push_to_hub=true baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${SCHEME}_$a baseline.hub_private=true \
  baseline.hub_token=$HF_TOKEN output_dir=predictions/pdbch/foldseek_$SCHEME
```

## Inference with a local Foldseek database

Inference is structure-based. Provide a flat directory of query structures named `<query_uid><structure_suffix>`,
e.g. `Q12345.pdb` or `1abc_A.pdb`. If `$RUN` holds a trained Foldseek database and `train_records.pkl`:

```bash
QUERY_DIR=/absolute/path/to/query_structures
python -m profuse.baseline mode=inference baseline=foldseek dataset=pdb dataset.source=$PDBCH dataset.aspect=$A \
  dataset.dataset_name=pdbch exp_name=${EXP}_inference $FS baseline.work_dir=$RUN \
  baseline.query_input_dir=$QUERY_DIR output_dir=predictions/pdbch/${EXP}_inference
```

- Add `dataset.fasta_path=/path/to/query.fasta` to also load the query sequences into the in-memory
  `ProteinDataset`.
- Change `baseline.structure_suffix` if the query files are `.cif`, `.mmcif` or another consistent suffix.
- If `$RUN` has no database yet, the same command builds it from the PDBch training split first, as long as
  `dataset=pdb` points at the benchmark directory.

## Inference from Hugging Face Hub artifacts

To load the baseline artifacts from the Hub instead of a local `baseline.work_dir`:

```bash
python -m profuse.baseline mode=inference baseline=foldseek baseline.load_from_hub=true \
  baseline.hub_repo_id=$HF_ORG/pdbch_foldseek_${SCHEME}_$a baseline.hub_token=$HF_TOKEN \
  dataset=pdb dataset.source=$PDBCH dataset.aspect=$A dataset.dataset_name=pdbch $FS \
  baseline.query_input_dir=$QUERY_DIR output_dir=predictions/pdbch/${EXP}_inference
```

## Outputs

- train/eval: the Foldseek database and the staged structure directories under `baseline.work_dir`, and the
  test predictions `<output_dir>/predictions_<ASPECT>_foldseek.csv`;
- inference: `<output_dir>/predictions_<ASPECT>_foldseek.csv`, with an incremented file name if that file exists.

Score prediction files with the paper guide's Section 5 (PDBch).
