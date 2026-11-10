# Experiment Guides

Command guides for the experiments in this repository. Start with the paper's reproduction guide; the other guides
add model details, experiments around the paper's results, and the scripts and configs they use.

Layout: this index; one guide per topic, `experiments/<topic>.md`, named after the paper's model (`attnpoolmlp.md`),
benchmark (`pdbch.md`) or benchmark and experiment (`cafa3_split_sensitivity.md`); the scripts in
`experiments/scripts/` and the Hydra configs in `experiments/configs/`, each with its README.

## The paper

- [paper_reproduction.md](paper_reproduction.md): the commands behind every result of the paper, with the settings
  of the reported runs.
  - Section 1: environment, external tools and the code each run used.
  - Section 2: data and embeddings: benchmark directories; the data releases, their builders and dataset cards
    (2.1); ESM-1b residue stores and residue means, GO-term embeddings, PDBch residues, the inference dataset (2.2).
  - Section 3: training: ProteinCNN (3.1), MeanPoolMLP (3.2), AttnPoolMLP with the shared and SPROF-GO recipes (3.3,
    3.4), CrossAttnFusion with the shared and PFresGO-derived recipes (3.5, 3.6), LatentFusion (3.7), MeanPoolMLP on
    CAFA3 and the C3 → C5 transfer (3.8), StructGNN on PDBch (3.9), ProteinCNN on CAFA3 min50 (3.10).
  - Section 4: inference. Section 5: evaluation (profuse-cafa5 views All, `seq_30`, NK, LK; CAFA3; AUPR_t term bins;
    PDBch).
  - Section 6: alignment baselines and Foldseek. Section 7: homology combinations (+WS, +LD). Section 8: seed
    ensembles and the CAFA 5 stacking. Section 9: official CAFA 5 scoring of the NK/LK targets.
  - Section 10 and the last section: what was validated, and what could not be reproduced or found.
- [pdbch.md](pdbch.md): StructGNN and Foldseek on PDBch: the PDBch part of the paper guide (ESM-1b residue store, the
  30 StructGNN runs and the Foldseek runs with their scripts, scoring), and the Foldseek baseline beyond the paper's
  runs (transfer rules, Hugging Face Hub artifacts, inference on new structures).

## Models

- [attnpoolmlp.md](attnpoolmlp.md): AttnPoolMLP, SPROF-GO's model on ESM-1b residues: how it maps to SPROF-GO, the
  hierarchy max constraint (MCM, MCLoss), differences from SPROF-GO, data-loading notes, and label diffusion with
  SPROF-GO's own settings.
- [crossattnfusion.md](crossattnfusion.md): CrossAttnFusion, PFresGO's GO-term decoder on ESM-1b residues: the
  decoder, its components and tests, differences from PFresGO, compute, and the memmap runner script.

## Experiments around the paper

- [cafa3_split_sensitivity.md](cafa3_split_sensitivity.md): MeanPoolMLP on the CAFA3 random and 30%-identity
  train/validation repartitions (the paper's split-sensitivity comparison), its runner, and how a repartition is made.
- [cafa3_cafa5_drift.md](cafa3_cafa5_drift.md): a four-condition CAFA3/CAFA 5 data-ontology drift experiment with
  MeanPoolMLP, not in the paper; the paper's C3 → C5 transfer is in the paper guide, Section 3.8.

## Scripts and configs

- [scripts/README.md](scripts/README.md): the train / predict / benchmark runners, one folder per model or baseline
  (`proteincnn/`, `meanpoolmlp/`, `crossattnfusion/`, `structgnn/`, `deepgoplus/`, `diamond/`, `mmseqs2/`,
  `foldseek/`, ...), the helpers of the paper guide (`paper/`), embedding scripts and the dataset-generation steps.
- [configs/README.md](configs/README.md): the experiment Hydra configs, how Hydra finds them, the configs of the
  paper's models, and the prediction-head presets.

## Conventions

- Commands run from the repository root. The Hydra entry points are Python modules (`python -m profuse.train`,
  `profuse.inference`, `profuse.baseline`, `profuse.ensemble`, `profuse.embed_protein`); `profuse` is the click CLI
  (`python -m profuse.cli`).
- Select GPUs with `CUDA_VISIBLE_DEVICES`. The runs were made with `WANDB_MODE=disabled` or offline logging.
- The guides use the shell variables of the paper guide's Section 3 (`A`, `a`, `S`, `B`, `OBO`, `RES`, `MEAN`) where
  they repeat its paths.
