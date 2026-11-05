# Ensemble audit on real CAFA3 predictions (2026-09-27)

Every combiner / setting of `profuse.models.ensemble`, run on existing predictions and
scored with the recommended protocol (`profuse benchmark run`, default settings,
unrestricted CAFA3 GT). Members are prediction files for all 3,328 test proteins:

- **het**: ProteinCNN M4r seed 0 (`cnn`, dense) + DiamondScore on profuse labels
  (`diamond`, sparse). This is the DeepGOPlus-style case.
- **seeds**: ProteinCNN M4r seeds 0, 1, 2 (three dense, similar members).

Combiners come from the shipped `profuse/conf/ensemble_combiner/*.yaml` where one exists
(`*_yaml` rows). "het" variants use equal weights unless the name says alpha
(DeepGOPlus alphas 0.55 / 0.59 / 0.46).

| scenario | variant | Fmax MFO / BPO / CCO |
|---|---|---|---| |  |  |
| single | ProteinCNN M4r seed 0 (cnn, cnn0) | 0.440 / 0.389 / 0.581 |
| single | ProteinCNN M4r seed 1 (cnn1) | 0.435 / 0.401 / 0.593 |
| single | ProteinCNN M4r seed 2 (cnn2) | 0.440 / 0.412 / 0.590 |
| single | DiamondScore, profuse labels (diamond) | 0.516 / 0.382 / 0.541 |
| het | het_alpha_ignore_missing_eps1e-8 | 0.504 / 0.448 / 0.595 |
| het | het_deepgoplus_yaml | 0.542 / 0.490 / 0.602 |
| het | het_diamond_first_yaml | 0.544 / 0.438 / 0.584 |
| het | het_ignore_missing_eps1e-8 | 0.502 / 0.446 / 0.596 |
| het | het_logit_mean | 0.496 / 0.436 / 0.556 |
| het | het_logit_mean_ignore_missing | 0.481 / 0.426 / 0.595 |
| het | het_max_yaml | 0.523 / 0.470 / 0.597 |
| het | het_mean | 0.537 / 0.482 / 0.604 |
| het | het_noisy_or_yaml | 0.536 / 0.480 / 0.602 |
| het | het_primary_fallback | 0.555 / 0.452 / 0.586 |
| het | het_weighted_sum_yaml | 0.505 / 0.446 / 0.596 |
| other | other_meta_rf_trainsplit_seeds | 0.372 / – / – |
| seeds | seeds_logit_mean | 0.458 / 0.414 / 0.596 |
| seeds | seeds_max_yaml | 0.452 / 0.411 / 0.592 |
| seeds | seeds_mean | 0.457 / 0.415 / 0.595 |
| seeds | seeds_noisy_or_yaml | 0.457 / 0.415 / 0.596 |
| seeds | seeds_weighted_sum_yaml | 0.454 / 0.414 / 0.596 |

`other_meta_rf_trainsplit_seeds` is `profuse/ensemble.py mode=meta_full ensemble_combiner=meta_rf`
with a deliberately tiny forest (4 trees, depth 4) fit on the **training** split. It checks
that the path runs, not what stacking can do.

Checks done outside the table (all on the real checkpoints and files):

| path | result |
|---|---|
| Hydra app, live `NeuralEnsembleMember` (M4r seed 0 checkpoint), GPU | equals the stored predictions to 2.6e-6 |
| Hydra app, `inference.source=fasta` (200 test sequences) | runs; equals the file-based ensemble to 8.9e-7 |
| Hydra app, live `BaselineEnsembleMember` (DIAMOND, `ensemble_members=diamond_cnn`) | runs; one DIAMOND search per batch |
| Hydra app, `mode=meta_full`, `ensemble_combiner=meta_rf`, default config | fails: label space reads `dataset.label_map_path` (null) |
| same, with `dataset.label_map_path=<scratch file>` | runs (709 s, of which ~9 min collecting member scores) |
| `EnsembleModel.to_config` → `from_config` | drops weight resolvers, reliability matrix, dynamic label space; neural member rebuilt without a model; meta-learner crashes |
| `HubEnsembleModel.save_pretrained` → `from_pretrained` | file members fail to load (source treated as an HF repo); combiner saved as normalize_weights only |
| `IdentityVetoWeightResolver(["diamond"])` vs `PrimaryFallbackWeightResolver("diamond")` | identical weights |

## After the simplification (c50452e)

Re-run through `profuse/ensemble.py` on the same checkpoints and files:

| check | result |
|---|---|
| `ensemble_combiner=deepgoplus`, live neural + DIAMOND member | same scores as before (max diff 0); 689k rows instead of 949k (no zero padding), no empty `member_name` column |
| `ensemble_combiner=primary_fallback` (new config) | equals `het_primary_fallback` above to 2.1e-6 |
| `mode=meta_full ensemble_combiner=meta_rf`, no extra overrides | runs: fits on the validation split with the dataset label map (199 s vs 709 s on the training split) |
| DeepGOPlus replication E2 (`deepgoplus_ensemble.py combine`) | identical scores (max diff 0; only row order changes) |

Meta-learner, test MFO Fmax (three ProteinCNN seeds; plain mean 0.457):

| forest | fit on | Fmax |
|---|---|---|
| 4 trees, depth 4 | training split | 0.372 |
| 4 trees, depth 4 | validation split | 0.363 |
| 100 trees, full depth | validation split | 0.446 |

## Reproduce

The combiners this audit rejected were removed in `c50452e` (branch
`fix/ensemble-deepgoplus`), so `compare_combiners.py` needs the code at `5e1226c`.

```bash
experiments/ensemble_audit/run_combiner_audit.sh              # variants + evaluations
python experiments/ensemble_audit/collect_combiner_audit.py    # this table
```
