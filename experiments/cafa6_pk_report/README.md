# CAFA6 Partial-Knowledge ground truth: gains created by GO graph changes between t0 and t1

Gökçe Uludoğan · 27 September 2026
Data: *CAFA6/Kaggle Evaluation Data*, figshare [32861969](https://figshare.com/articles/dataset/CAFA6_Kaggle_Evaluation_Data/32861969) (published 2026-07-01)
Everything below can be regenerated with `reproduce_cafa6_pk_artifact.py` in this folder (§10).

## Summary

- **About half of the PK ground truth comes from GO structure changes, not new annotations.** The t0-known annotations and the t1 annotations were propagated with different GO releases. When the PK "gains" are computed as the difference between the two, every ancestor edge that GO added between those releases shows up as a new annotation.
- **3,303 of 6,951 PK proteins (48%) have no gains other than these.** By aspect, that is 1,539 of 3,046 in BPO (51%), 1,432 of 2,716 in CCO (53%) and 548 of 1,837 in MFO (30%). These terms carry 38%, 29% and 31% of the PK information accretion (IA) in BPO, CCO and MFO.
- **Two terms account for most of it.** GO:0010496 *intercellular transport* (IA 7.43) is a gain for 1,529 PK BPO proteins. GO:0005576 *extracellular region* (IA 3.12) is a gain for 1,455 PK CCO proteins.
  - The GO:0010496 case comes from a GO edit that was later reverted. GO 2026-03-25 added GO:0010496 as a parent of 66 terms, most of them *intra*cellular transport terms. GO removed it again by the 2026-08-05 release.
- **A predictor with no biological information scores highly on PK.** It only re-propagates each protein's t0-known terms through GO 2026-03-25. With the official PK command, it reaches **Fmax 0.670 (BPO), 0.697 (CCO) and 0.462 (MFO)**. With those terms removed from the ground truth, it scores about 0.
- **The winning submission moves from 0.5243 to 0.5601 on the cleaned PK.** GOAlpha's public final submission reproduces its private leaderboard score (0.52432 vs 0.52430). With the cleaned PK ground truth it scores 0.5601; its PK BPO rises from 0.269 to 0.401. Leaderboard places 4–10 lie within 0.014, so methods that gain different amounts from the cleaning could swap places (§6).
- **Using a later GO release for t1 would not fix it.** With GO 2026-08-05, where the GO:0010496 edit is reverted, at least 53% of PK CCO and 30% of PK MFO proteins would still have only spurious gains. BPO would pick up a new spurious term instead, GO:0160108 (IA 13.9), for at least 482 proteins. The no-biology predictor would still reach Fmax 0.37 to 0.70 (§7). The problem comes from using different graphs for t0 and t1, not from one GO error.
- **NK and LK are essentially unaffected.** At most 2.7% of annotations (7% of IA, in NK CCO) are involved.

## 1. Which graph propagated which set

The frozen evaluation graph is `go-basic.obo` 2025-06-01. According to the figshare README, the t0 annotations were propagated with GO 2025-10-10 (GOA) and GO 2026-01-23 (SwissProt). The README's link for the t1 graph points to release 2025-03-25, which does not exist on release.geneontology.org.

To identify the graphs, we checked which GO releases each distributed set is *closed* under. A set is closed under a graph when adding every ancestor in that graph (within `terms_of_interest`) adds nothing new.

We also compared the distributed `terms_of_interest` with the intersection of the frozen graph and each release. `classify_ground_truth.py` builds `terms_of_interest` exactly that way, from the frozen graph and the t1 graph.

| GO release | terms_of_interest vs (frozen ∩ release): terms differing | NK GT: missing ancestors / protein-aspects | LK GT | PK_known (t0) |
|---|---|---|---|---|
| 2025-06-01 (frozen) | 1,750 | 0 / 0 of 845 | 0 / 0 of 529 | 0 / 0 of 7,599 |
| 2025-10-10 | 887 | 0 / 0 | 0 / 0 | 58 / 57 |
| 2026-01-23 | 215 | 0 / 0 | 0 / 0 | 309 / 130 |
| **2026-03-25** | **0** | **1 / 1** | **0 / 0** | **4,417 / 3,687** |
| 2026-05-19 | 327 | 25 / 5 | 27 / 6 | 4,757 / 3,707 |
| 2026-06-19 | 353 | 50 / 29 | 34 / 13 | 5,306 / 4,018 |
| 2026-08-05 | 516 | 49 / 30 | 34 / 13 | 3,789 / 2,798 |

- **The t1 graph was GO 2026-03-25.** The distributed `terms_of_interest` (38,372 terms) is exactly the frozen graph ∩ GO 2026-03-25, and differs from every other release by 215 or more terms.
- **The t1 sets were propagated with it.** The NK and LK ground truth is closed under the frozen graph and also under GO 2026-03-25 (one NK ancestor is the only exception), but not under any later release. This fits t1 annotations being propagated with GO 2026-03-25 (the last release before GOA 2026-04-30) and then re-propagated with the frozen graph. The comment in `classify_ground_truth.py` mentions this re-propagation ("During re-propagation with frozen graph…").
- **The t0-known set never saw the GO 2026-03-25 edges.** PK_known is closed under the frozen graph, but under GO 2026-03-25 it is missing 4,417 ancestors across 3,687 of its 7,599 protein-aspects.
- **This is how the edges enter the PK ground truth.** `classify_ground_truth.py` takes the gains as the `right_only` rows of `dfk.merge(df2, how='outer')`. Ancestors that exist only in the t1 propagation therefore become PK gains.

Please confirm that GO 2026-03-25 was the t1 graph. The rest of this report assumes it was.

## 2. The GO changes involved

Compared with the frozen graph, GO 2026-03-25 changed the ancestor set of 2,245 shared terms and added 1,757 ancestor links. The table shows how the number of descendants of the four most affected terms evolved:

| GO release (data-version) | GO:0010496 intercellular transport | GO:0005576 extracellular region | GO:0140104 molecular carrier activity | GO:0140522 fusogenic activity |
|---|---|---|---|---|
| 2025-06-01 (frozen) | 3 | 84 | 26 | 1 |
| 2025-10-10 | 3 | 84 | 26 | 1 |
| 2026-01-23 | 3 | 85 | 27 | 1 |
| **2026-03-25** | **180** | **275** | **78** | **2** |
| 2026-05-19 | 179 | 275 | 78 | 2 |
| 2026-06-19 (2026-06-15) | 178 | 275 | 78 | 2 |
| 2026-08-05 (2026-07-26) | 3 | 275 | 78 | 2 |

The new direct edges below the most affected terms are listed in full in `results/new_edges_under_top_artifact_terms.tsv`:

- **GO:0010496 *intercellular transport*: 66 new children.** Examples are GO:0042147 retrograde transport, endosome to Golgi; GO:0006888 ER to Golgi vesicle-mediated transport; GO:0051170 import into nucleus; GO:0051168 nuclear export; GO:0030150 protein import into mitochondrial matrix; and GO:0008333 endosome to lysosome transport.
  - In 59 of the 66 cases, GO:0010496 was added as an extra `is_a` parent and the term kept all its original parents.
  - All of these edges were gone again in GO 2026-08-05, where GO:0010496 is back to its original three children.
- **GO:0005576 *extracellular region*: 4 new children.** These are GO:0030312 external encapsulating structure (which brings in cell walls), GO:0042597 periplasmic space, GO:0072562 blood microparticle and GO:0140392 extracellular protein-containing complex. This change is still present in GO 2026-08-05, so it looks deliberate. For CAFA6 it has the same effect.
- **MFO.** GO:0140104 molecular carrier activity gained GO:0005319 lipid carrier activity as a child. GO:0140522 fusogenic activity gained GO:0005484 SNAP receptor activity. GO:0043168 anion binding gained five lipid- and phosphopantetheine-binding children.

## 3. Size of the effect

For PK, a gain counts as an artifact if GO 2026-03-25 implies it from that protein's t0-known terms in the same aspect (from `PK_known.tsv`). For NK and LK there are no known terms. There, a term counts as an artifact if it is a leaf in the frozen graph but GO 2026-03-25 implies it from the protein's other ground-truth terms.

| setting | aspect | proteins | annotations | artifact annotations | share | IA share | proteins with only artifact terms |
|---|---|---|---|---|---|---|---|
| NK | MFO | 578 | 4,648 | 7 | 0.2% | 0.4% | 0 |
| NK | BPO | 155 | 2,717 | 3 | 0.1% | 0.4% | 0 |
| NK | CCO | 112 | 1,028 | 28 | 2.7% | 7.3% | 0 |
| LK | MFO | 193 | 1,422 | 14 | 1.0% | 3.3% | 0 |
| LK | BPO | 198 | 3,987 | 21 | 0.5% | 2.8% | 0 |
| LK | CCO | 138 | 1,352 | 15 | 1.1% | 3.6% | 0 |
| **PK** | **MFO** | 1,837 | 5,428 | 962 | 17.7% | **31.2%** | **548** |
| **PK** | **BPO** | 3,046 | 18,036 | 1,723 | 9.6% | **38.3%** | **1,539** |
| **PK** | **CCO** | 2,716 | 7,587 | 1,642 | 21.6% | **29.2%** | **1,432** |

The terms that are artifacts for the most PK proteins:

| aspect | term | name | proteins | IA |
|---|---|---|---|---|
| BPO | GO:0010496 | intercellular transport | 1,529 | 7.43 |
| CCO | GO:0005576 | extracellular region | 1,455 | 3.12 |
| MFO | GO:0140104 | molecular carrier activity | 257 | 7.78 |
| MFO | GO:0043168 | anion binding | 90 | 0.91 |
| MFO | GO:0036094 | small molecule binding | 83 | 3.09 |
| MFO | GO:0043167 | ion binding | 83 | 0.19 |
| MFO | GO:0140522 | fusogenic activity | 68 | 12.36 |
| CCO | GO:0140149 | non-collagenous component of interstitial matrix | 52 | 4.70 |

If these terms are removed, the PK set keeps 3,648 proteins: MFO 1,289, BPO 1,507 and CCO 1,284. The cleaned file is `results/May2026_groundtruth_PK_no_t1_propagation_artifacts.tsv`.

## 4. The GO:0010496 gains are not curated annotations

We checked the human GOA file for the t1 date, `goa_human.gaf.234` (2026-04-30):

| check | value |
|---|---|
| PK BPO proteins gaining GO:0010496 | 1,558 |
| of which human (present in goa_human 234) | 453 |
| human gainers with a direct GO:0010496 annotation (any evidence) | **0** |
| human gainers whose experimental BP terms imply GO:0010496 under GO 2026-03-25 | 450 |
| … under the frozen GO 2025-06-01 | 0 |
| direct GO:0010496 rows in the whole file | 1 (Q9Y5I7, TAS, 2021) |

The terms that bring in GO:0010496 are ordinary intracellular transport annotations. The most common are retrograde transport, endosome to Golgi (56 proteins); ER to Golgi vesicle-mediated transport (52); mRNA export from nucleus (40); and protein import into nucleus (37).

## 5. Effect on scores

As a probe, we built a predictor from each PK protein's t0-known terms. It takes all terms GO 2026-03-25 implies from them (within `terms_of_interest`), removes the known terms themselves, and assigns score 1.0. That gives 4,417 predictions and uses no sequence or biological information.

We scored it with the evaluation command from the figshare README, using CAFA-evaluator-PK at commit `e386b08`:

```
cafaeval go-basic.obo predictions/ May2026_groundtruth_PK.tsv -ia IA.tsv -known May2026_groundtruth_PK_known.tsv \
  -no_orphans -norm cafa -prop fill -toi May2026_groundtruth_terms_of_interest.txt -max_terms 500 -th_step 0.001
```

| ground truth | namespace | Fmax | precision | recall | wFmax |
|---|---|---|---|---|---|
| official PK | BPO | **0.670** | 0.980 | 0.509 | 0.678 |
| official PK | CCO | **0.697** | 0.999 | 0.535 | 0.697 |
| official PK | MFO | **0.462** | 0.970 | 0.303 | 0.467 |
| PK without artifacts | BPO | 0.000 | 0.030 | 0.000 | 0.001 |
| PK without artifacts | CCO | 0.001 | 0.013 | 0.000 | 0.001 |
| PK without artifacts | MFO | 0.002 | 0.023 | 0.001 | 0.001 |

The official PK BPO and CCO scores therefore largely reward reproducing the GO 2026-03-25 edge changes. A method trained on labels propagated with the frozen graph, as distributed on Kaggle, has no way to learn those edges. We don't have the leaderboard submissions, so we can't say how much the PK ranking changes. Rescoring the submissions against the cleaned PK file would show that directly.

## 6. Effect on the Kaggle leaderboard: the winning submission

GOAlpha, the 1st-place team (private leaderboard 0.52430), published its final submission as the output of the public notebook [`liuhc98/goalpha-final-prediction`](https://www.kaggle.com/code/liuhc98/goalpha-final-prediction). The notebook copies `final_goalpha.tsv`, with the comment `#private 0.52430`. It is the only final submission from a top-ranked team that we could find publicly.

The Kaggle score is the mean of `f_micro_w` over the nine setting × aspect cells. Scored with the official commands, this submission gives **0.52432**, against 0.52430 on the leaderboard. The table replaces only the PK ground truth with the cleaned version from §3:

| setting | BPO | CCO | MFO |
|---|---|---|---|
| NK | 0.464 | 0.575 | 0.766 |
| LK | 0.600 | 0.662 | 0.717 |
| PK, official | 0.269 | 0.309 | 0.357 |
| PK, cleaned | **0.401** | **0.374** | **0.482** |
| **mean of 9 cells** | official **0.5243** | cleaned PK **0.5601** (+0.036) | |

![BPO partial knowledge, weighted micro precision–recall, official vs cleaned PK](figures/goalpha_bpo_pk_pr.png)

*BPO PK precision–recall curves (weighted, micro-averaged; marker = Fmax point). The bottom row zooms into the dashed box.* GOAlpha's official value (Fmax 0.269, C = 1.000) matches the one shown for GOAlpha in the organizers' CAFA6 results presentation. The starred baselines are our own, built from ProFuSE's CAFA5-based training data, so `reproduce_cafa6_pk_artifact.py` does not regenerate them. They land close to the organizers' baselines: naive 0.041 vs 0.044, BLAST 0.038 vs 0.041.

- **The official PK ground truth pulls the winner's score down.** GOAlpha predicts GO:0010496 for only 8 of the 1,529 proteins for which it is an ontology-derived BPO gain. Those proteins count as zero recall.
- **The free CCO gains help GOAlpha too, but less than they help a frequency prior.** GOAlpha predicts *extracellular region* for 1,260 of the 1,455 proteins where it is an artifact (median score 0.58). Its CCO score still rises on the cleaned ground truth (0.309 → 0.374). A frequency prior falls on it instead (our naive: 0.199 → 0.141).
- **The winner's lead over the baselines is real.** On the cleaned BPO PK, GOAlpha scores 0.401, against 0.06–0.13 for the baselines.

**Would the ranking change?** The cleaned PK moves different methods by different amounts. On the nine-cell scale, GOAlpha gains 0.036. Among our baselines, DiamondScore gains 0.017, BLAST-kNN 0.009 and naive 0.000. Compare that with the leaderboard gaps:

| place | team | private score | gap to the place above |
|---|---|---|---|
| 1 | GOAlpha | 0.52430 | |
| 2 | protein_team | 0.48731 | 0.03699 |
| 3 | yuanllo153 | 0.44640 | 0.04091 |
| 4 | FrOzen777 | 0.43883 | 0.00757 |
| 5 | AyPy | 0.43468 | 0.00415 |
| 6 | Stefan Stefanov | 0.43424 | 0.00044 |
| 7 | alan chen + john hsu | 0.42902 | 0.00522 |
| 8 | Xiong Peng | 0.42796 | 0.00106 |
| 9 | evansrita | 0.42688 | 0.00108 |
| 10 | Bowen Jin | 0.42531 | 0.00157 |

- **Places 4–10 lie within 0.014 of each other,** and neighbouring gaps are as small as 0.0004. Differences in how much each method gains, of the size seen above, would be enough to reorder them.
- **Overtaking GOAlpha would take a large gain.** protein_team would have to gain about 0.073, twice what GOAlpha gains.

We could not check this further, because no other top-10 final submission is public. `score_submission.sh` (§10) rescores any submission file on both ground truths, so the leaderboard can be rescored in one pass.

## 7. Would a later GO release avoid it?

GO reverted the GO:0010496 edit, so one might expect a later release to solve the problem. To check, we estimated the PK ground truth that each release would have produced as the t1 graph:
- **Genuine gains:** the official PK ground truth with the GO 2026-03-25 artifacts removed (§3).
- **Spurious gains:** the terms that release implies from each protein's t0-known set, re-propagated with the frozen graph, within that release's own terms of interest (frozen ∩ release).

Scores come from the same score-1 predictor as §5, built from that release. Our scoring of it reproduces the cafaeval numbers on the official ground truth exactly (0.670 / 0.697 / 0.462).

| t1 graph | aspect | est. PK proteins | spurious-only proteins | spurious IA share | no-biology Fmax / wFmax |
|---|---|---|---|---|---|
| 2026-01-23 (last release before t0) | MFO | 1,470 | 181 (12%) | 6.4% | 0.22 / 0.22 |
| | BPO | 1,588 | 81 (5%) | 1.2% | 0.11 / 0.11 |
| | CCO | 1,329 | 45 (3%) | 6.1% | 0.12 / 0.10 |
| 2026-03-25 (used) | MFO | 1,837 | 548 (30%) | 31.7% | 0.47 / 0.47 |
| | BPO | 3,046 | 1,539 (51%) | 38.5% | 0.68 / 0.68 |
| | CCO | 2,716 | 1,432 (53%) | 29.2% | 0.70 / 0.70 |
| 2026-08-05 (GO:0010496 edit reverted) | MFO | ≥1,837 | ≥548 (30%) | 32.0% | 0.47 / 0.48 |
| | BPO | ≥1,842 | ≥335 (18%) | 29.9% | 0.37 / 0.46 |
| | CCO | ≥2,716 | ≥1,432 (53%) | 29.5% | 0.70 / 0.70 |

The 2026-03-25 rows are slightly above the §5 values (0.675 vs 0.670 in BPO). That is because the estimated ground truth also includes the roughly 90 predicted terms that were missing from the official file.

What changes with GO 2026-08-05:
- **CCO and MFO do not change.** The GO:0005576 and MFO edits (§2) are still in the graph.
- **BPO loses the GO:0010496 gains but gains a new artifact.** GO:0160108 *animal gross anatomical part developmental process* is a leaf in the frozen graph, with IA 13.9. Starting with the June 2026 release, it became the parent of about 230 development terms (3,007 descendants in 2026-08-05), such as skeletal system development and blood vessel development. It becomes a spurious gain for 482 PK proteins. Because its IA is so high, the weighted score stays at 0.46 even though unweighted Fmax falls to 0.37.
- **The 2026-08-05 numbers are lower bounds.** Only proteins in `PK_known` can be evaluated. A protein with no gains under GO 2026-03-25 isn't in that file, but it would become PK under 2026-08-05 if a later edit such as GO:0160108 creates a gain for it. Counting those needs the full t0-known set.

Even GO 2026-01-23 creates some spurious gains. `PK_known` is closed only under the frozen graph, so any release that differs from it adds gains. The difference has to be taken between two sets propagated with the same graph.

Full per-release results, including 2026-05-19 and 2026-06-19, are in `results/counterfactual_t1_graph.tsv` and `results/counterfactual_top_spurious_terms.tsv`.

## 8. Suggested fixes

1. **Propagate the known set with the same graph as t1 before taking the difference.** In `classify_ground_truth.py`, apply the t1-graph propagation plus frozen re-propagation to `dfk` exactly as it is applied to `df2`. That removes the terms flagged here; our cleaned file approximates the result. Switching t1 to a newer GO release does not help (§7).
2. **Alternatively, propagate both t0 and t1 with the frozen graph only.** Some t1 annotations use terms that are missing from the frozen graph. Map each of those to its nearest ancestors that do exist in the frozen graph, using the t1 graph only for that lookup, and then propagate. This keeps the information in new terms without importing edge changes between existing terms.
3. **Rescore the PK leaderboard** with the corrected ground truth, or publish PK results both with and without these gains.
4. **Fix the t1 graph link in the figshare README** (it currently points to 2025-03-25).

The same issue will arise in any later round, such as CAFA Forever/LAFA, whenever the t1 graph is newer than the graph used for the known set.

## 9. Caveats

- **Known set.** We treat `May2026_groundtruth_PK_known.tsv` as exactly the t0-known set used for classification.
- **Genuine assertions.** A term implied by t0-known annotations under GO 2026-03-25 could also have been asserted by a curator between t0 and t1. Even then, it adds nothing at the protein level, because the new graph already implies it from known annotations. The raw t1 GAF would be needed to separate the two cases. For GO:0010496 in human, §4 finds no direct assertions.
- **NK/LK definition.** The artifact rule used for NK and LK is a heuristic, and the numbers there are small.
- **Tested graphs.** Only the public GO releases listed above were tested. If a different snapshot was used for t1, the counts may shift slightly.
- **Counterfactual (§7).** These numbers are estimates built from the distributed files, not reruns of the pipeline. The genuine gains are taken from the GO 2026-03-25 run, so their own propagation under another release is not modelled. Proteins outside `PK_known` are not covered.

## Deadline-compatible ontology-update baseline

The January baseline has now been scored against the actual distributed PK benchmark (rather than the counterfactual targets in §7). Using GO 2026-01-23 gives weighted micro Fmax **0.003629 BPO, 0.076310 CCO, and 0.001427 MFO**, versus **0.552420, 0.451952, and 0.473651** with the March oracle control. It produces 309 predictions and recovers 254 of 31,051 distributed PK labels after evaluation propagation. See [the deadline baseline analysis](ontology_update_deadline.md) for definitions, outputs, and reproduction commands.

The latest archived release checked on October 12, 2026, GO 2026-08-05, gives weighted micro Fmax **0.022753 BPO, 0.450465 CCO, and 0.472454 MFO** on the same distributed PK targets. BPO drops after the GO:0010496 edit is reverted, while CCO and MFO stay close to March. These scores use the existing distributed ground truth; §7 instead estimates a different ground truth for each release. Details and artifacts are in the linked baseline analysis.

Controlled edge ablations and release-sensitivity checks are now available in [the culprit analysis](ontology_culprit_analysis.md). Removing only the 66 March edges into intercellular transport reduces the baseline BPO weighted micro Fmax from 0.552420 to 0.031173; separate edits explain most of the CCO and much of the MFO baseline signal.

## 10. Reproduction

**Requirements:**
- Python 3.8 or later, standard library only.
- About 230 MB of downloads: the figshare files except `test_sequences.fasta`, six `go-basic.obo` releases and `goa_human.gaf.234.gz`.
- Runtime: under a minute for the analysis once the inputs are downloaded, plus about 7 minutes for the optional cafaeval step with 16 threads.

```bash
python3 reproduce_cafa6_pk_artifact.py --work cafa6_pk_repro

# optional: score the re-propagation predictor (needs the PK-aware evaluator)
pip install git+https://github.com/anphan0828/CAFA-evaluator-PK.git@e386b08
python3 reproduce_cafa6_pk_artifact.py --work cafa6_pk_repro --cafaeval "$(which cafaeval)" --threads 16
```

The fork installs as `cafaeval` version 1.2.1, the same version number as the PyPI package. The PyPI releases (1.2.1 and 1.3.0) do not have `-known` or `-toi`.

**Rescoring a submission (§6).** `score_submission.sh` runs the official commands for NK, LK and PK, and PK again with the cleaned ground truth. It prints the nine `f_micro_w` cells and both means. It needs the `--work` directory produced above. For the GOAlpha submission, which is downloaded here with the Kaggle CLI (version 2 or later, API token configured):

```bash
kaggle kernels output liuhc98/goalpha-final-prediction -p goalpha     # submission.tsv, 2.2 GB
CAFAEVAL="$(which cafaeval)" bash score_submission.sh goalpha/submission.tsv cafa6_pk_repro 16
```

Scoring one full submission takes under 10 minutes with 16 threads. To rescore the whole leaderboard, loop over the submission files.

**Outputs** (in `cafa6_pk_repro/results/`):

| file | contents |
|---|---|
| `summary.md` | all tables in this report |
| `graph_versions.tsv` | per-release term and edge changes vs the frozen graph (§2) |
| `closure_test.tsv` | closure of the NK/LK ground truth and PK_known under each release (§1) |
| `artifacts_by_setting_aspect.tsv`, `artifact_top_terms.tsv` | §3 |
| `new_edges_under_top_artifact_terms.tsv` | the new GO edges behind the top artifact terms (§2) |
| `goa_human_234_direct_GO0010496.tsv` | direct GO:0010496 rows in human GOA 2026-04-30 (§4) |
| `May2026_groundtruth_PK_no_t1_propagation_artifacts.tsv` | PK ground truth with the artifact terms removed |
| `predictions/repropagate_t0_known_with_t1_graph.tsv` | the §5 predictor |
| `cafaeval_repropagation_predictor.tsv`, `cafaeval_*/` | §5 scores (only with `--cafaeval`) |
| `counterfactual_t1_graph.tsv`, `counterfactual_top_spurious_terms.tsv` | §7 |
| `cafa6_pk_repro/scores/<submission>/` (outside `results/`) | `score_submission.sh` output: per-setting cafaeval results (§6) |

**Inputs.** The figshare files are verified against their published MD5s. For reference, the other inputs had these MD5s when downloaded (2026-09-27):

| file | MD5 |
|---|---|
| go-basic 2025-10-10 | `53ed4030239c61fb6e8b1074da8a5113` |
| go-basic 2026-01-23 | `2e9bc07134d7e14d290e2403a942474f` |
| go-basic 2026-03-25 | `edef6334993050e2f86347e23bf37f18` |
| go-basic 2026-05-19 | `ac0e62d6ead77e98ccbca856c5aaf857` |
| go-basic 2026-06-19 | `2505dfd5f7158c757252c53059fcf2e5` |
| go-basic 2026-08-05 | `26de643e50af9a1588f9a31062348cc4` |
| goa_human.gaf.234.gz | `1ae813367f6e562d698fe039d5ceea80` |

**Ontology handling** matches CAFA-evaluator: `is_a` and `part_of` edges within one namespace, obsolete terms dropped, and the three roots excluded from the artifact counts.
