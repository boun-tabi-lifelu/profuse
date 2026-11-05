# Evaluation robust to ontology-derived gains

A change in averaging or IA weights cannot identify whether a target arose from a new protein annotation or a new GO edge. Recommended primary evaluation: hold the scoring ontology fixed, re-propagate the t0-known set under that same propagation policy, and exclude its closure from both targets and predictions before calculating PK scores. This is a correction to evaluation eligibility; existing Fmax/weighted micro Fmax can then be retained.

For a chosen common propagation operator C (including any frozen evaluation-graph re-propagation), define per protein K*=C(A0), Y=C(A1)−K*, and P_tau*=C(P_tau)−K*. Use identical relation rules, identifier mappings, and terms of interest for all three closures. Remove known terms after propagation so propagation cannot reintroduce them. Evaluate only protein-aspect pairs with nonempty Y, and report the resulting cohort size alongside scores. Freeze IA weights from an explicitly declared training snapshot. Mapping terms absent from the chosen graph requires a published policy.

With only distributed propagated t0 labels K0 and distributed PK targets D, an approximation is Y=D−C(K0), P*=C(P)−C(K0). This removes graph-recoverable targets without rewriting the source files, but is not a full raw-annotation reconstruction: it cannot restore information lost from those files, identify original direct assertions, or recover proteins omitted from the distributed PK cohort. A G1 update control must use the same propagation policy as C for the guarantee of zero residual ontology-only recovery. Using a later prediction graph than C can introduce additional predictions; they should not be confused with a test of this guarantee.

The choice of common graph still affects what labels can be expressed. This evaluation removes mixed-graph leakage; it does not guarantee identical scores under every GO release. A frozen graph chosen in advance is preferable for longitudinal comparisons, with a clear policy for newly introduced terms.

Supplementary diagnostics can include unweighted and IA-weighted scores, per-term concentration of recovered IA, term-macro performance on a prespecified supported term set, paired protein/taxon-aware uncertainty, and a leave-one-major-term-out sensitivity analysis. These diagnose concentration but cannot replace the known-closure exclusion. Protein-macro Fmax already remains high for the ontology-update baseline (March BPO 0.670, CCO 0.697, MFO 0.462). Capping IA or changing averaging changes the scientific weighting rather than isolating annotation novelty. Avoid selecting a blacklist of terms after seeing benchmark results as the principal correction.

## Controlled edge attribution

Shares are reductions in baseline true-positive IA when only the specified new March edges are removed, with the original distributed targets held fixed. First denominator: all TP IA recovered by the March baseline in that aspect. Second denominator: all distributed target IA in that aspect.

| Aspect | New edges into | Edge count | Share of recovered IA lost | Share of all target IA lost |
|---|---|---:|---:|---:|
| BPO | GO:0010496 intercellular transport | 66 | 95.85% | 36.70% |
| CCO | GO:0005576 extracellular region | 4 | 86.65% | 25.30% |
| MFO | GO:0140104 molecular carrier activity | 1 | 47.65% | 14.89% |
| MFO | GO:0140522 fusogenic activity | 1 | 20.52% | 6.41% |
| MFO | GO:0043168 anion binding | 5 | 6.65% | 2.08% |
| MFO | All three MFO groups together | 7 | 74.81% | 23.37% |

Term-label shares differ from edge-attributable shares. Molecular carrier activity labels themselves account for 48.79% of recovered MFO IA and 15.24% of all MFO target IA; removing its one new edge loses 47.65% and 14.89%, because alternative implication paths/seeds preserve some labels. Anion-binding edge removal also removes downstream propagated gains in other ancestor terms, so its causal edge share exceeds the label share of anion binding alone. Joint ablation is measured directly; individual interventions must not be assumed additive.

Source artifacts: `results/ontology_culprits/edge_ablations.tsv` and `top_recovered_terms.tsv`. The set-based scorer reproduces prior full-precision baselines and agrees with the pinned evaluator at its saved precision.

The official PK evaluator already has protein-specific known-term exclusions: https://github.com/claradepaolis/CAFA-evaluator-PK/ . The proposal is to supply an ontology-consistent known closure, rather than changing the meaning of precision and recall. GO propagation depends on relation semantics: https://geneontology.org/docs/ontology-relations/ .
