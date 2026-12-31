# SOFIA Follow-Up Tests Plan (Tests A–G)

> **Provenance Notice:** These tests (A through G) were planned **after** seeing the results of the controlled fan-out sweep (`FANOUT_PLAN.md`, `outputs/fanout_sweep/`) and the influential-neighbor deletion test (`INFLUENCE_PLAN.md`, `outputs/influence_test/`). They are committed to Git before any result from Tests A–G exists. Never backdate commits or change a plan, threshold, seed, or node rule after seeing a result.

---

## Original Plan Specification (Verbatim)

```
=== RULES ===
1. Commit TESTS_PLAN.md (this full text) before any result below exists. State
   in it that these tests were planned after seeing the fan-out sweep and the
   influence test. Never backdate. Commits are pushed only from the e: repo.
2. Never change a plan, threshold, seed or node rule after seeing a result.
   Each test runs once. Report every cell, including failures.
3. Never overwrite outputs/fanout_sweep or outputs/influence_test.
4. Reuse the sweep's nodes, cached subgraphs, explainer seeds, 100 GNNExplainer
   epochs and chance-corrected top-10 agreement A unless stated otherwise.
5. Datasets: chameleon, tolokers, reddit. Explainers: saliency, gnnexplainer.
   A "cell" is one dataset x explainer.
6. Permutation tests: one-sided, 10,000 shuffles, trained model as the unit.
   Also report effect sizes with 95% bootstrap intervals over trained models
   (Test C: over nodes).
7. "Supported" for A, B and C = passes under BOTH explainers on at least 2 of
   3 datasets. In the plan, write what we conclude for yes, no and mixed.
8. All scripts need resume support, atomic saves, unit tests, and a separate
   smoke-test folder that a full run can never resume from.

Notation: FF = mean A between full models; SS = between sampled models at the
same fan-out; FS = between full and sampled models. Different-model pairs only.
gap = FF - FS.

=== TEST F: FALSE DRIFT (descriptive) ===
Group A = sweep full models 100-102. Group B = influence-test reference models
300-302. First verify both groups had identical training settings.
F0 (all datasets): gap = agreement within A - agreement between A and B.
   Expected near 0.
F1 (all): on up to 500 nodes with at least 2 neighbors, raw top-10 Jaccard;
   report Spearman(degree, 1 - Jaccard between A and B). Repeat for nodes with
   more than 10 neighbors using chance-corrected agreement.
F2 (chameleon, tolokers; saliency only): replace the within-A baseline with
   one model re-explained after Gaussian feature noise, std 0.001, 0.01, 0.1.
   Report the A-vs-B gap at each level.
F3 (chameleon, tolokers): train 3 full models with ONE full-batch step per
   epoch, seeds 500-502, same epochs. Report their gap against A and accuracy.
F4 (all): for the 10 ways to split the 6 full models 3 vs 3, paired Wilcoxon
   across nodes on within- vs between-group agreement. Report the share with
   p < 0.05. Note that the splits overlap.
F5 (all): recompute the gaps of the [5,5] and [2,2] sweep models using the
   [25,25] models as the control. Compare with the true gaps.

=== TEST G: KNOWN DRIFT (descriptive) ===
1. Using the explanations of models 300-302, for r = 0, 1, 2, 3, 5 replace r
   random top-10 neighbors of each node with random neighbors from outside its
   top 10. Repeat 200 times.
2. Expected overlap with a full model in group A, where o is the original
   overlap and d the number of neighbors:
   o - r*o/10 + r*(10-o)/(d-10). Convert it to the expected gap.
3. Report the average error of the measured gap, and whether it rises with r.
   Repeat with raw Jaccard.
4. Add the detection-limit simulation: 4 levels x 5 models, linear rise,
   per-level SDs from the sweep CSVs, 80% power, alpha 0.05 and 0.05/6.

=== TEST A: SHIFT OR NOISE (no training) ===
1. Re-explain the 3 full and 20 sampled sweep models. Save the score of every
   direct in-neighbor.
2. Recomputed mean gaps must match the sweep CSVs within 0.005 for every
   model. If not, STOP and report.
3. Per fan-out: shift = (FF + SS)/2 - FS; noise = (FF - SS)/2. Assert that
   shift + noise = gap.
4. Primary: positive slope of shift over levels 0,1,2,3 (25,10,5,2). Shuffle
   fan-out labels across the 20 sampled models and recompute SS, FS and shift
   each time. Holm over 6 cells.
5. Descriptive: slope of noise; gap after averaging neighbor ranks over the 5
   sampled models.

=== TEST C: WARNING SIGN (no training, uses Test A) ===
At [5,5] and [2,2]:
1. Alarm per node = 1 - mean agreement among sampled models 200-202.
2. "Unreliable" = the 20% of nodes with the lowest mean agreement between
   sampled models 203-204 and the 3 full models.
3. Baselines: degree, and 1 - mean predicted confidence of 200-202.
4. ROC-AUC averaged over the two fan-outs, 2,000 node bootstraps. Pass if the
   95% interval of (alarm - best baseline) is above 0. Re-pick the best
   baseline inside each bootstrap.
5. Also report the AUCs with per-node gap as the target.

=== TEST B: REPAIR (short training) ===
1. Start from the saved [5,5] and [2,2] models, seeds 200-204. Two arms from
   identical weights, 10 extra epochs each:
   REPAIR = full neighborhood (reddit: train_exact_full)
   CONTROL = the original fan-out
   Same learning rate, batch size, fresh Adam, and random seed = seed + 400.
2. Primary: gap REPAIR < CONTROL after 10 epochs, averaged over the two
   fan-outs. Shuffle arm labels within each fan-out. Holm over 6 cells.
3. Descriptive: gap before and after 2 and 5 epochs, share of the gap removed,
   training time, and full-inference accuracy (tolokers: also ROC-AUC).

=== TEST D: HOW FAR IT EXTENDS (chameleon, tolokers) ===
Same training loop, epochs, node rules and trend test as the sweep. 8 partial
models per level, seeds 200-207.
D1: 2-layer GAT, hidden 64, 1 head, add_self_loops=False, linear skip
    connection from each layer's input. 3 full GAT models (100-102) choose the
    nodes. Fan-outs [25,25] [10,10] [5,5] [2,2].
D3: GraphSAGE, reusing the sweep's full models and nodes. In every training
    batch take the full neighborhood, then keep each edge with probability
    q = 0.75, 0.50, 0.25, 0.10, redrawn per batch.
- Explain and evaluate on the complete graph. Report accuracy (tolokers: also
  ROC-AUC) at every level.
- Primary: gap rises with the level. Holm over 8 cells. A setting is supported
  if at least 3 of its 4 cells pass.
- If a full model is no better than predicting the largest class, or its
  ROC-AUC is below 0.6, mark it uninformative; it counts as not passed.

=== TEST E: PREDICTING DRIFT (descriptive, no training) ===
1. Hidden share H: fan-out = 1 - mean(min(f,d)/d) over the selected nodes;
   edge dropping = 1 - q.
2. Per cell, fit a non-decreasing isotonic curve of mean gap on H using ONLY
   the 4 GraphSAGE fan-out levels. Interpolate linearly; hold the ends constant.
3. Predict D1 and D3 without refitting. Report the mean absolute error next to
   a baseline that always predicts the average GraphSAGE gap.
```

---

## Pre-Specified Decision Interpretations (Rule 7)

For Tests **A**, **B**, and **C**, **"SUPPORTED"** requires passing under **BOTH** explainers (`saliency` and `gnnexplainer`) on at least **2 of 3** datasets (`chameleon`, `tolokers`, `reddit`).

- **Test A (Shift vs Noise):**
  - **YES (supported):** Aggressive sampling introduces a systematic *directional shift* in explanations away from the full-model explanation, not merely extra run-to-run variance.
  - **NO (0 datasets pass both explainers):** Observed drift is indistinguishable from increased seed-to-seed variance (noise) around the full-model explanation.
  - **MIXED (1 dataset or single-explainer cells only):** Sampling drift has a systematic shift component in specific dataset–explainer regimes, but not reliably across the benchmark.
- **Test B (Short Full-Neighborhood Repair):**
  - **YES (supported):** 10 epochs of full-neighborhood fine-tuning significantly reduces explanation drift relative to matched continued sampling.
  - **NO (0 datasets pass both explainers):** Explanation drift caused by sampled training is not reversed by 10 epochs of full-neighborhood fine-tuning.
  - **MIXED (1 dataset or single-explainer cells only):** Short repair partially recovers explanations in some settings, but is not universally effective across datasets and explainers.
- **Test C (Disagreement Warning Sign):**
  - **YES (supported):** Seed-to-seed disagreement among sampled models (`200–202`) reliably flags nodes whose explanations diverge most from full models, outperforming both node degree and model confidence.
  - **NO (0 datasets pass both explainers):** Sampled-model disagreement adds no reliable predictive value beyond simple degree/confidence baselines.
  - **MIXED (1 dataset or single-explainer cells only):** Disagreement is an informative warning signal in some regimes, but should not be claimed as a general detector.
- **Test D (Generality across GAT / Edge Dropping):**
  - Evaluated separately for **D1 (GAT)** and **D3 (Edge Dropping)** over 8 cells (Holm). A setting is supported if **at least 3 of its 4 cells** pass (uninformative full models count as not passed).


## AMENDMENT 1 (after 10-node chameleon smoke tests, before any full run)
The smoke tests printed results for 10 nodes. No change below was chosen
because of those numbers.
- Test A: fan-out labels are shuffled within each seed, not across all 20
  models. Models sharing a seed share their starting weights.
- Test B: crash fixed (models are copied before being explained), optimizer
  state is saved for resuming, and Reddit is explained only at epochs 0 and 10.
- Test D1: no attention dropout, because it hides neighbors at random even in
  the full model.
- Test D: separate cache folder per dataset (tolokers could load chameleon files).
- Smoke tests and full runs can no longer share an output folder.
- Test E: D1 uses the degrees of D1's own nodes.
- Test F5: same-seed model pairs are skipped.
- Tests F0, F3 and D: 95% intervals added, as the plan required.
- Test G: faster, more precise detection-limit simulation.
- Identical explanations are shared between tests to save time.
- Hypotheses, pass rules, seeds and node rules are unchanged.
