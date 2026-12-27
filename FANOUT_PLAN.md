# Fan-Out Sweep Plan

Committed BEFORE running. Do not change the plan after seeing results.

## HYPOTHESES
- **H1 (primary):** the explanation gap grows as fan-out shrinks.
- **H2 (secondary):** that growth is steeper for higher-degree nodes.

## DATA
- `reddit`, `chameleon`, `tolokers`.

## MODELS
Existing 2-layer GraphSAGE and config, all trained fresh.
- 3 full models, seeds 100-102 (`reddit` capped at `[500, 500]`).
- 5 sampled models, seeds 200-204, at each of `[2, 2]`, `[5, 5]`, `[10, 10]`, `[25, 25]`.
- Same epochs at every level. Report accuracy (`tolokers`: also ROC-AUC).

## NODES
- Test nodes, 11-500 unique in-neighbors (no self-loops), correct in all 3 full models. Do not filter on sampled models.
- Draw up to 500 (`reddit`: 300), seed 0. Save the IDs and use the same nodes everywhere.

## EXPLANATIONS
`saliency` and `gnnexplainer` (100 epochs).
- Cache ONE explanation subgraph per node and reuse it for all models.
- Reset the explainer seed per node.
- Rank only direct in-neighbors in that subgraph; keep exactly 10.

## OUTCOME (per node)
- `d` = in-neighbors available, `o` = overlap of the two top-10 sets
- `A = (o/10 - 10/d) / (1 - 10/d)` (chance-corrected agreement)
- `A_same` = mean over the 3 full-full pairs
- `A_cross` = mean over the 3 full models vs one sampled model
- `gap = A_same - A_cross`. Drop no nodes. Report SOFIA as secondary.

## TESTS
The unit is the trained model, not the node.
- **H1:** mean gap per sampled model (20 values). Spearman against aggressiveness (`25->0`, `10->1`, `5->2`, `2->3`). One-sided p from 10,000 shuffles of the fan-out labels across the 20 models.
- **H2:** per model, `Spearman(degree, gap)` across nodes, then the same test.
- Holm correction over the 6 dataset x explainer cells, separately for H1 and H2.
- A hypothesis is **SUPPORTED** only if it passes under BOTH explainers on at least 2 of 3 datasets.

## OUTPUT
- Every cell including nulls, mean gap and SD per fan-out, raw CSVs.
- Smoke-test with 1 seed and 10 nodes on `chameleon`, discard that output, then run `chameleon`, `tolokers`, `reddit`.

## AMENDMENT 1 (after the 10-node smoke test, before any full run)
- Full models use the same mini-batch loop, batch size and epochs as sampled
  models (512; reddit 256 for all). Before, full models took one full-batch
  step per epoch, so optimization differed as well as fan-out.
- Chameleon nodes come from all splits, because only 51 test nodes were
  eligible in the smoke test. Tolokers and reddit stay test-only.
- Hypotheses, outcome, tests and pass criteria are unchanged.

## AMENDMENT 2 (after chameleon and tolokers, before any reddit result)
- Reddit full models now train on the exact, uncapped neighborhood instead of a
  [500, 500] cap. The capped version needed about 17 days per model.
  Same architecture, batch size (256), epochs and seeds.
- Reddit can resume after an interruption.
- Hypotheses, nodes, outcome, tests and pass criteria are unchanged.
