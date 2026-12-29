# Influential-Neighbor Deletion Test Plan

Committed BEFORE running. Never change a plan, threshold or pass rule after seeing results.

## QUESTION
Does losing **influential** neighbors matter more than losing others?

## DATA
- `chameleon`, `tolokers`, `reddit`.
- Same architecture, epochs, batch sizes and node rules as the fan-out sweep (`chameleon` all splits, others test only).

## INFLUENCE SCORE (for every edge `u -> v`)
- Train 3 separate reference full models, seeds `300-302`. Never use them for scoring agreement.
- Score = absolute change in `v`'s predicted-class logit when `u` is left out of `v`'s second-layer mean, holding first-layer embeddings fixed.
- Average the ranks over the 3 models. Report how well the models agree.

## ARMS
For every node `v` with degree `d >= 5`, permanently delete `m = floor(0.2 * d)` incoming edges from the **TRAINING** graph only:
- **TOP:** the `m` most influential
- **RANDOM:** `m` chosen at random, redrawn for each seed
- **LEAST:** the `m` least influential

Then train normally with fan-out `[5, 5]`, **8 seeds per arm (`400-407`)**.

## SCORING
- Explain on the original graph with one cached subgraph per node, using `saliency` and `gnnexplainer` (100 epochs). Compare with sweep full models `100-102`.
- For each node, remove from scoring every neighbor deleted in ANY arm or seed. `RANDOM` must draw from a fixed per-node candidate set of size `2m` (which may include `TOP` or `LEAST` neighbors) so enough neighbors remain.
- Use only nodes with at least `11` neighbors left, correct in all 3 full models, `11-500` in-neighbors, up to `300` nodes, seed `0`. Same nodes in all arms.
- Take the top `5` of the remaining neighbors. Use chance-corrected agreement as in the sweep, with `k = 5` and `d =` neighbors remaining. `gap = A_same - A_cross`.

## TEST
The unit is the trained model.
- **Primary:** mean gap `TOP > RANDOM`, one-sided, `10,000` label shuffles over the `16` models. Holm over the 6 cells.
- **SUPPORTED** only if it passes under BOTH explainers on at least 2 of 3 datasets.
- **Secondary:** `TOP > LEAST`. Also report full-inference accuracy per arm.
- Report every cell. This is run once.

## IMPLEMENTATION & CHECKS
- Add resume support.
- Unit tests for:
  1. edge deletion counts matching across arms,
  2. no deleted neighbor being scored, and
  3. influence scores matching a brute-force leave-one-out on a tiny graph.
- Smoke test on `chameleon` with `10` nodes and `1` seed per arm, then discard it.
- **STOP.** Report the number of eligible nodes per dataset and wait for approval.

## AMENDMENT 1 (after the chameleon smoke test, before any full run)
- Fixed a device bug that would stop tolokers and reddit after the first model.
- The leak unit test had no eligible nodes, so it passed without checking
  anything. It now uses a larger graph.
- Reference-model agreement is reported within each node
  (check_influence_agreement.py). The earlier pooled figure is inflated by
  differences in degree between nodes.
- Arms, nodes, scoring, tests and pass rule are unchanged.
