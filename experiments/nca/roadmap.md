# NCA baselines: roadmap

Status: paused since 2026-10-10 (merged into master; tag `mednca-variant-b`).

## Open items (2026-10-10)

1. Raw-weight (`current_model_state`) val numbers for `guv3jqtv` and `z46nm48t`, to go
   with the EMA numbers.
2. OctreeNCA batch 20 × 40k with `cross_entropy_dice` (the pair of `58pyapml`): not
   started.
3. Linear-probe / U-Net / ViT reference numbers in the same results table.
4. Decide `n_eval_runs` for the final numbers (1 = upstream, 8 = +0.5 pt for Med-NCA), then
   run test.
5. Improvement phase on the better NCA. Candidates are in `experiments/nca/literature.md`.
   This phase deviates from upstream on purpose, so its allowed deviations have to be
   agreed first. The faithful ports stay as their own rows.

## Follow-ups (not now)
- Learned 1×1 head on hidden channels; more NCA steps.
- Per-pixel variance over `n_eval_runs` as an uncertainty/QC map.
- Whole-ROI inference without tiling (NCA is local and translation-invariant).
