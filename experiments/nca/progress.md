# NCA baselines on IGNITE: progress (2026-10-10)

Summary of what we tried to add Neural Cellular Automata to the pathseg benchmark. The
details, deviation tables and checks live in `experiments/nca/mednca/README.md` and
`experiments/nca/octreenca/README.md`. This page only summarises them.

## Goal and setup

- Two NCA baselines, ported faithfully from the authors' code (MECLabTUDA) as
  `SemanticSegmenter`s:
  - **Med-NCA** (Kalkhof et al., IPMI 2023): 2 levels (×4), 64 steps per level.
  - **OctreeNCA** (Lemke et al., BMVC 2025): 5 levels (×2), 10 steps per level and 28 at
    the coarsest.
- Evaluation is the benchmark's, identical for every model: IGNITE tissue compartments
  (16 classes, 0.5 µm/px), fold 0, 448 px tiles, stride 224, the shared tiler, stitching
  and metrics.
- All numbers below are **val mIoU from one stochastic pass** (`n_eval_runs=1`), logged
  during training. There are no test numbers yet.
- Muscle (class 13) has IoU 0 for every model. It is in fold 0's training split (~2.1M px),
  but almost all from patient 52, while the validation Muscle is only from patient 59: a
  cross-patient generalisation failure, not a missing class. The data are kept as shipped.

## Timeline

| Date | Step | Outcome |
|---|---|---|
| 10-06 | Med-NCA port: backbone and two-level forward, parity test vs upstream (1e-5), sanity checks | Pass |
| 10-06 | **Variant A**: benchmark protocol (full-tile BPTT, `cross_entropy_dice`, AdamW 1e-4, grad checkpointing), `channel_n` 64 | Trained, but slowly: 0.315 at 39k steps after 19 h (`ogemw00x`) |
| 10-06 | Throughput: same function and `state_dict`, NHWC layout, folded convs, fused pad / conv+ReLU, `torch.compile` per step | 8.3× faster (0.079 → 0.656 it/s) |
| 10-06 | **Variant B**: authors' recipe (112 px fine-level crop, upstream Dice + BCE, Adam (0.5, 0.5), lr 1.6e-3, batch 20, `channel_n` 48) | **0.406** (`7ro3wqzo`), the best NCA so far |
| 10-07 | Hypothesis: Dice + BCE over present classes leaves absent-class channels untrained → rerun Variant B with `cross_entropy_dice` | 0.383 (`58pyapml`): refuted, the loss is not the bottleneck |
| 10-07 | Eval-time averaging, `n_eval_runs=8` on `7ro3wqzo` | 0.412 (+0.5 pt) |
| 10-07 | Level ablations at eval (`diagnose_levels.py`) | Fine level alone ≈ 0; coarse level very sensitive to its downscaling. Otherwise inconclusive without retraining |
| 10-08 | OctreeNCA port on the shared NCA base (`pathseg/models/nca.py`), parity test (1e-5), sanity checks | Pass. 47.8k params vs Med-NCA's 132.5k |
| 10-08 | First OctreeNCA runs, LR/EMA every 200 steps (one upstream epoch) | wandb val ≈ 0.03: **the EMA weights didn't work** at 200 epochs. Raw weights ≈ 0.30 at 18k. Runs stopped |
| 10-08 | Fix: LR decay and EMA every 20 steps (upstream's 2000 epochs in 40k steps) | **0.387** (`guv3jqtv`, batch 20 × 40k) |
| 10-08 | Data pipeline turned out to be the bottleneck (CPU augmentations on whole ROIs) → decoded `.npy` cache | Same pixels, 1.34× per worker |
| 10-09 | OctreeNCA at exact upstream batch and length (batch 3 × 400k) | **0.396** (`z46nm48t`), +0.9 pt for 2.2× the wall time |

## Results

| Model | Recipe | Loss | Params | val mIoU | Run |
|---|---|---|---|---|---|
| Med-NCA, Variant A | benchmark protocol | `cross_entropy_dice` | 213.5k | 0.315 (39k, stopped) | `ogemw00x` |
| Med-NCA, Variant B | authors' (crop) | `upstream_dice_bce` | 132.5k | **0.406** (0.412 with 8 runs) | `7ro3wqzo` |
| Med-NCA, Variant B | authors' (crop) | `cross_entropy_dice` | 132.5k | 0.383 | `58pyapml` |
| OctreeNCA | authors', batch 20 × 40k | `upstream_dice_bce` | 47.8k | 0.387 (EMA) | `guv3jqtv` |
| OctreeNCA | authors', batch 3 × 400k | `upstream_dice_bce` | 47.8k | 0.396 (EMA) | `z46nm48t` |
| OctreeNCA | authors', batch 20 × 40k | `cross_entropy_dice` | 47.8k | not started | |

Per-class val IoU (last validation of each run):

| Class | Med-NCA A | Med-NCA B | Med-NCA B (CE) | Octree b20 | Octree b3 |
|---|---|---|---|---|---|
| **mIoU** | **0.315** | **0.406** | **0.383** | **0.387** | **0.396** |
| 0 Background | 0.824 | 0.834 | 0.827 | 0.834 | 0.838 |
| 1 Tumor epithelium | 0.546 | 0.614 | 0.605 | 0.550 | 0.612 |
| 2 Reactive epithelium | 0.081 | 0.201 | 0.150 | 0.225 | 0.225 |
| 3 Stroma | 0.550 | 0.609 | 0.604 | 0.564 | 0.613 |
| 4 Inflammation | 0.224 | 0.464 | 0.392 | 0.280 | 0.371 |
| 5 Alveolar tissue | 0.333 | 0.459 | 0.435 | 0.445 | 0.495 |
| 6 Fatty tissue | 0.236 | 0.391 | 0.370 | 0.352 | 0.253 |
| 7 Necrotic tissue | 0.063 | 0.117 | 0.071 | 0.067 | 0.134 |
| 8 Erythrocytes | 0.169 | 0.326 | 0.249 | 0.117 | 0.312 |
| 9 Bronchial epithelium | 0.220 | 0.185 | 0.080 | 0.345 | 0.240 |
| 10 Mucus/Plasma/Fluids | 0.345 | 0.374 | 0.367 | 0.431 | 0.422 |
| 11 Cartilage/Bone | 0.438 | 0.528 | 0.592 | 0.689 | 0.633 |
| 12 Macrophages | 0.204 | 0.253 | 0.254 | 0.253 | 0.320 |
| 13 Muscle | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 14 Liver | 0.430 | 0.629 | 0.675 | 0.537 | 0.387 |
| 15 Keratinization | 0.370 | 0.509 | 0.457 | 0.506 | 0.489 |

## What we learned

- **The authors' recipe matters more than the architecture.** Med-NCA goes from 0.315
  (benchmark protocol) to 0.406 (authors' recipe). The two NCAs end within 1–2 pt of each
  other: Med-NCA 0.406 vs OctreeNCA 0.387–0.396. That is despite OctreeNCA having 2.8×
  fewer parameters and much more context (5 levels).
- **The paper's ranking doesn't carry over.** OctreeNCA beats Med-NCA on PESO (binary).
  On 16-class IGNITE it is slightly below. Published NCA work stops at about 10 classes.
- **The loss isn't the bottleneck (Med-NCA).** Benchmark CE + Dice is 2.3 pt below upstream
  Dice + BCE. The OctreeNCA CE run is still to do.
- **OctreeNCA's training budget isn't the bottleneck either.** 10× more weight updates
  (batch 3 × 400k) give +0.9 pt. The per-class differences (±10–20 pt) go both ways, so
  one seed can't separate the two.
- **Single-seed noise.** Classes such as Liver, Fatty tissue, Bronchial epithelium and
  Erythrocytes move by 10–20 pt between runs that differ by a single setting. The mIoU
  differences of ≤1 pt above should not be over-read.
- **Pitfalls hit along the way:**
  - EMA horizon vs run length: an NCA averaged over far-apart weights is not a working
    model.
  - CPU-bound data loading: whole-ROI augmentations.
  - LightningCLI silently applies the checkpoint's hparams over the CLI.
  - `/dev/shm` limits in the sandbox.

## Next steps as of 2026-10-08 (historical; current list in `roadmap.md`)
Variant B (`7ro3wqzo`): val mIoU 0.407, below the U-Net baseline. The weakest classes are
Muscle 0.00 (expected: fold 0's training Muscle comes almost only from patient 52 and its
validation Muscle only from patient 59, so no model generalises to it; the data are kept as shipped), Necrosis 0.12, Bronchial epithelium 0.19 and Reactive epithelium 0.20.
`n_eval_runs=8` gives only +0.5 pt (0.412). Level ablations (`diagnose_levels.py`, README):
the fine level fails without the coarse state; the rest is inconclusive without training.
1. **Done:** Med-NCA with `cross_entropy_dice` (`58pyapml`) reached val mIoU 0.383, below
   Dice + BCE (0.406). The absent-class hypothesis is refuted, and the loss is not the
   bottleneck (README → "Loss").
2. **OctreeNCA port: done** (2026-10-08, branch `exp/octreenca`; details and checks in
   `experiments/nca/octreenca/README.md`). **Current phase: train it** and compare it with Med-NCA
   under the same evaluation. The user launches the runs on the host.
   - First runs (`jd1vbzbz` CE + Dice, `2q9vrks3` Dice + BCE), stopped by the user at ~21k
     steps: their wandb val curves (~0.03) measure the **EMA weights, which didn't work with
     200-step epochs** (only 200 epochs in 40k steps; the EMA still held the initial weights).
     The raw weights reached ~0.30 at 18k (40 val batches), on par with Med-NCA (README →
     "EMA at our run length"). To evaluate raw weights: copy the checkpoint and set
     `state_dict = current_model_state`.
   - Fix (committed): the configs step the LR and the EMA every **20** steps, i.e. upstream's
     2000 epochs in 40k steps (deviation 4). Batch stays 20 (user's choice over exact upstream
     batch 3 × 400k). Rerun **both** configs from scratch: `ignite_octreenca_upstream.yaml`
     (`upstream_dice_bce`, the faithful row next to `7ro3wqzo`) and `_celoss` (pairs with
     `58pyapml`). Each run gives the EMA and the raw-weights number.
   - Training is data-bound (CPU augmentations on whole ROIs): the model alone does 2.4–2.9
     it/s, but 8 workers delivered ~1.1–1.4 it/s. The configs now read the decoded `.npy`
     cache (same pixels, 1.34× per worker; already built in `data/fss/ignite/*_npy`). Run with
     `--data.num_workers=16 --no_compile`. Model-only, eager was faster than `compile_step`
     at batch 20 (2.9 vs 2.4 it/s); check in a real run before changing it.
   - Batch 20 × 40k is 10× fewer weight updates than upstream (400k at batch 3); the
     rescaled intervals only match the schedule's shape. `ignite_octreenca_upstream_bs3.yaml`
     (exact upstream batch and length, ~8–12 h, ~14 workers) measures the cost against the
     batch-20 Dice + BCE run `guv3jqtv` (README → "Batch 20 × 40k vs upstream batch 3 × 400k").
   - Runs on the host: `guv3jqtv` (batch 20, `upstream_dice_bce`, started 2026-10-08) and
     `z46nm48t` (batch 3 × 400k, started 2026-10-09). The batch-20 `_celoss` rerun has not
     been started yet. Val curves: `experiments/read_wandb_history.py`.
   - Record val mIoU and per-class IoU in both READMEs' results tables.
3. Then improve whichever of the two works better. Candidate changes, with sources:
   `experiments/nca/literature.md`. That phase deviates from upstream on purpose: before
   starting it, add its allowed deviations to this file with the user. The faithful ports
   stay as their own benchmark rows.
4. Final test numbers: decide `n_eval_runs` (1 = upstream, 8 = +0.5 pt), and fill the
   results tables.
