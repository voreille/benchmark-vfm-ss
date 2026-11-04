# OOD / uncertainty for the SPIE full paper

Branch `exp/ood-spie`. The paper is in `papers/spie-uncertainty-overleaf` (its own Overleaf
git, gitignored here).

## Goal
The short paper reports results from a master student's code (repo `MT-uncertainty-vit`, her
code in `src_malka/`; the nnU-Net side is in a second repo, `nnunet-uncertainty-benchmark`,
not available here). For the full paper:
1. redo the experiments in `pathseg` with **one protocol for every method** (her results folder
   is not available, so we will not reproduce her numbers: her protocol below is a reference
   for design decisions, not a target);
2. extend it to **pixel-wise** OOD for the representation-space scores (today they are
   token-level), so they can be compared with nnU-Net and the output-space scores at the
   same resolution.

## Her protocol (as read from her code, 2026-11-04)
Paths are relative to `MT-uncertainty-vit/src_malka/`.

### Data
- IGNITE H&E, 16 classes for the vFM models (ignore 255, background 0). nnU-Net uses the
  toolkit labels: 0 unannotated (ignore), 1 background, 17 labels (`metrics_utils2.py:74`).
- Two preprocessed versions are used: the standard `fss/ignite` (on the NAS) and her
  `data_preprocessed_with_context` (`pathseg/preprocessing/ignite/prepare_withcontext.py`: the
  ROI with surrounding context, labels inside the ROI only). Which one produced each table is
  **unknown**: the `run_inference.sh` ID runs use `fss/ignite`, while the artefact and semantic
  OOD runs use `with_context`.
- Models: fold 0 for MCD and TTA, folds 0–4 for the H0 ensembles. 448×448 crops, inference
  through the old `pathseg` window/stitch (`window_imgs_semantic` / `revert_window_logits_semantic`).

### Output-space scores (`metrics_utils2.py:181`, `inference_lightning_dropout.py:1165`)
- `p_mean`: mean of softmax over samples. `H_pred = H(p_mean)`, `H_mean = mean_t H(p_t)`,
  `MI = max(H_pred - H_mean, 0)`, `inv_conf = 1 - max p_mean`.
- **Energy under MCD = mean over samples of `-logsumexp(logits_t)`**, not the energy of the
  mean logits.
- MCD: dropout layer(s) in the decoder only, p = 0.1, T = 20.
- **TTA (the short paper's numbers): `tta_family custom` = random hflip (p 0.5) +
  brightness ±0.125, contrast ±0.5, saturation ±0.5, hue ±0.05 (each p 0.5), T = 20**
  (`inference_lightning_tta.py:400`, `sh/run_inference.sh`). The paper says "reversible
  flip-and-rotation": **wrong, fix in the full paper**. `inference_lightning_tta2.py` adds vflip,
  rot90, HED and HSV for an ablation (`tta_additionalexperiments/test_plan.txt`).
- nnU-Net: the provided 5-fold ensemble, with **per-fold temperature scaling** (fitted on the
  validation fold, 30k pixels, NLL) — `complete_temperaturescaling_perfold.py`. Whether the
  nnU-Net ECE in Table 1 is before or after scaling is **unknown**.

### ID metrics (`metrics_utils2.py:1120`, `:1396`)
- Dice micro and macro from the global confusion matrix, excluding ignore **and background**.
- **ECE: 20 equal-width bins, computed per image, then averaged over images** (not pooled).
  Background is included (only ignore is masked).
- Error-detection AUROC: positives are `pred != gt` on non-ignore pixels; **pixels pooled
  over images, with at most `auroc_max_px` (100k vFM; 200k in the nnU-Net run names) sampled
  per image**, seed 42.

### Synthetic artefacts (`generate_artifact_images.py:1435`)
- Test ROIs **drawn with replacement**, `n_modify` of them, split evenly over the types; v6
  command: 102 images over 6 types (black_occlusion, synthetic_fold, marker_blob,
  local_air_bubble, local_defocus_blur, local_brightness), i.e. about **17 images per type**.
  The paper's table shows 5 of them. Version v4 is also in use for the embedding runs.
- Operators adapted from Histopath-C (her local clone, not available here); the binary
  artefact mask is saved per image.
- Watch out: `apply_synthetic_fold` is defined 3 times (`:554`, `:636`, `:868`), so the last
  one is used.
- **Output-space artefact AUROC: computed within each image** (artefact pixels vs every other
  pixel of the same image, including background and ignore), with at most 50k pixels sampled,
  **then averaged over the images of each type** (`inference_lightning_dropout.py:2810`,
  `summary_ood.py:294`).

### Semantic OOD (leave Mucus/Plasma/Fluids out)
- Label 10 (vFM indexing) removed from the training labels, fold 0
  (`leave_one_out/metadata_excludingclass.py`). Test positives: pixels with gt = 10, on test
  images (`leave_one_out/leave_one_out_datamodulecreation.py:27`, `with_context` data). The
  rest is the same per-image mask pipeline as for artefacts.

### Representation-space scores (`residual_score.py`)
- Reference: train-split token reservoir (≤ 5000 tokens per class, ≤ 50 per tile), purity ≥ 0.9,
  labelled tokens only (`:220`). Test OOD tokens: all of them, no purity filter (`:233`),
  capped at 50k tokens by the reservoir.
- `StandardScaler` on the train set, then:
  - residual = L2 norm of the projection on the **last 30 components of the full PCA**
    (`:1075`);
  - kNN PCA: mean Euclidean distance to k = 30 neighbours in the first 50 PCA components;
  - kNN (z): the same in the standardised space (`:1095`, `:1114`).
- Labels: a token is an artefact token if `artifact_fraction >= 0.95` (`:251`). AUROC is
  **pooled over tokens**, with three comparisons (`:835`): artefact vs tokens from clean ID
  images, artefact vs non-artefact tokens of the same corrupted image, and non-artefact OOD vs
  ID. **Which one went into Table 2 is unknown.**
- Embedding: the encoder output (`embeddings`); the penultimate decoder layer was also tried.
- Tiling: her "no overlap" runs (tile 448, the name `NOOVERLAP`) are the recent ones; some
  older runs use stride 224.

## Our protocol (decisions, 2026-11-04)
- **Data:** IGNITE *with context* (the input nnU-Net sees), at least for evaluation; metrics
  only on labelled pixels.
- **Pixels counted:** labelled pixels only (ignore / unannotated excluded) for every metric,
  artefact AUROC included.
- **AUROC:** report both: within-image, averaged over images, and pooled over all pixels.
- **Artefacts:** 50 or 100 images per type, to decide (100 is possible without replacement:
  the test set has 138 ROIs).
- **Token-to-pixel (first baseline):** bilinear upsampling of token scores to pixel
  resolution, the way the logits are upsampled. The final choice will be made empirically.
- **Calibration:** report every model both uncalibrated and with temperature scaling (fitted
  on validation).

## Things that make the short-paper comparison unfair (to fix in the full paper)
1. **Resolution:** output scores are evaluated per pixel, embeddings per token (already said
   in the paper).
2. **Protocol:** output artefact AUROC is within-image and averaged over images; embedding
   AUROC is pooled over tokens, maybe against tokens from other images. Those are different
   quantities, not only different resolutions.
3. **Pixel set:** output artefact AUROC includes background and ignore pixels; embedding
   tokens are artefact fraction ≥ 0.95 only (the mixed tokens on the borders are dropped).
4. **Sample size:** about 17 images per artefact type; one draw, with replacement.
5. TTA described wrongly in the paper (colour jitter, not rotation).

## Open questions for the user
- nnU-Net inference code (from `nnunet-uncertainty-benchmark` or wherever it lives): needed to
  run the baseline the same way as the vFM models.
- Our own protocol, to decide: data version, artefact set (size, draws), AUROC definition
  (within-image or pooled, which pixels count as negatives), calibrated or not.
- How to bring token scores to pixels (bilinear or nearest upsampling, or pixel-level kNN as
  in `scripts/fit_ood_knn.py`): evaluation choice, decide before running.
