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
Provenance: the short paper's numbers come from her thesis, not from this repo. Her code as
read: `MT-uncertainty-vit` @ `dfaa0fb` and `MT-uncertainty` @ `5727a62` (each a single
"Initial commit"; GitHub `malkasalvadorarboleda/MT-uncertainty`).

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

### nnU-Net side (repo `MT-uncertainty`, `src/`; read 2026-11-04)
- Model: the IGNITE toolkit's
  `nnUNetTrainerV2_BN_pathology_DA_ignore0_hed005__nnUNet_RGB_scaleTo_0_1_bs8_ps512`
  (nnU-Net v1), folds 0–4, `model_best`. Input: the `_with_context` PNG / 255. Ensemble = mean
  of the fold softmaxes; `H_mean`, MI and energy as on the vFM side (energy is averaged over folds).
- Two inference versions:
  - `inference_ignite_cv5_baseline.py`, `cv5_inference_metrics2(_ood).py`: **one forward pass
    on the whole image** (`trainer.network(x)`). No sliding window, no Gaussian, no mirroring.
  - `cv5_inference_metrics2_ood_overlap.py:538` (the later one, "ESTE ES EL SCRIPT BUENO"):
    **nnU-Net-style sliding window**: patch 512, step 0.5, Gaussian σ = 1/8, constant zero
    padding, softmax per tile and then a Gaussian-weighted mean of the probabilities, AMP.
    **No mirroring** (nnU-Net's own inference mirrors by default).
  - Which one produced the short paper's numbers: unknown.
- **Channel 0 (unannotated, the ignore label) stays in the softmax**: 17 channels, argmax over
  all of them (`:1298`). Entropy, inv_conf and energy therefore include a channel that was
  never a target (only pushed down as a negative by the CE, if the ignore is implemented as a loss mask; to verify), while the vFM models have 16 classes.
- Temperature: one T per fold, fitted on that fold's validation images, 30k pixels, NLL, on
  tiled logits (`complete_temperaturescaling_perfold.py`, `temperatures_perfold_overlap.json`).
  T is applied per tile before the softmax.
- nnU-Net TTA (`tta_inference_metrics2_calibrated_ood_overlap.py`, fold 0): **nnU-Net's
  pathology colour transforms (HED, HSV, …) + flips + rot90**, inverted on the probabilities.
  **Not the same family as the vFM TTA** (hflip + torchvision colour jitter).
- Also there: conformal prediction (`aps_cp_inference.py`, `conformal_prediction_utils.py`),
  WSI scripts. Not used in the short paper.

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

## Tasks (2026-11-04)
### 1. New patient-level split (do first: everything else trains on it)
Facts (`data/fss/ignite/metadata.csv`, checked 2026-11-04):
- The official train/test split is patient-disjoint (48 train, 34 test patients, no overlap).
  **Keep the official test set unchanged** (the released nnU-Net never saw it either).
- The 5 shipped `validation_fold`s are **ROI-level, not patient-level**: 46 of the 48 train
  patients have ROIs in more than one fold, so every validation fold leaks patients from its
  training set. That biases model selection, temperature fitting and the CV ensemble.
- Rare classes in train: Muscle (13) in 7 ROIs / 5 patients (most pixels from patients 52 and
  59); Liver (14) in 10 ROIs / 4 patients; Keratinization (15) in 17 ROIs / 3 patients;
  Alveolar (6) in 14 ROIs / 10 patients.
- Muscle in fold 0: ~2.1M training pixels, almost all from patient 52; validation only from
  patient 59. The IoU of 0 every model gets is a cross-patient failure (the old "no Muscle in
  training" note was wrong, fixed on master 2026-11-04).

Task:
- Write a new split file: 5 patient-disjoint folds of the train patients, stratified so each
  fold's training set contains every class. With 3–5 patients for the rarest classes, a class
  can't be in every validation fold: report per-class validation coverage instead.
- Additive: a new CSV or column under a new name (e.g. `validation_fold_patient`); the
  existing `validation_fold` and the benchmark results stay as they are. This is a data-split
  change: confirm the design with the user before using it.
- Also for the with-context metadata (`metadata_with_context.csv`).

### 2. Ensembles: CV vs deep ensemble ("Lost in the Folds", arXiv 2605.18329)
- CV-5: one model per new fold. DE-5: fixed training data, 5 seeds (their nnU-Net
  modification: `Kirscher/LostInFolds`). Decide which fixed train/val partition the DE uses
  (e.g. new fold 0 for all seeds), and where the temperature is fitted.
- For all model families: nnU-Net (retrained) and the vFMs (frozen encoder: a DE only varies
  the decoder; compare with MCD).

### 3. nnU-Net
- Retrain nnU-Net v2 on the new split (pathology augmentation, native ignore label, so no
  channel 0), CV-5 and DE-5. Check GPU budget first (2D, about 1000 epochs per model).
- Keep the released IGNITE nnU-Net as a reference row, with channel 0 masked (decision pending).
- Inference for every nnU-Net row through our evaluation (one wrapper), sliding window as
  decided.

### 4. vFM models (H0-mini, UNI2-h)
- Retrain decoders on the new split: CV-5, DE-5, MCD (p = 0.1, T = 20), TTA (family to decide).

### 5. Evaluation (one module, shared by all rows)
- With-context data, labelled pixels; Dice, ECE (uncalibrated and temperature-scaled),
  error AUROC; both AUROC aggregations.
- Artefact set: regenerate (50 or 100 per type, without replacement), same images for all models.
- Semantic OOD: leave Mucus/Plasma/Fluids out on the new split (retrain the vFM decoders
  and nnU-Net without it).
- Representation-space scores (residual, kNN) at token level and bilinearly upsampled to pixels.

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
6. nnU-Net and the vFMs use **different TTA families**, and nnU-Net TTA is fold 0 only.
7. nnU-Net scores include the untrained channel 0; the vFM scores don't.

## Open questions for the user
- nnU-Net inference: the sliding window (patch 512, step 0.5, Gaussian) as the baseline?
  With or without mirroring? Proposal: no mirroring for the deterministic and ensemble runs,
  flips/rot90 as TTA, as for the vFMs.
- Channel 0: mask its logit (−inf) before the softmax, so that both models have the same 16
  classes? Proposal: yes (it changes nnU-Net's scores, so it needs a decision).
- TTA: one family for both models (proposal: flips + rot90 as the main TTA; colour as an
  ablation, for both).
- nnU-Net inference code (from `nnunet-uncertainty-benchmark` or wherever it lives): needed to
  run the baseline the same way as the vFM models.
- Our own protocol, to decide: data version, artefact set (size, draws), AUROC definition
  (within-image or pooled, which pixels count as negatives), calibrated or not.
- How to bring token scores to pixels (bilinear or nearest upsampling, or pixel-level kNN as
  in `scripts/fit_ood_knn.py`): evaluation choice, decide before running.
