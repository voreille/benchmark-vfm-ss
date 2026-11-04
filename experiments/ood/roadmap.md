# OOD / uncertainty: roadmap

Next step: task 1 (patient-level split + per-fold class statistics); the user confirms
the split design before anything trains on it.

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
