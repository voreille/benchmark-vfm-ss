# Few-shot headroom gate (2026-10-10)

Question: before building a prototype-conditioned NCA that refines frozen H0-mini token
predictions for class-disjoint few-shot segmentation, is there error in the prototype
baseline that **local spatial dynamics** could fix? Plan:
`/box/.claude/plans/so-i-am-hesitating-abundant-lemur.md` (Phase 0).

## Setup
- **Features:** frozen H0-mini tokens of whole training-split ROIs
  (`pathseg/preprocessing/export_token_features.py`), 768-d, one token = 14 px = 7 µm.
  - IGNITE: 269 ROIs.
  - ANORAK: 595 ROIs (`split_with_test_fold0.csv`).
  - Test ROIs are not exported.
- **Episodes:**
  - query = a 32×32-token crop (224 µm), positive (≥ 8 foreground tokens) or negative
    (class absent, 25 %);
  - K ∈ {1, 5} support crops containing the class, never from the query's patient;
  - 200 episodes per class and K, seed 0, saved as JSON;
  - token label = foreground if > 50 % of its pixels are the class, ignore if > 50 %
    ignore.
- **Leave one class out:** every learned scalar (α, β, σ, morphology, LR weight decay) is
  fitted on the other classes' episodes, never on the held-out class.

### Methods
| Method | Description |
|---|---|
| prototype | L2-normalised fg/bg prototypes; logit α(cos_fg − cos_bg) + β |
| smooth | Gaussian smoothing of the margin; σ ∈ {0, .5, 1, 1.5, 2, 3} |
| morph | opening, closing or both; size 2/3/5 |
| support_lr | logistic regression on the support tokens only |
| proto_spatial_fixed | prototype with every boundary (±1 token of the GT edge) and speckle (≤ 4-token component) error corrected. An upper bound for a purely local refiner, generous because it uses the GT edge. |
| ceiling | 16-/7-way softmax linear probe on tokens of the other 4 patient folds, argmax. See limitations: it is not a real ceiling for rare classes. |

Metrics:
- class IoU summed over the positive queries, then the macro mean over classes;
- FPR on negative queries.

Run:
```
R=experiments/fewshot_gate/results; G="uv run python experiments/fewshot_gate/run_gate.py"
$G --dataset ignite --out $R/ignite
$G --dataset anorak --patient-key roi --out $R/anorak_roi
$G --dataset anorak --patient-key anorak_case --out $R/anorak_case
$G --dataset anorak --patient-key roi --calib-dataset ignite --out $R/ignite_to_anorak
uv run python experiments/fewshot_gate/summarize.py $R/*/results.json
uv run python experiments/fewshot_gate/region_diag.py --dataset ignite --results $R/ignite
uv run python experiments/fewshot_gate/region_diag.py --dataset anorak --patient-key roi --results $R/anorak_roi
```
About 20 min per protocol on one A100. Per-class tables: `summarize.py`.

## Results (mean IoU over classes)

| Protocol | K | prototype | smooth | morph | support_lr | spatial_fixed | ceiling | neg FPR |
|---|---|---|---|---|---|---|---|---|
| IGNITE (15 classes) | 1 | 0.294 | 0.295 | 0.291 | 0.304 | 0.505 | 0.602 | 0.033 |
| | 5 | 0.475 | 0.476 | 0.475 | 0.539 | 0.665 | 0.598 | 0.040 |
| ANORAK, ROI-disjoint (6) | 1 | 0.433 | 0.436 | 0.433 | 0.499 | 0.580 | 0.503 | 0.165 |
| | 5 | 0.568 | 0.571 | 0.568 | 0.662 | 0.716 | 0.505 | 0.186 |
| ANORAK, `DaNNN`-disjoint | 1 | 0.461 | 0.464 | 0.461 | 0.511 | 0.610 | 0.498 | 0.156 |
| | 5 | 0.550 | 0.551 | 0.550 | 0.651 | 0.699 | 0.512 | 0.189 |
| IGNITE → ANORAK calibration | 1 | 0.373 | 0.376 | 0.373 | 0.499 | 0.545 | 0.503 | 0.111 |
| | 5 | 0.558 | 0.562 | 0.558 | 0.662 | 0.712 | 0.505 | 0.171 |

### Error tokens of the prototype, pooled over classes
| Protocol | K | boundary | speckle | region | of which FN region |
|---|---|---|---|---|---|
| IGNITE | 1 | 0.26 | 0.02 | 0.72 | 0.58 |
| | 5 | 0.30 | 0.03 | 0.67 | 0.45 |
| ANORAK (ROI) | 1 | 0.21 | 0.02 | 0.77 | 0.48 |
| | 5 | 0.26 | 0.02 | 0.72 | 0.36 |

### Region errors (`region_diag.py`)
| Protocol | K | FN region tokens in a GT component the prototype partly found | FP region tokens in a component not touching GT |
|---|---|---|---|
| IGNITE | 1 | 0.76 | 0.57 |
| | 5 | 0.86 | 0.56 |
| ANORAK (ROI) | 1 | 0.92 | 0.76 |
| | 5 | 0.95 | 0.81 |

An oracle that fills every partly found GT component and drops every detached FP
component reaches 0.73 / 0.82 (IGNITE, K = 1 / 5) and 0.86 / 0.90 (ANORAK). It picks the
extent and the false regions from the GT, so it is not a reachable bound.

## Reading
1. **Non-learned spatial refinement adds nothing:**
   - smoothing gives +0.1 to +0.4 pt, and the smallest σ (0.5) is chosen everywhere;
   - morphology gives ≤ 0, and "none" is chosen almost everywhere.
2. **Speckle is negligible (1–3 % of error tokens).** Errors are about 25 % boundary and
   70 % large regions.
3. **The plan's go criterion is not met:**
   - spatial refinement gains far less than 3 pt at 1-shot;
   - speckle and boundary errors are not the majority.
4. **The region errors are mostly under-segmentation, not missed tissue.** 76–95 % of
   missed region tokens sit in tissue the prototype partly found. On IGNITE that is the
   dominant error: FN region is 58 % of error tokens at 1-shot.
   - A refiner that propagates from confident seeds and knows where the tissue ends could
     in principle recover much of it.
   - That needs long-range propagation (tens of tokens), not ±1-token cleanup.
   - Deciding the extent is a semantic decision from the features. The better support
     model does exactly that, without any spatial dynamics: support_lr beats the
     prototype by +1 pt (IGNITE 1-shot) to +10 pt (ANORAK 5-shot).
5. **About 60–80 % of false-positive region tokens are whole false regions**, i.e.
   semantic confusions. ANORAK's negative FPR (0.16–0.19, against 0.03 on IGNITE) shows
   the growth patterns being mistaken for each other. Local dynamics cannot fix that.
6. **ANORAK id sensitivity:**
   - ROI-disjoint vs `DaNNN`-disjoint episodes agree within 3 pt (0.433 vs 0.461 at
     1-shot, 0.568 vs 0.550 at 5-shot);
   - the gate shows no sign of `DaNNN`-level leakage, so the id question does not affect
     it;
   - this says nothing about the benchmark's folds, which are untouched.
7. **Cross-dataset calibration:** α, β fitted on IGNITE transfer to ANORAK at a cost of
   6 pt at 1-shot and 1 pt at 5-shot. The prototype scale is mostly dataset-agnostic.

**Non-learned verdict: no-go for "NCA refines prototype maps" as specified.** The cheap
spatial fixes are worth nothing, and the remaining errors are either semantic confusions
or extent decisions that a better support model already improves. That left one spatial
question: learned propagation over long ranges (item 4), measured against support_lr and
with a receptive-field-matched CNN. The next section tests it.

## Learned refiner (`refine_cnn.py`, 2026-10-13)

- **Base:** the support LR, with its weight decay chosen on the training classes.
- **Refiner:** a small residual CNN predicting a correction to its logit. The last layer
  is zero-initialised, so training starts exactly at support_lr.
- **Training:** BCE on episodes of the **training classes only**:
  - 400 per class, seed 1, 25 % negatives;
  - class folds: 5 on IGNITE, leave one class out on ANORAK;
  - 3000 AdamW steps, batch 64;
  - flip/rot90 augmentation, with the affinity channels permuted to match.
- **Evaluation:** the gate's saved episodes.
- **Inputs:**
  - **maps:** the cosine margin and the support-LR logits for the 3 weight decays;
  - **aff:** the cosine of each token to its 8 neighbours at dilation 1 and 2. These are
    class-agnostic "where does the region end" cues.
  - **feat:** a learned 768 → 16 projection of the features (class-specific).
- **Models:**
  - **pointwise:** 1×1 convolutions on maps + aff, i.e. recalibration only;
  - **spatial:** 6 dilated 3×3 convolutions, receptive field 41 tokens (287 µm).
- The support LR here is solved by batched Newton: the same objective, ≥ 99.8 %
  query-sign agreement with the gate's LBFGS, and the same mean IoU (0.303 vs 0.304).

Mean IoU (positive queries) / FPR on negative queries:

| Protocol | K | support_lr | pointwise | spatial, maps | spatial, maps + aff | spatial, + feat |
|---|---|---|---|---|---|---|
| IGNITE, 5 class folds | 1 | 0.303 / 0.148 | 0.314 / 0.033 | 0.352 / 0.038 | **0.356** / 0.036 | 0.123 / 0.079 |
| | 5 | 0.538 / 0.057 | 0.564 / 0.039 | **0.591** / 0.036 | 0.586 / 0.038 | 0.223 / 0.034 |
| IGNITE, + patient-disjoint refiner training | 1 | 0.303 / 0.148 | 0.302 / 0.029 | 0.341 / 0.039 | **0.350** / 0.036 | 0.148 / 0.075 |
| | 5 | 0.538 / 0.057 | 0.551 / 0.037 | 0.575 / 0.033 | **0.577** / 0.032 | 0.325 / 0.050 |
| ANORAK, leave one class out | 1 | **0.499** / 0.441 | 0.445 / 0.184 | 0.478 / 0.172 | 0.470 / 0.172 | 0.159 / 0.157 |
| | 5 | **0.662** / 0.356 | 0.588 / 0.197 | 0.544 / 0.187 | 0.547 / 0.175 | 0.133 / 0.106 |
| ANORAK, refiner trained on IGNITE | 1 | **0.499** / 0.441 | 0.428 / 0.165 | **0.498** / 0.209 | 0.479 / 0.183 | 0.386 / 0.096 |
| | 5 | **0.662** / 0.356 | 0.642 / 0.250 | **0.660** / 0.263 | 0.659 / 0.246 | 0.654 / 0.214 |

Seeds (episode sampling and init; seed 1 above), on GPU 1, about 15 min each:
```
for s in 2 3; do
  uv run python experiments/fewshot_gate/refine_cnn.py --dataset ignite \
    --results experiments/fewshot_gate/results/ignite --class-folds 5 --patient-halves --seed $s
  uv run python experiments/fewshot_gate/refine_cnn.py --dataset anorak --patient-key roi \
    --results experiments/fewshot_gate/results/anorak_roi --train-dataset ignite \
    --train-results experiments/fewshot_gate/results/ignite --seed $s
done
```

"Patient-disjoint": patients are split into two halves. The refiner is trained on
training-class episodes whose query is in one half and evaluated on queries of the other
half, then the halves are swapped. Each evaluation episode is scored once, and the
refiner gets half the training data.

### Reading
1. **IGNITE has learned, class-agnostic spatial headroom:**
   - +4.7 pt (1-shot) and +3.9 pt (5-shot) over support_lr, patient-disjoint;
   - +5 pt without the patient split;
   - spatial over pointwise: +2.6 to +4.8 pt, so the gain comes from context, not
     recalibration;
   - at 1-shot the negative-query FPR also drops from 0.15 to 0.04.

   The non-learned refiners found nothing because the useful correction is learned and
   long-range, not smoothing.
2. **Class-specific input overfits.** The feature projection collapses on held-out
   classes (0.12–0.39): it learns the training classes' semantics. The refiner has to stay
   class-agnostic: maps plus affinities.
3. **ANORAK: no IoU gain.**
   - Trained on 5 tumour-pattern classes, the refiner hurts IoU (−2 to −12 pt). It mostly
     learns to shrink the foreground; the FPR drops, but IoU is lost.
   - Trained on IGNITE's 15 classes, it matches support_lr IoU and cuts the
     negative-query FPR by a quarter to a half (0.44 → 0.21, 0.36 → 0.26).
   - Class diversity of the refiner's training set is the bottleneck, as expected for
     class-disjoint meta-training.
4. **The metric hides the FPR part:** IoU is computed over positive queries only. A
   deployment metric that counts false positives on tissue without the class would
   favour the refiners on ANORAK too.

**Updated verdict: conditional go.** A learned, class-agnostic, spatially local refiner
with a 41-token receptive field gains about 4–5 pt over the strongest non-spatial
baseline on IGNITE, under patient-disjoint training. Pointwise recalibration explains
less than half of that gain. An NCA is a weight-tied, iterated, local version of this
refiner, so the question for a follow-up project is well posed: does an NCA match or beat
this CNN at the same receptive field, with fewer parameters or better transfer? Needed
for it:
- this CNN as the baseline;
- support_lr as the base;
- more training classes: more datasets, since ANORAK shows that 5 classes are not enough;
- a metric that also counts false positives on negative crops.

## Limitations
- **The ceiling is not a ceiling for rare classes.**
  - It is a multiclass argmax trained on class-imbalanced tokens (≤ 400k, 300 Adam steps).
  - It falls below the binary-calibrated prototype on, e.g., cribriform, micropapillary
    and lepidic, and on Keratinization at 5-shot.
  - Muscle is 0 because only one patient has it.
  - A one-vs-rest probe with a tuned threshold would be fairer. It was not needed for the
    verdict.
- **Token level only (7 µm):** sub-token boundary quality is not measured. The ±1-token
  boundary band makes `proto_spatial_fixed` generous.
- **Refiner:** one seed, one architecture and one training length, no tuning. The class
  folds on IGNITE hold out 3 classes at a time, so each refiner sees 12 classes.
- **One seed and one crop size (224 µm).** Larger crops would contain more components and
  give a refiner more context.
