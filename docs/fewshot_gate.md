# Few-shot headroom gate: summary (2026-10-13, branch `exp/fewshot-gate`)

Moved out of the NCA progress page (`docs/nca_baselines.md`) when the NCA work was merged into master.

The question was whether to start a prototype-conditioned NCA refining frozen H0-mini
token predictions for class-disjoint few-shot segmentation. Before building it, a gate
measured the prototype baseline's errors. Details: `experiments/fewshot_gate/README.md`.

- **Setup:** leave one class out; patient-disjoint 32×32-token episodes; IGNITE (15
  classes) and ANORAK (6 patterns).
- **Prototype mean IoU** (1 / 5-shot): IGNITE 0.29 / 0.48, ANORAK 0.43 / 0.57.
- **Smoothing and morphology:** +0.4 pt at best. Isolated speckle is 1–3 % of error
  tokens, boundaries about 25 %, large regions about 70 %.
- **Support logistic regression:** +1 to +10 pt over the prototype. The support model
  matters more than spatial cleanup.
- **Large regions:**
  - missed tissue is mostly under-segmentation of partly found tissue;
  - false regions are mostly whole confused regions, as the ANORAK negative FPR of 0.17
    shows.
- **ANORAK ROI- vs `DaNNN`-disjoint episodes:** agree within 3 pt.
- **Non-learned verdict:** no-go for the spec as written. What was left was long-range
  learned propagation, which would have to beat support_lr.
- **Learned refiner (2026-10-13):** a class-agnostic residual CNN on the support-LR maps
  plus neighbour affinities, with a 41-token receptive field, trained on other classes.
  - **IGNITE, patient-disjoint training:** +4.7 / +3.9 pt over support_lr. Spatial beats
    pointwise by 2.6–4.8 pt.
  - **ANORAK:** no IoU gain. With only 5 training classes it hurts IoU; trained on IGNITE
    it matches support_lr and cuts the negative FPR by a quarter to a half.
  - **Class-specific feature input:** collapses on the held-out classes.
  - **Updated verdict:** conditional go for an NCA-vs-this-CNN project. It needs more
    training classes (more datasets) and a metric that counts false positives.

