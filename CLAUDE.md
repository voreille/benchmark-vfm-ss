# CLAUDE.md

## What this repo is
`pathseg` is a segmentation **benchmark** for histopathology. Every semantic segmentation model is a
`SemanticSegmenter` (`encoder` + `decoder`, `forward(imgs, task) -> dict[task, logits]`,
logits `B×K×H×W` at input resolution) trained by `pathseg.training.semantic.SemanticTraining`
via LightningCLI configs. Data, transforms, tiling/stitching (`GridPadTiler`), losses,
and metrics are shared across models. That shared pipeline is what makes results
comparable. **Do not change its behaviour** (additive extensions: see "Conventions").

## Project docs
- NCA baselines (Med-NCA, OctreeNCA): spec and working rules in `docs/nca_spec.md` (read it
  before touching any NCA code); progress and results in `docs/nca_baselines.md`; details in
  `experiments/mednca/README.md` and `experiments/octreenca/README.md`. Tag `mednca-variant-b`
  marks the end of the Med-NCA work.

## Current work: few-shot headroom gate (branch `exp/fewshot-gate`, 2026-10-13)
Question: is a prototype-conditioned NCA refining frozen H0-mini token predictions for
class-disjoint few-shot segmentation worth a new repo? Plan:
`/box/.claude/plans/so-i-am-hesitating-abundant-lemur.md`. Results and verdicts:
`experiments/fewshot_gate/README.md`; summary: `docs/fewshot_gate.md`.
- **Features:** `pathseg/preprocessing/export_token_features.py` (additive) wrote
  `data/features/h0-mini/{ignite,anorak}`, train split only.
- **Gate:**
  - `run_gate.py`: prototype, smoothing, morphology, support LR and ceiling; results in
    `experiments/fewshot_gate/results/<protocol>/`, gitignored;
  - `summarize.py`;
  - `region_diag.py`;
  - `refine_cnn.py`: learned refiner; caches episode inputs as `refine_cache_*.pt`.
- **Status:**
  - The non-learned refiners give nothing (no-go).
  - A learned class-agnostic residual CNN (maps + neighbour affinities, receptive field 41
    tokens) beats the support LR on IGNITE by +4.7 / +3.9 pt (1 / 5-shot,
    patient-disjoint training), and spatial beats pointwise.
  - ANORAK: no IoU gain (5 training classes hurt; trained on IGNITE it gives IoU parity
    and a lower negative FPR).
  - Verdict: conditional go for an "NCA vs this CNN" project.
- **Next:**
  1. Seeds 2 and 3 of the refiner have NOT been run yet (as of 2026-10-15). Command in
     `experiments/fewshot_gate/README.md` → "Learned refiner"; outputs
     `refine_cnn*_seed{2,3}.json`. Then add a seed mean ± sd to the README table.
  2. Decide with the user: a new repo (NCA vs this CNN, support LR as base, more datasets
     starting with BCSS, a metric that counts negative-crop FPs), or finish the NCA
     benchmark first (raw-weight evals, `n_eval_runs`, test numbers).
- **Gotchas:**
  - The gate's support LR uses per-episode LBFGS, about 0.3–1.6 s per episode.
    `refine_cnn.support_logreg_batched` (batched Newton, same objective, tested) is 10×+
    faster: use it for anything new.
  - Two jobs on one GPU slow both badly. GPU 0 is often used by another user's process.
  - The class-specific feature input to the refiner overfits the training classes: keep
    refiners class-agnostic.
  - Tests: `tests/test_fewshot_gate.py` (9, CPU).

## Separation of concerns (repo rule)
- `pathseg.models`: contracts + concrete architectures (`pathseg.models.architectures`).
  Only what is **kept at inference** lives here.
- Lightning modules (`pathseg.training.*`): everything that exists only to train.
  That covers data fetching, augmentation, losses, crop/sampling strategies, auxiliary
  heads (e.g. GRL + linear probes), and optimizer setup.
- Test for any new piece: "is it used when we run inference with a trained
  checkpoint?" Yes means architecture; no means Lightning module.

## Conventions
- Shared benchmark code (data, transforms, tiler, losses, metrics, `SemanticTraining`):
  existing behaviour is frozen, so every model already in the table must give the same
  results.
  - **Allowed without asking (additive):** new classes or functions, and new entries in
    existing builders/registries under a new name (e.g. a new `loss_name` branch in
    `build_criterion`). Existing names, defaults and signatures stay unchanged. Add a test
    for the new entry and log it in the README of the experiment that needs it.
  - **Stop and ask:** anything that changes what existing code computes, its defaults or
    signatures, and anything touching evaluation (tiler, stitching, metrics, data splits).
  - Prefer extending the shared mechanism over working around it. Don't add a parallel
    knob that silently overrides an existing config field (like the former
    `MedNCATraining(loss=...)` vs `loss_name`).
- One change per commit, clear messages.
- No Claude attribution in commits or PRs: no `Co-Authored-By: Claude ...` or
  `Claude-Session: ...` trailers, no "Generated with Claude Code" footer.
- Outputs (checkpoints, wandb) stay out of git.

## Gotchas
- `pathseg validate/test --ckpt_path X`: LightningCLI applies the hparams stored in the
  checkpoint over the YAML and the CLI, silently. To eval with other model args, patch
  `ckpt["hyper_parameters"]["network"]["init_args"]` in a copy of the checkpoint.
- Tiler settings can't be overridden on the CLI (jsonargparse yields a `NestedArg`); set them in YAML.
- `--trainer.overfit_batches=1` does not fix the batch here (`WeightedRandomSampler` + random augmentations); overfit with a manual loop.
- In the claude-box sandbox, `/dev/shm` is 64 MB, so DataLoader workers fail or hang
  ("unable to allocate shared memory"). Use `--data.num_workers=0` there. The host is
  fine with 8 workers.
- Local wandb runs: `experiments/read_wandb_history.py runs/wandb/run-*-<id>/run-<id>.wandb`
  prints the val curves (wandb 0.30 has no Python reader for `.wandb` files).
- IGNITE fold 0: the training split has no Muscle (class 13), so its IoU is 0 for every
  model. That is how the data are shipped; keep it.
- `tests/test_semantic_models.py` is broken (imports a missing `pathseg.models.decoders.linear`); run tests by path.
