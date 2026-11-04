# CLAUDE.md

## What this repo is
`pathseg` is a segmentation **benchmark** for histopathology. Every semantic segmentation model is a
`SemanticSegmenter` (`encoder` + `decoder`, `forward(imgs, task) -> dict[task, logits]`,
logits `B×K×H×W` at input resolution) trained by `pathseg.training.semantic.SemanticTraining`
via LightningCLI configs. Data, transforms, tiling/stitching (`GridPadTiler`), losses,
and metrics are shared across models. That shared pipeline is what makes results
comparable. **Do not change its behaviour** (additive extensions: see "Conventions").

## Research lines
Each line has a folder `experiments/<topic>/` with:
- `README.md`: question, setup, how to run, file map, working rules and gotchas (stable);
- `roadmap.md`: tasks, open decisions, the next step;
- `progress.md`: dated log and results tables (append-only);
- its scripts, and `results/` (gitignored).

When working on a line, read its `roadmap.md` first (then the README). At the end of each
step, update `roadmap.md` and `progress.md`. Keep topic-specific notes there, not in this
file.

| Line | Folder | Branch | Status |
|---|---|---|---|
| NCA baselines (Med-NCA, OctreeNCA) | `experiments/nca/` | master (tag `mednca-variant-b`) | paused |
| Few-shot headroom gate | `docs/fewshot_gate.md`, `experiments/fewshot_gate/` (old layout) | `exp/fewshot-gate` | paused |
| OOD / uncertainty (SPIE full paper) | `experiments/ood/` | `exp/ood-spie` | active |

## Where code goes
| Code | Where |
|---|---|
| Reused by several experiments, or part of models / evaluation | `pathseg/` (with tests in `tests/`) |
| Specific to one study (drivers, ablations, diagnostics, sanity checks) | `experiments/<topic>/` |
| Generic repo tooling, independent of any study (data prep, feature export) | `scripts/` |

`experiments/` imports from `pathseg`, never the reverse. When a second experiment needs a
function from an experiment folder, move it into `pathseg` with a test.

## Current work: OOD / uncertainty for the SPIE full paper (branch `exp/ood-spie`, 2026-11-04)
- Goal: redo a master student's short-paper experiments in `pathseg` under one protocol for all
  models (her results are not available: we don't reproduce them), and extend the
  representation-space OOD scores to pixel resolution for a fair comparison with nnU-Net.
  Her protocol, our protocol decisions, and open questions: `docs/ood_uncertainty.md`.
- Her code (reference only: don't import from it or copy it wholesale; mounted only sometimes):
  vFM side `/home/valentin/workspaces/MT-uncertainty-vit/src_malka/`, nnU-Net side
  `/home/valentin/workspaces/MT-uncertainty/src/`.
- Paper: `papers/spie-uncertainty-overleaf` (its own Overleaf git; never commit it here).
- The OOD evaluation protocol (artefact set, AUROC definition, token-to-pixel mapping) is
  evaluation code: stop and ask before changing or choosing it.
- Existing own code: `pathseg/ood/`, `scripts/fit_ood_{pca,knn}.py`,
  `scripts/score_residual_pca_maps.py`, `scripts/generate_artifact_dataset.py`.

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
- IGNITE fold 0: Muscle (class 13) gets IoU 0 for every model. It is *not* absent from
  training: fold 0's training split has ~2.1M Muscle pixels, almost all from one patient (52);
  fold 0's validation Muscle (~0.95M px) comes only from patient 59, so the models don't
  generalise across patients. The shipped `validation_fold`s are ROI-level (46/48 train
  patients span several folds), not patient-level. Keep them as shipped for the benchmark.
- `tests/test_semantic_models.py` is broken (imports a missing `pathseg.models.decoders.linear`); run tests by path.
