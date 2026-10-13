"""Tests for the few-shot headroom gate (``experiments/fewshot_gate``) and the token
feature export (``pathseg.preprocessing.export_token_features``)."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "fewshot_gate"))

import fsl  # noqa: E402
import refine_cnn  # noqa: E402
from run_gate import support_logreg_multi  # noqa: E402
from pathseg.preprocessing.export_token_features import (  # noqa: E402
    IGNORE,
    tile_starts,
    token_fractions,
)


def test_tile_starts_cover_and_end_at_edge():
    for size in (448, 500, 896, 1960):
        s = tile_starts(size, 448)
        assert s[0] == 0 and s[-1] + 448 == size
        assert all(b - a <= 448 for a, b in zip(s, s[1:]))


def test_token_fractions():
    mask = torch.zeros(28, 28, dtype=torch.uint8)
    mask[:14, :7] = 2  # half of token (0, 0)
    mask[14:, 14:] = IGNORE
    mask[14:21, :14] = 9  # unknown label counts as ignore
    frac, ign = token_fractions(mask, num_classes=3, patch=14)
    assert frac.shape == (3, 2, 2)
    assert torch.isclose(frac[2, 0, 0], torch.tensor(0.5))
    assert torch.isclose(frac[0, 0, 0], torch.tensor(0.5))
    assert ign[1, 1] == 1 and torch.isclose(ign[1, 0], torch.tensor(0.5))
    assert torch.allclose(frac.sum(0) + ign, torch.ones(2, 2))


def test_prototypes_ignore_and_multishot():
    torch.manual_seed(0)
    f1, f2 = F.normalize(torch.randn(8, 4, 4), dim=0), F.normalize(torch.randn(8, 4, 4), dim=0)
    t1 = torch.zeros(4, 4, dtype=torch.int8)
    t1[:2] = fsl.FG
    t1[3, 3] = fsl.IGN
    t2 = torch.zeros(4, 4, dtype=torch.int8)
    t2[:, :1] = fsl.FG
    p_fg, p_bg = fsl.prototypes([(f1, t1), (f2, t2)])
    fg = torch.cat([f1[:, t1 == 1], f2[:, t2 == 1]], 1).mean(1)
    bg = torch.cat([f1[:, t1 == 0], f2[:, t2 == 0]], 1).mean(1)  # (3, 3) of shot 1 left out
    assert torch.allclose(p_fg, F.normalize(fg, dim=0))
    assert torch.allclose(p_bg, F.normalize(bg, dim=0))
    d = fsl.margin(f1, p_fg, p_bg)
    assert torch.allclose(d[1, 2], f1[:, 1, 2] @ p_fg - f1[:, 1, 2] @ p_bg)


def test_prototypes_reject_empty_foreground():
    f = F.normalize(torch.randn(8, 4, 4), dim=0)
    try:
        fsl.prototypes([(f, torch.zeros(4, 4, dtype=torch.int8))])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _toy_rois(n_patients=4, rois_per_patient=2, size=40):
    rng = np.random.default_rng(0)
    rois = []
    for p in range(n_patients):
        for k in range(rois_per_patient):
            frac = torch.zeros(3, size, size)
            frac[0] = 1
            y, x = rng.integers(0, size - 12, 2)
            frac[0, y : y + 12, x : x + 12] = 0
            frac[1 + (p + k) % 2, y : y + 12, x : x + 12] = 1
            rois.append(
                fsl.Roi(f"p{p}_r{k}", f"p{p}", torch.randn(8, size, size).half(),
                        frac.half(), torch.zeros(size, size).half())
            )
    return rois


def test_episodes_patient_disjoint_deterministic_and_negatives_absent():
    rois = _toy_rois()
    index = fsl.build_index(rois, crop=16, stride=8, min_valid=0.5)
    args = dict(classes=[1, 2], shots=2, n=20, neg_ratio=0.3, min_fg=4, seed=3)
    eps, skipped = fsl.sample_episodes(rois, index, **args)
    eps2, _ = fsl.sample_episodes(rois, index, **args)
    assert eps == eps2 and not skipped
    by_id = {r.sample_id: r for r in rois}
    for ep in eps:
        assert all(s["patient"] != ep["query"]["patient"] for s in ep["support"])
        q = ep["query"]
        t = fsl.binary_target(by_id[q["roi"]], ep["class"], q["y"], q["x"], q["h"], q["w"])
        assert (t == fsl.FG).sum() == 0 if ep["negative"] else (t == fsl.FG).sum() >= 4
        for s in ep["support"]:
            ts = fsl.binary_target(by_id[s["roi"]], ep["class"], s["y"], s["x"], s["h"], s["w"])
            assert (ts == fsl.FG).sum() >= 4 and (ts == fsl.BG).sum() >= 4


def test_error_categories_partition_and_spatial_fixed():
    t = np.zeros((32, 32), np.int8)
    t[8:20, 8:20] = fsl.FG
    t[0, :4] = fsl.IGN
    pred = (t == fsl.FG).copy()
    pred[8:20, 8] = False  # boundary FN
    pred[28, 28] = True  # speckle FP
    pred[24:32, 0:8] = True  # region FP (64 tokens)
    e = fsl.error_categories(pred, t)
    c = fsl.counts(pred, t)
    assert e["fp_boundary"] + e["fp_speckle"] + e["fp_region"] == c["fp"]
    assert e["fn_boundary"] + e["fn_speckle"] + e["fn_region"] == c["fn"]
    assert e["fp_speckle"] == 1 and e["fp_region"] == 64 and e["fn_boundary"] == 12
    fixed = fsl.spatial_fixed(pred, t)
    cf = fsl.counts(fixed, t)
    assert cf["fn"] == 0 and cf["fp"] == 64


def test_fit_affine_recovers_parameters():
    g = torch.Generator().manual_seed(0)
    d = torch.rand(20000, generator=g) * 2 - 1
    t = (torch.rand(20000, generator=g) < torch.sigmoid(6 * d - 1)).double()
    a, b = fsl.fit_affine(d, t)
    assert abs(a - 6) < 0.5 and abs(b + 1) < 0.2


def test_affinity_permutation_matches_augmentation():
    f = F.normalize(torch.randn(2, 16, 12, 12, dtype=torch.float64), dim=1)
    a = refine_cnn.affinities(f)
    for (flip, k), perm in refine_cnn.AFF_PERM.items():
        def aug(x, flip=flip, k=k):
            return torch.rot90(x.flip(-1) if flip else x, k, (-2, -1))
        assert torch.allclose(refine_cnn.affinities(aug(f)), aug(a)[:, perm])


def test_batched_newton_logreg_matches_lbfgs():
    torch.manual_seed(0)
    sups, qs = [], []
    for n_shots in (1, 3):
        shots = []
        for _ in range(n_shots):
            f = F.normalize(torch.randn(16, 8, 8), dim=0)
            t = (f[0] + 0.3 * torch.randn(8, 8) > 0).to(torch.int8)
            t[0, 0] = fsl.IGN
            shots.append((f, t))
        sups.append(shots)
        qs.append(F.normalize(torch.randn(16, 8, 8), dim=0))
    wds = [1e-3, 1e-2]
    new = refine_cnn.support_logreg_batched(sups, qs, wds)
    for s, q, n in zip(sups, qs, new):
        old = support_logreg_multi(s, q, wds, iters=200)
        assert torch.allclose(n, old, atol=2e-2)
