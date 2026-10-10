"""Few-shot headroom gate: episodes, prototype baseline, non-learned refiners, metrics.

Works on the token grids written by ``pathseg.preprocessing.export_token_features``.
Everything is binary per target class c: a token is foreground if more than half of its
pixels are c, ignored if more than half are the ignore label, background otherwise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage

FG, BG, IGN = 1, 0, -1


# ----------------------------------------------------------------------------- data
@dataclass
class Roi:
    sample_id: str
    patient: str
    feats: torch.Tensor  # E×h×w fp16, not normalised
    frac: torch.Tensor  # K×h×w fp16
    ign: torch.Tensor  # h×w fp16


def patient_of(row: pd.Series, key: str) -> str:
    if key == "patient_id":
        return f"p{row['patient_id']}"
    if key == "roi":
        return str(row["sample_id"])
    if key == "anorak_case":  # train001_Da382 -> Da382 (meaning unconfirmed)
        return str(row["sample_id"]).split("_", 1)[1]
    raise ValueError(key)


def load_rois(feat_root: Path, patient_key: str, limit: int | None = None) -> list[Roi]:
    manifest = pd.read_csv(feat_root / "manifest.csv")
    if limit is not None:
        manifest = manifest.head(limit)
    rois = []
    for _, row in manifest.iterrows():
        d = torch.load(feat_root / row["path"])
        rois.append(
            Roi(row["sample_id"], patient_of(row, patient_key), d["features"],
                d["class_frac"], d["ignore_frac"])
        )
    return rois


def load_class_names(feat_root: Path) -> dict[int, str]:
    meta = json.loads((feat_root / "classes.json").read_text())
    return {int(k): v for k, v in meta["names"].items()}


def binary_target(roi: Roi, c: int, y: int, x: int, h: int, w: int) -> torch.Tensor:
    frac_c = roi.frac[c, y : y + h, x : x + w].float()
    ign = roi.ign[y : y + h, x : x + w].float()
    t = torch.full(frac_c.shape, BG, dtype=torch.int8)
    t[frac_c > 0.5] = FG
    t[ign > 0.5] = IGN
    return t


def token_labels(roi: Roi, y: int, x: int, h: int, w: int) -> torch.Tensor:
    """Multiclass token label (argmax class if its fraction > 0.5, else -1)."""
    frac = roi.frac[:, y : y + h, x : x + w].float()
    mx, lab = frac.max(0)
    lab[(mx <= 0.5) | (roi.ign[y : y + h, x : x + w].float() > 0.5)] = -1
    return lab


# ----------------------------------------------------------------------------- episodes
def _starts(size: int, crop: int, stride: int) -> list[int]:
    if size <= crop:
        return [0]
    s = list(range(0, size - crop + 1, stride))
    if s[-1] + crop < size:
        s.append(size - crop)
    return s


@dataclass
class CropIndex:
    pos: np.ndarray  # N×5: roi, y, x, h, w
    fg: np.ndarray  # N×K foreground token counts
    absent: np.ndarray  # N×K: class fraction summed over the crop < 1 token
    valid: np.ndarray  # N valid tokens


def build_index(rois: list[Roi], crop: int, stride: int, min_valid: float) -> CropIndex:
    pos, fg, absent, valid = [], [], [], []
    for r, roi in enumerate(rois):
        _, gh, gw = roi.frac.shape
        frac = roi.frac.float()
        ok = roi.ign.float() <= 0.5
        fg_map = (frac > 0.5) & ok
        for y in _starts(gh, crop, stride):
            for x in _starts(gw, crop, stride):
                h, w = min(crop, gh), min(crop, gw)
                v = int(ok[y : y + h, x : x + w].sum())
                if v < min_valid * h * w:
                    continue
                pos.append((r, y, x, h, w))
                fg.append(fg_map[:, y : y + h, x : x + w].sum((1, 2)).numpy())
                absent.append(frac[:, y : y + h, x : x + w].sum((1, 2)).numpy() < 1.0)
                valid.append(v)
    return CropIndex(np.array(pos), np.array(fg), np.array(absent), np.array(valid))


def sample_episodes(
    rois: list[Roi],
    index: CropIndex,
    classes: list[int],
    shots: int,
    n: int,
    neg_ratio: float,
    min_fg: int,
    seed: int,
) -> tuple[list[dict], dict[int, str]]:
    """``n`` episodes per class. Support crops contain ≥ ``min_fg`` foreground and
    ≥ ``min_fg`` background tokens, come from distinct ROIs when possible, and never from
    the query's patient. Returns the episodes and the skipped classes with a reason."""
    patients = np.array([rois[r].patient for r in index.pos[:, 0]])
    episodes, skipped = [], {}
    for c in classes:
        rng = np.random.default_rng([seed, c, shots])
        bg = index.valid - index.fg[:, c]
        sup_ok = np.flatnonzero((index.fg[:, c] >= min_fg) & (bg >= min_fg))
        pos_ok = np.flatnonzero(index.fg[:, c] >= min_fg)
        neg_ok = np.flatnonzero(index.absent[:, c])
        if len(set(patients[sup_ok])) < 2:
            skipped[c] = f"support crops from {len(set(patients[sup_ok]))} patient(s)"
            continue
        made, tries = 0, 0
        while made < n and tries < 50 * n:
            tries += 1
            negative = rng.random() < neg_ratio
            pool = neg_ok if negative else pos_ok
            if len(pool) == 0:
                continue
            q = int(rng.choice(pool))
            cand = sup_ok[patients[sup_ok] != patients[q]]
            if len(cand) < shots:
                continue
            # distinct ROIs first, then fill with any remaining crops
            cand = rng.permutation(cand)
            _, first = np.unique(index.pos[cand, 0], return_index=True)
            order = np.concatenate([cand[np.sort(first)], np.delete(cand, first)])
            sup = order[:shots]
            episodes.append(
                {
                    "class": int(c),
                    "shots": shots,
                    "negative": bool(negative),
                    "query": _crop_dict(rois, index, q),
                    "support": [_crop_dict(rois, index, s) for s in sup],
                }
            )
            made += 1
        if made < n:
            skipped[c] = f"only {made}/{n} episodes"
    return episodes, skipped


def _crop_dict(rois, index, i) -> dict:
    r, y, x, h, w = (int(v) for v in index.pos[i])
    return {"roi": rois[r].sample_id, "patient": rois[r].patient, "y": y, "x": x, "h": h, "w": w}


# ----------------------------------------------------------------------------- prototype
def crop_feats(roi: Roi, cd: dict, device) -> torch.Tensor:
    f = roi.feats[:, cd["y"] : cd["y"] + cd["h"], cd["x"] : cd["x"] + cd["w"]]
    return F.normalize(f.to(device).float(), dim=0)


def prototypes(
    supports: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``supports``: (normalised feats E×h×w, target h×w). Means over all foreground /
    background tokens of all shots (ignored tokens left out), then L2-normalised."""
    fg = torch.cat([f[:, t == FG] for f, t in supports], dim=1)
    bg = torch.cat([f[:, t == BG] for f, t in supports], dim=1)
    if fg.shape[1] == 0 or bg.shape[1] == 0:
        raise ValueError("support has no foreground or no background token")
    return F.normalize(fg.mean(1), dim=0), F.normalize(bg.mean(1), dim=0)


def margin(q: torch.Tensor, p_fg: torch.Tensor, p_bg: torch.Tensor) -> torch.Tensor:
    """Cosine margin D = cos(q, p_fg) − cos(q, p_bg), h×w (q already normalised)."""
    return torch.einsum("chw,c->hw", q, p_fg - p_bg)


# ----------------------------------------------------------------------------- calibration
def fit_affine(d: torch.Tensor, t: torch.Tensor, iters: int = 100) -> tuple[float, float]:
    """α, β minimising BCE(σ(αD + β), t) over the given tokens (1-D tensors)."""
    ab = torch.tensor([10.0, 0.0], dtype=torch.float64, device=d.device, requires_grad=True)
    d, t = d.double(), t.double()
    opt = torch.optim.LBFGS([ab], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(ab[0] * d + ab[1], t)
        loss.backward()
        return loss

    opt.step(closure)
    ab = ab.detach()
    return float(ab[0]), float(ab[1])


def gaussian(d: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return d
    return torch.from_numpy(
        ndimage.gaussian_filter(d.cpu().numpy(), sigma, mode="reflect")
    ).to(d.device)


def morph(mask: np.ndarray, op: str, k: int) -> np.ndarray:
    if k <= 1 or op == "none":
        return mask
    st = np.ones((k, k), bool)
    if op == "open":
        return ndimage.binary_opening(mask, st, border_value=0)
    if op == "close":
        return ndimage.binary_closing(mask, st, border_value=0)
    if op == "open_close":
        return ndimage.binary_closing(ndimage.binary_opening(mask, st), st)
    raise ValueError(op)


# ----------------------------------------------------------------------------- logistic regression
def support_logreg(
    supports: list[tuple[torch.Tensor, torch.Tensor]],
    queries: torch.Tensor,
    weight_decay: float,
    iters: int = 100,
) -> torch.Tensor:
    """Binary LR (weights + bias) on the support tokens; returns logits for ``queries``
    (E×h×w)."""
    x = torch.cat([f[:, t >= 0] for f, t in supports], dim=1).T.double()
    y = torch.cat([t[t >= 0] for _, t in supports]).double()
    w = torch.zeros(x.shape[1] + 1, dtype=torch.float64, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x @ w[:-1] + w[-1]
        loss = F.binary_cross_entropy_with_logits(logits, y) + weight_decay * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (torch.einsum("chw,c->hw", queries.double(), w[:-1]) + w[-1]).float()


def fit_multiclass_probe(
    x: torch.Tensor, y: torch.Tensor, num_classes: int, steps: int = 300, wd: float = 1e-4
) -> torch.Tensor:
    """Softmax linear probe on normalised tokens (N×E, labels N). Returns (E+1)×K."""
    w = torch.zeros(x.shape[1] + 1, num_classes, device=x.device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(x @ w[:-1] + w[-1], y) + wd * (w[:-1] ** 2).sum()
        loss.backward()
        opt.step()
    return w.detach()


# ----------------------------------------------------------------------------- metrics
def counts(pred: np.ndarray, t: np.ndarray) -> dict:
    v = t >= 0
    p, g = pred & v, (t == FG)
    return {
        "tp": int((p & g).sum()),
        "fp": int((p & ~g & v).sum()),
        "fn": int((~p & g).sum()),
        "valid": int(v.sum()),
    }


def error_categories(pred: np.ndarray, t: np.ndarray, small: int = 4) -> dict:
    """Split error tokens into boundary (within 1 token of the GT edge), speckle (in a
    connected error component of ≤ ``small`` tokens, not boundary) and region (rest)."""
    v = t >= 0
    g = t == FG
    st = np.ones((3, 3), bool)
    band = (ndimage.binary_dilation(g, st) & ~ndimage.binary_erosion(g, st, border_value=1)) & v
    out = {}
    for name, err in (("fp", pred & ~g & v), ("fn", ~pred & g)):
        lab, n = ndimage.label(err, st)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        is_small = (sizes[lab] <= small) & err
        b = err & band
        out[f"{name}_boundary"] = int(b.sum())
        out[f"{name}_speckle"] = int((is_small & ~band).sum())
        out[f"{name}_region"] = int((err & ~band & ~is_small).sum())
    return out


def spatial_fixed(pred: np.ndarray, t: np.ndarray, small: int = 4) -> np.ndarray:
    """Upper bound for a local refiner: ``pred`` with every boundary and speckle error
    corrected (region errors left)."""
    v = t >= 0
    g = t == FG
    st = np.ones((3, 3), bool)
    band = (ndimage.binary_dilation(g, st) & ~ndimage.binary_erosion(g, st, border_value=1)) & v
    fixed = pred.copy()
    for err in (pred & ~g & v, ~pred & g):
        lab, n = ndimage.label(err, st)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        local = err & (band | (sizes[lab] <= small))
        fixed[local] = g[local]
    return fixed


def aggregate(rows: list[dict]) -> dict:
    """Per-class metrics from per-episode counts: foreground IoU and Dice summed over the
    positive queries; foreground false-positive rate over the negative queries."""
    pos = [r for r in rows if not r["negative"]]
    neg = [r for r in rows if r["negative"]]
    tp = sum(r["tp"] for r in pos)
    fp = sum(r["fp"] for r in pos)
    fn = sum(r["fn"] for r in pos)
    out = {
        "iou": tp / max(tp + fp + fn, 1),
        "dice": 2 * tp / max(2 * tp + fp + fn, 1),
        "ep_iou": float(np.mean([r["tp"] / max(r["tp"] + r["fp"] + r["fn"], 1) for r in pos]))
        if pos else float("nan"),
        "n_pos": len(pos),
        "n_neg": len(neg),
    }
    if neg:
        out["neg_fpr"] = sum(r["fp"] for r in neg) / max(sum(r["valid"] for r in neg), 1)
    return out
