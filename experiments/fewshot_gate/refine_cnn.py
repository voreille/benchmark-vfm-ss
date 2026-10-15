"""Can a *learned* refiner improve on the support logistic regression?

Last check of the gate (README → "Learned refiner"). A small residual CNN takes per-token
maps of a few-shot episode and corrects the support-LR logit:
    logit = lr_logit + net(inputs),   last layer zero-initialised (starts at support_lr)
Trained on episodes of the *training classes* only (class folds: the evaluated classes
never appear as the episode class in training), evaluated on the gate's saved episodes.

Inputs:
  maps      cosine margin D (×10), support-LR logits for the 3 weight decays (/5, clipped)
  aff       cosine affinity of each token to its 8 neighbours at dilation 1 and 2 (16 maps):
            class-agnostic cues for where a tissue region ends
  feat      a learned 768 → 16 projection of the query features (class-specific; can learn
            training-class semantics, so it can also hurt held-out classes)
Models:
  pointwise_aff   1×1 convs, maps + aff: recalibration without spatial context
  spatial_maps    dilated 3×3 convs (receptive field 41 tokens), maps only
  spatial_aff     same, maps + aff
  spatial_feat    same, maps + aff + feat

    uv run python experiments/fewshot_gate/refine_cnn.py --dataset ignite \
        --results experiments/fewshot_gate/results/ignite
    uv run python experiments/fewshot_gate/refine_cnn.py --dataset anorak --patient-key roi \
        --results experiments/fewshot_gate/results/anorak_roi
    # controls: refiner trained on the other half of the patients; trained on IGNITE only
    ... --dataset ignite --results .../ignite --class-folds 5 --patient-halves
    ... --dataset anorak --patient-key roi --results .../anorak_roi \
        --train-dataset ignite --train-results .../ignite

The support LR is solved by batched Newton (``support_logreg_batched``, same objective as
the gate's LBFGS; query-sign agreement ≥ 99.8 % per episode, 10× faster).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import fsl
import numpy as np
import torch
import torch.nn.functional as F
from run_gate import LR_WD
from torch import nn

SHIFTS = [(dy * s, dx * s) for s in (1, 2) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
          if (dy, dx) != (0, 0)]
MODELS = ["pointwise_aff", "spatial_maps", "spatial_aff", "spatial_feat"]


def support_logreg_batched(supports, queries, wds, iters=25):
    """Same objective as ``run_gate.support_logreg_multi`` (mean BCE over the support
    tokens + wd·‖w‖², bias unregularised), for B episodes × len(wds) problems at once,
    solved by damped Newton with a backtracking step choice per problem.
    ``supports``: per episode a list of (feats E×h×w, target h×w); ``queries``: per
    episode E×h×w. Returns per episode len(wds)×h×w logits."""
    xs, ys = [], []
    for sups in supports:
        xs.append(torch.cat([f[:, t >= 0] for f, t in sups], dim=1).T)
        ys.append(torch.cat([t[t >= 0] for _, t in sups]).float())
    B, N, E = len(xs), max(len(y) for y in ys), xs[0].shape[1]
    dev = xs[0].device
    X = torch.zeros(B, N, E + 1, device=dev)
    Y = torch.zeros(B, N, device=dev)
    M = torch.zeros(B, N, device=dev)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, : len(y), :E], X[i, : len(y), E], Y[i, : len(y)], M[i, : len(y)] = x, 1, y, 1
    n = M.sum(1)
    wd = torch.tensor(wds, device=dev)
    reg = torch.ones(E + 1, device=dev)
    reg[E] = 0
    J = len(wds)
    w = torch.zeros(B, J, E + 1, device=dev)

    def loss(w):
        z = torch.einsum("bne,bje->bjn", X, w)
        bce = F.binary_cross_entropy_with_logits(z, Y[:, None].expand_as(z), reduction="none")
        return (bce * M[:, None]).sum(-1) / n[:, None] + wd * (w[..., :E] ** 2).sum(-1)

    cur = loss(w)
    for _ in range(iters):
        z = torch.einsum("bne,bje->bjn", X, w)
        p = torch.sigmoid(z)
        r = (p - Y[:, None]) * M[:, None] / n[:, None, None]
        g = torch.einsum("bjn,bne->bje", r, X) + 2 * wd[:, None] * w * reg
        s = p * (1 - p) * M[:, None] / n[:, None, None]
        H = torch.einsum("bne,bjn,bnf->bjef", X, s, X)
        H = H + torch.diag_embed(2 * wd[:, None] * reg + 1e-6)
        step = torch.linalg.solve(H.double(), g.double()).float()
        best_w, best = w, cur
        for a in (1.0, 0.5, 0.25, 0.125):
            cand = w - a * step
            lc = loss(cand)
            better = lc < best
            best_w = torch.where(better[..., None], cand, best_w)
            best = torch.where(better, lc, best)
        if torch.allclose(best, cur, rtol=0, atol=1e-7):
            w = best_w
            break
        w, cur = best_w, best
    return [torch.einsum("chw,jc->jhw", q, w[i, :, :E]) + w[i, :, E][:, None, None]
            for i, q in enumerate(queries)]


def records(rois, episodes, device, cache=None, chunk=32):
    """Per-episode tensors: maps (4×h×w), support-LR logits, target (h×w), query crop."""
    if cache is not None and cache.exists():
        return torch.load(cache)
    by_id = {r.sample_id: r for r in rois}
    out = []
    for i in range(0, len(episodes), chunk):
        eps = episodes[i : i + chunk]
        sups, qfs = [], []
        for ep in eps:
            c = ep["class"]
            sups.append([(fsl.crop_feats(by_id[s["roi"]], s, device),
                          fsl.binary_target(by_id[s["roi"]], c, s["y"], s["x"], s["h"], s["w"])
                          .to(device)) for s in ep["support"]])
            qfs.append(fsl.crop_feats(by_id[ep["query"]["roi"]], ep["query"], device))
        lrs = support_logreg_batched(sups, qfs, LR_WD)
        for ep, sp, qf, lr in zip(eps, sups, qfs, lrs):
            q = ep["query"]
            d = fsl.margin(qf, *fsl.prototypes(sp))
            out.append({
                "class": ep["class"], "negative": ep["negative"], "query": q,
                "maps": torch.cat([d[None] * 10, (lr / 5).clamp(-4, 4)]).half().cpu(),
                "lr": lr.float().cpu(),
                "t": fsl.binary_target(by_id[q["roi"]], ep["class"], q["y"], q["x"], q["h"], q["w"]),
            })
    if cache is not None:
        torch.save(out, cache)
    return out


def affinities(f):
    """f: B×E×h×w normalised → B×16×h×w cosine to shifted neighbours (0 outside)."""
    p = 2
    fp = F.pad(f, (p, p, p, p))
    h, w = f.shape[-2:]
    return torch.stack([(f * fp[:, :, p + dy : p + dy + h, p + dx : p + dx + w]).sum(1)
                        for dy, dx in SHIFTS], 1)


class Refiner(nn.Module):
    def __init__(self, kind, width=32):
        super().__init__()
        self.kind = kind
        n_in = 4 + (0 if kind == "spatial_maps" else 16) + (16 if kind == "spatial_feat" else 0)
        self.proj = nn.Conv2d(768, 16, 1) if kind == "spatial_feat" else None
        if kind == "pointwise_aff":
            layers, c = [], n_in
            for _ in range(4):
                layers += [nn.Conv2d(c, width, 1), nn.GELU()]
                c = width
        else:  # receptive field 1 + 2·(1+2+4+8+4+1) = 41 tokens
            layers, c = [], n_in
            for dil in (1, 2, 4, 8, 4, 1):
                layers += [nn.Conv2d(c, width, 3, padding=dil, dilation=dil), nn.GELU()]
                c = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, maps, aff, feats, base):
        x = [maps]
        if self.kind != "spatial_maps":
            x.append(aff)
        if self.proj is not None:
            x.append(self.proj(feats))
        return base + self.head(self.body(torch.cat(x, 1)))[:, 0]


def pad(x, size=32, value=0):
    """Edge crops can be smaller than the crop size: pad bottom/right."""
    h, w = x.shape[-2:]
    return F.pad(x, (0, size - w, 0, size - h), value=value)


class Stack:
    """All episodes of one shot count as padded GPU tensors, so a step only indexes."""

    def __init__(self, recs, rois_by_id, device, chunk=256):
        self.maps = torch.stack([pad(r["maps"]) for r in recs]).to(device)
        self.lr = torch.stack([pad(r["lr"]) for r in recs]).to(device)
        self.t = torch.stack([pad(r["t"], value=fsl.IGN) for r in recs]).to(device)
        feats, aff = [], []
        for i in range(0, len(recs), chunk):
            f = torch.stack([pad(fsl.crop_feats(rois_by_id[r["query"]["roi"]], r["query"], device))
                             for r in recs[i : i + chunk]])
            feats.append(f.half())
            aff.append(affinities(f).half())
        self.feats, self.aff = torch.cat(feats), torch.cat(aff)

    def batch(self, idx, wd_idx, kind, augment, rng=None):
        idx = torch.as_tensor(idx, device=self.maps.device)
        maps, aff = self.maps[idx].float(), self.aff[idx].float()
        feats = self.feats[idx].float() if kind == "spatial_feat" else None
        base, t = self.lr[idx, wd_idx], self.t[idx]
        if augment:
            k = int(rng.integers(4))
            flip = bool(rng.integers(2))
            aug = lambda x: None if x is None else torch.rot90(x.flip(-1) if flip else x, k, (-2, -1))
            maps, aff, feats, base, t = map(aug, (maps, aff, feats, base, t))
            # the 16 affinity maps are tied to neighbour directions: permute them with the
            # same flip / rotation so each channel keeps its geometric meaning
            aff = aff[:, AFF_PERM[(flip, k)]]
        return maps, aff, feats, base, t


def _aff_perm():
    """Channel permutation of the affinity maps under flip-then-rot90 of the grid."""
    perms = {}
    for flip in (False, True):
        for k in range(4):
            out = []
            for dy, dx in SHIFTS:
                # where does the neighbour offset (dy, dx) of an output token come from?
                # apply the inverse transform to the offset
                y, x = dy, dx
                for _ in range(k):  # inverse of rot90 (counter-clockwise) is clockwise
                    y, x = x, -y
                if flip:
                    x = -x
                out.append(SHIFTS.index((y, x)))
            perms[(flip, k)] = out
    return perms


AFF_PERM = _aff_perm()


def train(kind, stack, idx_pool, wd_idx, steps, bs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Refiner(kind).to(stack.maps.device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        idx = rng.choice(idx_pool, bs, replace=False)
        maps, aff, feats, base, t = stack.batch(idx, wd_idx, kind, True, rng)
        logit = net(maps, aff, feats, base)
        v = t >= 0
        loss = F.binary_cross_entropy_with_logits(logit[v], (t[v] == fsl.FG).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def predict(net, stack, recs, idx_pool, wd_idx, bs=512):
    out = []
    for i in range(0, len(idx_pool), bs):
        idx = idx_pool[i : i + bs]
        maps, aff, feats, base, _ = stack.batch(idx, wd_idx, net.kind, False)
        pred = (net(maps, aff, feats, base) > 0).cpu().numpy()
        for p, j in zip(pred, idx):
            h, w = recs[j]["t"].shape
            out.append(p[:h, :w])
    return out


def per_class(recs, preds):
    by_c = {}
    for r, p in zip(recs, preds):
        row = fsl.counts(p, r["t"].numpy())
        row["negative"] = r["negative"]
        by_c.setdefault(r["class"], []).append(row)
    return {c: fsl.aggregate(rows) for c, rows in by_c.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", type=Path, default=Path("data/features/h0-mini"))
    p.add_argument("--dataset", required=True)
    p.add_argument("--patient-key", default="patient_id")
    p.add_argument("--results", type=Path, required=True, help="gate output dir (episodes)")
    p.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    p.add_argument("--n-train", type=int, default=400, help="training episodes per class")
    p.add_argument("--class-folds", type=int, default=0, help="0 = leave one class out")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=1, help="training-episode seed (gate used 0)")
    p.add_argument("--patient-halves", action="store_true",
                   help="refiner trained on query patients disjoint from the evaluated queries "
                        "(two patient halves, swapped)")
    p.add_argument("--train-dataset", default=None,
                   help="train the refiner on all classes of this dataset instead (one fold)")
    p.add_argument("--train-patient-key", default="patient_id")
    p.add_argument("--train-results", type=Path, default=None, help="cache dir for --train-dataset")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    cross = args.train_dataset is not None

    root = args.features / args.dataset
    rois = fsl.load_rois(root, args.patient_key)
    for r in rois:  # crops then slice GPU memory (≤ 9 GB fp16)
        r.feats = r.feats.to(device)
    rois_by_id = {r.sample_id: r for r in rois}
    names = fsl.load_class_names(root)
    index = fsl.build_index(rois, 32, 16, 0.5)
    if cross:
        troot = args.features / args.train_dataset
        trois = fsl.load_rois(troot, args.train_patient_key)
        for r in trois:
            r.feats = r.feats.to(device)
        assert not set(rois_by_id) & {r.sample_id for r in trois}
        rois_by_id.update({r.sample_id: r for r in trois})
        tclasses = [c for c in sorted(fsl.load_class_names(troot)) if c != 0]
        tindex = fsl.build_index(trois, 32, 16, 0.5)
    summary = {"args": {k: str(v) for k, v in vars(args).items()}, "shots": {}}
    for k in args.shots:
        t0 = time.time()
        ev_eps = json.loads((args.results / f"episodes_{args.dataset}_{k}shot.json").read_text())
        classes = sorted({e["class"] for e in ev_eps})
        ev = records(rois, ev_eps, device, args.results / f"refine_cache_eval_{k}shot.pt")
        tr_name = f"refine_cache_train_{k}shot_seed{args.seed}_n{args.n_train}.pt"
        if cross:
            tr_eps, _ = fsl.sample_episodes(trois, tindex, tclasses, k, args.n_train, 0.25, 8,
                                            args.seed)
            tr = records(trois, tr_eps, device, args.train_results / tr_name)
        else:
            tr_eps, _ = fsl.sample_episodes(rois, index, classes, k, args.n_train, 0.25, 8,
                                            args.seed)
            tr = records(rois, tr_eps, device, args.results / tr_name)
        recs = ev + tr
        stack = Stack(recs, rois_by_id, device)
        is_ev = np.arange(len(recs)) < len(ev)
        cls = np.array([r["class"] for r in recs])
        pats = sorted({r["query"]["patient"] for r in recs})
        perm = np.random.default_rng(args.seed).permutation(len(pats))
        half_of = {pt: int(perm[i] % 2) for i, pt in enumerate(pats)}
        half = np.array([half_of[r["query"]["patient"]] for r in recs])
        halves = [(0, 1), (1, 0)] if args.patient_halves else [(None, None)]
        print(f"{k}-shot: {len(tr)} train / {len(ev)} eval episodes ({time.time() - t0:.0f}s)",
              flush=True)
        n_folds = 1 if cross else (args.class_folds or len(classes))
        folds = [classes[i::n_folds] for i in range(n_folds)]
        res = {m: {} for m in ["support_lr"] + MODELS}
        for held in folds:
            acc = {m: ([], []) for m in res}  # evaluated records, predictions
            for h_tr, h_ev in halves:
                # cross-dataset: every training record (class ids of the datasets overlap)
                tr_m = ~is_ev & (cross | ~np.isin(cls, held))
                ev_m = is_ev & np.isin(cls, held)
                if h_tr is not None:
                    tr_m &= half == h_tr
                    ev_m &= half == h_ev
                tr_i, ev_i = np.flatnonzero(tr_m), np.flatnonzero(ev_m)
                tr_f, ev_f = [recs[i] for i in tr_i], [recs[i] for i in ev_i]

                # weight decay of the base LR: chosen on the training classes
                def lr_iou(j, tr_f=tr_f):
                    pc = per_class(tr_f, [r["lr"][j].numpy() > 0 for r in tr_f])
                    return np.mean([v["iou"] for v in pc.values()])
                wd_idx = max(range(len(LR_WD)), key=lr_iou)
                acc["support_lr"][0].extend(ev_f)
                acc["support_lr"][1].extend(r["lr"][wd_idx].numpy() > 0 for r in ev_f)
                for m in MODELS:
                    net = train(m, stack, tr_i, wd_idx, args.steps, args.batch_size, args.seed)
                    acc[m][0].extend(ev_f)
                    acc[m][1].extend(predict(net, stack, recs, ev_i, wd_idx))
            for m, (rs, ps) in acc.items():
                res[m].update(per_class(rs, ps))
            print(f"  fold {[names[c] for c in held]} done ({time.time() - t0:.0f}s)", flush=True)

        cols = ["support_lr"] + MODELS
        print(f"\n### {args.dataset} {k}-shot: IoU (positive queries) / neg FPR")
        print("| class | " + " | ".join(cols) + " |")
        print("|---|" + "---|" * len(cols))
        for c in classes:
            print(f"| {names[c]} | " + " | ".join(
                f"{res[m][c]['iou']:.3f} / {res[m][c].get('neg_fpr', float('nan')):.3f}"
                for m in cols) + " |")
        print("| **mean** | " + " | ".join(
            f"**{np.mean([res[m][c]['iou'] for c in classes]):.3f}** / "
            f"{np.nanmean([res[m][c].get('neg_fpr', np.nan) for c in classes]):.3f}"
            for m in cols) + " |", flush=True)
        summary["shots"][str(k)] = {m: {names[c]: v for c, v in r.items()} for m, r in res.items()}
    out = f"refine_cnn_from_{args.train_dataset}.json" if cross else "refine_cnn.json"
    if args.patient_halves:
        out = out.replace(".json", "_patient_halves.json")
    if args.seed != 1:  # seed 1 keeps the original names
        out = out.replace(".json", f"_seed{args.seed}.json")
    (args.results / out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
