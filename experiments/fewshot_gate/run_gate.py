"""Few-shot headroom gate: prototype baseline vs non-learned spatial refiners.

For each held-out class c, every calibrated quantity (α, β of the prototype logit, the
smoothing σ, the morphology op/size, the support-LR weight decay) is chosen on episodes
of the *other* classes (leave-one-class-out), or on another dataset (``--calib-dataset``).
Nothing is fitted on c except what comes from the support crops of each episode.
The supervised ceiling is a softmax linear probe on tokens of other patients.

    uv run python experiments/fewshot_gate/run_gate.py --dataset ignite --out experiments/fewshot_gate/results/ignite
    uv run python experiments/fewshot_gate/run_gate.py --dataset anorak --patient-key roi --out .../anorak
    uv run python experiments/fewshot_gate/run_gate.py --dataset anorak --patient-key roi \
        --calib-dataset ignite --out .../ignite_to_anorak
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import fsl

SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
MORPH = [("none", 1)] + [(op, k) for op in ("open", "close", "open_close") for k in (2, 3, 5)]
LR_WD = [1e-4, 1e-3, 1e-2]
DEFAULT_PATIENT_KEY = {"ignite": "patient_id", "anorak": "roi"}


def support_logreg_multi(supports, query, wds, iters=60):
    """One binary LR per weight decay in ``wds``, fitted jointly (the problems are
    separable). Returns len(wds)×h×w logits."""
    x = torch.cat([f[:, t >= 0] for f, t in supports], dim=1).T
    y = torch.cat([t[t >= 0] for _, t in supports]).float()
    wd = torch.tensor(wds, device=x.device)
    w = torch.zeros(x.shape[1] + 1, len(wds), device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x @ w[:-1] + w[-1]
        bce = F.binary_cross_entropy_with_logits(
            logits, y[:, None].expand_as(logits), reduction="none"
        ).mean(0)
        loss = (bce + wd * (w[:-1] ** 2).sum(0)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return torch.einsum("chw,cj->jhw", query, w[:-1]) + w[-1][:, None, None]


def patient_folds(rois, n_folds, seed):
    patients = sorted({r.patient for r in rois})
    perm = np.random.default_rng(seed).permutation(len(patients))
    return {p: int(perm[i] % n_folds) for i, p in enumerate(patients)}


def fit_ceilings(rois, num_classes, folds, n_folds, device, max_tokens=400_000, seed=0):
    rng = np.random.default_rng(seed)
    probes = []
    for f in range(n_folds):
        xs, ys = [], []
        for roi in rois:
            if folds[roi.patient] == f:
                continue
            _, gh, gw = roi.frac.shape
            lab = fsl.token_labels(roi, 0, 0, gh, gw).flatten()
            keep = lab >= 0
            xs.append(F.normalize(roi.feats.float(), dim=0).flatten(1).T[keep])
            ys.append(lab[keep])
        x, y = torch.cat(xs), torch.cat(ys)
        if len(y) > max_tokens:
            idx = torch.from_numpy(rng.choice(len(y), max_tokens, replace=False))
            x, y = x[idx], y[idx]
        probes.append(fsl.fit_multiclass_probe(x.to(device), y.to(device), num_classes))
    return probes


def episode_records(rois, episodes, probes, folds, device):
    by_id = {r.sample_id: r for r in rois}
    records = []
    for ep in episodes:
        c = ep["class"]
        sups = []
        for s in ep["support"]:
            roi = by_id[s["roi"]]
            sups.append(
                (fsl.crop_feats(roi, s, device),
                 fsl.binary_target(roi, c, s["y"], s["x"], s["h"], s["w"]).to(device))
            )
        qd = ep["query"]
        qroi = by_id[qd["roi"]]
        q = fsl.crop_feats(qroi, qd, device)
        t = fsl.binary_target(qroi, c, qd["y"], qd["x"], qd["h"], qd["w"])
        p_fg, p_bg = fsl.prototypes(sups)
        d = fsl.margin(q, p_fg, p_bg).cpu()
        lr = support_logreg_multi(sups, q, LR_WD).cpu().numpy()
        w = probes[folds[qroi.patient]]
        ceil = (torch.einsum("chw,ck->khw", q, w[:-1]) + w[-1][:, None, None]).argmax(0)
        records.append(
            {
                "class": c,
                "negative": ep["negative"],
                "d": d,
                "t": t.numpy(),
                "lr": lr > 0,
                "ceil": (ceil == c).cpu().numpy(),
                "labels": fsl.token_labels(qroi, qd["y"], qd["x"], qd["h"], qd["w"]).numpy(),
            }
        )
    return records


def macro_iou(records, pred_fn):
    """Mean over classes of the class IoU (summed over its positive queries)."""
    by_c = {}
    for r in records:
        row = fsl.counts(pred_fn(r), r["t"])
        row["negative"] = r["negative"]
        by_c.setdefault(r["class"], []).append(row)
    return float(np.mean([fsl.aggregate(rows)["iou"] for rows in by_c.values()]))


def calibrate(calib, smoothed):
    """α, β for every σ, and the σ / morphology / LR-wd chosen on ``calib`` records."""
    out = {"ab": {}}
    for s in SIGMAS:
        d = torch.cat([smoothed[s][id(r)].flatten() for r in calib])
        t = torch.from_numpy(np.concatenate([r["t"].ravel() for r in calib]))
        v = t >= 0
        out["ab"][s] = fsl.fit_affine(d[v], (t[v] == fsl.FG).double())

    def proto_pred(r, s=0.0):
        a, b = out["ab"][s]
        return (a * smoothed[s][id(r)] + b > 0).numpy()

    out["sigma"] = max(SIGMAS, key=lambda s: macro_iou(calib, lambda r: proto_pred(r, s)))
    out["morph"] = max(MORPH, key=lambda m: macro_iou(calib, lambda r: fsl.morph(proto_pred(r), *m)))
    out["lr_wd"] = max(range(len(LR_WD)), key=lambda j: macro_iou(calib, lambda r: r["lr"][j]))
    return out, proto_pred


def evaluate_class(recs, cal, proto_pred):
    preds = {
        "prototype": lambda r: proto_pred(r),
        "smooth": lambda r: proto_pred(r, cal["sigma"]),
        "morph": lambda r: fsl.morph(proto_pred(r), *cal["morph"]),
        "support_lr": lambda r: r["lr"][cal["lr_wd"]],
        "ceiling": lambda r: r["ceil"],
        "proto_spatial_fixed": lambda r: fsl.spatial_fixed(proto_pred(r), r["t"]),
    }
    res = {}
    for name, fn in preds.items():
        rows = []
        for r in recs:
            row = fsl.counts(fn(r), r["t"])
            row["negative"] = r["negative"]
            rows.append(row)
        res[name] = fsl.aggregate(rows)
    err = {}
    conf = {}
    for r in recs:
        p = proto_pred(r)
        for k, v in fsl.error_categories(p, r["t"]).items():
            err[k] = err.get(k, 0) + v
        fp = p & (r["t"] == fsl.BG)
        for lab in r["labels"][fp]:
            conf[int(lab)] = conf.get(int(lab), 0) + 1
    res["errors"] = err
    res["fp_gt_class"] = dict(sorted(conf.items(), key=lambda kv: -kv[1]))
    return res


def build(args, dataset, patient_key, out_dir, device):
    root = args.features / dataset
    rois = fsl.load_rois(root, patient_key, args.limit)
    names = fsl.load_class_names(root)
    num_classes = max(names) + 1
    classes = [c for c in sorted(names) if c != 0]
    index = fsl.build_index(rois, args.crop, args.stride, args.min_valid)
    folds = patient_folds(rois, 5, args.seed)
    probes = fit_ceilings(rois, num_classes, folds, 5, device, seed=args.seed)
    recs, skipped = {}, {}
    for k in args.shots:
        eps, sk = fsl.sample_episodes(
            rois, index, classes, k, args.n_episodes, args.neg_ratio, args.min_fg, args.seed
        )
        (out_dir / f"episodes_{dataset}_{k}shot.json").write_text(json.dumps(eps))
        skipped[k] = sk
        t0 = time.time()
        recs[k] = episode_records(rois, eps, probes, folds, device)
        print(f"{dataset} {k}-shot: {len(eps)} episodes in {time.time() - t0:.0f}s, skipped {sk}",
              flush=True)
    return recs, names, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--features", type=Path, default=Path("data/features/h0-mini"))
    p.add_argument("--dataset", required=True)
    p.add_argument("--calib-dataset", default=None, help="default: leave-one-class-out")
    p.add_argument("--patient-key", default=None)
    p.add_argument("--calib-patient-key", default=None)
    p.add_argument("--shots", type=int, nargs="+", default=[1, 5])
    p.add_argument("--n-episodes", type=int, default=200)
    p.add_argument("--neg-ratio", type=float, default=0.25)
    p.add_argument("--crop", type=int, default=32)
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--min-fg", type=int, default=8)
    p.add_argument("--min-valid", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    pk = args.patient_key or DEFAULT_PATIENT_KEY.get(args.dataset, "patient_id")
    recs, names, skipped = build(args, args.dataset, pk, args.out, device)
    if args.calib_dataset:
        cpk = args.calib_patient_key or DEFAULT_PATIENT_KEY.get(args.calib_dataset, "patient_id")
        calib_recs, _, _ = build(args, args.calib_dataset, cpk, args.out, device)

    results = {"args": {k: str(v) for k, v in vars(args).items()}, "patient_key": pk,
               "skipped": {str(k): v for k, v in skipped.items()}, "shots": {}}
    for k in args.shots:
        pool = calib_recs[k] if args.calib_dataset else recs[k]
        smoothed = {s: {id(r): fsl.gaussian(r["d"], s) for r in pool + recs[k]} for s in SIGMAS}
        per_class = {}
        for c in sorted({r["class"] for r in recs[k]}):
            calib = pool if args.calib_dataset else [r for r in pool if r["class"] != c]
            cal, proto_pred = calibrate(calib, smoothed)
            res = evaluate_class([r for r in recs[k] if r["class"] == c], cal, proto_pred)
            res["calibration"] = {
                "alpha_beta": cal["ab"][0.0], "sigma": cal["sigma"],
                "morph": list(cal["morph"]), "lr_wd": LR_WD[cal["lr_wd"]],
            }
            per_class[names[c]] = res
        results["shots"][str(k)] = per_class
        print_table(k, per_class)
    (args.out / "results.json").write_text(json.dumps(results, indent=1))


METHODS = ["prototype", "smooth", "morph", "support_lr", "proto_spatial_fixed", "ceiling"]


def print_table(k, per_class):
    print(f"\n### {k}-shot: foreground IoU (positive queries) | FPR on negatives (prototype)")
    print("| class | " + " | ".join(METHODS) + " | neg FPR | err bnd/spk/reg |")
    print("|---|" + "---|" * (len(METHODS) + 2))
    for name, res in per_class.items():
        e = res["errors"]
        tot = max(sum(e.values()), 1)
        b = (e["fp_boundary"] + e["fn_boundary"]) / tot
        s = (e["fp_speckle"] + e["fn_speckle"]) / tot
        g = (e["fp_region"] + e["fn_region"]) / tot
        print(f"| {name} | " + " | ".join(f"{res[m]['iou']:.3f}" for m in METHODS)
              + f" | {res['prototype'].get('neg_fpr', float('nan')):.3f} | {b:.2f}/{s:.2f}/{g:.2f} |")
    mean = {m: np.mean([r[m]["iou"] for r in per_class.values()]) for m in METHODS}
    print("| **mean** | " + " | ".join(f"**{mean[m]:.3f}**" for m in METHODS) + " | | |")


if __name__ == "__main__":
    main()
