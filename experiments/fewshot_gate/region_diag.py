"""Are the prototype's region errors reachable by propagation from correct seeds?

Recomputes the prototype predictions (σ = 0, the stored per-class α, β) on the saved
episodes and splits the region-error tokens (not boundary, not speckle; see
``fsl.error_categories``):
  - FN region tokens in a GT foreground component that contains a true positive
    ("seeded": growing from detected tissue could reach them) vs in a component the
    prototype missed entirely ("unseeded");
  - FP region tokens in a predicted component that touches GT foreground ("attached")
    vs one that doesn't ("detached": a whole false region, i.e. a semantic confusion).
Also the IoU after the oracle "fill seeded GT components, drop detached FP
components", a generous bound for a seed-propagating refiner.

    uv run python experiments/fewshot_gate/region_diag.py --dataset ignite \
        --results experiments/fewshot_gate/results/ignite
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

import fsl

ST = np.ones((3, 3), bool)


def region_masks(pred, t, small=4):
    v = t >= 0
    g = t == fsl.FG
    band = (ndimage.binary_dilation(g, ST) & ~ndimage.binary_erosion(g, ST, border_value=1)) & v
    out = {}
    for name, err in (("fp", pred & ~g & v), ("fn", ~pred & g)):
        lab, n = ndimage.label(err, ST)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        out[name] = err & ~band & ~((sizes[lab] <= small) & err)
    return out


def oracle_propagate(pred, t):
    v = t >= 0
    g = t == fsl.FG
    out = pred.copy()
    lab, _ = ndimage.label(g, ST)
    seeded = np.unique(lab[pred & g])
    out |= np.isin(lab, seeded[seeded > 0])
    lab, _ = ndimage.label(pred, ST)
    attached = np.unique(lab[pred & g])
    detached = (lab > 0) & ~np.isin(lab, attached)
    out[detached & v] = False
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=Path("data/features/h0-mini"))
    p.add_argument("--dataset", required=True)
    p.add_argument("--patient-key", default="patient_id")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)

    res = json.loads((args.results / "results.json").read_text())
    root = args.features / args.dataset
    rois = {r.sample_id: r for r in fsl.load_rois(root, args.patient_key)}
    names = fsl.load_class_names(root)
    summary = {}
    for k, per_class in res["shots"].items():
        eps = json.loads((args.results / f"episodes_{args.dataset}_{k}shot.json").read_text())
        acc = {}
        for ep in eps:
            name = names[ep["class"]]
            a, b = per_class[name]["calibration"]["alpha_beta"]
            sups = []
            for s in ep["support"]:
                roi = rois[s["roi"]]
                sups.append((fsl.crop_feats(roi, s, device),
                             fsl.binary_target(roi, ep["class"], s["y"], s["x"], s["h"], s["w"])
                             .to(device)))
            q = ep["query"]
            qroi = rois[q["roi"]]
            d = fsl.margin(fsl.crop_feats(qroi, q, device), *fsl.prototypes(sups)).cpu()
            t = fsl.binary_target(qroi, ep["class"], q["y"], q["x"], q["h"], q["w"]).numpy()
            pred = (a * d + b > 0).numpy()
            g = t == fsl.FG
            reg = region_masks(pred, t)
            lab, _ = ndimage.label(g, ST)
            seeded = np.isin(lab, np.unique(lab[pred & g])) & g
            plab, _ = ndimage.label(pred, ST)
            attached = np.isin(plab, np.unique(plab[pred & g])) & pred
            c = acc.setdefault(name, {"fn_seeded": 0, "fn_unseeded": 0, "fp_attached": 0,
                                      "fp_detached": 0, "rows": [], "rows_oracle": []})
            c["fn_seeded"] += int((reg["fn"] & seeded).sum())
            c["fn_unseeded"] += int((reg["fn"] & ~seeded).sum())
            c["fp_attached"] += int((reg["fp"] & attached).sum())
            c["fp_detached"] += int((reg["fp"] & ~attached).sum())
            for key, pr in (("rows", pred), ("rows_oracle", oracle_propagate(pred, t))):
                row = fsl.counts(pr, t)
                row["negative"] = ep["negative"]
                c[key].append(row)
        out = {}
        print(f"\n### {args.dataset} {k}-shot")
        print("| class | proto IoU | oracle propagate IoU | FN region seeded | FP region detached |")
        print("|---|---|---|---|---|")
        for name, c in acc.items():
            fn = c["fn_seeded"] + c["fn_unseeded"]
            fp = c["fp_attached"] + c["fp_detached"]
            out[name] = {
                "iou": fsl.aggregate(c["rows"])["iou"],
                "iou_oracle_propagate": fsl.aggregate(c["rows_oracle"])["iou"],
                **{kk: c[kk] for kk in ("fn_seeded", "fn_unseeded", "fp_attached", "fp_detached")},
            }
            print(f"| {name} | {out[name]['iou']:.3f} | {out[name]['iou_oracle_propagate']:.3f} "
                  f"| {c['fn_seeded'] / max(fn, 1):.2f} | {c['fp_detached'] / max(fp, 1):.2f} |")
        tot = {kk: sum(v[kk] for v in out.values())
               for kk in ("fn_seeded", "fn_unseeded", "fp_attached", "fp_detached")}
        print(f"| **mean / pooled** | **{np.mean([v['iou'] for v in out.values()]):.3f}** "
              f"| **{np.mean([v['iou_oracle_propagate'] for v in out.values()]):.3f}** "
              f"| **{tot['fn_seeded'] / (tot['fn_seeded'] + tot['fn_unseeded']):.2f}** "
              f"| **{tot['fp_detached'] / (tot['fp_attached'] + tot['fp_detached']):.2f}** |")
        summary[k] = out
    (args.results / "region_diag.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
