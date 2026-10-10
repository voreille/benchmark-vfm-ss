"""Export frozen-encoder token features of whole ROIs, with token-level class fractions.

For each ROI of a ``data/fss/<dataset>`` folder, the ROI is cropped to a multiple of the
patch size, cut into ``tile × tile`` crops (non-overlapping, the last row/column of crops
shifted inwards to end at the ROI edge, so no padding unless the ROI is smaller than one
tile), run through ``pathseg.models.encoder.Encoder`` (input ``img / 255`` as in the
training modules) and stitched back into one token grid. Where shifted crops overlap, the
later crop's tokens are kept.

One ``.pt`` file per ROI:
    features     fp16  E×h×w   patch-token embeddings (not normalised)
    class_frac   fp16  K×h×w   fraction of each token's pixels per class
    ignore_frac  fp16  h×w     fraction of each token's pixels with the ignore label
plus ``manifest.csv`` (ids, split, fold, grid size, mpp, encoder, tile, git commit).

    uv run python -m pathseg.preprocessing.export_token_features data/fss/ignite \
        --out data/features/h0-mini/ignite --split train
    uv run python -m pathseg.preprocessing.export_token_features data/fss/anorak \
        --out data/features/h0-mini/anorak --split train \
        --split-csv data/fss/anorak/split_with_test_fold0.csv
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from pathseg.models.encoder import Encoder

IGNORE = 255


def _load(root: Path, relpath: str, npy_dir: str, mode: str) -> np.ndarray:
    npy = root / npy_dir / f"{Path(relpath).stem}.npy"
    if npy.exists():
        return np.load(npy)
    return np.asarray(Image.open(root / relpath).convert(mode))


def tile_starts(size: int, tile: int) -> list[int]:
    """Crop origins covering ``[0, size)``; the last one ends at ``size``."""
    starts = list(range(0, size - tile + 1, tile))
    if starts[-1] + tile < size:
        starts.append(size - tile)
    return starts


@torch.no_grad()
def encode_roi(
    encoder: Encoder,
    img: torch.Tensor,
    tile: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """``img``: 3×H×W uint8 with H, W multiples of the patch size and ≥ ``tile``.
    Returns the E×(H/p)×(W/p) token grid in fp32."""
    patch = encoder.patch_size[0]
    _, height, width = img.shape
    origins = [(y, x) for y in tile_starts(height, tile) for x in tile_starts(width, tile)]
    grid = torch.zeros(encoder.embed_dim, height // patch, width // patch)
    t = tile // patch
    for i in range(0, len(origins), batch_size):
        chunk = origins[i : i + batch_size]
        crops = torch.stack([img[:, y : y + tile, x : x + tile] for y, x in chunk])
        crops = crops.to(device, non_blocking=True).float() / 255.0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            (fmap,) = encoder.forward_feature_maps(crops)
        fmap = fmap.float().cpu()
        for (y, x), f in zip(chunk, fmap):
            grid[:, y // patch : y // patch + t, x // patch : x // patch + t] = f
    return grid


def token_fractions(
    mask: torch.Tensor, num_classes: int, patch: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mask``: H×W labels in ``[0, num_classes) ∪ {IGNORE}``. Returns per-token class
    fractions (K×h×w) and the ignore fraction (h×w). Unknown labels count as ignore."""
    m = mask.long().clone()
    m[(m >= num_classes)] = num_classes
    onehot = F.one_hot(m, num_classes + 1).permute(2, 0, 1).float()[None]
    frac = F.avg_pool2d(onehot, patch)[0]
    return frac[:num_classes], frac[num_classes]


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="dataset folder, e.g. data/fss/ignite")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="train", help="'all' to export every ROI")
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help="CSV with sample_id, split, validation_fold, overriding metadata.csv",
    )
    parser.add_argument("--encoder-id", default="h0-mini")
    parser.add_argument("--tile", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=None, help="first N ROIs only")
    args = parser.parse_args()

    meta = pd.read_csv(args.root / "metadata.csv")
    if args.split_csv is not None:
        split = pd.read_csv(args.split_csv)[["sample_id", "split", "validation_fold"]]
        meta = meta.drop(columns=["split", "validation_fold"], errors="ignore").merge(
            split, on="sample_id", how="left"
        )
    if args.split != "all":
        meta = meta[meta["split"] == args.split]
    if args.limit is not None:
        meta = meta.head(args.limit)

    label_map = json.loads((args.root / "label_map.json").read_text())
    class_ids = sorted(v for v in label_map.values() if v != IGNORE)
    num_classes = max(class_ids) + 1
    class_names = {v: k for k, v in label_map.items() if v != IGNORE}

    device = torch.device(args.device)
    encoder = Encoder(encoder_id=args.encoder_id, img_size=(args.tile, args.tile))
    encoder.eval().to(device)
    patch = encoder.patch_size[0]
    if args.tile % patch:
        raise ValueError(f"tile {args.tile} is not a multiple of patch size {patch}")

    feat_dir = args.out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    rows = []
    for i, r in enumerate(meta.itertuples(index=False)):
        out = feat_dir / f"{r.sample_id}.pt"
        img = _load(args.root, r.image_relpath, "images_npy", "RGB")
        mask = _load(args.root, r.mask_relpath, "masks_semantic_npy", "L")
        if mask.shape != img.shape[:2]:
            raise ValueError(f"{r.sample_id}: mask {mask.shape} vs image {img.shape}")
        height, width = (s // patch * patch for s in img.shape[:2])
        if not out.exists():
            img_t = torch.from_numpy(np.ascontiguousarray(img[:height, :width])).permute(2, 0, 1)
            mask_t = torch.from_numpy(np.ascontiguousarray(mask[:height, :width]))
            pad_h, pad_w = max(0, args.tile - height), max(0, args.tile - width)
            if pad_h or pad_w:  # ROI smaller than a tile: pad, crop tokens back
                # reflect needs pad < size; replicate for very thin ROIs
                mode = "reflect" if pad_h < height and pad_w < width else "replicate"
                img_t = F.pad(img_t[None].float(), (0, pad_w, 0, pad_h), mode=mode)[0]
                img_t = img_t.round().to(torch.uint8)
            grid = encode_roi(encoder, img_t, args.tile, args.batch_size, device)
            grid = grid[:, : height // patch, : width // patch]
            class_frac, ignore_frac = token_fractions(mask_t, num_classes, patch)
            tmp = out.with_suffix(".tmp")
            torch.save(
                {
                    "features": grid.half(),
                    "class_frac": class_frac.half(),
                    "ignore_frac": ignore_frac.half(),
                    "sample_id": r.sample_id,
                },
                tmp,
            )
            tmp.rename(out)
        rows.append(
            {
                "dataset_id": getattr(r, "dataset_id", args.root.name),
                "sample_id": r.sample_id,
                "patient_id": getattr(r, "patient_id", None),
                "split": r.split,
                "validation_fold": r.validation_fold,
                "path": str(out.relative_to(args.out)),
                "grid_h": height // patch,
                "grid_w": width // patch,
                "height": height,
                "width": width,
                "mpp": getattr(r, "mpp_x", None),
                "encoder_id": args.encoder_id,
                "patch_size": patch,
                "tile": args.tile,
                "commit": commit,
            }
        )
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(meta)} ROIs", flush=True)

    pd.DataFrame(rows).to_csv(args.out / "manifest.csv", index=False)
    (args.out / "classes.json").write_text(
        json.dumps({"num_classes": num_classes, "names": class_names}, indent=2)
    )
    print(f"wrote {len(rows)} ROIs to {args.out}")


if __name__ == "__main__":
    main()
