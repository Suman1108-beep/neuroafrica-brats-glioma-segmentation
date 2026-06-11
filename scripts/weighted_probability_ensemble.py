#!/usr/bin/env python3
"""
Weighted probability ensembling for BraTS-GoAT region predictions.

This blends nnU-Net region probability .npz files, converts WT/TC/ET regions
back to official BraTS labels, applies small-component filtering, and creates
Synapse-ready zip files.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from tqdm import tqdm


@dataclass(frozen=True)
class Variant:
    name: str
    weights: tuple[float, float, float]


def parse_variant(text: str) -> Variant:
    if "=" not in text:
        raise argparse.ArgumentTypeError("Variant must be name=w_wt,w_tc,w_et")
    name, value = text.split("=", 1)
    weights = tuple(float(x) for x in value.split(","))
    if len(weights) != 3:
        raise argparse.ArgumentTypeError("Variant needs three Swin weights: WT,TC,ET")
    if any(w < 0 or w > 1 for w in weights):
        raise argparse.ArgumentTypeError("Weights must be between 0 and 1")
    clean = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    return Variant(clean, weights)  # weights are Swin weights; plain weight is 1-w


def filter_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    mask = mask.astype(bool, copy=False)
    if min_voxels <= 0 or not mask.any():
        return mask
    labeled, n_components = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    if n_components == 0:
        return mask
    sizes = np.bincount(labeled.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[labeled]


def probs_to_segmentation(
    probs: np.ndarray,
    min_wt: int,
    min_tc: int,
    min_et: int,
) -> np.ndarray:
    # nnU-Net stores region probabilities as (WT, TC, ET) in z, y, x order.
    wt = probs[0] > 0.5
    tc = probs[1] > 0.5
    et = probs[2] > 0.5

    wt = filter_small_components(wt, min_wt)
    tc = filter_small_components(tc & wt, min_tc)
    et = filter_small_components(et & tc, min_et)

    seg_zyx = np.zeros(wt.shape, dtype=np.uint8)
    seg_zyx[wt] = 2
    seg_zyx[tc] = 1
    seg_zyx[et] = 3
    return np.transpose(seg_zyx, (2, 1, 0))


def load_probs(path: Path) -> np.ndarray:
    with np.load(path) as data:
        probs = data["probabilities"].astype(np.float32, copy=False)
    if probs.ndim != 4 or probs.shape[0] != 3:
        raise ValueError(f"Expected probabilities with shape (3,z,y,x), got {probs.shape} in {path}")
    return probs


def save_segmentation(seg_xyz: np.ndarray, reference_path: Path, output_path: Path) -> None:
    reference = nib.load(str(reference_path))
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    image = nib.Nifti1Image(seg_xyz.astype(np.uint8, copy=False), reference.affine, header)
    nib.save(image, str(output_path))


def zip_folder(folder: Path, zip_path: Path) -> None:
    files = sorted(folder.glob("*.nii.gz"))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file in files:
            zf.write(file, arcname=file.name)


def run_variant(
    variant: Variant,
    plain_dir: Path,
    swin_dir: Path,
    out_root: Path,
    min_wt: int,
    min_tc: int,
    min_et: int,
) -> dict[str, object]:
    out_dir = out_root / variant.name
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "change_summary.csv"

    plain_npzs = sorted(plain_dir.glob("*.npz"))
    if not plain_npzs:
        raise RuntimeError(f"No .npz files found in {plain_dir}")

    w = np.asarray(variant.weights, dtype=np.float32)[:, None, None, None]
    changed_voxels = 0
    total_voxels = 0
    written = 0

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case", "changed_voxels", "total_voxels", "changed_fraction"],
        )
        writer.writeheader()

        for plain_npz in tqdm(plain_npzs, desc=variant.name):
            case_id = plain_npz.stem
            swin_npz = swin_dir / plain_npz.name
            plain_nii = plain_dir / f"{case_id}.nii.gz"
            if not swin_npz.exists():
                raise RuntimeError(f"Missing Swin probability file: {swin_npz}")
            if not plain_nii.exists():
                raise RuntimeError(f"Missing plain reference prediction: {plain_nii}")

            plain_probs = load_probs(plain_npz)
            swin_probs = load_probs(swin_npz)
            if plain_probs.shape != swin_probs.shape:
                raise RuntimeError(f"Shape mismatch for {case_id}: {plain_probs.shape} vs {swin_probs.shape}")

            blended = plain_probs * (1.0 - w) + swin_probs * w
            seg = probs_to_segmentation(blended, min_wt=min_wt, min_tc=min_tc, min_et=min_et)

            plain_seg = np.asanyarray(nib.load(str(plain_nii)).dataobj).astype(np.uint8)
            changed = int(np.count_nonzero(seg != plain_seg))
            total = int(seg.size)
            changed_voxels += changed
            total_voxels += total

            save_segmentation(seg, plain_nii, out_dir / f"{case_id}.nii.gz")
            writer.writerow(
                {
                    "case": case_id,
                    "changed_voxels": changed,
                    "total_voxels": total,
                    "changed_fraction": changed / total,
                }
            )
            written += 1

    zip_path = out_root / f"{variant.name}.zip"
    zip_folder(out_dir, zip_path)
    return {
        "name": variant.name,
        "weights_swin_wt_tc_et": variant.weights,
        "written": written,
        "zip": str(zip_path),
        "changed_voxels": changed_voxels,
        "total_voxels": total_voxels,
        "changed_fraction": changed_voxels / max(1, total_voxels),
    }


def run_variants_one_pass(
    variants: list[Variant],
    plain_dir: Path,
    swin_dir: Path,
    out_root: Path,
    min_wt: int,
    min_tc: int,
    min_et: int,
) -> list[dict[str, object]]:
    plain_npzs = sorted(plain_dir.glob("*.npz"))
    if not plain_npzs:
        raise RuntimeError(f"No .npz files found in {plain_dir}")

    state = {}
    csv_files = []
    try:
        for variant in variants:
            out_dir = out_root / variant.name
            out_dir.mkdir(parents=True, exist_ok=True)
            csv_file = (out_dir / "change_summary.csv").open("w", newline="", encoding="utf-8")
            writer = csv.DictWriter(
                csv_file,
                fieldnames=["case", "changed_voxels", "total_voxels", "changed_fraction"],
            )
            writer.writeheader()
            csv_files.append(csv_file)
            state[variant.name] = {
                "variant": variant,
                "out_dir": out_dir,
                "writer": writer,
                "changed_voxels": 0,
                "total_voxels": 0,
                "written": 0,
                "weights": np.asarray(variant.weights, dtype=np.float32)[:, None, None, None],
            }

        for plain_npz in tqdm(plain_npzs, desc="cases"):
            case_id = plain_npz.stem
            swin_npz = swin_dir / plain_npz.name
            plain_nii = plain_dir / f"{case_id}.nii.gz"
            if not swin_npz.exists():
                raise RuntimeError(f"Missing Swin probability file: {swin_npz}")
            if not plain_nii.exists():
                raise RuntimeError(f"Missing plain reference prediction: {plain_nii}")

            plain_probs = load_probs(plain_npz)
            swin_probs = load_probs(swin_npz)
            if plain_probs.shape != swin_probs.shape:
                raise RuntimeError(f"Shape mismatch for {case_id}: {plain_probs.shape} vs {swin_probs.shape}")

            plain_seg = np.asanyarray(nib.load(str(plain_nii)).dataobj).astype(np.uint8)
            total = int(plain_seg.size)

            for item in state.values():
                w = item["weights"]
                blended = plain_probs * (1.0 - w) + swin_probs * w
                seg = probs_to_segmentation(blended, min_wt=min_wt, min_tc=min_tc, min_et=min_et)
                changed = int(np.count_nonzero(seg != plain_seg))

                save_segmentation(seg, plain_nii, item["out_dir"] / f"{case_id}.nii.gz")
                item["writer"].writerow(
                    {
                        "case": case_id,
                        "changed_voxels": changed,
                        "total_voxels": total,
                        "changed_fraction": changed / total,
                    }
                )
                item["changed_voxels"] += changed
                item["total_voxels"] += total
                item["written"] += 1
    finally:
        for csv_file in csv_files:
            csv_file.close()

    results = []
    for item in state.values():
        variant = item["variant"]
        zip_path = out_root / f"{variant.name}.zip"
        zip_folder(item["out_dir"], zip_path)
        results.append(
            {
                "name": variant.name,
                "weights_swin_wt_tc_et": variant.weights,
                "written": item["written"],
                "zip": str(zip_path),
                "changed_voxels": item["changed_voxels"],
                "total_voxels": item["total_voxels"],
                "changed_fraction": item["changed_voxels"] / max(1, item["total_voxels"]),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plain-dir", type=Path, required=True)
    parser.add_argument("--swin-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        type=parse_variant,
        default=[],
        help="name=w_wt,w_tc,w_et where weights are Swin weights",
    )
    parser.add_argument("--min-wt", type=int, default=250)
    parser.add_argument("--min-tc", type=int, default=150)
    parser.add_argument("--min-et", type=int, default=100)
    args = parser.parse_args()

    variants = args.variant or [
        Variant("plain095_swin005", (0.05, 0.05, 0.05)),
        Variant("plain090_swin010", (0.10, 0.10, 0.10)),
        Variant("plain085_swin015", (0.15, 0.15, 0.15)),
        Variant("region_wt015_tc010_et005", (0.15, 0.10, 0.05)),
    ]

    args.out_root.mkdir(parents=True, exist_ok=True)
    results = run_variants_one_pass(
        variants=variants,
        plain_dir=args.plain_dir,
        swin_dir=args.swin_dir,
        out_root=args.out_root,
        min_wt=args.min_wt,
        min_tc=args.min_tc,
        min_et=args.min_et,
    )

    summary_path = args.out_root / "ensemble_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
