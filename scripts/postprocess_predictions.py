from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from tqdm import tqdm


def filter_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    if min_voxels <= 0:
        return mask.astype(bool)

    mask = mask.astype(bool)
    if not mask.any():
        return mask

    structure = np.ones((3, 3, 3), dtype=bool)
    labeled, num_components = ndimage.label(mask, structure=structure)
    if num_components == 0:
        return mask

    component_sizes = np.bincount(labeled.ravel())
    keep = component_sizes >= min_voxels
    keep[0] = False
    return keep[labeled]


def segmentation_to_regions(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wt = np.isin(seg, (1, 2, 3))
    tc = np.isin(seg, (1, 3))
    et = seg == 3
    return wt, tc, et


def regions_to_segmentation(wt: np.ndarray, tc: np.ndarray, et: np.ndarray) -> np.ndarray:
    seg = np.zeros(wt.shape, dtype=np.uint8)
    seg[wt] = 2
    seg[tc] = 1
    seg[et] = 3
    return seg


def postprocess_array(seg: np.ndarray, min_wt: int, min_tc: int, min_et: int) -> np.ndarray:
    unique = set(int(x) for x in np.unique(seg))
    unexpected = unique - {0, 1, 2, 3}
    if unexpected:
        raise RuntimeError(f"Prediction contains unexpected labels: {sorted(unexpected)}")

    wt, tc, et = segmentation_to_regions(seg)
    wt = filter_small_components(wt, min_wt)
    tc = filter_small_components(tc & wt, min_tc)
    et = filter_small_components(et & tc, min_et)
    return regions_to_segmentation(wt, tc, et)


def postprocess_file(input_file: Path, output_file: Path, min_wt: int, min_tc: int, min_et: int) -> None:
    img = nib.load(str(input_file))
    seg = np.asanyarray(img.dataobj)
    out = postprocess_array(seg, min_wt=min_wt, min_tc=min_tc, min_et=min_et)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    out_img = nib.Nifti1Image(out, affine=img.affine, header=img.header)
    out_img.set_data_dtype(np.uint8)
    nib.save(out_img, str(output_file))


def postprocess_folder(input_dir: Path, output_dir: Path, min_wt: int, min_tc: int, min_et: int) -> None:
    input_files = sorted(input_dir.glob("*.nii.gz"))
    if not input_files:
        raise RuntimeError(f"No .nii.gz predictions found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for input_file in tqdm(input_files, desc="Postprocessing"):
        postprocess_file(
            input_file=input_file,
            output_file=output_dir / input_file.name,
            min_wt=min_wt,
            min_tc=min_tc,
            min_et=min_et,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Postprocess BraTS region predictions.")
    parser.add_argument("--input", required=True, help="Folder with raw nnU-Net .nii.gz predictions.")
    parser.add_argument("--output", required=True, help="Folder for postprocessed predictions.")
    parser.add_argument("--min-wt", type=int, default=250, help="Minimum WT connected component size in voxels.")
    parser.add_argument("--min-tc", type=int, default=150, help="Minimum TC connected component size in voxels.")
    parser.add_argument("--min-et", type=int, default=100, help="Minimum ET connected component size in voxels.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    postprocess_folder(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        min_wt=args.min_wt,
        min_tc=args.min_tc,
        min_et=args.min_et,
    )


if __name__ == "__main__":
    main()
