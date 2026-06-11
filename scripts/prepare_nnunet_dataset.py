from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
from tqdm import tqdm


CHANNELS = (
    ("0000", "t1c", ("t1c", "t1ce", "t1gd", "t1-contrast", "t1_contrast")),
    ("0001", "t1n", ("t1n", "t1", "t1w", "t1native", "t1_native")),
    ("0002", "t2f", ("t2f", "flair", "t2flair", "t2_flair")),
    ("0003", "t2w", ("t2w", "t2")),
)

SEGMENTATION_SUFFIXES = (
    "seg",
    "segmentation",
    "label",
    "labels",
    "gt",
    "mask",
)

VALID_LABELS = {0, 1, 2, 3}


@dataclass(frozen=True)
class CaseFiles:
    case_id: str
    source_dir: Path
    modalities: dict[str, Path]
    label: Path | None


def strip_nii_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def sanitize_case_id(case_id: str) -> str:
    case_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id.strip())
    case_id = case_id.strip("._-")
    if not case_id:
        raise ValueError("Empty case id after sanitization")
    return case_id


def suffix_matches(stem: str, suffixes: Iterable[str]) -> bool:
    stem = stem.lower()
    for suffix in suffixes:
        suffix = suffix.lower()
        if stem == suffix:
            return True
        if stem.endswith(f"-{suffix}") or stem.endswith(f"_{suffix}"):
            return True
    return False


def find_matching_file(files: list[Path], suffixes: Iterable[str]) -> Path | None:
    matches = [
        f for f in files
        if f.name.endswith((".nii.gz", ".nii")) and suffix_matches(strip_nii_suffix(f), suffixes)
    ]
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise RuntimeError(f"Ambiguous files for suffixes {tuple(suffixes)}: {names}")
    return matches[0] if matches else None


def discover_case_dirs(root: Path) -> list[Path]:
    root = root.resolve()
    candidates = [root]
    candidates.extend(p for p in root.rglob("*") if p.is_dir())
    case_dirs = []
    for candidate in candidates:
        files = [p for p in candidate.iterdir() if p.is_file()]
        if not files:
            continue
        has_all_modalities = all(
            find_matching_file(files, suffixes) is not None
            for _, _, suffixes in CHANNELS
        )
        if has_all_modalities:
            case_dirs.append(candidate)
    return sorted(set(case_dirs))


def discover_cases(root: Path, require_label: bool) -> list[CaseFiles]:
    cases = []
    for case_dir in discover_case_dirs(root):
        files = [p for p in case_dir.iterdir() if p.is_file()]
        modalities = {}
        for channel_id, _, suffixes in CHANNELS:
            match = find_matching_file(files, suffixes)
            if match is None:
                raise RuntimeError(f"Missing modality {suffixes} in {case_dir}")
            modalities[channel_id] = match

        label = find_matching_file(files, SEGMENTATION_SUFFIXES)
        if require_label and label is None:
            raise RuntimeError(f"Missing segmentation label in {case_dir}")

        cases.append(
            CaseFiles(
                case_id=sanitize_case_id(case_dir.name),
                source_dir=case_dir,
                modalities=modalities,
                label=label,
            )
        )
    return cases


def make_unique_case_ids(cases: list[CaseFiles]) -> list[CaseFiles]:
    seen: dict[str, int] = {}
    unique_cases = []
    for case in cases:
        base_id = case.case_id
        count = seen.get(base_id, 0)
        seen[base_id] = count + 1
        if count == 0:
            unique_id = base_id
        else:
            unique_id = f"{base_id}_dup{count:02d}"
        unique_cases.append(
            CaseFiles(
                case_id=unique_id,
                source_dir=case.source_dir,
                modalities=case.modalities,
                label=case.label,
            )
        )
    return unique_cases


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()

    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "symlink":
        os.symlink(src, dst)
    else:
        raise ValueError(f"Unknown copy mode: {mode}")


def validate_label_file(label_path: Path) -> None:
    img = nib.load(str(label_path))
    data = np.asanyarray(img.dataobj)
    unique = set(int(x) for x in np.unique(data))
    unexpected = unique - VALID_LABELS
    if unexpected:
        raise RuntimeError(
            f"{label_path} contains labels {sorted(unexpected)}. "
            f"Expected only {sorted(VALID_LABELS)} for BraTS 2026."
        )


def write_dataset_json(dataset_dir: Path, dataset_name: str, num_training: int) -> None:
    dataset_json = {
        "channel_names": {
            "0": "t1c",
            "1": "t1n",
            "2": "t2f",
            "3": "t2w",
        },
        "labels": {
            "background": 0,
            "whole tumor": [1, 2, 3],
            "tumor core": [1, 3],
            "enhancing tumor": 3,
        },
        "regions_class_order": [2, 1, 3],
        "numTraining": num_training,
        "file_ending": ".nii.gz",
        "name": dataset_name,
        "reference": "BraTS 2026 GoAT challenge",
        "release": "1.0",
        "description": "Region-based nnU-Net baseline. Outputs official BraTS labels: 1=NCR, 2=ED, 3=ET.",
    }
    with (dataset_dir / "dataset.json").open("w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2)
        f.write("\n")


def write_manifest(dataset_dir: Path, train_cases: list[CaseFiles], test_cases: list[CaseFiles]) -> None:
    with (dataset_dir / "case_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "case_id", "source_dir", "t1c", "t1n", "t2f", "t2w", "label"],
        )
        writer.writeheader()
        for split, cases in (("train", train_cases), ("test", test_cases)):
            for case in cases:
                writer.writerow(
                    {
                        "split": split,
                        "case_id": case.case_id,
                        "source_dir": str(case.source_dir),
                        "t1c": str(case.modalities["0000"]),
                        "t1n": str(case.modalities["0001"]),
                        "t2f": str(case.modalities["0002"]),
                        "t2w": str(case.modalities["0003"]),
                        "label": str(case.label) if case.label else "",
                    }
                )


def prepare_dataset(args: argparse.Namespace) -> None:
    train_roots = [Path(p).resolve() for p in args.train_roots]
    test_roots = [Path(p).resolve() for p in args.test_roots]

    train_cases = []
    for root in train_roots:
        train_cases.extend(discover_cases(root, require_label=True))
    test_cases = []
    for root in test_roots:
        test_cases.extend(discover_cases(root, require_label=False))

    train_cases = make_unique_case_ids(train_cases)
    test_cases = make_unique_case_ids(test_cases)

    if args.limit_train_cases:
        train_cases = train_cases[: args.limit_train_cases]
    if args.limit_test_cases:
        test_cases = test_cases[: args.limit_test_cases]

    dataset_dir = (
        Path(args.nnunet_raw).resolve()
        / f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    )

    print(f"Found {len(train_cases)} labeled training cases")
    print(f"Found {len(test_cases)} test/validation cases")
    print(f"Output dataset: {dataset_dir}")

    if args.dry_run:
        return

    if dataset_dir.exists() and args.overwrite:
        shutil.rmtree(dataset_dir)

    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"
    images_ts = dataset_dir / "imagesTs"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)
    images_ts.mkdir(parents=True, exist_ok=True)

    if not args.skip_label_check:
        for case in tqdm(train_cases, desc="Checking labels"):
            if case.label is None:
                raise RuntimeError(f"Training case has no label: {case.source_dir}")
            validate_label_file(case.label)

    for case in tqdm(train_cases, desc="Writing training cases"):
        for channel_id, src in case.modalities.items():
            link_or_copy(src, images_tr / f"{case.case_id}_{channel_id}.nii.gz", args.copy_mode)
        if case.label is None:
            raise RuntimeError(f"Training case has no label: {case.source_dir}")
        link_or_copy(case.label, labels_tr / f"{case.case_id}.nii.gz", args.copy_mode)

    for case in tqdm(test_cases, desc="Writing test/validation cases"):
        for channel_id, src in case.modalities.items():
            link_or_copy(src, images_ts / f"{case.case_id}_{channel_id}.nii.gz", args.copy_mode)

    write_dataset_json(dataset_dir, args.dataset_name, len(train_cases))
    write_manifest(dataset_dir, train_cases, test_cases)
    print("Done.")
    print(f"Next: nnUNetv2_plan_and_preprocess -d {args.dataset_id} --verify_dataset_integrity")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert BraTS 2026 GoAT-style folders into nnU-Net v2 raw dataset format."
    )
    parser.add_argument("--train-roots", nargs="+", required=True, help="Folders with labeled training case folders.")
    parser.add_argument("--test-roots", nargs="*", default=[], help="Folders with validation/test case folders.")
    parser.add_argument("--nnunet-raw", required=True, help="Path to nnUNet_raw.")
    parser.add_argument("--dataset-id", type=int, default=240, help="nnU-Net dataset id.")
    parser.add_argument("--dataset-name", default="BraTS2026GoATBaseline", help="nnU-Net dataset name.")
    parser.add_argument(
        "--copy-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to place files in nnUNet_raw. symlink saves disk space.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Delete and recreate the output dataset folder.")
    parser.add_argument("--skip-label-check", action="store_true", help="Do not check labels for values 0,1,2,3.")
    parser.add_argument("--dry-run", action="store_true", help="Only discover cases and print summary.")
    parser.add_argument("--limit-train-cases", type=int, default=0, help="Use only first N training cases.")
    parser.add_argument("--limit-test-cases", type=int, default=0, help="Use only first N test/validation cases.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    prepare_dataset(args)


if __name__ == "__main__":
    main()
