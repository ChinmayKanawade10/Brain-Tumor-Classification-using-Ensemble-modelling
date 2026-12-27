"""List the test scans that have a near-identical scan in the training data.

    python check_duplicates.py --dataset path/to/dataset

Two scans count as near-identical if the correlation of their 64x64 versions is 0.99 or more. That finds
copies with another brightness, contrast or file size, but not two different slices of one patient.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from mri_pipeline import list_scans, read_scan

THRESHOLD = 0.99


def fingerprint(scan: np.ndarray) -> np.ndarray:
    """64x64 pixels with mean 0 and length 1, so that a dot product of two is their correlation."""
    small = cv2.resize(scan, (64, 64), interpolation=cv2.INTER_AREA).astype("float32").ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-9)


def nearest(test: list[np.ndarray], training: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """For each test scan: the position of the most similar training scan, and the similarity."""
    similarity = np.stack([fingerprint(s) for s in test]) @ np.stack([fingerprint(s) for s in training]).T
    return similarity.argmax(1), similarity.max(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path, help="folder with MRI_data and MRI_brain_segment")
    parser.add_argument("--results", default=Path("results"), type=Path)
    args = parser.parse_args()

    names, scans, hashes = {}, {}, {}
    with ThreadPoolExecutor(4) as pool:
        for split in ("Testing", "Training"):
            names[split] = list_scans(args.dataset, split)
            paths = [args.dataset / "MRI_data" / split / n for n in names[split]]
            scans[split] = list(pool.map(read_scan, paths))
            hashes[split] = list(pool.map(lambda p: hashlib.sha256(p.read_bytes()).hexdigest(), paths))
    position, similarity = nearest(scans["Testing"], scans["Training"])
    known = set(hashes["Training"])

    args.results.mkdir(exist_ok=True)
    found = np.flatnonzero(similarity >= THRESHOLD)
    with open(args.results / "near_copies.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["test_scan", "training_scan", "similarity", "identical_file"])
        for i in found:
            writer.writerow([names["Testing"][i], names["Training"][position[i]], f"{similarity[i]:.4f}",
                             hashes["Testing"][i] in known])
    identical = sum(hashes["Testing"][i] in known for i in found)
    print(f"{len(found)} of {len(similarity)} test scans have a near-identical training scan, {identical} of them the same file")


if __name__ == "__main__":
    main()
