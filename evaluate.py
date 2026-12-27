"""Compare the ensemble with each of its models on the same test scans.

    python evaluate.py --dataset path/to/dataset --models path/to/trained-models --images path/to/preprocessed

The first run fills --images with the preprocessed test scans, which takes a few minutes. Later runs reuse them.
Run check_duplicates.py before this, to also get the scores without scans that are in the training data.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
import numpy as np

import mri_pipeline as mri

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALL = "All test scans"
CLEAN = "Without near-copies in training"


def interval(values: np.ndarray, rounds: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean, from drawing the same scans again and again."""
    drawn = np.random.default_rng(seed).integers(0, len(values), (rounds, len(values)))
    low, high = np.percentile(values[drawn].mean(1), [2.5, 97.5])
    return float(low), float(high)


def score(truth: np.ndarray, predicted: np.ndarray) -> dict:
    right = predicted == truth
    low, high = interval(right.astype("float32"))
    recall = {name: float(right[truth == i].mean()) for i, name in enumerate(mri.CLASS_NAMES) if (truth == i).any()}
    return {"correct": int(right.sum()), "scans": len(truth), "accuracy": float(right.mean()),
            "low": low, "high": high, "recall": recall}


def compare(truth: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """How much better a is than b on the same scans, in percentage points."""
    difference = (a == truth).astype("float32") - (b == truth)
    low, high = interval(difference)
    return {"points": float(difference.mean()) * 100, "low": low * 100, "high": high * 100,
            "only_a": int((difference > 0).sum()), "only_b": int((difference < 0).sum())}


def fill_images(dataset: Path, models: Path, images: Path) -> list[str]:
    """Preprocess the test scans that are not in the folder yet. Returns the names of all of them."""
    names = mri.list_scans(dataset, "Testing")
    missing = [n for n in names if not (images / n).exists()]
    if missing:
        print(f"preprocessing {len(missing)} scans", flush=True)
        skull_stripper = mri.load_skull_stripper(models / "skull_stripping.keras")
        for c in mri.CLASS_NAMES:
            (images / c).mkdir(parents=True, exist_ok=True)
        for i in range(0, len(missing), 64):
            part = missing[i:i + 64]
            scans = [mri.read_scan(dataset / "MRI_data" / "Testing" / n) for n in part]
            for name, image in zip(part, mri.preprocess(scans, skull_stripper)):
                # Saved as JPG, like the images that the classifiers were trained on
                cv2.imencode(".jpg", image)[1].tofile(images / name)
    return names


def report(scores: dict, comparisons: dict) -> str:
    lines = ["# Scores on the test scans", "", "Written by `evaluate.py`. The range is a 95% interval over the test scans.", ""]
    for group, systems in scores.items():
        lines += [f"## {group}", "", "| System | Correct | Accuracy | 95% interval | " + " | ".join(f"Recall {c}" for c in mri.CLASS_NAMES) + " |",
                  "|---|---|---|---|" + "---|" * len(mri.CLASS_NAMES)]
        for name, s in systems.items():
            recall = " | ".join(f"{s['recall'][c]:.3f}" if c in s["recall"] else "-" for c in mri.CLASS_NAMES)
            lines.append(f"| {name} | {s['correct']} of {s['scans']} | {s['accuracy']:.4f} | {s['low']:.3f} to {s['high']:.3f} | {recall} |")
        lines += ["", "| Ensemble against | Difference in points | 95% interval | Only the ensemble is right | Only the model is right |", "|---|---|---|---|---|"]
        for name, c in comparisons[group].items():
            lines.append(f"| {name} | {c['points']:+.2f} | {c['low']:+.2f} to {c['high']:+.2f} | {c['only_a']} | {c['only_b']} |")
        lines.append("")
    return "\n".join(lines)


def chart(scores: dict, path: Path) -> None:
    """Accuracy with its interval, one row per system and one color per group of scans."""
    colors, ink, soft = ("#257de0", "#f47230"), "#191919", "#666666"
    systems = list(scores[ALL])[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    for g, (group, results) in enumerate(scores.items()):
        shift = (0.14 if g == 0 else -0.14) if len(scores) > 1 else 0
        for row, name in enumerate(systems):
            s = results[name]
            ax.plot([s["low"] * 100, s["high"] * 100], [row + shift] * 2, color=colors[g], lw=2, solid_capstyle="round", zorder=2)
            ax.plot(s["accuracy"] * 100, row + shift, "o", ms=9, color=colors[g], mec="white", mew=2, zorder=3,
                    label=f"{group} ({s['scans']})" if row == 0 else None)
            above = shift >= 0
            ax.annotate(f"{s['accuracy'] * 100:.1f}", (s["accuracy"] * 100, row + shift), xytext=(0, 7 if above else -7),
                        textcoords="offset points", ha="center", va="bottom" if above else "top", fontsize=8, color=soft)
    ax.set_yticks(range(len(systems)), systems, color=ink)
    ax.set_ylim(-0.5, len(systems) - 0.5)
    ax.set_xlabel("Accuracy in %, with 95% interval", color=soft)
    ax.tick_params(axis="x", colors=soft, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    if len(scores) > 1:
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, labelcolor=soft, fontsize=9, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path, help="folder with MRI_data and MRI_brain_segment")
    parser.add_argument("--models", required=True, type=Path, help="folder with the .keras files")
    parser.add_argument("--images", required=True, type=Path, help="folder for the preprocessed test scans")
    parser.add_argument("--results", default=Path("results"), type=Path)
    args = parser.parse_args()

    names = fill_images(args.dataset, args.models, args.images)
    truth = np.array([mri.CLASS_NAMES.index(n.split("/")[0]) for n in names])
    images = [mri.read_scan(args.images / n) for n in names]
    print(f"classifying {len(names)} scans", flush=True)
    probabilities = mri.classify(images, mri.load_classifiers(args.models))
    predicted = {name: p.argmax(1) for name, p in probabilities.items()}
    predicted["Ensemble"] = mri.ensemble(probabilities).argmax(1)

    copies_file = args.results / "near_copies.csv"
    groups = {ALL: np.ones(len(names), bool)}
    copy = None
    if copies_file.exists():
        with open(copies_file, newline="", encoding="utf-8") as file:
            copies = {row["test_scan"] for row in csv.DictReader(file)}
        copy = np.array([n in copies for n in names])
        groups[CLEAN] = ~copy
    else:
        print(f"no {copies_file}, so the scores include scans that may be in the training data")

    scores = {g: {n: score(truth[k], p[k]) for n, p in predicted.items()} for g, k in groups.items()}
    comparisons = {g: {n: compare(truth[k], predicted["Ensemble"][k], predicted[n][k]) for n in mri.CLASSIFIERS} for g, k in groups.items()}

    args.results.mkdir(exist_ok=True)
    with open(args.results / "predictions.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["scan", "true_class", *predicted] + (["near_copy_in_training"] if copy is not None else []))
        for i, name in enumerate(names):
            writer.writerow([name, mri.CLASS_NAMES[truth[i]], *(mri.CLASS_NAMES[p[i]] for p in predicted.values())] + ([bool(copy[i])] if copy is not None else []))
    text = report(scores, comparisons)
    (args.results / "scores.md").write_text(text, encoding="utf-8", newline="\n")
    chart(scores, args.results / "accuracy.png")
    print(text)


if __name__ == "__main__":
    main()
