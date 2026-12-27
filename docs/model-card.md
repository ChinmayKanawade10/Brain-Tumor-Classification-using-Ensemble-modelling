# Model card

| | U-Net | DenseNet121 | InceptionV3 | VGG16 |
|---|---|---|---|---|
| Task | Finds the brain | Classifies | Classifies | Classifies |
| Starts from | Random weights | ImageNet | ImageNet | ImageNet |
| Input | 256x256, grey | 224x224 | 299x299 | 224x224 |
| Trained on | 304 scans, 20% of them for validation | 4687 scans | 4687 scans | 4687 scans |
| File | 93 MB | 60 MB | 222 MB | 185 MB |

The classifiers end in the same layers: average pooling, 1024 and 512 units with 50% dropout, and four outputs.

## Results

Recall per class on all 1212 test scans, from `results/scores.md`:

| Class | Scans | DenseNet121 | InceptionV3 | VGG16 | Ensemble |
|---|---|---|---|---|---|
| Glioma | 252 | 0.873 | 0.841 | 0.893 | 0.877 |
| Meningioma | 306 | 0.807 | 0.918 | 0.915 | 0.922 |
| No tumor | 405 | 0.968 | 0.970 | 0.980 | 0.983 |
| Pituitary | 249 | 0.980 | 0.992 | 0.996 | 0.996 |

The U-Net agreed with the hand-drawn masks on 93.45% of the pixels in the validation scans, in the last epoch recorded in `notebooks/01_skull_stripping.ipynb`.

## Use it for

Learning, and comparing methods on this dataset.

## Do not use it for

- Any decision about a patient.
- Scans from other machines or hospitals, or other tumor types. It was not tested on them.
- Pictures that are not brain MRI scans. It names one of the four classes for anything.

## Known weaknesses

- Gliomas are often taken for meningiomas, and meningiomas for pituitary tumors.
- VGG16 and InceptionV3 alone are too sure of themselves. The mean of all three is not.
- The U-Net sometimes leaves a piece of skull, or cuts into the brain at the edge.
