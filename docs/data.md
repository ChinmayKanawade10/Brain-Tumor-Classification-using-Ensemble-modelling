# Data

| | |
|---|---|
| Source | [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar |
| Licence | CC BY 4.0 |
| Version | The first one, from 2021. Since February 2026 Kaggle offers a second version with other files, so choose version 1 to repeat the results |
| Size | 7022 scans in my copy, as JPG |
| Personal data | No names or patient numbers |
| Raw scans | Training: glioma 1321, meningioma 1339, no tumor 1594, pituitary 1457. Test: 300, 306, 405, 300 |

## Folders

```text
dataset/
├── MRI_data/
│   ├── Training/   glioma, meningioma, notumor, pituitary
│   └── Testing/    the same four
└── MRI_brain_segment/
    ├── axial/      101 scans, outlined by hand
    ├── coronal/    103
    └── sagittal/   100
```

`MRI_brain_segment` is my own work and not part of the Kaggle dataset. `evaluate.py` and `check_duplicates.py` read its file names, to leave those scans out.

## Preparation

1. 304 scans were taken out to train the U-Net: 205 from the training folder and 99 from the test folder.
2. Every other scan was prepared with `notebooks/02_preprocessing.ipynb`: skull removed, central 85%, 224x224, CLAHE.

## Split

| Split | Scans | How it was chosen |
|---|---|---|
| Training | 4687 | 85% of the training folder |
| Validation | 826 | 15% of the training folder |
| Test | 1212 | The test folder without the U-Net scans |

Training and validation are as recorded in the notebooks, 5513 together. My copy of the training folder has 5506 scans after step 1. I cannot explain the difference of 7.

## Known problems

- 474 of the 1212 test scans have a near-identical scan in the training folder, and 101 are the same file. By class: 362 healthy, 109 meningioma, 3 pituitary, 0 glioma. `results/near_copies.csv` has the pairs.
- Scans are called near-identical when their 64x64 versions correlate with 0.99 or more. That does not find two different slices of the same patient.
- The scans come from several sources with different contrast, sharpness and views. The labels were taken as they are.
