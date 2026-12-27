<div align="center">

# Brain Tumor Classification with an Ensemble

**Names the tumor type in a brain MRI scan, and says how sure it is. Three networks vote, after a fourth has removed the skull.**

<sub>Originally developed in October 2024. Documented and published in December 2026.</sub>

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.1-FF6F00)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8)
![Test scans](https://img.shields.io/badge/test_scans-1212-257de0)
![Licence](https://img.shields.io/badge/licence-MIT-lightgrey)

[Results](#results) · [What the ensemble adds](#what-the-ensemble-really-adds) · [Architecture](#architecture) · [Quick start](#quick-start) · [Limitations](#limitations)

</div>

---

## Overview

Networks with different architectures have different strengths, and make different mistakes. I built this project on that idea: train several of them, let them decide together, and get a result that is more accurate and more trustworthy, because medical data is a place where a confident wrong answer does harm.

The project sorts MRI scans into glioma, meningioma, pituitary tumor and no tumor. A U-Net that I trained on 304 scans, outlined by hand, first cuts the brain out of the scan. DenseNet121, InceptionV3 and VGG16 then each give their probabilities, and the mean decides. The ensemble turned out as accurate as its best member, not better. What it gained is a confidence that can be believed.

![Four scans from the test set above, the same scans without skull below, each with the predicted class](docs/images/examples.png)

*Four test scans, one per class. Above the original, below what the classifiers see, with the answer of the ensemble. Made with `mri_pipeline.py` and the trained models.*

> [!IMPORTANT]
> This is a study project and not a medical device. It must not be used for a diagnosis.

## Features

| Feature | What it does | Notes |
|---|---|---|
| Skull stripping | A U-Net finds the brain in axial, coronal and sagittal scans, and everything else turns black | Now and then a piece of skull stays, as in the fourth example |
| Classification | One of four classes, with a probability for each | About 2 seconds per scan on a laptop CPU (Intel i7-1260P) |
| Evaluation | One command compares the ensemble with each network on the same scans, with 95% intervals | Writes the tables, charts and every single prediction to `results/` |
| Check for near-copies | Finds test scans that are also in the training data | Also finds copies with other brightness or size |

## Results

1212 test scans. No network saw them in training, but 474 of them have a near-identical scan there, see [below](#a-third-of-the-test-scans-was-not-new). The columns on the right leave those out.

| Method | Accuracy, all 1212 scans | 95% interval | Accuracy, 738 scans without near-copies | 95% interval | Source |
|---|---|---|---|---|---|
| Always "no tumor", the largest class | 33.4% | | | | `results/predictions.csv` |
| DenseNet121 | 91.0% | 89.4 to 92.6 | 91.3% | 89.3 to 93.2 | `results/scores.md` |
| InceptionV3 | 93.5% | 92.1 to 94.9 | 91.6% | 89.6 to 93.5 | `results/scores.md` |
| VGG16 | 94.9% | 93.6 to 96.1 | 93.6% | 91.9 to 95.4 | `results/scores.md` |
| **Ensemble** | **94.8%** | 93.6 to 96.0 | **93.2%** | 91.3 to 95.0 | `results/scores.md` |

On all scans, the ensemble is clearly ahead of DenseNet121 (3.8 points) and InceptionV3 (1.3 points). Against VGG16 it is a tie: the ensemble gets 11 scans right that VGG16 misses, and misses 12 that VGG16 gets.

### What the ensemble really adds

A network that says "99%" should be wrong once in a hundred times. On the 738 scans without near-copies, VGG16 is on average 96.6% sure and 93.6% right. The ensemble is 93.1% sure and 93.2% right.

![Stated confidence and accuracy of each network and the ensemble](results/confidence.png)

When the ensemble is at least 90% sure, it is wrong on 6 of 575 scans. VGG16 is wrong on 22 of 671.

Test scan `Te-me_0163` shows how that happens. VGG16 calls the meningioma a pituitary tumor and is 99% sure. DenseNet121 (87%) and InceptionV3 (69%) say meningioma. The ensemble gives the right answer with only 52%, which is a fair way of saying that somebody should look at this scan.

Two things put this into perspective. The ensemble is no better at sorting scans from sure to unsure: on the surest 80%, both are right 98.6% of the time. And correcting the confidence of VGG16 alone might be cheaper. I did not try that.

A small mistake had hidden part of this. My first version of the ensemble fed InceptionV3 images of 224x224 pixels, although it was trained with 299x299. InceptionV3 alone dropped from 1133 to 1041 correct scans, and the ensemble from 1149 to 1136, so it looked worse than VGG16. Now each network's own input size decides.

### A third of the test scans was not new

The Kaggle dataset comes with a fixed training and test folder. Of my 1212 test scans, 474 (39%) have a near-identical scan in the training folder, and 101 are the same file. Most are healthy scans: 362 of 405. Without them, VGG16 loses 1.3 points and the ensemble 1.6. `check_duplicates.py` lists every pair in `results/near_copies.csv`.

### Where it fails

![The four most confident mistakes of the ensemble](docs/images/mistakes.png)

*The four mistakes the ensemble was most sure of.*

Of 63 mistakes, 23 are gliomas called meningioma, and 17 are meningiomas called pituitary tumor. In the first picture, the meningioma sits right above the pituitary gland, and all three networks fall for it. Missing a tumor completely is rare: 5 of 807 tumor scans were called healthy.

## Architecture

```mermaid
flowchart LR
    S["MRI scan"] --> U["U-Net removes the skull<br/>mri_pipeline.py"]
    U --> P["Crop, resize, contrast<br/>mri_pipeline.py"]
    P --> D["DenseNet121<br/>224x224"]
    P --> I["InceptionV3<br/>299x299"]
    P --> V["VGG16<br/>224x224"]
    D --> M["Mean of the<br/>probabilities"]
    I --> M
    V --> M
    M --> R["Class and<br/>confidence"]
    S -. "missing or not an image" .-> X["Error with the path"]
    classDef model fill:#dbeafe,stroke:#2563eb,color:#111
    class U,D,I,V model
```

Blue steps are trained networks. The notebook demo and the evaluation go through the same functions, so the demo gives the same answer as the evaluation.

One scan on its way through, `Te-me_0048.jpg`, a meningioma:

1. The U-Net marks the brain at 256x256 pixels, and the rest is set to black.
2. The central 85% is kept and resized to 224x224, and CLAHE raises the local contrast.
3. DenseNet121 gives meningioma 80%, InceptionV3 96%, VGG16 100%. DenseNet121 also gives pituitary 18%.
4. The mean is meningioma with 92%.

### Design decisions

| Decision | Why it fits here | What it costs |
|---|---|---|
| Remove the skull before classifying | The classifiers only see brain, not jaws, eyes and noses that differ from scan to scan | A fourth network to train, and 304 scans outlined by hand. How much accuracy it adds was not measured |
| Average the probabilities of three architectures | A network that is sure and wrong gets outvoted, or at least slowed down | Three times the computing, for no gain in accuracy over VGG16 alone |
| Keep the 304 U-Net scans out of the classification data | The test stays free of scans that the pipeline has already learned from | 205 training scans and 99 test scans fewer |
| CLAHE instead of simple histogram equalisation | It kept more detail in the scans I compared in `notebooks/02_preprocessing.ipynb` | Judged by eye, not measured |

More in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Models | TensorFlow 2.15.1 | The U-Net, the three classifiers and their training |
| Images | OpenCV 4.10, Pillow 13.0.0 | Masking, cropping, contrast and resizing |
| Evaluation | NumPy 1.26.4, scikit-learn 1.5.2 | Scores, intervals, comparison of fingerprints, reports in the notebooks |
| Charts | Matplotlib 3.11.2, seaborn 0.13.2 | The charts in `results/` and in the notebooks |
| Tests | pytest 9.2.0 | 18 tests, without a GPU, models or scans |

## Quick start

### Prerequisites

| Need | Details |
|---|---|
| Python | 3.11 |
| Trained models | `DenseNet121_finetuned.keras`, `InceptionV3_finetuned.keras`, `VGG16_finetuned.keras` and `skull_stripping.keras`, together 560 MB. They are not in this repo. The notebooks create them |
| Dataset | Only for the evaluation and training, see [docs/data.md](docs/data.md) |

### Run locally

1. Clone the repository.
   ```bash
   git clone https://github.com/ChinmayKanawade10/Brain-Tumor-Classification-using-Ensemble-modelling.git
   cd Brain-Tumor-Classification-using-Ensemble-modelling
   ```
2. Create a virtual environment and install the dependencies.
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the tests. They need neither models nor scans.
   ```bash
   python -m pytest -q
   ```

You should see `18 passed` after about 20 seconds.

## Usage

Classify one scan, with the four model files in `trained-models/`:

```python
import mri_pipeline as mri

skull_stripper = mri.load_skull_stripper("trained-models/skull_stripping.keras")
classifiers = mri.load_classifiers("trained-models")

name, probabilities = mri.predict_scan("scan.jpg", skull_stripper, classifiers)
print(name, round(probabilities[name], 2))
```

For `Te-me_0163.jpg`, this prints `meningioma 0.52`. Loading the models takes about half a minute, each scan about 2 seconds.

| Task | Command |
|---|---|
| Find test scans that are also in training | `python check_duplicates.py --dataset dataset` |
| Repeat all results on this page | `python evaluate.py --dataset dataset --models trained-models --images preprocessed` |

`dataset` holds the folders `MRI_data` and `MRI_brain_segment`. The first evaluation prepares the test scans and saves them in `preprocessed`.

## Data

The scans come from the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar on Kaggle, licensed under CC BY 4.0. It has no data for skull stripping, so I took 304 scans in three views and outlined the brain by hand.

| Class | Training folder | Used for testing |
|---|---|---|
| Glioma | 1321 | 252 |
| Meningioma | 1339 | 306 |
| No tumor | 1594 | 405 |
| Pituitary | 1457 | 249 |

The split and the preparation are in [docs/data.md](docs/data.md).

## Project structure

```text
├── mri_pipeline.py          # from a scan to a class: all steps, and loading the models
├── evaluate.py              # compares the ensemble with each network
├── check_duplicates.py      # finds test scans that are also in training
├── notebooks/
│   ├── 01_skull_stripping.ipynb     # trains the U-Net
│   ├── 02_preprocessing.ipynb       # prepares all scans
│   ├── 03_train_densenet121.ipynb   # one notebook per classifier
│   ├── 03_train_inceptionv3.ipynb
│   ├── 03_train_resnet152.ipynb     # not in the ensemble
│   ├── 03_train_vgg16.ipynb
│   ├── 04_ensemble.ipynb            # the vote, and a demo with four scans
│   └── versions/                    # the earlier preprocessing, without skull stripping
├── results/                 # tables, charts and every prediction
├── docs/                    # architecture, data, models, training runs
└── tests/                   # class order, preprocessing, image sizes, scores, copies
```

## Development

| Task | Command |
|---|---|
| Run the tests | `python -m pytest -q` |

The tests replace the trained networks with small stand-ins. They check that the preprocessing gives the same pixels as the notebook, that each network gets its own image size, and that the class names follow the order of the training folders.

<details>
<summary>Troubleshooting</summary>

| Problem | Fix |
|---|---|
| `Layer 'conv1/conv' expected 1 variables, but received 0 variables during loading` | Models saved on Colab do not load with plain `load_model` on Windows in TensorFlow 2.15. Use `mri_pipeline.load_classifier` |
| Loading a model takes minutes | The same function is faster, because it unpacks the weights first |

</details>

## Limitations

- The networks were trained with the near-copies. The dataset also does not say which scans belong to the same patient, so different slices of one patient may be on both sides.
- Without near-copies, only 43 healthy scans are left in the test. How often it raises a false alarm is therefore uncertain.
- Gliomas are the hardest class: 31 of 252 get a wrong answer.
- Each network was trained once. The intervals cover the choice of test scans, not the luck of a training run.
- The training notebooks were corrected after the models were trained, above all for ResNet152, which is not in the ensemble. I have not trained again, see [docs/experiments.md](docs/experiments.md).
- The settings for training were chosen by hand. If I did it again, I would use hyperparameter optimisation: the networks are large and the data is limited, so I expect a good search to help.

Training and fine-tuning were difficult, but the hardest part was getting the right data. There is little of it for this problem, and I found nothing ready-made for skull stripping.

## Documentation

| Document | Purpose |
|---|---|
| [docs/architecture.md](docs/architecture.md) | The parts, their limits, and what happens when something fails |
| [docs/data.md](docs/data.md) | Where the scans come from, how they were split and cleaned |
| [docs/model-card.md](docs/model-card.md) | The four networks, what they are for and what not |
| [docs/experiments.md](docs/experiments.md) | All training runs, and what did not work |

## Licence and credits

The code is under the MIT licence, see [LICENSE](LICENSE).

The scans in the pictures are from the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar (CC BY 4.0), resized, and with the skull removed in the lower rows. The classifiers start from ImageNet weights that come with Keras.

Built by [Chinmay Kanawade](https://github.com/ChinmayKanawade10).
