# Architecture

Four trained networks in a row: one removes the skull, three classify what is left. The notebooks train them, and `mri_pipeline.py` uses them. Everything that touches a scan after training goes through that one file, so that the demo and the evaluation cannot drift apart.

## Overview

```mermaid
flowchart TB
    subgraph Training
        N1["01_skull_stripping.ipynb"] --> N2["02_preprocessing.ipynb"]
        N2 --> N3["03_train_*.ipynb"]
    end
    N1 -- "skull_stripping.keras" --> P["mri_pipeline.py"]
    N3 -- "three classifiers" --> P
    P --> E["evaluate.py"]
    P --> N4["04_ensemble.ipynb"]
    P --> C["check_duplicates.py"]
    C -- "near_copies.csv" --> E
    E --> R["results/"]
```

| Part | Job | Must not do |
|---|---|---|
| `mri_pipeline.py` | Read, preprocess and classify scans. Load the models. Hold the class names | Know the true class |
| `evaluate.py` | Run the test scans, count, compare, draw | Have its own version of the preprocessing |
| `check_duplicates.py` | Compare test and training scans | Use a trained network |
| `notebooks/` | Train the networks, and show how each step looks | Be needed to use the models |

## From scan to class

| Step | Shape | Function |
|---|---|---|
| Read in grey | height x width | `read_scan` |
| Resize, and mark the brain where the U-Net gives more than 0.5 | 256 x 256 | `preprocess` |
| Keep the central 85%, resize, raise the contrast with CLAHE | 224 x 224 | `preprocess` |
| Save as JPG and read again, because the classifiers were trained on saved scans | 224 x 224 | `to_jpg` |
| Resize to what each network was trained with, three equal channels, values from 0 to 1 | 224 x 224 x 3, or 299 x 299 x 3 for InceptionV3 | `classify` |
| Average the probabilities | 4 | `ensemble` |

Three rules hold this together. The class names are in alphabetical order, because Keras numbers the training folders that way. And the image size comes from the network itself, never from a constant. And the demo takes the same steps as the evaluation, including the JPG: for a scan that is a close call, those few changed pixels can decide the class. Breaking any of them gives no error message, so `tests/` checks all three.

## Failures

| What fails | What you see | What the program does |
|---|---|---|
| The scan does not exist | `no such scan:` and the path | Stops |
| The file is not an image | `not a readable image:` and the path | Stops |
| `near_copies.csv` is missing | A note that the scores include scans from the training data | Evaluates all scans only |
| The evaluation is interrupted while preparing scans | | The next run continues with the missing ones |
| The scan is no brain MRI at all | One of the four classes | Nothing. There is no check for this |

## Decisions

### Only the weights of the U-Net are read from its file

Keras 3 saved the U-Net and Keras 2 the classifiers. TensorFlow 2.15, which this project uses for the classifiers, cannot open the U-Net file. `load_skull_stripper` builds the network in code and copies the weights into it. A test compares that code with the notebook. It would stop being needed if all models were saved again with one version.

### The mean of the probabilities, not a vote by majority

A majority vote throws away how sure each network was. The mean keeps it, and that is where the believable confidence comes from. A weighted mean might do better, but the weights would have to be chosen on validation scans, not on the test.

## What would change at ten times the size

`evaluate.py` holds all prepared scans in memory, about 60 MB now. `check_duplicates.py` compares every test scan with every training scan, 1212 by 5506. With ten times both, that is a hundred times the comparisons, and a table of about 2.7 GB. It would then have to work in blocks.
