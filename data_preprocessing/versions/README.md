# How the preprocessing developed

The current version is [`Data_Preprocessing.ipynb`](../Data_Preprocessing.ipynb). The earlier version is kept to show how it got there. The training notebooks do not use it.

| Version | Steps | Writes to | Used for training |
|---|---|---|---|
| [1: without skull stripping](v1_without_skull_stripping.ipynb) | Crop to the central 85%, resize to 224x224, CLAHE | `preprocessed_v1` | no |
| Current | The same steps, after a U-Net has removed the skull | `preprocessed_v2` | yes, by all four networks |

No score was recorded for version 1, so the notebooks do not show how much the skull stripping adds.
