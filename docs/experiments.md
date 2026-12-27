# Experiments

All runs are recorded in `notebooks/`. Each network was trained in two stages: first only the new layers on top, then also the last layers of the network itself, at a tenth of the learning rate.

| Network | First stage | Validation | Second stage | Validation | Test, 1212 scans | Source |
|---|---|---|---|---|---|---|
| DenseNet121 | 15 epochs | 0.834 | last 70 layers, 15 epochs | 0.886 | 0.910 | `03_train_densenet121.ipynb` |
| InceptionV3 | 15 epochs | 0.822 | last 90 layers, 15 epochs | 0.914 | 0.935 | `03_train_inceptionv3.ipynb` |
| VGG16 | 15 epochs | 0.764 | last 8 layers, 10 epochs | 0.914 | 0.949 | `03_train_vgg16.ipynb` |
| ResNet152 | 15 epochs | 0.541 | last 90 layers, stopped in epoch 6 | 0.547 | - | `03_train_resnet152.ipynb` |

Validation is the accuracy after the last complete epoch. The test scores were measured again with `evaluate.py`.

## What did not work

**ResNet152** never got far above 55%. Its pretrained weights expect pixels from 0 to 255 minus a mean, and got values from 0 to 1. With such input, the ImageNet version of the network calls a photo of a temple and one of a flower both "cleaver", with 4% and 5% confidence. With the input it expects, its answers are "bell cote" (83%) and "honeycomb" (79%). DenseNet121 lost nothing from the same scaling in a small test, which may be why nobody notices it at first.

**The first ensemble** gave InceptionV3 images of the wrong size:

| | InceptionV3 at 224x224 | InceptionV3 at 299x299 |
|---|---|---|
| InceptionV3 alone | 1041 of 1212 | 1133 of 1212 |
| Ensemble | 1136 of 1212 | 1149 of 1212 |

## Corrected after these runs

The models are older than these corrections, so training again will not repeat them exactly:

- Validation images were rotated, shifted and flipped like training images. Now they stay as they are, so new validation scores will not compare with the ones above.
- ResNet152 now gets the input that its weights expect.
- The U-Net notebook kept the last epoch (validation loss 0.1277) instead of the best one (0.1145).

## Not tested

- How much the skull stripping adds. There are no recorded scores without it.
- More than one training run per network.
- Other weights for the vote, and hyperparameter optimisation.
