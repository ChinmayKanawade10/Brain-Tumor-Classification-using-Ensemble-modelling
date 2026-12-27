# Scores on the test scans

Written by `evaluate.py`. The range is a 95% interval over the test scans.

## All test scans

| System | Correct | Accuracy | 95% interval | Recall glioma | Recall meningioma | Recall notumor | Recall pituitary |
|---|---|---|---|---|---|---|---|
| DenseNet121 | 1103 of 1212 | 0.9101 | 0.894 to 0.926 | 0.873 | 0.807 | 0.968 | 0.980 |
| InceptionV3 | 1133 of 1212 | 0.9348 | 0.921 to 0.949 | 0.841 | 0.918 | 0.970 | 0.992 |
| VGG16 | 1150 of 1212 | 0.9488 | 0.936 to 0.961 | 0.893 | 0.915 | 0.980 | 0.996 |
| Ensemble | 1149 of 1212 | 0.9480 | 0.936 to 0.960 | 0.877 | 0.922 | 0.983 | 0.996 |

| Ensemble against | Difference in points | 95% interval | Only the ensemble is right | Only the model is right |
|---|---|---|---|---|
| DenseNet121 | +3.80 | +2.56 to +5.12 | 54 | 8 |
| InceptionV3 | +1.32 | +0.33 to +2.39 | 29 | 13 |
| VGG16 | -0.08 | -0.83 to +0.74 | 11 | 12 |

## Without near-copies in training

| System | Correct | Accuracy | 95% interval | Recall glioma | Recall meningioma | Recall notumor | Recall pituitary |
|---|---|---|---|---|---|---|---|
| DenseNet121 | 674 of 738 | 0.9133 | 0.893 to 0.932 | 0.873 | 0.873 | 0.953 | 0.980 |
| InceptionV3 | 676 of 738 | 0.9160 | 0.896 to 0.935 | 0.841 | 0.919 | 0.907 | 0.992 |
| VGG16 | 691 of 738 | 0.9363 | 0.919 to 0.954 | 0.893 | 0.914 | 0.953 | 0.996 |
| Ensemble | 688 of 738 | 0.9322 | 0.913 to 0.950 | 0.877 | 0.919 | 0.953 | 0.996 |

| Ensemble against | Difference in points | 95% interval | Only the ensemble is right | Only the model is right |
|---|---|---|---|---|
| DenseNet121 | +1.90 | +0.68 to +3.25 | 20 | 6 |
| InceptionV3 | +1.63 | +0.27 to +2.98 | 20 | 8 |
| VGG16 | -0.41 | -1.49 to +0.68 | 7 | 10 |
