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

| System | Stated confidence | Right | Gap in points | 95% interval | Wrong when at least 90% sure |
|---|---|---|---|---|---|
| DenseNet121 | 92.7% | 91.0% | +1.7 | +0.3 to +3.2 | 34 of 962 |
| InceptionV3 | 95.3% | 93.5% | +1.9 | +0.7 to +3.1 | 15 of 1047 |
| VGG16 | 97.2% | 94.9% | +2.4 | +1.3 to +3.5 | 29 of 1122 |
| Ensemble | 93.3% | 94.8% | -1.5 | -2.6 to -0.4 | 7 of 959 |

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

| System | Stated confidence | Right | Gap in points | 95% interval | Wrong when at least 90% sure |
|---|---|---|---|---|---|
| DenseNet121 | 92.4% | 91.3% | +1.0 | -0.7 to +2.9 | 21 of 576 |
| InceptionV3 | 95.0% | 91.6% | +3.4 | +1.7 to +5.1 | 13 of 630 |
| VGG16 | 96.6% | 93.6% | +3.0 | +1.4 to +4.6 | 22 of 671 |
| Ensemble | 93.1% | 93.2% | -0.2 | -1.6 to +1.3 | 6 of 575 |
