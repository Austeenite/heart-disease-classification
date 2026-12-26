# Heart Disease Classification: MATLAB and Python compared

Neural network classification of heart disease from 13 patient features (Cleveland data). Based on my MSc coursework in MATLAB, revisited in Python on Google Colab.

## Data analysis
303 patients, 13 features, no missing values or duplicate rows in this version; 164 without disease and 139 with. The original UCI data lists missing values, so these appear to have been filled before upload.

- Strongest rank correlations with disease: `thal` (0.52), `ca` (0.49), `cp` (0.47), `exang` (0.43), `thalach` (-0.42) and `oldpeak` (0.41).
- Median maximum heart rate was 142 with disease and 161 without.
- For logistic regression, shuffling `ca` or `thal` reduced test accuracy the most (about 6 and 4 percentage points).

These are associations in a small dataset, not causes.

![Disease rate by category](categorical_features.png)
![Measurements by disease status](numeric_features.png)
![Feature importance](feature_importance.png)

## Methods
| | MATLAB coursework | Python (Colab) |
|---|---|---|
| Classes | 3 (none, mild, severe) | 2 (none, disease) |
| Patients | Course subset, 60 in the test set | 303, 61 in each test set |
| Network | `feedforwardnet(20)` | scikit-learn MLP, 20 tanh neurons |
| Training | Levenberg-Marquardt | L-BFGS |
| Runs | 1 | 30 random 80/20 splits |
| Outlier filling | Per class, before splitting | Tested with and without |

## Results (Python, mean of 30 splits)
| Model | Accuracy | Disease recall |
|---|---|---|
| Network, original preprocessing (leaks labels) | 100.0% | 100.0% |
| **Network, corrected** | **77.7%** | **76.0%** |
| **Logistic regression, corrected** | **83.3%** | **77.6%** |

The MATLAB coursework reported 96.7% on the three-class task. It is not directly comparable with these figures.

![Confusion matrices](confusion_matrices.png)

## Discussion
The original method filled outliers separately within each class, using all patients, before the train/test split. This uses the true answer to reshape the test data. With two classes, my Python version of that step gave 100% accuracy, and 88% even when the features were random noise (54% for always guessing the larger class). After correction, noise scored 49%.

The 96.7% from MATLAB used the same kind of step, so it is not a reliable estimate of performance on new patients. After correction, the simpler logistic regression did better than the neural network.

## Data source
- [Heart Disease Cleveland](https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland), Kaggle, uploaded by ritwikb3. The data file is not included in this repository.
- Original: Janosi, A., Steinbrunn, W., Pfisterer, M. and Detrano, R. (1989). [Heart Disease](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository, CC BY 4.0.

## Limitations
- Small dataset; not a diagnostic tool.
- The Python outlier step approximates MATLAB's `filloutliers`.
- The corrected models were not extensively tuned.

## How to run
Open `heart_disease_classification.ipynb` in Google Colab, run all cells and upload the CSV when asked.
