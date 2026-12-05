# Model Evaluation

Evaluation on independent participants is executed in notebook **after** cross-validated selection and feature/hyperparameter tuning. Four folds are entirely training-only. The prior inspected holdout is not a prospective blind validation cohort.

## Recording-level test

| Model   | Split                       |   Accuracy |   Balanced accuracy |   Precision |   Recall |   F1-score |
|:--------|:----------------------------|-----------:|--------------------:|------------:|---------:|-----------:|
| Dummy   | Independent subject holdout |   0.72093  |             0.5     |    0.72093  | 1        |   0.837838 |
| SVM     | Independent subject holdout |   0.488372 |             0.33871 |    0.636364 | 0.677419 |   0.65625  |

Healthy recall = 0; confusion matrix [healthy, Parkinson's] `[[0,12],[10,21]]`. Thus the selected model does not beat the majority baseline on balanced accuracy.

## Participant-level test

|   Participants |   Accuracy |   Balanced accuracy |   Healthy recall / specificity |   Parkinson recall / sensitivity |   F1 (Parkinson) |
|---------------:|-----------:|--------------------:|-------------------------------:|---------------------------------:|-----------------:|
|              7 |   0.428571 |                 0.3 |                              0 |                              0.6 |              0.6 |

Only seven people are evaluated, including two controls; both controls are classified incorrectly. Confusion matrix `[[0,2],[2,3]]`. An uncalibrated SVM uses participant-level majority voting; there is no calibrated probability interpretation.
