# Best Model Selection

The model is chosen **before evaluating test participants**, using only the 152 training recordings from 25 people. Four folds of `StratifiedGroupKFold` are person-disjoint; `GridSearchCV` tunes pipeline feature count and hyperparameters, scoring mean balanced accuracy. This is feature selection *inside each CV fit*, not global screening.

| Model               |   CV_balanced_accuracy | Parameters                                                                                        |
|:--------------------|-----------------------:|:--------------------------------------------------------------------------------------------------|
| SVM                 |               0.882325 | {'model__C': 1.0, 'model__gamma': 'scale', 'select__k': 8}                                        |
| Logistic Regression |               0.863844 | {'model__C': 1.0, 'select__k': 8}                                                                 |
| Random Forest       |               0.815927 | {'model__max_depth': 3, 'model__min_samples_leaf': 1, 'model__n_estimators': 150, 'select__k': 8} |

**Selected:** SVM, tuned CV balanced accuracy 0.8823. The tuned independent-test balanced accuracy is only 0.3387. The small test cohort and prior holdout inspection limit inference. Never optimize or re-select using the observed test result.
