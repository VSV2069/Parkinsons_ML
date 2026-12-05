# ML Methodology

1. Extract participant IDs from recording names and remove identifiers and status from features.
2. Make participant-disjoint 80/20 holdout before fitting any model or feature-selection transform.
3. Use 4-fold `StratifiedGroupKFold` within **training participants**.
4. Compare baseline Logistic Regression, SVM, Random Forest, Dummy; score accuracy, precision, recall, F1 and balanced accuracy.
5. **Feature selection/engineering decision:** retain interpretable source features; `SelectKBest(f_classif)` evaluates 8, 15, or all 22 features in pipeline, separately refitted within each training fold. No unsupported synthetic feature combinations are introduced.
6. Tune selected hyperparameters with `GridSearchCV(scoring='balanced_accuracy')` on training folds only, with scaling inside each relevant pipeline.
7. Refit CV-winning candidate on all training people, then report the fixed held-out-participant test once.
8. Aggregate recordings into one prediction per held-out subject (majority vote when probabilities are unavailable).
9. Explain the chosen model via training-only permutation importance and discuss small-sample and hyperparameter-search limitations.
10. Show random recording split results **after** final assessment as a leakage warning, not a tuning input.
