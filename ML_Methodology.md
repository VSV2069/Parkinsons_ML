# ML Methodology

1. Extract participant IDs from recording names and remove identifiers and status from features.
2. Make participant-disjoint 80/20 holdout before fitting any model or feature-selection transform.
3. Use 4-fold `StratifiedGroupKFold` within **training participants**.
4. Compare a Dummy baseline and seven algorithms (Logistic Regression, Decision Tree, Random Forest, k-NN, SVM, Gaussian Naive Bayes, Gradient Boosting); score balanced accuracy, ROC-AUC, macro-F1, accuracy, precision, recall and F1, with training scores and fit times.
5. **Feature selection/engineering decision:** retain interpretable source features; `SelectKBest(f_classif)` evaluates 8, 15, or all 22 features in pipeline, separately refitted within each training fold. No unsupported synthetic feature combinations are introduced.
6. Tune feature count and regularisation hyperparameters of all seven models with `GridSearchCV` (all metrics recorded, refit on balanced accuracy) on training folds only, with scaling inside each relevant pipeline.
7. Select the model by mean rank over five criteria (balanced accuracy, ROC-AUC, macro-F1, stability, overfit gap); refit it on all training people, then report the fixed held-out-participant test once (including ROC-AUC).
8. Aggregate recordings into one prediction per held-out subject (majority vote when probabilities are unavailable).
9. Explain the chosen model via out-of-fold permutation importance, Logistic Regression coefficients, error analysis and a practical-meaning discussion.
10. Estimate generalisation of the whole procedure with nested participant-level CV over all 32 people (95 % bootstrap CIs); this is reported after model selection and not used to change it.
