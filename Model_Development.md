# Model Development

**Problem type:** supervised binary classification (`status`: 0 = healthy, 1 = Parkinson's) with grouped, imbalanced data (32 people, 8 healthy).

**Candidates (notebook §7):** a majority-class `DummyClassifier` baseline and seven algorithms from different families:

| Model | Why it is a candidate | Imbalance handling |
|---|---|---|
| Logistic Regression | linear, interpretable, L2-regularised | `class_weight="balanced"` |
| Decision Tree | readable rules, interactions | `class_weight="balanced"` |
| Random Forest | low-variance tree ensemble | `class_weight="balanced"` |
| k-Nearest Neighbors | assumption-free, similarity-based | none (limitation) |
| SVM (RBF) | strong for small, non-linear problems | `class_weight="balanced"` |
| Gaussian Naive Bayes | very few parameters, stable | class priors |
| Gradient Boosting (histogram) | strongest tabular learner family | `class_weight="balanced"` |

**Training pipeline:** every model is a `Pipeline` of `SelectKBest(f_classif)` → `StandardScaler` (for scale-sensitive models only) → classifier. Scaling and feature selection are therefore fitted **inside each training fold only**. Inputs are numeric, so no categorical encoding is needed.

**Steps:**
1. Baseline: default settings, 4-fold `StratifiedGroupKFold` on the 25 training people, with training scores and fit times (§7.1, `results/baseline_cv.csv`).
2. Tuning: `GridSearchCV` on the same folds for every model. The grid includes the number of features (k = 8, 15, all) and regularisation parameters: `C`; `max_depth` / `min_samples_leaf`; `n_neighbors`; `var_smoothing`; `learning_rate` (§8).
3. Regularisation: a validation curve for Logistic Regression `C` shows the train/validation trade-off (§8.1).
4. Selection by five criteria (§10), then refit on all training people.
5. Final test of the selected model on the 7 held-out people (§13).
6. Nested participant-level cross-validation over all 32 people (§14).
