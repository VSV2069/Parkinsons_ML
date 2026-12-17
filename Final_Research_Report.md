# Parkinson’s Disease Classification from Voice Measurements
## Final Research Report: Participant-Aware Feature Selection and Tuned Machine Learning

### Abstract
This individual study uses the UCI Parkinsons dataset: 195 voice recordings from 32 participants (24 Parkinson's, 8 healthy controls). Because people contribute repeated recordings, every evaluation separates participants.
- **Models:** seven algorithms (Logistic Regression, Decision Tree, Random Forest, k-NN, SVM, Gaussian Naive Bayes, Gradient Boosting) and a Dummy baseline are compared, then tuned for feature count and regularisation with participant-grouped CV on the training people only.
- **Selection:** plain CV favoured SVM (0.882), but nested CV inside the training people showed this was selection luck (0.723). Chosen by five criteria on nested scores, the best model is **Logistic Regression** (nested balanced accuracy 0.825; 5 of 6 healthy training people recognised).
- **Test:** on 43 recordings from seven held-out people, Logistic Regression reaches balanced accuracy **0.464** and ROC-AUC 0.570, up from the first version's SVM (0.339 / 0.285) but still at chance. Both healthy test people are classified as Parkinson's, and they are misclassified by 6 of 7 models in nested CV.
- **Nested CV:** over all 32 people, participant ROC-AUC is 0.64–0.79 (the signal is real), but balanced accuracy is 0.54–0.75. 5 of the 8 healthy people look like patients to most models.
- **Conclusion:** the results do not support clinical claims and show how fragile small-cohort ML evaluation is.

### 1. Research question and hypothesis
Can numerical dysphonia/voice measures discriminate Parkinson's disease from healthy controls **for participants not present during training**? Hypothesis: some predictive signal exists, but record-random test scores overestimate participant-level generalization.

### 2. Objectives
Describe data origin; check validity, missingness and outliers; visualize univariate/bivariate/multivariate relationships; prevent person-identity leakage; compare a majority baseline and seven classifiers; perform fold-internal feature selection and hyperparameter tuning; evaluate held-out individuals; interpret acoustic associations and document limitations.

### 3. Data source, structure and ethics
The UCI Parkinsons dataset (`parkinsons/parkinsons.data`) includes 195 observations, 22 numeric predictors, a `name` recording identifier and binary `status`. There are 147 Parkinson's recordings and 48 controls, but the independent unit is 32 individuals. Participants are extracted from identifiers such as S01. We make no inference about clinical deployment, and telemonitoring data included in the archive are not merged into this classification study.

### 4. Data understanding, preprocessing, EDA
The notebook checks columns, types, missing/duplicate/invalid values, distributions and IQR outlier candidates. Outliers are inspected, not automatically discarded. EDA covers target imbalance, histograms, group boxplots, correlations, pair plots, and participant-aggregated summaries. Raw acoustic features are numeric; no categorical encoding is required. Recording IDs and labels are excluded from predictors. Any fitting transformations occur within training-only pipelines.

### 5. Problem definition and split strategy
- **Problem:** supervised binary classification. The inputs are 22 numeric acoustic features; the target is `status`. The data are imbalanced and grouped by person. Since all inputs are numeric, no categorical encoding is needed.
- **Split:** `GroupShuffleSplit(test_size=0.20, random_state=42)` holds out 7 people (43 recordings), leaving 25 training people (152 recordings). No participant appears in both sets. Four `StratifiedGroupKFold` folds inside the training people are used for every comparison and tuning step.
- **Disclosure:** the holdout outcomes were inspected in earlier development iterations, so the holdout is an independent-participant test within this project, not a blinded external validation.

### 6. Candidate models and baseline
Seven algorithms from different families are compared, each with a justification (notebook §7):
- linear (Logistic Regression);
- trees and ensembles (Decision Tree, Random Forest, histogram Gradient Boosting);
- instance-based (k-NN);
- kernel (RBF SVM);
- probabilistic (Gaussian Naive Bayes).

Imbalance is handled with `class_weight="balanced"` where available and with balanced metrics. With default settings, validation balanced accuracy ranges from 0.70 (k-NN) to 0.84 (Logistic Regression), against 0.50 for the Dummy. Unrestricted trees reach 1.00 on the training people.

### 7. Feature selection, tuning and regularisation
- **Feature selection:** `SelectKBest(f_classif)` with k = 8, 15 or all 22, refitted inside every training fold. No synthetic features are created, because with 32 people they would be unstable.
- **Tuning:** `GridSearchCV` tunes every model on the same participant folds. The regularisation parameters are `C` (LR, SVM), `max_depth` / `min_samples_leaf` (trees), `learning_rate` (boosting), `n_neighbors` (k-NN) and `var_smoothing` (NB).
- **Validation curve:** for Logistic Regression `C`, weak regularisation raises training accuracy towards 1.0 while validation accuracy falls, which is classic overfitting.
- **Results:** six of seven models select only 8 features. Tuning raised validation balanced accuracy by 0.02–0.18.

### 8. Model comparison
| Model | Val bal. acc (± std) | Val ROC-AUC | Val macro-F1 | Train bal. acc | Overfit gap |
|---|---|---|---|---|---|
| SVM (RBF) | 0.882 (± 0.110) | 0.880 | 0.835 | 0.963 | 0.081 |
| k-NN | 0.880 (± 0.147) | 0.907 | 0.858 | 0.973 | 0.094 |
| Logistic Regression | 0.864 (± 0.128) | 0.900 | 0.810 | 0.941 | 0.077 |
| Gradient Boosting | 0.846 (± 0.159) | 0.878 | 0.811 | 1.000 | 0.154 |
| Random Forest | 0.822 (± 0.175) | 0.909 | 0.775 | 0.986 | 0.163 |
| Decision Tree | 0.811 (± 0.148) | 0.824 | 0.752 | 0.962 | 0.151 |
| Gaussian Naive Bayes | 0.791 (± 0.187) | 0.939 | 0.716 | 0.877 | 0.086 |
| Dummy | 0.500 | 0.500 | 0.433 | 0.500 | 0.000 |

- **The top three are within 0.02 of each other**, which is less than one fold standard deviation.
- **Tree models overfit most.**
- **All models train in milliseconds**; tuning time ranges from under 1 s (NB) to about 7.5 s (RF).

Advantages and limitations of each model are tabulated in notebook §9.2 and `Model_Comparison.md`.

### 9. Best model selection
- **The problem with plain CV:** section 8's scores come from the folds that were also used to choose each model's settings. Picking the best of ~120 settings on 25 people rewards luck. In the first version this rule chose SVM, which then failed on the held-out people.
- **The fix:** every model is re-evaluated with **nested CV inside the training people**. The outer loop has 5 person-disjoint folds; the inner loop runs the full grid search. The held-out people are not used.
- **Rule:** models are ranked on nested balanced accuracy, nested ROC-AUC, nested macro-F1, stability and overfit gap. The lowest mean rank wins.

| Model | Plain-CV bal. acc | Nested bal. acc | Optimism | Healthy people recognised | Mean rank |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.864 | **0.825** | 0.039 | **5/6** | **2.4** |
| Gaussian Naive Bayes | 0.791 | 0.786 | 0.005 | 4/6 | 3.2 |
| Gradient Boosting | 0.846 | 0.767 | 0.079 | 4/6 | 3.6 |
| Random Forest | 0.822 | 0.749 | 0.073 | 3/6 | 4.0 |
| k-NN | 0.880 | 0.761 | 0.119 | 3/6 | 4.2 |
| SVM (RBF) | 0.882 | 0.723 | 0.159 | 3/6 | 4.8 |
| Decision Tree | 0.811 | 0.708 | 0.103 | 3/6 | 5.8 |

**Selected: Logistic Regression** (`C = 1`, 8 features: MDVP:Fo, MDVP:Flo, MDVP:APQ, HNR, RPDE, spread1, spread2, PPE).
- best nested balanced accuracy and macro-F1;
- smallest overfit gap and low optimism;
- best recognition of healthy people;
- simple, regularised and interpretable.

*Transparency:* the rule was revised after the first version's held-out result. The new rule does not use the held-out people, but they are no longer a blind test.

### 10. Final held-out participant test
| Model | Accuracy | Balanced acc | ROC-AUC | Sensitivity | Specificity | Macro-F1 |
|---|---|---|---|---|---|---|
| Dummy | 0.721 | 0.500 | 0.500 | 1.000 | 0.000 | 0.419 |
| **Logistic Regression** | 0.558 | 0.464 | 0.570 | 0.677 | 0.250 | 0.464 |
| *first version: SVM* | *0.488* | *0.339* | *0.285* | *0.677* | *0.000* | *0.328* |

- **Participant level** (majority vote): balanced accuracy 0.300, confusion matrix `[[0, 2], [2, 3]]`.
- **Healthy people:** S13 and S49 are classified as Parkinson's by 83 % and 67 % of their recordings.
- **Patients:** S25 and S44 are missed.

### 11. Nested participant-level cross-validation (all 32 people)
| Model | Participant bal. acc (95 % CI) | Participant ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| Gaussian Naive Bayes | 0.750 (0.55–0.92) | 0.786 | 0.750 | 0.750 |
| Gradient Boosting | 0.646 (0.47–0.84) | 0.635 | 0.917 | 0.375 |
| **Logistic Regression** | 0.625 (0.42–0.82) | 0.755 | 0.750 | 0.500 |
| Random Forest | 0.625 (0.44–0.82) | 0.786 | 0.875 | 0.375 |
| k-NN | 0.604 (0.46–0.78) | 0.781 | 0.958 | 0.250 |
| Decision Tree | 0.542 (0.35–0.74) | 0.654 | 0.708 | 0.375 |
| SVM (RBF) | 0.542 (0.35–0.75) | 0.781 | 0.708 | 0.375 |

- **Hardest people:** S43 and S50 (healthy) and S25 (Parkinson's) are misclassified by all 7 models; S13, S49 (healthy) and S08 by 6.
- **Healthy people overall:** 5 of the 8 are misclassified by at least 4 of 7 models.
- **What this means:** the test set's low score mainly reflects these people. The limitation is the data (only 8 healthy people, several sounding like patients), not the choice of algorithm.

### 12. Interpretation
- **Out-of-fold permutation importance** (Logistic Regression): spread2, MDVP:Fo, spread1 and PPE lead.
- **Coefficients:** MDVP:APQ +1.31, spread2 +1.17, PPE +1.01, RPDE +0.97 and spread1 +0.88 point towards Parkinson's; MDVP:Fo −0.44 points towards healthy.
- **Practical meaning:** pitch instability, voice irregularity, amplitude variation and a lower average pitch indicate Parkinson's. This is consistent with impaired voice-muscle control. At best the model is a screening signal, and its main error is false alarms for healthy people.

### 13. Conclusions, limitations and future work
- **What the project delivers:** a complete, leakage-safe workflow. Choosing the model with nested CV (Logistic Regression instead of SVM) removed the selection-bias error of the first version and improved the held-out result.
- **What limits it:** the data. Only 8 healthy people, several of whom look like patients.
- **Limitations:**
  - a previously inspected holdout;
  - approximate pooled scores;
  - no external cohort;
  - not a clinical tool.
- **Future work:**
  - recruit more healthy participants;
  - tune the decision threshold inside nested CV;
  - calibrate probabilities;
  - validate externally.

### References
1. UCI Machine Learning Repository, Parkinsons: https://archive.ics.uci.edu/dataset/174/parkinsons
2. Little et al. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. https://doi.org/10.1109/TBME.2008.2005954
3. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*. https://jmlr.org/papers/v12/pedregosa11a.html
4. scikit-learn documentation: https://scikit-learn.org/stable/
