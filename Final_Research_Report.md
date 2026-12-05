# Parkinson’s Disease Classification from Voice Measurements
## Final Research Report: Participant-Aware Feature Selection and Tuned Machine Learning

### Abstract
This individual study uses the UCI Parkinsons dataset with 195 voice recordings from 32 participants (24 Parkinson's, 8 healthy controls). Since people contribute repeated recordings, evaluation separates participants between training and test. Models and acoustic-feature subsets are selected by **four-fold group-aware cross-validation within the training partition only**, with scaling and feature selection performed inside fitted pipelines. The best tuned model was **SVM**, with training CV balanced accuracy **0.8823**. On 43 recordings from seven held-out people it achieved accuracy **0.4884** and balanced accuracy **0.3387**. These poor holdout results do not support medical screening claims and underline the fragility of small-subject ML studies.

### 1. Research question and hypothesis
Can numerical dysphonia/voice measures discriminate Parkinson's disease from healthy controls **for participants not present during training**? Hypothesis: some predictive signal exists, but record-random test scores overestimate participant-level generalization.

### 2. Objectives
Describe data origin; check validity, missingness and outliers; visualize univariate/bivariate/multivariate relationships; prevent person-identity leakage; compare a majority baseline and three classifiers; perform fold-internal feature selection and hyperparameter tuning; evaluate held-out individuals; interpret acoustic associations and document limitations.

### 3. Data source, structure and ethics
The UCI Parkinsons dataset (`parkinsons/parkinsons.data`) includes 195 observations, 22 numeric predictors, a `name` recording identifier and binary `status`. There are 147 Parkinson's recordings and 48 controls, but the independent unit is 32 individuals. Participants are extracted from identifiers such as S01. We make no inference about clinical deployment, and telemonitoring data included in the archive are not merged into this classification study.

### 4. Data understanding, preprocessing, EDA
The notebook checks columns, types, missing/duplicate/invalid values, distributions and IQR outlier candidates. Outliers are inspected, not automatically discarded. EDA covers target imbalance, histograms, group boxplots, correlations, pair plots, and participant-aggregated summaries. Raw acoustic features are numeric; no categorical encoding is required. Recording IDs and labels are excluded from predictors. Any fitting transformations occur within training-only pipelines.

### 5. Split strategy and protection against leakage
`GroupShuffleSplit(test_size=0.20, random_state=42)` holds out 7 people (43 recordings), leaving 25 training people (152 recordings). No participant ID appears in both sets. Four `StratifiedGroupKFold` folds within the training split are used for model choice. A separate random-record comparison is displayed **only after** model selection and independent holdout results, as a demonstration of inflated performance through subject overlap. It is not used to rank final models.

**Disclosure:** The dataset and holdout outcomes have been inspected during prior development iterations. Although this particular pipeline's tuning never fits to held-out participants, the existing holdout is **not a newly blinded external-validation sample**. Repeatedly changing the method based on those outcomes would bias assessment; no such improvement claim is made.

### 6. Feature engineering / feature selection and tuning
Rather than inventing unstable composite biomarkers in this very small dataset, `SelectKBest(f_classif)` tests **k = 8, 15, or all 22 existing acoustic predictors**, recomputed independently in each training fold. Logistic Regression and SVM use `StandardScaler` inside a pipeline. `GridSearchCV`, scoring=`balanced_accuracy`, examines LR regularization C ∈ {0.1, 1, 10}, SVM C ∈ {0.1, 1, 10} with gamma ∈ {scale, 0.01}, and Random Forest maximum depth ∈ {3, None} and minimum leaf size ∈ {1, 3} (150 trees), crossed with feature counts. No outcome from the independent participant holdout is provided to GridSearchCV. With only eight control people overall, validation-fold estimates are unstable.

### 7. Comparison and model selection
Training-only untuned reference CV (four folds) is recorded in `results/train_only_group_cv.csv`; the tuned training-only results in `results/training_only_tuning_summary.csv` are:

| Candidate | Tuned group CV balanced accuracy | Optimal hyperparameters |
|---|---:|---|
| SVM | 0.8823 | `{'model__C': 1.0, 'model__gamma': 'scale', 'select__k': 8}` |
| Logistic Regression | 0.8638 | `{'model__C': 1.0, 'select__k': 8}` |
| Random Forest | 0.8159 | `{'model__max_depth': 3, 'model__min_samples_leaf': 1, 'model__n_estimators': 150, 'select__k': 8}` |

The selected model is **SVM**, chosen by highest mean training-only group CV balanced accuracy (0.8823). This tuning score can be optimistic from choosing the best of several configurations in the same folds; external nested validation would give a less biased tuning-performance estimate.

### 8. Independent participant-disjoint holdout evaluation
| Model | Accuracy | Balanced accuracy | Parkinson precision | Parkinson recall | Parkinson F1 |
|---|---:|---:|---:|---:|---:|
| Dummy | 0.7209 | 0.5000 | 0.7209 | 1.0000 | 0.8378 |
| SVM | 0.4884 | 0.3387 | 0.6364 | 0.6774 | 0.6562 |

The tuned model is **worse than the Dummy classifier** on balanced accuracy, and all 12 healthy control recordings in the test group were misclassified as Parkinson's (healthy recall/specificity = 0). For test recordings ordered [healthy, Parkinson's], confusion matrix: `[[0, 12], [10, 21]]`. This is a substantive failure, not a minor presentation issue.

### 9. Participant-level aggregation
When a calibrated probability is not provided (as for the tuned SVM), participant predictions are aggregated by majority vote of recordings, with ties favoring positive. There are only 7 participant test cases (2 healthy and 5 Parkinson's). Subject accuracy: **0.4286**; balanced accuracy: **0.3000**; healthy recall: **0.0000**; Parkinson recall: **0.6000**; Parkinson F1: **0.6000**. Participant confusion matrix [healthy, Parkinson's]: `[[0, 2], [2, 3]]`. This is far too few individuals for stable clinical conclusions.

### 10. Interpretation
Training-set permutation importance on the selected SVM pipeline ranks `spread2`, `RPDE`, `MDVP:Fo(Hz)`, and `PPE` among the leading measures in this fit. `results/training_only_permutation_importance.csv` and the notebook visualization provide the estimated score decrease when each input column is shuffled. Correlated features make individual rankings unstable; no causality or validated biomarker claim is implied.

### 11. Results, limitations and implications
Key findings: class and person imbalance, correlated acoustic variables, inflated random-record results, and weak held-out generalization. Selection and feature-selection leakage are controlled programmatically; uncertainty from only eight control individuals, prior holdout inspection, group distribution shifts and selection bias from searching hyperparameters **cannot be eliminated using the same dataset**. In particular a high tuned CV score does not certify diagnostic accuracy.

### 12. Conclusions and future work
The project fulfills the methodological stages of data understanding, preprocessing, visualization, feature selection, model comparison, hyperparameter optimization, participant-safe test and interpretation, but does **not** demonstrate a usable Parkinson's diagnostic model. Recommended next research: newly recruited external participants, larger balanced cohorts, pre-registered nested group-aware validation, confidence intervals over people rather than recordings, and transparent false-negative/false-positive risk analysis.

### References
1. UCI Machine Learning Repository, Parkinsons: https://archive.ics.uci.edu/dataset/174/parkinsons
2. Little et al. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. https://doi.org/10.1109/TBME.2008.2005954
3. Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*. https://jmlr.org/papers/v12/pedregosa11a.html
4. scikit-learn documentation: https://scikit-learn.org/stable/


### Submission protocol clarification
The final notebook has one ordered evaluation route. Earlier experimental record-vs-subject diagnostic models, which were evaluated using the fixed held-out participants, were removed from the final executable workflow. Thus the presented holdout comparison is limited to the predeclared Dummy reference and the training-selected tuned classifier. The dataset was used iteratively during development, so the holdout results remain exploratory, not pristine external-validation evidence.
