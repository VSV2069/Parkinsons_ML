# Oral Defense Guide

**Opening (30 sec).** This project asks if voice features can generalize to *new people* when identifying Parkinson's disease. Our 195 recordings represent just 32 different people.

**Data (60 sec).** Show the target distribution, missing values and EDA graphics. Point out imbalance and correlation among features.

**Leakage protection (60 sec).** Explain why random rows are not independent when one person contributes multiple recordings. The principal split reserves seven different people; model selection uses training participants only.

**Feature selection / tuning (60 sec).** Show `SelectKBest` within cross-validation and `GridSearchCV` across Logistic Regression, SVM and Random Forest. Best chosen CV model: SVM, CV balanced accuracy 88.2%. Selected k and hyperparameters are printed in the notebook.

**Final test (60 sec).** Explain holdout balanced accuracy 33.9% and participant-level balanced accuracy 30.0%. All held-out healthy recordings were classified incorrectly. The current model is NOT fit for screening. A large gap between CV and held-out scores is a legitimate negative result.

**Interpretation (45 sec).** Display training-only permutation importance and note correlated predictors are not causal biomarkers.

**Limitations / Q&A.** Only 32 people (8 healthy controls); tiny holdout; previous development inspected holdout; no external recruitment; need nested CV and new patient cohort. Avoid claiming diagnostic accuracy or automatically equating 195 recordings with 195 patients.
