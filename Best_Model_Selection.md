# Best Model Selection

## The problem with the first version
The first version chose the model from **plain cross-validation scores**. Those are the same 4 folds that were used to pick each model's best settings. When ~120 settings are tried on 25 people and the best is kept, part of the score is luck (**selection bias**). That rule picked **SVM** (0.882), which then scored 0.339 balanced accuracy on the held-out people.

## The fix: choose with nested cross-validation (training people only)
- **Outer loop:** 5 participant-disjoint folds over the 25 training people.
- **Inner loop:** the full grid search on the outer-training people only.

Every score is measured on people who played no part in choosing that model's settings. The held-out test people are not used.

| Model | Plain-CV bal. acc | **Nested bal. acc** | Optimism | Nested ROC-AUC | Nested macro-F1 | Healthy people recognised |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.864 | **0.825** | 0.039 | 0.854 | **0.793** | **5 of 6** |
| Gaussian Naive Bayes | 0.791 | 0.786 | 0.005 | **0.917** | 0.789 | 4 of 6 |
| Gradient Boosting | 0.846 | 0.767 | 0.079 | 0.894 | 0.780 | 4 of 6 |
| k-Nearest Neighbors | 0.880 | 0.761 | 0.119 | 0.854 | 0.792 | 3 of 6 |
| Random Forest | 0.822 | 0.749 | 0.073 | 0.896 | 0.761 | 3 of 6 |
| SVM (RBF) | **0.882** | 0.723 | **0.159** | 0.847 | 0.721 | 3 of 6 |
| Decision Tree | 0.811 | 0.708 | 0.103 | 0.775 | 0.716 | 3 of 6 |

## Rule: five criteria, mean rank (lowest wins; simplicity breaks ties)
Nested balanced accuracy ↑, nested ROC-AUC ↑, nested macro-F1 ↑, stability (fold std) ↓, overfit gap ↓.

| Model | Bal acc | ROC-AUC | Macro-F1 | Stability | Overfit gap | **Mean rank** |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 1 | 4 | 1 | 5 | 1 | **2.4** |
| Gaussian Naive Bayes | 2 | 1 | 3 | 7 | 3 | 3.2 |
| Gradient Boosting | 3 | 3 | 4 | 2 | 6 | 3.6 |
| Random Forest | 5 | 2 | 5 | 1 | 7 | 4.0 |
| k-Nearest Neighbors | 4 | 5 | 2 | 6 | 4 | 4.2 |
| SVM (RBF) | 6 | 6 | 6 | 4 | 2 | 4.8 |
| Decision Tree | 7 | 7 | 7 | 3 | 5 | 5.8 |

The same rule applied to plain-CV scores would still pick SVM (mean rank 2.2). The difference comes entirely from measuring on unseen people.

## Selected: Logistic Regression (`C = 1`, 8 features)
Features: MDVP:Fo, MDVP:Flo, MDVP:APQ, HNR, RPDE, spread1, spread2, PPE.

**Why it is the most appropriate model:**
- best nested balanced accuracy and macro-F1;
- smallest overfit gap and very low optimism (0.039), so its score is trustworthy;
- best recognition of healthy people (5 of 6);
- few parameters plus L2 regularisation suit 25 training people with correlated features;
- directly interpretable coefficients.

**Transparency:** this rule replaced the plain-CV rule after the first version's SVM performed poorly on the held-out people. The new rule does not use those people, but the holdout is no longer blind.
