# Model Comparison

Tuned configuration of each model, evaluated on the validation folds of **unseen training people** (4-fold participant-disjoint CV). Source: `results/tuned_model_comparison.csv`, notebook §9.

| Model | Val balanced acc (± std) | Val ROC-AUC | Val macro-F1 | Train balanced acc | Overfit gap | Gain vs default | Tuning time (s) |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | **0.882** (± 0.110) | 0.880 | 0.835 | 0.963 | 0.081 | +0.072 | 0.9 |
| k-Nearest Neighbors | 0.880 (± 0.147) | 0.907 | **0.858** | 0.973 | 0.094 | +0.179 | 1.3 |
| Logistic Regression | 0.864 (± 0.128) | 0.900 | 0.810 | 0.941 | **0.077** | +0.021 | 1.7 |
| Gradient Boosting | 0.846 (± 0.159) | 0.878 | 0.811 | 1.000 | 0.154 | +0.046 | 2.3 |
| Random Forest | 0.822 (± 0.175) | 0.909 | 0.775 | 0.986 | 0.163 | +0.058 | 7.5 |
| Decision Tree | 0.811 (± 0.148) | 0.824 | 0.752 | 0.962 | 0.151 | +0.075 | 1.2 |
| Gaussian Naive Bayes | 0.791 (± 0.187) | **0.939** | 0.716 | 0.877 | 0.086 | +0.052 | 0.5 |
| Dummy | 0.500 | 0.500 | 0.433 | 0.500 | 0.000 | – | 0.0 |

**Generalisation to all 32 people** (nested participant-level CV, §14, `results/nested_cv_all_participants.csv`):

| Model | Participant balanced acc (95 % CI) | Participant ROC-AUC (95 % CI) | Sensitivity | Specificity |
|---|---|---|---|---|
| Gaussian Naive Bayes | **0.750** (0.55–0.92) | 0.786 (0.57–0.97) | 0.750 | **0.750** |
| Gradient Boosting | 0.646 (0.47–0.84) | 0.635 (0.34–0.90) | 0.917 | 0.375 |
| Logistic Regression | 0.625 (0.42–0.82) | 0.755 (0.54–0.94) | 0.750 | 0.500 |
| Random Forest | 0.625 (0.44–0.82) | 0.786 (0.61–0.94) | 0.875 | 0.375 |
| k-Nearest Neighbors | 0.604 (0.46–0.78) | 0.781 (0.58–0.94) | 0.958 | 0.250 |
| Decision Tree | 0.542 (0.35–0.74) | 0.654 (0.40–0.88) | 0.708 | 0.375 |
| SVM (RBF) | 0.542 (0.35–0.75) | 0.781 (0.59–0.94) | 0.708 | 0.375 |
| Dummy | 0.500 | 0.500 | 1.000 | 0.000 |

## Advantages and limitations

| Model | Advantages | Limitations here |
|---|---|---|
| Logistic Regression | fast, interpretable, best nested CV and smallest optimism (selected) | linear boundary only; correlated features make single coefficients unstable |
| Decision Tree | readable rules, no scaling needed | high variance; overfits easily |
| Random Forest | robust, handles interactions | less interpretable; slowest to tune; fits training people almost perfectly |
| k-NN | simple, no assumptions | sensitive to irrelevant features; no class weighting; lowest specificity (0.25) in nested CV |
| SVM (RBF) | strong on small non-linear data, best plain CV | largest selection optimism (0.882 → 0.723 nested); threshold fails for healthy people |
| Gaussian Naive Bayes | very few parameters, best generalisation | assumes independent features (strongly violated); weakest training-CV balanced accuracy |
| Gradient Boosting | flexible, often most accurate | many hyperparameters; overfits 25 people |

## Key observations
- The top three in training CV (SVM, k-NN, Logistic Regression) differ by ≤ 0.02, which is less than their fold standard deviation.
- Tree models overfit most (gaps 0.15–0.16).
- All training-CV scores (0.79–0.88) are **optimistic**: on new people, participant balanced accuracy is 0.54–0.75.
- Healthy people are the hard class. Every model except Naive Bayes has a specificity of 0.50 or less on new people.
- All models train in milliseconds; only the tuning cost differs.

**Model selection** uses nested CV inside the training people, not the plain-CV table above. See `Best_Model_Selection.md`: Logistic Regression is selected, and SVM has the largest optimism.
