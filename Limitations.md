# Limitations

- **Very small independent sample:** 32 people in all, 8 controls, 7 held-out individuals including 2 controls.
- **Class imbalance:** 147 of 195 recordings are Parkinson's; reporting accuracy alone would be deceptive.
- **Repeated measures:** multiple recordings per person; record-random splits exaggerate person-level generalization.
- **Cross-validation variability:** group folds have few controls; plain-CV scores were optimistic (SVM 0.882 → 0.723 in nested CV), so model selection now uses nested CV.
- **Hyperparameter search winner's bias:** model selection uses the same CV estimate that is reported; nested CV (now included, §14) confirms this optimism; an external cohort is still needed.
- **Previously inspected holdout:** the separate test group has been viewed in earlier development, so this is not a prospectively blinded external evaluation.
- **False positives:** both healthy test people are classified as Parkinson's; 5 of 8 healthy people overall are misclassified by most models.
- **Generalizability:** clinic/site, acquisition equipment, demographics, and disease spectrum are not independently validated.
- **No clinical diagnostic use:** patient safety, calibration and external confirmation are outside the project's scope.
