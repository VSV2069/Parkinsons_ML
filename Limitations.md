# Limitations

- **Very small independent sample:** 32 people in all, 8 controls, 7 held-out individuals including 2 controls.
- **Class imbalance:** 147 of 195 recordings are Parkinson's; reporting accuracy alone would be deceptive.
- **Repeated measures:** multiple recordings per person; record-random splits exaggerate person-level generalization.
- **Cross-validation variability:** group folds have few controls; tuned CV score of 0.8823 is not a stable out-of-population estimate.
- **Hyperparameter search winner's bias:** model selection uses the same CV estimate that is reported; nested CV/external cohort is needed for unbiased tuning assessment.
- **Previously inspected holdout:** the separate test group has been viewed in earlier development, so this is not a prospectively blinded external evaluation.
- **False positives:** no held-out control recording was correctly recognized by the tuned selected model.
- **Generalizability:** clinic/site, acquisition equipment, demographics, and disease spectrum are not independently validated.
- **No clinical diagnostic use:** patient safety, calibration and external confirmation are outside the project's scope.
