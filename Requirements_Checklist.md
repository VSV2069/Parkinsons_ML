# Final Project Requirements | Evidence Checklist

Legend: **PASS** = included and technically verified; **LIMITATION** = research limitation requiring disclosure; **PENDING** = outside the submitted file.

## Part I | Data collection, understanding, preparation and EDA

- [x] Problem statement, research question, objective, hypotheses (notebook opening, `Final_Research_Report.md`).
- [x] Dataset origin, loading, description, descriptive statistics (`parkinsons/parkinsons.data`, notebook §§1–2).
- [x] Missingness, duplicates, invalid values, outlier screening (notebook §3).
- [x] Numeric preprocessing rationale and identifiers excluded from features (notebook §§3, 5).
- [x] Univariate, bivariate, multivariate, correlations, participant-aggregated EDA and findings (notebook §4, report).

## Part II | ML design, modeling and analysis

- [x] Binary target definition and 22 predictor matrix (notebook §5).
- [x] Participant-disjoint train/test split and overlap assertion (notebook §6).
- [x] Dummy baseline, Logistic Regression, SVM, Random Forest (notebook §7).
- [x] Group-aware cross-validation **using training participants only** (notebook §7).
- [x] Fold-local feature selection and scaling through pipeline + GridSearchCV (notebook §8).
- [x] Tuning/selection based on training-only balanced accuracy (notebook §8).
- [x] Out-of-fold error analysis on training participants (notebook §9).
- [x] Training-only feature interpretation (notebook §10).
- [x] Final held-out participant evaluation only after model selection, with standard metrics, confusion matrix, class-specific report (notebook §11).
- [x] Recording and participant-level metrics differentiated (notebook §12).
- [x] Reproducible CSV exports and results/conclusions (notebook §§13–14).

## Submission

- [x] Single runnable Jupyter Notebook (53 cells: 38 code + 15 Markdown), seven plotted PNG outputs, dependency file, included dataset.
- [x] Technical report, references, limitations, future work, supporting Markdown chapters.
- [x] Reproducibility notes and oral-defense preparation guide.
- [ ] **Oral defense/presentation:** must be delivered by the student; cannot be completed by a ZIP file.

## Scientific limitations, not missing workflow components

- [!] The held-out participants were viewed during earlier iterations; this is not external cohort validation.
- [!] Non-nested tuning CV may exhibit selection optimism; only 32 participants (eight controls) makes estimates highly uncertain.
- [!] Low performance for healthy controls on held-out participants rules out medical/clinical performance claims.
