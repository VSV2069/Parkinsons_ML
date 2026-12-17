# Model Interpretation (selected model: Logistic Regression)

1. **Out-of-fold permutation importance (§12.1):** features are shuffled on unseen validation people. Leading features: `spread2` (0.049), `MDVP:Fo(Hz)` (0.040), `spread1` (0.029), `PPE` (0.029). See `results/oof_permutation_importance.csv`.
2. **Coefficients of the selected model (§12.2, standardised):**
   - towards Parkinson's: `MDVP:APQ` +1.31, `spread2` +1.17, `PPE` +1.01, `RPDE` +0.97, `spread1` +0.88, `MDVP:Flo` +0.29, `HNR` +0.17;
   - towards healthy: `MDVP:Fo(Hz)` −0.44.
3. **Errors (§§11, 13, 14):** out-of-fold, the model recognises 89 % of Parkinson's and 78 % of healthy recordings. The hardest people are healthy people whose voices resemble patients'.

**Practical meaning:**
- Pitch instability (spread1, spread2, PPE), voice irregularity (RPDE), amplitude variation (shimmer, APQ) and lower average pitch indicate Parkinson's. This is consistent with impaired control of the voice muscles.
- RPDE has a large coefficient but almost no permutation importance, because it duplicates information in spread1/spread2/PPE (correlated features).
- At best, the model is a screening signal that refers people for clinical assessment, not a diagnosis.

Importance values are associations, not causes.
