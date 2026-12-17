# Reproducibility and Results

From the folder containing `Coding_process.ipynb` and `parkinsons/`, install `requirements.txt` and run **Kernel → Restart & Run All** (about 2–3 minutes). All random steps use `random_state=42`; two consecutive runs gave identical results. All tables in `results/` are written by the notebook:

| File | Content |
|---|---|
| `baseline_cv.csv` | default-setting CV for all 8 models (validation and training scores, fit time) |
| `tuned_model_comparison.csv` | tuned CV metrics, overfit gap, timing and best parameters |
| `nested_selection_training_people.csv` | nested-CV scores inside the training people (used for selection) |
| `model_selection_ranks.csv` | five-criterion ranks and mean rank (nested scores) |
| `plain_cv_ranks_for_comparison.csv` | the same rule on plain-CV scores (would pick SVM) |
| `hard_participants.csv` | people misclassified by most models in nested CV |
| `holdout_recording_metrics.csv` | final test, recording level (Dummy vs selected model) |
| `participant_predictions.csv`, `participant_metrics.csv` | final test, one decision per person |
| `nested_cv_all_participants.csv` | nested CV over 32 people with 95 % CIs |
| `oof_permutation_importance.csv` | out-of-fold permutation importance |
| `logistic_regression_coefficients.csv` | interpretable reference coefficients |

**Key results:**
- Selected Logistic Regression: nested balanced accuracy 0.825 inside the training people (plain CV 0.864).
- Held-out recordings: balanced accuracy 0.464, ROC-AUC 0.570. Held-out participants: balanced accuracy 0.300.
- Nested CV over all 32 people: participant balanced accuracy 0.54–0.75 (Logistic Regression 0.625).

**Execution audit:** 72 cells (45 code, 27 Markdown), 13 inline charts, zero execution errors.
