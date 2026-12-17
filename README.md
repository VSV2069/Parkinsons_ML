# Parkinson’s Voice Classification | Final Submission

**Primary deliverables:** `Coding_process.ipynb` (fully executed analysis), `Final_Research_Report.md` (written report), `Requirements_Checklist.md`, `Oral_Defense_Guide.md`, and the supporting chapter documents.

## Run locally
Keep the `parkinsons/` folder beside the notebook. Install `requirements.txt` and run **Kernel → Restart & Run All**. The full run takes about 2–3 minutes; the nested cross-validation in §14 is the slowest step. The saved outputs can be inspected without rerunning.

## Design
- The UCI voice dataset has 195 recordings from 32 people. Identifiers never enter the models.
- A participant-disjoint split reserves 7 people for the final test.
- Seven algorithms plus a Dummy baseline are compared, then tuned (feature count + regularisation) with participant-grouped CV on the training people only.
- The best model is chosen by five criteria (balanced accuracy, ROC-AUC, macro-F1, stability, overfit gap), all measured with **nested CV inside the training people**, so selection luck cannot pick the winner. Selected: **Logistic Regression**.
- The selected model is tested once on the held-out people, at recording and participant level, with ROC-AUC.
- Nested participant-level CV over all 32 people, with bootstrap confidence intervals, checks generalisation.
- Interpretation uses out-of-fold permutation importance, Logistic Regression coefficients, error analysis and a practical-meaning discussion.

## Important limits
This small, imbalanced cohort is **not a clinical diagnostic evaluation**. The fixed holdout was examined in earlier iterations. Performance on new people is limited (participant balanced accuracy 0.54–0.75), mainly because only 8 people are healthy and several sound like patients.

**Execution audit:** 72 notebook cells (45 code, 27 Markdown), 13 inline charts, zero execution errors in the verified run.
