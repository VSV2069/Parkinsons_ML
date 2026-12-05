# Model Interpretation

The **selected tuned SVM pipeline** is interpreted with permutation feature importance using **training participants only**. Shuffling each feature and measuring loss in balanced accuracy yields descriptive feature sensitivity, not a causal effect. See `results/training_only_permutation_importance.csv` and notebook §11. Leading features include `spread2`, `RPDE`, `MDVP:Fo(Hz)` and `PPE`; correlation can redistribute apparent importance. The interpretation is in-sample exploratory analysis, not a test-set explanation or clinical validation.
