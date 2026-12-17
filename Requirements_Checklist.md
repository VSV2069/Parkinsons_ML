# Requirements Checklist — Part II (Machine Learning Modelling and Evaluation)

| Req. | Item | Where |
|---|---|---|
| 5.1 | Problem statement, input features, target, problem type, expected outcome, evaluation strategy | notebook opening table; `Problem_Statement.md` |
| 5.2 | Feature selection (SelectKBest inside folds) | §8 |
| 5.2 | Feature engineering — deliberately not done, justified | §8 text, `ML_Methodology.md` |
| 5.2 | Encoding — not needed (all numeric), explained | §5 |
| 5.2 | Scaling inside pipelines | §7 |
| 5.2 | Train / validation / test split by participant | §6, §7 |
| 5.2 | Class imbalance (class weights, balanced metrics) | §7 table |
| 5.2 | Leakage awareness | §§6–8, §13 |
| 5.3 | Seven algorithms + Dummy, each justified | §7 |
| 5.4 | Baseline performance | §7.1 |
| 5.4 | Hyperparameter selection, CV, optimisation | §8 |
| 5.4 | Feature selection during tuning | §8 |
| 5.4 | Regularisation (parameters + validation curve) | §8, §8.1 |
| 5.4 | Class balancing | §7 |
| 5.5 | Accuracy, precision, recall, F1, macro-F1, balanced accuracy, **ROC-AUC**, specificity, confusion matrices, ROC curve | §§9, 11, 13, 14 |
| 5.5 | Metric justification | `Model_Evaluation.md`, §10 |
| 5.6 | Comparison table: performance, training scores, overfit gap, timing, grid size | §9.1 |
| 5.6 | Generalisation performance | §9.1 (gap), §14 nested CV |
| 5.6 | Computational considerations | §9.1–9.3 |
| 5.6 | Advantages and limitations | §9.2 |
| 5.7 | Best model by five criteria (not one metric), measured with nested CV on unseen training people; explained | §10, §10.1 |
| 5.8 | Feature importance (out-of-fold) | §12.1 |
| 5.8 | Model coefficients | §12.2 |
| 5.8 | Confusion-matrix interpretation, prediction errors | §§11, 13.2 |
| 5.8 | Practical meaning | §12.3, §16 |

**Execution:** 72 cells, 13 charts, zero errors; results exported to `results/`.

**Scientific limitations (disclosed, not missing steps):**
- only 32 people (8 healthy);
- the held-out people were inspected in earlier versions;
- the 7-person test set contains 3 of the hardest people, so the test score is low;
- not a clinical tool.

**Still to do by the student:** the oral defence.
