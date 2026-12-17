# Model Evaluation

## Metrics and why they were chosen
| Metric | Why it is used |
|---|---|
| **Balanced accuracy** (main) | mean of sensitivity and specificity; not fooled by 75 % Parkinson's recordings (the Dummy has 0.72 accuracy but 0.50 balanced accuracy) |
| **ROC-AUC** | ranking quality over all thresholds; separates bad scores from a badly placed threshold |
| **Macro-F1** | precision and recall averaged over **both** classes |
| Precision, sensitivity, specificity | the clinical error types: false alarms vs missed patients |
| Confusion matrix | exact counts of each error |
| Accuracy | reported for completeness; misleading under imbalance |

All metrics are given at recording level and at **participant level** (one decision per person).

## Training people, out-of-fold (selected Logistic Regression)
Healthy recall 0.78, Parkinson's recall 0.89, macro-F1 0.82. Misclassified training people: S43 (healthy → PD), S06 and S08 (PD → healthy).

## Final test: 7 held-out people (43 recordings)
| Model | Accuracy | Balanced acc | ROC-AUC | Precision | Sensitivity | Specificity | F1 | Macro-F1 |
|---|---|---|---|---|---|---|---|---|
| Dummy | 0.721 | 0.500 | 0.500 | 0.721 | 1.000 | 0.000 | 0.838 | 0.419 |
| **Logistic Regression** | 0.558 | 0.464 | 0.570 | 0.700 | 0.677 | 0.250 | 0.689 | 0.464 |
| *(first version: SVM)* | *0.488* | *0.339* | *0.285* | *0.636* | *0.677* | *0.000* | *0.656* | *0.328* |

**Participant level:** accuracy 0.429, balanced accuracy 0.300, confusion matrix `[[0, 2], [2, 3]]`.
- Both healthy test people (S13, S49) are classified as Parkinson's, by 83 % and 67 % of their recordings.
- S25 and S44 are missed.

**Why the test score is low:** in nested CV over all 32 people, S13 and S49 are misclassified by 6 of 7 models and S25 by all 7 (`results/hard_participants.csv`). The test set contains 3 of the hardest people in the dataset.

## Nested participant-level CV (all 32 people)
- Participant balanced accuracy ranges from 0.54 to 0.75 across models; Logistic Regression scores 0.625 (95 % CI 0.42–0.82).
- Participant ROC-AUC is 0.64–0.79 for all models, so the voice signal is real.
- 5 of the 8 healthy people are misclassified by at least 4 of 7 models.

**Conclusion:** the honest selection procedure fixed the choice of model, but performance on new people stays limited by the data: only 8 healthy people, several of whom sound like patients.
