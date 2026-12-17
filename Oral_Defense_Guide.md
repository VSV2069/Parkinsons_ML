# Oral Defense Guide

**Opening (30 sec).** Can voice measurements recognise Parkinson's disease in **new people**? 195 recordings come from only 32 people (8 healthy), so the person is the unit of evaluation.

**Problem definition (30 sec).** Binary classification; 22 acoustic inputs; target `status`; balanced accuracy as the main metric because 75 % of recordings are Parkinson's.

**Leakage protection (60 sec).** Split by person; scaling and feature selection inside pipelines; tuning only on training people.

**Models and tuning (60 sec).** Seven algorithms plus a Dummy (§7 justification table). Baseline first, then tuning of feature count and regularisation. Show the validation curve: weak regularisation leads to overfitting.

**Key insight: selection bias (90 sec).** Show the plain-CV vs nested-CV chart (§10).
- Plain CV said SVM was best (0.882). In nested CV, where every score comes from people who were not used to tune that model, SVM drops to 0.723 and Logistic Regression is best (0.825).
- Picking the best of many settings on 25 people rewards luck.
- So we choose with nested CV and five criteria; Logistic Regression wins (mean rank 2.4) and recognises 5 of 6 healthy training people.

**Final test (60 sec).**
- Logistic Regression improves on the first version's SVM (balanced accuracy 0.464 vs 0.339; AUC 0.570 vs 0.285) but is still at chance on these 7 people.
- Both healthy test people are called Parkinson's. Nested CV shows they are wrong for 6 of 7 models: the test set contains 3 of the hardest people.

**Interpretation (45 sec).** Pitch instability (spread1, spread2, PPE), irregularity (RPDE), amplitude variation (APQ) and lower average pitch point to Parkinson's. At best this is a screening signal; the main error is false alarms for healthy people.

**Likely questions:**
- *"Isn't changing the model after the test cheating?"* The new rule uses only training people. We disclose that the holdout was seen before, so we don't call it a blind test. The reason for the change, selection bias, is shown by nested CV without the test set.
- *"Why is the test still bad?"* Only 2 healthy test people, and both are among the hardest in the dataset for every model. The fix is more healthy participants, not a different algorithm.
- *"Is it clinically useful?"* No.
