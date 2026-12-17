# Conclusions

- **Data:** 195 recordings from 32 people (8 healthy), always evaluated by person.
- **Models:** seven models and a Dummy were compared and tuned.
  - Plain CV favoured SVM (0.882), but nested CV showed this was selection luck (0.723).
  - Chosen by five criteria on nested CV, the best model is **Logistic Regression**: nested balanced accuracy 0.825, 5 of 6 healthy training people recognised, smallest overfit gap.
- **Test (7 people):**
  - Logistic Regression improves on the old SVM (balanced accuracy 0.464 vs 0.339; ROC-AUC 0.570 vs 0.285) but stays at chance level.
  - Both healthy test people sound like patients to 6 of 7 models.
- **Nested CV over 32 people:**
  - The signal is real: participant ROC-AUC is 0.64–0.79.
  - Decisions on new people are limited (balanced accuracy 0.54–0.75), mainly because only 8 people are healthy and 5 of them look like patients to most models.
- **Lessons:**
  - split by person;
  - choose models with nested CV;
  - prefer simple, regularised models for tiny cohorts;
  - more healthy participants are the real fix.
- **Interpretation:** pitch instability, voice irregularity, amplitude variation and lower pitch point to Parkinson's.
- **Bottom line:** a complete, leakage-safe ML workflow — not a clinical tool.
