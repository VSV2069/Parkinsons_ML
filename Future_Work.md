
## 16. Future Work

Several improvements could strengthen this study and provide a more reliable assessment of machine learning models for voice-based Parkinson's disease classification.

### 16.1 Collect a Larger and More Diverse Dataset

Future research should use a larger dataset containing more participants, particularly healthy controls. A greater number of independent participants would provide stronger evidence about generalization and reduce dependence on the characteristics of a small sample.

Where possible, data should also represent different recording environments, demographic groups, and voice characteristics.

### 16.2 Perform External Validation

The selected models should be evaluated on an independent dataset that was not used during model development or selection.

External validation would help determine whether the observed performance generalizes beyond the original dataset. It would also help identify potential differences caused by recording equipment, data collection procedures, or participant characteristics.

### 16.3 Improve Group-Aware Evaluation

Future experiments should use repeated group-aware cross-validation or other carefully designed participant-level evaluation strategies.

The splitting procedure should keep all recordings from the same participant within one partition. Reporting the mean, standard deviation, and class-specific metrics would provide a clearer picture of performance variability.

Any final model selection and hyperparameter tuning should be conducted without using the final test participants for model selection.

### 16.4 Investigate Class Imbalance

Additional experiments should examine methods for improving the recognition of healthy controls, including class weighting, appropriate resampling strategies, and decision-threshold adjustment.

These methods should be evaluated using group-aware validation. Their effectiveness should be assessed through balanced accuracy, class-specific recall, precision, and F1-score rather than accuracy alone.

### 16.5 Explore Hyperparameter Optimization and Additional Models

Seven algorithms are now compared. Future work should select among them with nested participant-level CV (which favoured Gaussian Naive Bayes here) and tune the decision threshold inside that nested loop.

Hyperparameter tuning should use participant-level cross-validation to avoid information leakage. The objective should be defined in advance, such as maximizing balanced accuracy or improving healthy-control recall without an unacceptable reduction in performance on the Parkinson's class.

### 16.6 Assess Feature Importance Stability

The coefficient analysis is based on the training people, and permutation importance is now measured out-of-fold. Future work should investigate whether the same features remain important across different participant-level training folds.

Possible approaches include examining coefficient stability and using permutation importance on held-out participants. Such analyses could help distinguish consistently useful features from those whose apparent importance depends on a particular sample.

### 16.7 Investigate Clinical Applicability

Before any practical medical application could be considered, the models would require independent validation, assessment on representative populations, and evaluation within an appropriate clinical research framework.

Future studies should also investigate how false-positive and false-negative predictions affect the intended use of the system. Machine learning predictions should not be treated as a replacement for professional medical diagnosis.

### 16.8 Summary

Future research should prioritize a larger and more diverse participant sample, external validation, robust group-aware evaluation, improved recognition of healthy controls, and more stable feature interpretation.

These improvements would help determine whether voice-based machine learning models can generalize reliably to new individuals and whether their performance is sufficiently robust for further investigation.