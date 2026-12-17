
## 6. Data Preprocessing

Data preprocessing was performed to check data quality, identify potential issues, and prepare the dataset for machine learning.

### 6.1 Data Cleaning

The dataset was checked for missing values, duplicate records, invalid target values, and infinite numerical values. No missing values, exact duplicate rows, or infinite numerical values were found. The `status` target variable contained only the valid classes 0 and 1.

Potential outliers were identified using the Interquartile Range (IQR) method. Some voice features, including NHR and MDVP:PPQ, contained observations outside the IQR-based limits. However, these observations were not automatically removed because statistical outliers are not necessarily data errors. In voice measurements, unusual values may represent meaningful differences between individuals.

Therefore, no rows or feature values were removed or modified during cleaning.

### 6.2 Target and Feature Separation

The target variable was defined as `status`, where 1 represents Parkinson's disease and 0 represents a healthy control.

The `name` column was excluded from the model inputs because it identifies individual recordings rather than providing a voice measurement. Participant identifiers were extracted separately from the recording names and preserved for group-based data splitting.

The final feature matrix contained 22 numerical voice features, while the target vector contained the corresponding binary class labels. Participant identifiers were retained only for evaluation and were not used as predictive features.

### 6.3 Feature Scaling

The numerical features have different measurement scales. For example, fundamental frequency is measured in Hertz, whereas jitter and shimmer features use other numerical scales.

Standardization was therefore used for the scale-sensitive models: Logistic Regression, SVM, k-Nearest Neighbors and Gaussian Naive Bayes. Decision Tree, Random Forest and Gradient Boosting were trained without scaling, because tree-based models split on thresholds and do not require standardized inputs.

To prevent data leakage, the scaler was fitted only on the training data within a machine learning pipeline. The same fitted transformation was then applied to the corresponding validation or test data.

### 6.4 Data Leakage Prevention

Each participant has multiple voice recordings. If recordings were randomly divided into training and testing sets, recordings from the same participant could appear in both sets. This could allow a model to benefit from participant-specific patterns and produce overly optimistic performance estimates.

To investigate this risk, two evaluation strategies were considered:

- **Record-random splitting (historical exploratory approach, removed from final notebook):** individual recordings can be divided between training and testing sets, but participant overlap would invalidate an unseen-person claim. The same participant could appear in both sets.
- **Subject-based splitting:** all recordings from a participant were assigned to the same set, preventing participant overlap between training and testing data.

Participant identifiers were used only to control the splitting process. They were excluded from the model's feature matrix.

### 6.5 Preprocessing Summary

The final modeling dataset consisted of 195 recordings and 22 numerical input features. The binary target variable was stored separately, and participant identifiers were preserved for group-aware evaluation.

No observations were removed during cleaning. Feature scaling was applied only where appropriate and was fitted within the training pipeline. Both record-based and subject-based evaluation were used to examine how the choice of splitting strategy affects model generalization.