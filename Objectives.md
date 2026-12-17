# 3. Objectives

The main objective of this project is to evaluate machine learning models for Parkinson's disease classification using voice measurements, with particular emphasis on their ability to generalize to previously unseen participants.

The specific objectives are:

1. **Understand the dataset:** Examine its structure, features, target variable, data types, class distribution, and data quality.

2. **Prepare the data:** Identify missing values, duplicates, invalid entries, and potential outliers, and prepare the features for machine learning.

3. **Explore the data:** Analyze the distributions and relationships of voice measurements and investigate differences between the Parkinson's and healthy control groups.

4. **Develop classification models:** Train, tune and compare Logistic Regression, Decision Tree, Random Forest, k-Nearest Neighbors, SVM, Gaussian Naive Bayes and Gradient Boosting, using a Dummy Classifier as a baseline.

5. **Avoid identity leakage:** Use participant-disjoint train/test separation and group-aware training cross-validation; explain why record-random splitting would be misleading.

6. **Assess generalization:** Apply stratified group cross-validation to evaluate model performance across different participant groups while preventing the same participant from appearing in both training and validation sets within a fold.

7. **Evaluate model performance:** Compare accuracy, balanced accuracy, precision, recall, and F1-score, paying particular attention to the classification of healthy controls.

8. **Interpret the results:** Use training-only permutation importance for the tuned selected model, analyze class-wise failures and limitations, and suggest directions for future research.