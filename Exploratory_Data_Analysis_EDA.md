
## 7. Exploratory Data Analysis (EDA)

Exploratory Data Analysis (EDA) was conducted to understand the distribution of the voice features, examine differences between the two target classes, and identify relationships among numerical variables.

### 7.1 Target Variable Distribution

The target variable `status` contains two classes: 0 represents healthy controls and 1 represents individuals with Parkinson's disease.

The dataset contains 147 recordings from individuals with Parkinson's disease (75.38%) and 48 recordings from healthy controls (24.62%). This indicates a class imbalance, with Parkinson's recordings representing the majority of observations.

This imbalance is important when interpreting model performance. Accuracy alone may be misleading, so balanced accuracy and class-specific precision, recall, and F1-score are also considered during evaluation.

### 7.2 Distribution of Numerical Features

The distributions of numerical voice features were examined using descriptive statistics and visualizations, such as histograms and box plots.

The features represent different characteristics of voice production, including fundamental frequency, jitter, shimmer, noise-related measurements, and nonlinear measures.

Some features have different numerical scales and may contain skewed distributions or extreme observations. These patterns support the use of appropriate preprocessing and careful interpretation of statistical outliers.

### 7.3 Comparison Between Target Classes

Voice features were compared between healthy controls and individuals with Parkinson's disease using grouped visualizations and descriptive statistics.

The comparison helps identify features whose distributions differ between the two classes. Such differences may indicate that some voice measurements contain useful information for classification.

However, overlapping distributions are also important. A feature that differs between groups does not necessarily classify every individual correctly, and observed associations do not establish causation.

### 7.4 Relationships and Correlations Between Features

Relationships among numerical features were examined using correlation analysis and a correlation heatmap.

Some voice measurements may be strongly correlated because they describe related aspects of voice production. For example, several jitter features measure variations in fundamental frequency, while multiple shimmer features describe variations in amplitude.

Correlated features may provide overlapping information. This can affect the interpretation of Logistic Regression coefficients and should be considered when explaining the contribution of individual variables.

Correlation does not imply causation, and correlation values alone do not establish which features are most useful for predicting Parkinson's disease.

### 7.5 Key EDA Observations

The exploratory analysis highlighted three important characteristics of the dataset:

1. The target classes are imbalanced, with approximately 75% of recordings belonging to the Parkinson's disease class.
2. Voice features have different distributions and measurement scales, and some contain statistical outliers that should not automatically be treated as errors.
3. Relationships among voice features may indicate overlapping information, making individual feature interpretation more difficult.

These observations informed the preprocessing and evaluation strategy. In particular, class imbalance motivated the use of balanced accuracy and class-specific metrics, while repeated recordings from the same individuals motivated subject-based evaluation.

EDA provides an initial understanding of the dataset, but the predictive usefulness of the features must be assessed through model evaluation on appropriately separated data.