
#  Data Sources

## 1. Primary Data Source

The dataset used in this project was obtained from the UCI Machine Learning Repository:

**Dataset:** Parkinsons  
**Repository:** UCI Machine Learning Repository  
**URL:** https://archive.ics.uci.edu/dataset/174/parkinsons

The dataset contains biomedical voice measurements collected for research on distinguishing people with Parkinson's disease from healthy controls. It is associated with the Parkinson's voice analysis research conducted by Little et al. (2009).

## 2. Data Collection in the Original Study

The original researchers collected voice recordings from participants with Parkinson's disease and healthy individuals. The recordings were processed to extract numerical measurements describing different characteristics of the voice, including fundamental frequency, frequency variation, amplitude variation, noise-related measures, and nonlinear signal characteristics.

These measurements were organized into a structured dataset suitable for statistical analysis and machine learning classification.

In this project, the published dataset was used rather than collecting new voice recordings. The analysis focuses on the numerical features provided in the dataset and the binary target variable indicating participant status.

## 3. Why This Dataset Was Selected

The dataset was selected for the following reasons:

1. **Relevance:** It directly supports the study of machine learning classification using voice measurements.
2. **Public availability:** The dataset is publicly accessible through a recognized research repository.
3. **Structured format:** The data are provided in a tabular format that can be processed using Python and pandas.
4. **Multiple recordings:** Several recordings are available for individual participants, making it possible to investigate how record-based and subject-based evaluation affect model performance.
5. **Comparative analysis:** The dataset supports the comparison of multiple classification algorithms using the same input features and target variable.

## 4.4. Dataset Files

The downloaded dataset directory contains the following files:

- `parkinsons.data`: the main tabular dataset used in the analysis.
- `parkinsons.names`: descriptive information about the dataset and its attributes.
- `telemonitoring`: an additional dataset file supplied with the downloaded collection, not used in the current classification experiments.

The main file was loaded into a pandas DataFrame for data understanding, preprocessing, exploratory analysis, and model development.

## 4.5. Data Source Limitations

The dataset is relatively small and contains repeated recordings from the same participants. Consequently, individual recordings cannot be assumed to represent fully independent observations.

The dataset's published documentation and the locally loaded file must also be checked for consistency in their reported number of instances and participants. The local file used in this project contains 195 rows and 24 columns. Participant counts are examined separately during data understanding and preprocessing.

The dataset is suitable for an exploratory machine learning study, but its size and composition limit the conclusions that can be drawn about performance on a broader population.