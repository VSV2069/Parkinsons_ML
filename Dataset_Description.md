
# 5. Dataset Description

## 5.1. Dataset Overview

The Parkinson's dataset used in this project contains 195 voice recordings and 24 original columns. Each row represents a voice recording, while the columns describe the recording identifier, numerical voice measurements, and the participant's health status.

The dataset includes recordings from individuals with Parkinson's disease and healthy controls. Since some participants contributed multiple recordings, the rows are not fully independent observations.

## 5.2. Dataset Structure

The original dataset contains the following types of columns:

- **Recording identifier:** `name`
- **Numerical voice features:** 22 measurements describing different characteristics of the voice
- **Target variable:** `status`

The `name` column identifies individual recordings. It is useful for identifying participants and grouping their recordings, but it is not used as a predictive feature in the classification models.

The `status` column is the target variable. A value of `1` indicates Parkinson's disease, while a value of `0` indicates a healthy control.

## 5.3. Voice Features

The numerical features can be organized into several broad categories:

1. **Fundamental frequency:** `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, and `MDVP:Flo(Hz)`. These represent measures related to the fundamental frequency of the voice.

2. **Frequency variation (jitter):** `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`, `MDVP:PPQ`, and `Jitter:DDP`. These describe different forms of variation in vocal frequency.

3. **Amplitude variation (shimmer):** `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, and `Shimmer:DDA`. These measure different aspects of variation in voice amplitude.

4. **Noise-related measurements:** `NHR` and `HNR`. These represent measures related to noise and harmonic structure in the voice signal.

5. **Nonlinear and complexity-related measurements:** `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, and `PPE`. These describe additional signal characteristics that may capture patterns not represented by basic frequency and amplitude measurements.

These groups provide a useful overview of the dataset. The features are numerical measurements, and their exact definitions follow the original dataset documentation.

## 5.4. Data Types and Quality

The initial data inspection using pandas showed that the dataset contains:

- 195 rows and 24 columns
- One string column (`name`)
- 22 numerical feature columns stored as `float64`
- One integer target column (`status`)
- No missing values in the original columns
- No exact duplicate rows
- No infinite values in the numerical columns

The target variable contains only the two expected values, `0` and `1`.

## 5.5. Target Class Distribution

The dataset contains 147 recordings associated with Parkinson's disease and 48 recordings from healthy controls.

This corresponds to approximately 75.38% Parkinson's recordings and 24.62% healthy recordings. Therefore, the dataset is imbalanced toward the Parkinson's class.

This imbalance is important when evaluating model performance. A classifier can achieve relatively high accuracy by predicting the majority class frequently, even if it performs poorly on healthy controls. For this reason, the project also uses balanced accuracy, precision, recall, F1-score, and confusion matrices.

## 5.6. Participant-Level Structure

The recording identifiers were used to extract participant IDs. The dataset contains 32 unique participants: 24 associated with Parkinson's disease and 8 healthy controls.

Each participant has multiple recordings, with six or seven recordings per participant in this dataset. All recordings belonging to a given participant have the same target label.

This structure is central to the research question. Randomly splitting individual recordings can place recordings from the same participant in both training and testing sets. Subject-based splitting avoids this overlap and provides a more appropriate evaluation of generalization to unseen participants.