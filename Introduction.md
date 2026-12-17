# 1. Introduction

Parkinson's disease is a progressive neurological disorder that affects movement and can influence speech production. Changes in voice characteristics, including variations in frequency, amplitude, and vocal stability, can be studied using signal-processing techniques and machine learning.

Machine learning provides methods for identifying patterns in voice measurements and using these patterns to classify recordings. However, achieving high classification accuracy on a dataset does not necessarily mean that a model will perform equally well on people whose recordings were not included during training.

This project investigates the classification of Parkinson's disease using voice measurements from the Parkinson's dataset available through the UCI Machine Learning Repository. Several machine learning models are compared, including Logistic Regression, Decision Tree, Random Forest, k-Nearest Neighbors, Support Vector Machine (SVM), Gaussian Naive Bayes and Gradient Boosting, alongside a simple baseline classifier.

A central focus of this study is preventing identity leakage. Randomly splitting recordings could place the same participant in both training and test sets. The final notebook therefore uses participant-disjoint holdout separation and group-aware cross-validation inside training. Earlier record-random exploratory comparisons were removed from the final execution workflow.

The purpose of this research is to evaluate classical models under a participant-aware protocol and identify limitations of voice-based classification on a relatively small dataset.