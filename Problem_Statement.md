# 2. Problem Statement

Machine learning models can achieve high classification performance when evaluated on voice recordings from a dataset. However, this performance may not accurately represent how well the models generalize to individuals whose recordings were not used during training.

The Parkinson's dataset contains multiple voice recordings from the same participants. If recordings are randomly divided into training and testing sets, recordings from one participant may appear in both sets. Since recordings from the same person can share individual voice characteristics, this evaluation strategy may produce overly optimistic performance estimates.

A more reliable approach for evaluating generalization to unseen individuals is to separate the data by participant. Under this strategy, all recordings belonging to a particular participant are assigned exclusively to either the training set or the testing set.

The main problem addressed in this project is determining how the choice of data-splitting strategy affects the measured performance of machine learning models for Parkinson's disease classification using voice features.

The study also investigates whether models can distinguish between recordings associated with Parkinson's disease and those from healthy controls when evaluated on participants they have never encountered during training.