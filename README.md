<div align="center">

<img src="assets/banner.svg" alt="Parkinson's Voice Classification" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![Dataset](https://img.shields.io/badge/data-UCI%20Parkinsons-6b7280)
![Status](https://img.shields.io/badge/status-final%20submission-3fa66b)

**Can a short voice recording tell Parkinson's disease apart from a healthy voice — for a person the model has never heard?**

[Overview](#-overview) · [Pipeline](#-pipeline) · [Data](#-the-data) · [EDA](#-exploratory-data-analysis) · [Models](#-model-comparison) · [Selection](#-best-model-selection) · [Results](#-results-on-unseen-people) · [Interpretation](#-interpretation) · [Run it](#-run-it-yourself) · [Docs](#-project-documents)

</div>

---

## 📌 Overview

This is **Part II (Machine Learning Modelling and Evaluation)** of a two-part course project. It follows [Part I — Air Quality EDA](https://github.com/VSV2069/Part1_AirQuality_EDA).

The UCI Parkinsons dataset has **195 voice recordings from only 32 people**, and each person contributes about six recordings. A random train/test split would let the model "recognise the speaker" instead of the disease. So every evaluation in this project is **participant-aware**: no person ever appears on both sides of a split.

<table>
<tr>
<td align="center"><h2>195</h2>recordings</td>
<td align="center"><h2>32</h2>people<br/><sub>24 Parkinson's · 8 healthy</sub></td>
<td align="center"><h2>22</h2>acoustic features</td>
<td align="center"><h2>7 + 1</h2>models<br/><sub>+ Dummy baseline</sub></td>
<td align="center"><h2>72</h2>notebook cells<br/><sub>0 execution errors</sub></td>
</tr>
</table>

> [!IMPORTANT]
> **Headline result.** There is a real signal in the voice (participant-level ROC-AUC 0.64–0.79 in nested CV), but on **new people** balanced accuracy is only **0.54–0.75**. With just 8 healthy people, several of whom sound like patients, this is **not a clinical diagnostic tool**. The project's main contribution is an *honest* evaluation that shows how optimistic ordinary cross-validation can be.

---

## 🧭 Pipeline

```mermaid
flowchart TD
    A[("🎙️ UCI Parkinsons<br/>195 recordings · 32 people")] --> B["🧹 Data understanding<br/>& quality checks"]
    B --> C["📊 EDA<br/>distributions · boxplots<br/>correlations · pairplot"]
    C --> D{"✂️ Participant-disjoint split"}
    D -->|25 people| E["🏋️ Training people"]
    D -->|7 people| F["🔒 Held-out test people<br/>touched once"]
    E --> G["⚙️ 7 models + Dummy<br/>grouped CV baseline"]
    G --> H["🎛️ Tuning<br/>SelectKBest k + regularisation<br/>inside each fold"]
    H --> I["🏆 Selection on NESTED CV<br/>5 criteria"]
    I --> J["✅ Logistic Regression"]
    J --> F
    F --> K["📈 Recording & participant<br/>metrics · ROC"]
    E -.-> L["🔁 Nested CV over all 32 people<br/>+ bootstrap 95 % CI"]
    J --> M["🔍 Interpretation<br/>permutation importance<br/>coefficients · error analysis"]

    style F fill:#fde2e2,stroke:#e04f4f
    style J fill:#dff3e6,stroke:#3fa66b
    style D fill:#fff4dd,stroke:#f2a03d
```

**Leakage guards used throughout**

| Risk | Guard |
|---|---|
| Same speaker in train and test | `StratifiedGroupKFold` / group splits by participant ID (`S01`, `S02`, …) |
| Scaling or feature selection seeing validation data | `StandardScaler` and `SelectKBest` live **inside** the `Pipeline`, refit per fold |
| Picking the model that got lucky in CV | Final selection uses **nested** CV inside the training people |
| Recording ID leaking identity | `name` column never enters any model |
| Majority class looking good | Balanced accuracy, macro-F1, ROC-AUC, specificity + class weights |

---

## 🗂️ The data

<img src="assets/01_class_balance.png" align="right" width="42%" alt="Class balance"/>

**Source:** [UCI Machine Learning Repository — Parkinsons](https://archive.ics.uci.edu/dataset/174/parkinsons) (Little et al., 2007), stored in `parkinsons/parkinsons.data`.

| Group | Features |
|---|---|
| **Pitch** | `MDVP:Fo(Hz)`, `Fhi(Hz)`, `Flo(Hz)` |
| **Jitter** (pitch instability) | `Jitter(%)`, `Jitter(Abs)`, `RAP`, `PPQ`, `DDP` |
| **Shimmer** (loudness instability) | `Shimmer`, `Shimmer(dB)`, `APQ3`, `APQ5`, `APQ`, `DDA` |
| **Noise** | `NHR`, `HNR` |
| **Nonlinear dynamics** | `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE` |
| **Target** | `status` — 1 = Parkinson's, 0 = healthy |

**Imbalance:** 147 Parkinson's vs 48 healthy recordings (75 / 25 %). At the level that matters — people — it is **24 vs 8**.

<br clear="right"/>

---

## 📊 Exploratory data analysis

<table>
<tr>
<td width="50%"><img src="assets/03_boxplots_by_class.png" alt="Boxplots by class"/><br/><sub><b>Feature by class.</b> Parkinson's voices have lower pitch, more jitter and shimmer, and less harmonic signal (HNR).</sub></td>
<td width="50%"><img src="assets/04_correlation_heatmap.png" alt="Correlation heatmap"/><br/><sub><b>Correlation heatmap.</b> Jitter and shimmer families are almost duplicates (ρ ≈ 0.9+) — a strong reason to select features inside the folds.</sub></td>
</tr>
</table>

<details>
<summary><b>🔎 More EDA — distributions and pairplot</b></summary>
<br/>
<table>
<tr>
<td width="35%"><img src="assets/02_feature_distributions.png" alt="Feature distributions"/></td>
<td width="65%"><img src="assets/05_pairplot.png" alt="Pairplot"/><br/><sub>Classes overlap heavily in any two dimensions — no single feature separates them.</sub></td>
</tr>
</table>
</details>

---

## ⚙️ Model comparison

Seven algorithms with different inductive biases, plus a **Dummy** majority-class baseline, are evaluated with participant-grouped CV on the training people, then tuned (number of features `k` + regularisation).

| Model | Why it is included | Tuned val. balanced acc. | Val. ROC-AUC | Overfit gap | Best params |
|---|---|:---:|:---:|:---:|---|
| Dummy | floor to beat | 0.500 | 0.500 | 0.00 | – |
| **Logistic Regression** | linear, interpretable, regularised | 0.864 | 0.900 | **0.08** | `C=1, k=8` |
| Decision Tree | non-linear rules | 0.811 | 0.824 | 0.15 | `depth=5, leaf=5, k=15` |
| Random Forest | bagged trees, robust | 0.822 | 0.909 | 0.16 | `leaf=3, k=8` |
| k-Nearest Neighbors | instance-based | 0.880 | 0.907 | 0.09 | `k_nn=3, k=8` |
| SVM (RBF) | margin-based, non-linear | **0.882** | 0.880 | 0.08 | `C=1, γ=scale, k=8` |
| Gaussian Naive Bayes | probabilistic, tiny-data friendly | 0.791 | **0.939** | 0.09 | `k=8` |
| Gradient Boosting | boosted shallow trees | 0.846 | 0.878 | 0.15 | `depth=2, lr=0.1, k=8` |

<p align="center"><img src="assets/07_tuned_model_comparison.png" width="95%" alt="Tuned model comparison"/></p>

<details>
<summary><b>📉 Regularisation: validation curve for Logistic Regression</b></summary>
<br/>
<p align="center"><img src="assets/06_regularisation_curve.png" width="70%" alt="Validation curve"/></p>
Weak regularisation (large C) pushes training accuracy towards 1.0 while performance on unseen people falls — classic overfitting. C ≈ 1 is the sweet spot.
</details>

---

## 🏆 Best model selection

On ordinary (plain) CV, **SVM** looks best (0.882). But the same CV scores were used to *choose* hyper-parameters, so they are optimistic. Re-measuring every tuned model with **nested CV** inside the training people tells a different story:

<p align="center"><img src="assets/08_plain_vs_nested_cv.png" width="85%" alt="Plain vs nested CV"/></p>

| Model | Plain CV | Nested CV | Optimism |
|---|:---:|:---:|:---:|
| SVM (RBF) | 0.882 | 0.723 | **−0.160** |
| k-Nearest Neighbors | 0.880 | 0.761 | −0.119 |
| **Logistic Regression** | 0.864 | **0.825** | **−0.039** |

The winner is chosen by **five criteria**, all on nested scores — balanced accuracy, ROC-AUC, macro-F1, stability across folds and overfit gap:

| Model | Balanced acc. | ROC-AUC | Macro-F1 | Stability | Overfit gap | **Mean rank** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 **Logistic Regression** | 1 | 4 | 1 | 5 | 1 | **2.4** |
| 🥈 Gaussian Naive Bayes | 2 | 1 | 3 | 7 | 3 | 3.2 |
| 🥉 Gradient Boosting | 3 | 3 | 4 | 2 | 6 | 3.6 |
| Random Forest | 5 | 2 | 5 | 1 | 7 | 4.0 |
| k-Nearest Neighbors | 4 | 5 | 2 | 6 | 4 | 4.2 |
| SVM (RBF) | 6 | 6 | 6 | 4 | 2 | 4.8 |
| Decision Tree | 7 | 7 | 7 | 3 | 5 | 5.8 |

<sub>Rank 1 = best on that criterion. All criteria measured with nested CV inside the training people.</sub>

> ✅ **Selected: Logistic Regression** — best nested balanced accuracy (0.825), smallest overfit gap, recognises 5 of 6 healthy training people, and is the simplest model to explain.

---

## 📈 Results on unseen people

<p align="center"><img src="assets/00_evaluation_funnel.png" width="85%" alt="Evaluation funnel"/></p>

### Final test — 7 held-out people (43 recordings)

<table>
<tr>
<td width="55%"><img src="assets/12_holdout_confusion_roc.png" alt="Holdout confusion matrix and ROC"/></td>
<td>

| Metric | LogReg | Dummy |
|---|:---:|:---:|
| Balanced accuracy | 0.464 | 0.500 |
| ROC-AUC | 0.570 | 0.500 |
| Sensitivity | 0.677 | 1.000 |
| Specificity | 0.250 | 0.000 |
| Macro-F1 | 0.464 | 0.419 |

</td>
</tr>
</table>

Per person, the model gets **3 of 5 patients** right, but **both healthy test people (S13, S49) are predicted as Parkinson's** — and in nested CV they are misclassified by 6 of 7 models. The test set is simply very hard.

### Generalisation check — nested CV over all 32 people

<table>
<tr>
<td width="50%"><img src="assets/00_nested_auc_ci.png" alt="Nested CV ROC-AUC with CI"/></td>
<td width="50%"><img src="assets/13_nested_cv_generalisation.png" alt="Nested CV balanced accuracy"/></td>
</tr>
</table>

| Model | Participant bal. acc. (95 % CI) | Participant ROC-AUC (95 % CI) | Sensitivity | Specificity |
|---|:---:|:---:|:---:|:---:|
| Gaussian Naive Bayes | 0.75 (0.55–0.92) | 0.79 (0.57–0.97) | 0.75 | 0.75 |
| Gradient Boosting | 0.65 (0.47–0.84) | 0.64 (0.34–0.90) | 0.92 | 0.38 |
| **Logistic Regression** | 0.63 (0.42–0.82) | 0.76 (0.54–0.94) | 0.75 | 0.50 |
| Random Forest | 0.63 (0.44–0.82) | 0.79 (0.61–0.94) | 0.88 | 0.38 |
| Dummy | 0.50 | 0.50 | 1.00 | 0.00 |

<details>
<summary><b>🧩 The "hard participants" — misclassified by most models</b></summary>
<br/>

| Person | True status | Models wrong (of 7) | In final test |
|---|---|:---:|:---:|
| S25 | Parkinson's | 7 | ✔ |
| S43 | healthy | 7 | |
| S50 | healthy | 7 | |
| S08 | Parkinson's | 6 | |
| S49 | healthy | 6 | ✔ |
| S13 | healthy | 6 | ✔ |
| S07 | healthy | 5 | |
| S32 | Parkinson's | 5 | |

5 of the 8 healthy people "sound like patients" to most models — the main reason specificity is low.
</details>

---

## 🔍 Interpretation

<table>
<tr>
<td width="50%"><img src="assets/10_permutation_importance.png" alt="Permutation importance"/><br/><sub><b>Out-of-fold permutation importance.</b> Shuffling <code>spread2</code>, pitch <code>Fo</code>, <code>spread1</code> or <code>PPE</code> hurts performance on unseen people the most.</sub></td>
<td width="50%"><img src="assets/11_lr_coefficients.png" alt="Logistic Regression coefficients"/><br/><sub><b>Model coefficients.</b> Amplitude perturbation (<code>APQ</code>), frequency-variation measures (<code>spread2</code>, <code>PPE</code>) and <code>RPDE</code> push towards Parkinson's; a higher average pitch pushes towards healthy.</sub></td>
</tr>
</table>

<details>
<summary><b>🧮 Error analysis on training people (out-of-fold)</b></summary>
<br/>
<p align="center"><img src="assets/09_oof_confusion_matrix.png" width="45%" alt="OOF confusion matrix"/></p>
</details>

**In plain words:** a voice with more irregular pitch variation and less stable loudness is more likely to come from a person with Parkinson's. That agrees with the clinical literature on dysphonia — but the evidence here comes from 32 people and must not be over-read.

---

## 🚀 Run it yourself

```bash
git clone https://github.com/VSV2069/Parkinsons_ML.git
cd Parkinsons_ML
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab Coding_process.ipynb
```

Then **Kernel → Restart & Run All**. The full run takes **about 2–3 minutes** (nested CV in §14 is the slowest step). The saved outputs can be read without rerunning. Keep the `parkinsons/` folder next to the notebook.

<details>
<summary><b>📁 Repository structure</b></summary>

```text
Parkinsons_ML/
├── Coding_process.ipynb          ← main, fully executed analysis (72 cells)
├── Final_Research_Report.md      ← full written report
├── requirements.txt
├── parkinsons/                   ← UCI dataset (+ telemonitoring files, not used)
├── results/                      ← every table the notebook produces, as CSV
│   ├── baseline_cv.csv
│   ├── tuned_model_comparison.csv
│   ├── nested_selection_training_people.csv
│   ├── model_selection_ranks.csv
│   ├── holdout_recording_metrics.csv
│   ├── participant_predictions.csv
│   ├── nested_cv_all_participants.csv
│   ├── oof_permutation_importance.csv
│   ├── logistic_regression_coefficients.csv
│   └── hard_participants.csv  …
├── assets/                       ← figures used in this README
└── *.md                          ← one document per report chapter (see below)
```
</details>

---

## 📚 Project documents

| Background | Data | Modelling | Results |
|---|---|---|---|
| [Introduction](Introduction.md) | [Data Sources](Data_Sources.md) | [ML Methodology](ML_Methodology.md) | [Model Interpretation](Model_Interpretation.md) |
| [Problem Statement](Problem_Statement.md) | [Dataset Description](Dataset_Description.md) | [Model Development](Model_Development.md) | [Reproducibility and Results](Reproducibility_and_Results.md) |
| [Objectives](Objectives.md) | [Data Preprocessing](Data_Preprocessing.md) | [Model Evaluation](Model_Evaluation.md) | [Limitations](Limitations.md) |
| [References](References.md) | [Exploratory Data Analysis](Exploratory_Data_Analysis_EDA.md) | [Model Comparison](Model_Comparison.md) | [Conclusions](Conclusions.md) |
|  |  | [Best Model Selection](Best_Model_Selection.md) | [Future Work](Future_Work.md) |

📄 **[Final Research Report](Final_Research_Report.md)** · ✅ **[Requirements Checklist](Requirements_Checklist.md)** · 🎤 **[Oral Defense Guide](Oral_Defense_Guide.md)**

---

## ⚠️ Limitations

- **Tiny, imbalanced cohort** — 32 people, only 8 healthy; confidence intervals are wide.
- **The fixed holdout was examined in earlier iterations**, so it is not perfectly untouched.
- **One dataset, one recording protocol** (sustained vowel). No external validation.
- **Not a diagnostic evaluation.** Results must not be used for medical decisions.

## 🔭 Future work

- A **larger, more diverse dataset** with many more healthy controls.
- **External validation** on an independent dataset (different equipment and recording procedures).
- **Repeated group-aware CV**, reporting mean ± std and class-specific metrics.
- Better recognition of healthy people: class weighting, resampling and **decision-threshold adjustment**.
- A simple user interface: record a voice → extract the same acoustic features → run the trained pipeline.

---

<div align="center">

**Data:** Little, M. A. et al. (2007). *Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection.* UCI Machine Learning Repository.

Made by [**VSV2069**](https://github.com/VSV2069) · Part II of the ML course project · Part I: [Air Quality EDA](https://github.com/VSV2069/Part1_AirQuality_EDA)

</div>
