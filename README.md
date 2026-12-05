# Parkinson’s Voice Classification | Final Submission

**Primary deliverables:** `Coding_process.ipynb` (fully ordered executable analysis), `Final_Research_Report.md` (written report), `Requirements_Checklist.md`, `Oral_Defense_Guide.md`, and the accompanying research chapter documents.

## Run locally

Keep the `parkinsons/` folder beside the notebook. Install the dependencies from `requirements.txt` and run Jupyter **Kernel → Restart & Run All**. The first cell selects `%matplotlib inline` so charts appear below code cells. The recorded outputs can be inspected without rerunning.

## Design

The UCI voice dataset has 195 recordings from 32 people. Identifiers never enter classifiers. A participant-disjoint split provides a fixed final test. Training-participant-only group cross-validation is used for baseline comparison, feature selection (`SelectKBest`), and hyperparameter tuning (`GridSearchCV`). Independent holdout results and one-vote-per-person results are reported separately.

## Important limits

This small cohort, heavily imbalanced by participant, is **not a clinical diagnostic evaluation**. The fixed holdout was examined in earlier project iterations and is *not* a truly untouched external cohort. The project demonstrates a leakage-conscious approach but cannot guarantee generalization. Oral defense must be completed separately.

**Execution audit:** 53 total notebook cells, 38 executable cells, seven displayed PNG charts, and zero execution errors in the verified run.
