# Hyperparameter Tuning Dashboard
**Task 9 — AI/ML Developer · Phase 1 Industry Immersion (PlaceMux / Altrodav Technologies)**

An interactive Streamlit app that walks through the full hyperparameter-tuning workflow —
end to end, live, on real data — and outputs a downloadable report of the best config and
the confirmed improvement.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then in the app:
1. **Sidebar → "Load data & run baseline"** — loads a real sklearn dataset, does a
   stratified train/test split with a fixed seed, and fits a default-hyperparameter
   baseline model.
2. **Sidebar → "Run hyperparameter search"** — runs GridSearchCV or RandomizedSearchCV
   with StratifiedKFold cross-validation on the *training* data only.
3. Walk through the tabs: **Overview → Data & Split → Baseline → Hyperparameter Search
   → Results & Confirmation → Export/Report**.
4. Download the JSON report / Markdown summary from the last tab.

No external data files or internet access are required — datasets are the real,
built-in scikit-learn datasets (Breast Cancer, Wine, Digits), so it's fully demoable
live on real (if small) data, per the Definition of Done.

## How this covers the task brief / marking scheme

| Brief requirement | Where it's implemented |
|---|---|
| Reproducible ML environment with fixed seeds | `RANDOM_SEED = 42` used in the split, `StratifiedKFold`, and every estimator. Shown in the sidebar. |
| Train/validation/test discipline | Test set is split off **once**, before any tuning, and only scored at the end. Optional extra validation carve-out available. |
| Baseline-first mindset | Dedicated **Baseline** tab fits default hyperparameters and scores them on the test set before any tuning happens. |
| Pick hyperparameters that matter most | Each model (Random Forest, Gradient Boosting, SVM, Logistic Regression) ships a curated grid with a written justification of *why* those params matter most — shown in the **Hyperparameter Search** tab. |
| Choose a search strategy and a CV scheme | Toggle between `GridSearchCV` / `RandomizedSearchCV`, configurable `StratifiedKFold` fold count, all shown explicitly. |
| Run the search, scoring by the business metric | `scoring=` metric is selectable (accuracy, weighted F1, precision, recall) and used directly by the search object. |
| Select settings by validated (not training) score | `best_params_` / `best_score_` come from `cv_results_` (validated), never from training accuracy — displayed with the full CV results table. |
| Confirm the gain holds on the held-out test set | **Results & Confirmation** tab compares baseline vs. tuned metrics **on the test set only**, plus a CV-vs-test gap check that flags possible overfitting. |
| Record the best config and the improvement | **Export/Report** tab renders a full JSON report and a Markdown summary, both downloadable, listing best config, CV score, and test-set improvement. |
| Demoable live on real data | Everything runs live in the browser against real scikit-learn datasets — no mock data, no pre-baked results. |

## Pitfalls explicitly avoided (and visibly checked in-app)

- **Tuning on the test set** — the test split is created once, before any search
  object ever sees the data, and is only used for the final `predict()` call.
- **Reporting CV best as final without test confirmation** — the app always shows
  CV score and test score side by side and flags a warning if they diverge by more
  than 5 points.
- **Searching params that don't matter** — each model's grid is a small, curated set
  of the 3–5 hyperparameters with the largest known effect on that model family,
  with the rationale written out in the UI.

## Project structure

```
hp_tuning_dashboard/
├── app.py              # the full Streamlit dashboard
├── requirements.txt    # pinned minimal dependencies
└── README.md            # this file
```

## Notes for presenting / grading

- Try switching between models and search strategies to show the grid, CV results,
  and confirmed test gain update live — this demonstrates the "systematic" and
  "reproducible" nature of the workflow, not a one-off script.
- The downloadable JSON/Markdown report is designed to be the literal deliverable
  named in the brief: *"A tuned model with the best config, CV results and confirmed
  test-set gain over default."*
"# task10-" 
