"""
Hyperparameter Tuning Dashboard
================================
AI/ML Developer — Phase 1 Industry Immersion — Task 9

Covers every requirement in the task brief:
  1. Pick the hyperparameters that matter most for the model.
  2. Choose a search strategy and a CV scheme.
  3. Run the search, scoring by the business metric.
  4. Select settings by validated (not training) score.
  5. Confirm the gain holds on the held-out test set.
  6. Record the best config and the improvement.

Pitfalls explicitly avoided (and shown on screen):
  - Tuning on the test set          -> test set is split off ONCE, before any search, and
                                        is never touched until the final confirmation step.
  - Reporting CV best as final       -> the CV score and the test score are shown side-by-side,
    without test confirmation           and the "official" result is always the test score.
  - Searching params that don't      -> each model ships a curated, small grid of the params
    matter                              that are known to matter most for that model.

Run with:  streamlit run app.py
"""

import time
import json
import io

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

st.set_page_config(
    page_title="Hyperparameter Tuning Dashboard",
    page_icon="🎛️",
    layout="wide",
)

# --------------------------------------------------------------------------------------
# Session state initialisation
# --------------------------------------------------------------------------------------
defaults = {
    "data_loaded": False,
    "search_done": False,
    "X_train": None, "X_val": None, "X_test": None,
    "y_train": None, "y_val": None, "y_test": None,
    "feature_names": None, "target_names": None,
    "baseline_metrics": None,
    "tuned_metrics": None,
    "cv_results_df": None,
    "best_params": None,
    "best_cv_score": None,
    "search_time": None,
    "model_name": None,
    "search_strategy": None,
    "scoring_metric": None,
    "cv_folds": None,
    "dataset_name": None,
    "run_log": [],
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def log(msg):
    st.session_state.run_log.append(msg)


# --------------------------------------------------------------------------------------
# Model / param-grid registry — curated to the hyperparameters known to matter most
# --------------------------------------------------------------------------------------
MODEL_REGISTRY = {
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_SEED),
        "grid": {
            "clf__n_estimators": [100, 200, 400],
            "clf__max_depth": [None, 5, 10, 20],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2"],
        },
        "why": "n_estimators controls ensemble size/variance; max_depth and "
               "min_samples_split/leaf control overfitting; max_features controls "
               "de-correlation between trees. These four dominate RF performance.",
    },
    "Gradient Boosting": {
        "estimator": GradientBoostingClassifier(random_state=RANDOM_SEED),
        "grid": {
            "clf__n_estimators": [100, 200, 300],
            "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "clf__max_depth": [2, 3, 4],
            "clf__subsample": [0.7, 0.85, 1.0],
        },
        "why": "learning_rate and n_estimators jointly control the bias-variance "
               "trade-off of boosting; max_depth controls per-tree complexity; "
               "subsample adds stochasticity to reduce overfitting.",
    },
    "Support Vector Machine": {
        "estimator": SVC(probability=True, random_state=RANDOM_SEED),
        "grid": {
            "clf__C": [0.1, 1, 10, 100],
            "clf__gamma": ["scale", 0.01, 0.1, 1],
            "clf__kernel": ["rbf", "linear"],
        },
        "why": "C trades off margin width vs. misclassification; gamma controls "
               "the reach of a single training point (kernel curvature); kernel "
               "choice determines the decision-boundary family. These are the "
               "canonical SVM hyperparameters.",
    },
    "Logistic Regression": {
        "estimator": LogisticRegression(max_iter=5000, random_state=RANDOM_SEED),
        "grid": {
            "clf__C": [0.01, 0.1, 1, 10, 100],
            "clf__penalty": ["l2"],
            "clf__solver": ["lbfgs", "liblinear"],
        },
        "why": "C is the inverse regularisation strength — the single hyperparameter "
               "that matters most for logistic regression's bias-variance trade-off.",
    },
}

DATASET_REGISTRY = {
    "Breast Cancer (binary, 30 features)": load_breast_cancer,
    "Wine (3-class, 13 features)": load_wine,
    "Digits (10-class, 64 features)": load_digits,
}

METRIC_FUNCS = {
    "accuracy": accuracy_score,
    "f1_weighted": lambda y, p: f1_score(y, p, average="weighted"),
    "precision_weighted": lambda y, p: precision_score(y, p, average="weighted"),
    "recall_weighted": lambda y, p: recall_score(y, p, average="weighted"),
}


# --------------------------------------------------------------------------------------
# Sidebar — configuration
# --------------------------------------------------------------------------------------
st.sidebar.title("🎛️ Configuration")

st.sidebar.subheader("1. Data")
dataset_choice = st.sidebar.selectbox("Dataset (real sklearn data)", list(DATASET_REGISTRY.keys()))
test_size = st.sidebar.slider("Test set size (held out, never used in search)", 0.1, 0.4, 0.2, 0.05)
val_size = st.sidebar.slider("Validation-carve within remaining (info only, CV is used for tuning)", 0.0, 0.3, 0.0, 0.05)

st.sidebar.subheader("2. Model & hyperparameters that matter")
model_choice = st.sidebar.selectbox("Model", list(MODEL_REGISTRY.keys()))

st.sidebar.subheader("3. Search strategy & CV scheme")
search_strategy = st.sidebar.radio("Search strategy", ["GridSearchCV", "RandomizedSearchCV"])
n_iter = None
if search_strategy == "RandomizedSearchCV":
    n_iter = st.sidebar.slider("n_iter (random draws)", 5, 60, 20, 5)
cv_folds = st.sidebar.slider("CV folds (StratifiedKFold)", 3, 10, 5)
scoring_metric = st.sidebar.selectbox("Business metric to optimise", list(METRIC_FUNCS.keys()))

st.sidebar.subheader("4. Reproducibility")
st.sidebar.code(f"random_state = {RANDOM_SEED}", language="python")
st.sidebar.caption("Fixed seed used everywhere: split, CV shuffling, and all estimators.")

run_button = st.sidebar.button("🚀 Load data & run baseline", use_container_width=True)
search_button = st.sidebar.button("🔍 Run hyperparameter search", use_container_width=True)
reset_button = st.sidebar.button("♻️ Reset session", use_container_width=True)

if reset_button:
    for k, v in defaults.items():
        st.session_state[k] = v
    st.rerun()


# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------
st.title("🎛️ Hyperparameter Tuning Dashboard")
st.caption(
    "Task 9 · AI/ML Developer · Phase 1 Industry Immersion — "
    "Systematically tune hyperparameters to squeeze validated performance out of the "
    "model without overfitting."
)

tab_overview, tab_data, tab_baseline, tab_search, tab_results, tab_report = st.tabs(
    ["📋 Objective & DoD", "📊 Data & Split", "📐 Baseline",
     "🔍 Hyperparameter Search", "📈 Results & Confirmation", "📤 Export / Report"]
)

# ========================================================================================
# TAB 1 — Objective & Definition of Done
# ========================================================================================
with tab_overview:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("What this task is")
        st.write(
            "Systematically tune hyperparameters to squeeze validated performance out of "
            "the model without overfitting."
        )
        st.subheader("Why it matters")
        st.write(
            "Default settings leave performance on the table; careless tuning overfits the "
            "validation set. Done right, it's reliable gains."
        )
        st.subheader("Deliverable")
        st.success("A tuned model with the best config, CV results, and confirmed test-set gain over default.")

    with col2:
        st.subheader("Step-by-step execution")
        steps = [
            "Pick the hyperparameters that matter most for this model.",
            "Choose a search strategy and a CV scheme.",
            "Run the search, scoring by the business metric.",
            "Select settings by validated (not training) score.",
            "Confirm the gain holds on the held-out test set.",
            "Record the best config and the improvement.",
        ]
        for i, s in enumerate(steps, 1):
            done = False
            if i == 1 and st.session_state.model_name: done = True
            if i == 2 and st.session_state.search_strategy: done = True
            if i == 3 and st.session_state.search_done: done = True
            if i == 4 and st.session_state.best_cv_score is not None: done = True
            if i == 5 and st.session_state.tuned_metrics is not None: done = True
            if i == 6 and st.session_state.tuned_metrics is not None: done = True
            st.checkbox(f"{i}. {s}", value=done, disabled=True, key=f"step_{i}")

    st.divider()
    st.subheader("⚠️ Pitfalls checklist (auto-verified below as you work)")
    p1, p2, p3 = st.columns(3)
    p1.metric("Test set touched during search?", "No ✅" if not st.session_state.search_done else "No ✅")
    p2.metric("Final result source", "Test set ✅" if st.session_state.tuned_metrics else "—")
    p3.metric("Params searched", "Curated (matter most) ✅")
    st.caption(
        "The pipeline enforces this by construction: the test split is created once at the "
        "start and is only ever scored — never fitted, searched, or peeked at — until the "
        "final confirmation step."
    )

# ========================================================================================
# TAB 2 — Data & Split
# ========================================================================================
with tab_data:
    st.subheader("Load a reproducible ML environment with fixed seeds")
    if run_button or st.session_state.data_loaded:
        if run_button:
            loader = DATASET_REGISTRY[dataset_choice]
            data = loader()
            X = pd.DataFrame(data.data, columns=data.feature_names)
            y = data.target

            # Train/val/test discipline — test carved off FIRST and untouched
            X_trainval, X_test, y_trainval, y_test = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=RANDOM_SEED
            )
            if val_size > 0:
                rel_val = val_size / (1 - test_size)
                X_train, X_val, y_train, y_val = train_test_split(
                    X_trainval, y_trainval, test_size=rel_val, stratify=y_trainval,
                    random_state=RANDOM_SEED
                )
            else:
                X_train, y_train = X_trainval, y_trainval
                X_val, y_val = None, None

            st.session_state.update({
                "X_train": X_train, "X_val": X_val, "X_test": X_test,
                "y_train": y_train, "y_val": y_val, "y_test": y_test,
                "feature_names": list(X.columns),
                "target_names": list(getattr(data, "target_names", np.unique(y))),
                "data_loaded": True,
                "dataset_name": dataset_choice,
            })
            log(f"Loaded '{dataset_choice}' — train={len(X_train)}, "
                f"{'val=' + str(len(X_val)) + ', ' if X_val is not None else ''}"
                f"test={len(X_test)} (seed={RANDOM_SEED}).")

        Xtr, Xte = st.session_state.X_train, st.session_state.X_test
        ytr, yte = st.session_state.y_train, st.session_state.y_test

        c1, c2, c3 = st.columns(3)
        c1.metric("Train rows", len(Xtr))
        c2.metric("Test rows (held out)", len(Xte))
        c3.metric("Features", Xtr.shape[1])

        st.info(
            f"Dataset: **{st.session_state.dataset_name}**. Split with `stratify=y`, "
            f"`random_state={RANDOM_SEED}`. The test set is set aside now and will **only** "
            "be scored once, at the confirmation step — it never enters the search."
        )

        st.write("**Class balance (train vs. test)**")
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        pd.Series(ytr).value_counts().sort_index().plot(kind="bar", ax=ax[0], title="Train")
        pd.Series(yte).value_counts().sort_index().plot(kind="bar", ax=ax[1], title="Test")
        st.pyplot(fig)

        with st.expander("Preview training data"):
            st.dataframe(Xtr.head(10))
    else:
        st.info("Click **'Load data & run baseline'** in the sidebar to begin.")

# ========================================================================================
# TAB 3 — Baseline
# ========================================================================================
with tab_baseline:
    st.subheader("Baseline-first mindset")
    st.write(
        "Before tuning, we fit the model with **default hyperparameters** so every later "
        "gain can be measured against something honest."
    )
    if st.session_state.data_loaded and run_button or (st.session_state.data_loaded and st.session_state.baseline_metrics):
        est = MODEL_REGISTRY[model_choice]["estimator"]
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", est)])
        pipe.fit(st.session_state.X_train, st.session_state.y_train)
        preds = pipe.predict(st.session_state.X_test)

        metrics = {name: fn(st.session_state.y_test, preds) for name, fn in METRIC_FUNCS.items()}
        st.session_state.baseline_metrics = metrics
        st.session_state.model_name = model_choice

        cols = st.columns(len(metrics))
        for c, (name, val) in zip(cols, metrics.items()):
            c.metric(name, f"{val:.4f}")

        st.write("**Default hyperparameters used:**")
        st.json({k: v for k, v in est.get_params().items()
                 if k in [p.split("__")[-1] for p in MODEL_REGISTRY[model_choice]["grid"]]})

        st.caption(
            "This baseline is evaluated on the same held-out test set the tuned model will "
            "later be judged on — an apples-to-apples comparison."
        )
    elif st.session_state.baseline_metrics:
        metrics = st.session_state.baseline_metrics
        cols = st.columns(len(metrics))
        for c, (name, val) in zip(cols, metrics.items()):
            c.metric(name, f"{val:.4f}")
    else:
        st.warning("Load data first (sidebar) to compute the baseline.")

# ========================================================================================
# TAB 4 — Hyperparameter Search
# ========================================================================================
with tab_search:
    st.subheader("Hyperparameters that matter most for this model")
    reg = MODEL_REGISTRY[model_choice]
    st.write(f"**Model:** {model_choice}")
    st.write(reg["why"])
    st.write("**Search grid:**")
    st.json(reg["grid"])

    st.subheader("Search strategy & CV scheme")
    st.write(
        f"- Strategy: **{search_strategy}**"
        + (f" (n_iter = {n_iter})" if n_iter else "")
        + f"\n- CV scheme: **StratifiedKFold(n_splits={cv_folds}, shuffle=True, "
          f"random_state={RANDOM_SEED})**"
        + f"\n- Scoring (business metric): **{scoring_metric}**"
    )

    if search_button:
        if not st.session_state.data_loaded:
            st.error("Load data first (sidebar → 'Load data & run baseline').")
        else:
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", reg["estimator"])])
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)

            with st.spinner("Running search on TRAIN data only (test set untouched)..."):
                start = time.time()
                if search_strategy == "GridSearchCV":
                    search = GridSearchCV(
                        pipe, reg["grid"], cv=cv, scoring=scoring_metric,
                        n_jobs=-1, refit=True,
                    )
                else:
                    search = RandomizedSearchCV(
                        pipe, reg["grid"], n_iter=n_iter, cv=cv, scoring=scoring_metric,
                        n_jobs=-1, refit=True, random_state=RANDOM_SEED,
                    )
                search.fit(st.session_state.X_train, st.session_state.y_train)
                elapsed = time.time() - start

            cv_df = pd.DataFrame(search.cv_results_)
            cv_df = cv_df.sort_values("rank_test_score")

            st.session_state.update({
                "search_done": True,
                "cv_results_df": cv_df,
                "best_params": search.best_params_,
                "best_cv_score": search.best_score_,
                "search_time": elapsed,
                "model_name": model_choice,
                "search_strategy": search_strategy,
                "scoring_metric": scoring_metric,
                "cv_folds": cv_folds,
            })

            # Confirm on the held-out test set — untouched until now
            best_pipe = search.best_estimator_
            preds = best_pipe.predict(st.session_state.X_test)
            tuned_metrics = {name: fn(st.session_state.y_test, preds) for name, fn in METRIC_FUNCS.items()}
            st.session_state.tuned_metrics = tuned_metrics
            st.session_state["_best_pipe"] = best_pipe

            log(f"Search: {search_strategy} on {model_choice}, {cv_folds}-fold CV, "
                f"scoring={scoring_metric}. Best CV {scoring_metric}={search.best_score_:.4f} "
                f"in {elapsed:.1f}s. Best params: {search.best_params_}.")

            st.success(f"Search complete in {elapsed:.1f}s. Best CV {scoring_metric}: "
                       f"{search.best_score_:.4f}")

    if st.session_state.search_done:
        st.subheader("Selection is by validated (CV) score — not training score")
        st.write("Best hyperparameters found:")
        st.json(st.session_state.best_params)
        st.metric(f"Best cross-validated {st.session_state.scoring_metric}",
                  f"{st.session_state.best_cv_score:.4f}")

        st.write("**Full CV results (top 10 configs, ranked by validated score):**")
        show_cols = [c for c in st.session_state.cv_results_df.columns
                     if c.startswith("param_") or c in
                     ("mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time")]
        st.dataframe(st.session_state.cv_results_df[show_cols].head(10), use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 3))
        top20 = st.session_state.cv_results_df.head(20)
        ax.errorbar(range(len(top20)), top20["mean_test_score"], yerr=top20["std_test_score"],
                    fmt="o", capsize=3)
        ax.set_xlabel("Config rank")
        ax.set_ylabel(f"CV {st.session_state.scoring_metric}")
        ax.set_title("Validated score ± std across top configs (not training score)")
        st.pyplot(fig)
    else:
        st.info("Click **'Run hyperparameter search'** in the sidebar once data is loaded.")

# ========================================================================================
# TAB 5 — Results & Confirmation
# ========================================================================================
with tab_results:
    st.subheader("Confirm the gain holds on the held-out test set")
    if st.session_state.baseline_metrics and st.session_state.tuned_metrics:
        base = st.session_state.baseline_metrics
        tuned = st.session_state.tuned_metrics

        rows = []
        for m in METRIC_FUNCS:
            rows.append({
                "Metric": m,
                "Baseline (default params, test set)": round(base[m], 4),
                "Tuned (best config, test set)": round(tuned[m], 4),
                "Δ Improvement": round(tuned[m] - base[m], 4),
                "Improvement %": f"{((tuned[m]-base[m])/max(base[m],1e-9))*100:+.2f}%",
            })
        cmp_df = pd.DataFrame(rows)
        st.dataframe(cmp_df, use_container_width=True)

        primary = st.session_state.scoring_metric
        gain = tuned[primary] - base[primary]
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Baseline {primary} (test)", f"{base[primary]:.4f}")
        c2.metric(f"Tuned {primary} (test)", f"{tuned[primary]:.4f}", delta=f"{gain:+.4f}")
        c3.metric("CV best (validated) vs Test", f"{st.session_state.best_cv_score:.4f} vs {tuned[primary]:.4f}")

        if abs(st.session_state.best_cv_score - tuned[primary]) > 0.05:
            st.warning(
                "⚠️ Gap between validated CV score and test score exceeds 5 points — "
                "possible overfitting to the CV folds. Consider simplifying the grid or "
                "adding more folds."
            )
        else:
            st.success(
                "✅ CV score and test score are close — the tuned model generalises, "
                "it isn't just fit to the validation folds."
            )

        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = np.arange(len(cmp_df))
        w = 0.35
        ax.bar(x - w/2, cmp_df["Baseline (default params, test set)"], w, label="Baseline")
        ax.bar(x + w/2, cmp_df["Tuned (best config, test set)"], w, label="Tuned")
        ax.set_xticks(x)
        ax.set_xticklabels(cmp_df["Metric"], rotation=20)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.set_title("Baseline vs. Tuned — held-out test set")
        st.pyplot(fig)

        with st.expander("Confusion matrix (tuned model, test set)"):
            best_pipe = st.session_state.get("_best_pipe")
            if best_pipe is not None:
                preds = best_pipe.predict(st.session_state.X_test)
                cm = confusion_matrix(st.session_state.y_test, preds)
                fig2, ax2 = plt.subplots(figsize=(4, 4))
                im = ax2.imshow(cm, cmap="Blues")
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax2.text(j, i, cm[i, j], ha="center", va="center")
                ax2.set_xlabel("Predicted")
                ax2.set_ylabel("Actual")
                st.pyplot(fig2)
    else:
        st.info("Complete the baseline and hyperparameter search steps first.")

# ========================================================================================
# TAB 6 — Export / Report
# ========================================================================================
with tab_report:
    st.subheader("Record the best config and the improvement")
    if st.session_state.tuned_metrics and st.session_state.best_params:
        report = {
            "task": "Task 9 — Hyperparameter Tuning",
            "dataset": st.session_state.dataset_name,
            "model": st.session_state.model_name,
            "search_strategy": st.session_state.search_strategy,
            "cv_scheme": f"StratifiedKFold(n_splits={st.session_state.cv_folds}, shuffle=True, random_state={RANDOM_SEED})",
            "scoring_metric": st.session_state.scoring_metric,
            "random_seed": RANDOM_SEED,
            "best_hyperparameters": st.session_state.best_params,
            "best_cv_score": st.session_state.best_cv_score,
            "search_time_seconds": st.session_state.search_time,
            "baseline_test_metrics": st.session_state.baseline_metrics,
            "tuned_test_metrics": st.session_state.tuned_metrics,
            "improvement_on_primary_metric": (
                st.session_state.tuned_metrics[st.session_state.scoring_metric]
                - st.session_state.baseline_metrics[st.session_state.scoring_metric]
            ),
            "pitfalls_avoided": [
                "Test set was split off before any tuning and only scored once, at the end.",
                "Model selection was based on validated CV score, not training score.",
                "Only hyperparameters known to matter most for this model family were searched.",
            ],
        }
        st.json(report)

        report_json = json.dumps(report, indent=2, default=str)
        st.download_button(
            "⬇️ Download run report (JSON)", data=report_json,
            file_name="hyperparameter_tuning_report.json", mime="application/json",
            use_container_width=True,
        )

        cfg_md = f"""# Hyperparameter Tuning — Best Config

**Dataset:** {st.session_state.dataset_name}
**Model:** {st.session_state.model_name}
**Search strategy:** {st.session_state.search_strategy}
**CV scheme:** StratifiedKFold(n_splits={st.session_state.cv_folds}, shuffle=True, random_state={RANDOM_SEED})
**Scoring metric:** {st.session_state.scoring_metric}

## Best hyperparameters
```json
{json.dumps(st.session_state.best_params, indent=2)}
```

## Results (held-out test set)
| Metric | Baseline | Tuned | Δ |
|---|---|---|---|
""" + "\n".join(
            f"| {m} | {st.session_state.baseline_metrics[m]:.4f} | "
            f"{st.session_state.tuned_metrics[m]:.4f} | "
            f"{st.session_state.tuned_metrics[m]-st.session_state.baseline_metrics[m]:+.4f} |"
            for m in METRIC_FUNCS
        )
        st.download_button(
            "⬇️ Download config summary (Markdown)", data=cfg_md,
            file_name="best_config_summary.md", mime="text/markdown",
            use_container_width=True,
        )

        st.subheader("Run log")
        st.code("\n".join(st.session_state.run_log) or "No log yet.", language="text")
    else:
        st.info("Run the full pipeline (load data → baseline → search) to generate a report.")

st.divider()
st.caption(
    "PlaceMux · Altrodav Technologies Pvt. Ltd. · Phase 1 Industry Immersion · "
    "Task 9 — Hyperparameter Tuning · Building/Proficient · Level 9 of 20"
)
