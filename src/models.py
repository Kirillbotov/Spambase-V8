"""Деревья и ансамбли для классификации писем Spambase."""
from itertools import product

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

from .common import make_pipeline

SEED = 42
RF = "Random Forest"
GB = "Gradient Boosting"
VOTE = "Soft Voting"
BASE = "Gini, 3"
METRICS = ["roc_auc", "f1", "recall"]


def decision_trees():
    trees = {}
    for criterion in ["gini", "entropy"]:
        for depth, leaf in [(3, 1), (None, 10)]:
            name = criterion.title() + (", 3" if depth else ", без лимита")
            trees[name] = DecisionTreeClassifier(
                criterion=criterion, max_depth=depth, min_samples_leaf=leaf,
                random_state=SEED)
    return trees


def tune_ensembles(X, y):
    """Сравниваем параметры на одной и той же отложенной части train."""
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    rows = []
    best = {}
    for name in [RF, GB]:
        best_auc = -1
        values = ["sqrt", "log2"] if name == RF else [0.05, 0.1]
        for n, value in product([50, 100, 200], values):
            if name == RF:
                model = RandomForestClassifier(
                    n_estimators=n, max_features=value, random_state=SEED)
            else:
                model = GradientBoostingClassifier(
                    n_estimators=n, learning_rate=value, max_depth=3, random_state=SEED)
            pipe = make_pipeline(model).fit(X_fit, y_fit)
            auc = roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1])
            rows.append([name, n, value, auc])
            if auc > best_auc:
                best_auc = auc
                best[name] = clone(model)
    table = pd.DataFrame(rows, columns=["Model", "n_estimators", "Parameter", "Val ROC-AUC"])
    best[RF].set_params(oob_score=True)
    best[VOTE] = VotingClassifier(
        estimators=[("rf", best[RF]), ("gb", best[GB])], voting="soft")
    return best, table


def validate(models, X, y):
    """Каждый фолд содержит обе категории писем в исходной пропорции."""
    records = []
    for name, model in models.items():
        scores = cross_validate(make_pipeline(model), X, y, cv=5,
                                scoring=METRICS, error_score="raise")
        for i in range(5):
            records.append([name, i + 1] + [scores["test_" + m][i] for m in METRICS])
    folds = pd.DataFrame(records, columns=["Model", "Fold", "ROC-AUC", "F1", "Recall"])
    values = folds.groupby("Model", sort=False)[["ROC-AUC", "F1", "Recall"]]
    summary = values.mean().add_prefix("CV ").join(values.std().add_prefix("SD "))
    return folds, summary
