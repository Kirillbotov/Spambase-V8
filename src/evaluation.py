"""Итоговая оценка на отложенных письмах и сохранение результатов."""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.tree import plot_tree

from .metrics import model_scores
from .common import FIGURES, OUT, make_pipeline
from .models import RF, GB, VOTE, decision_trees

LABELS = ["Обычное", "Спам"]
FILES = dict(zip(decision_trees(), ["gini_3", "gini_full", "entropy_3", "entropy_full"]))
FILES.update({RF: "forest", GB: "boosting", VOTE: "voting"})


def save_table(df, name):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / name, index=df.index.name is not None, encoding="utf-8-sig")


def save_plot(fig, name, show):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def draw_tree(tree, columns, show=True):
    fig, ax = plt.subplots(figsize=(22, 8))
    plot_tree(tree, feature_names=list(columns), class_names=LABELS,
              filled=True, rounded=True, precision=4, fontsize=11, ax=ax)
    save_plot(fig, "04_decision_tree.png", show)


def draw_matrix(matrix, name, show):
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    chart = ConfusionMatrixDisplay(matrix, display_labels=LABELS)
    chart.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d",
               text_kw={"fontsize": 16})
    ax.set(xlabel="Прогноз", ylabel="Фактический класс", title=name)
    save_plot(fig, "cm_" + FILES[name] + ".png", show)


def evaluate(fitted, X_train, y_train, X_test, y_test, group, show=True):
    rows, reports = [], []
    predictions = pd.DataFrame({"spam": y_test})
    for name, pipe in fitted.items():
        prob = pipe.predict_proba(X_test)
        pred = pipe.classes_[prob.argmax(axis=1)]
        predictions[FILES[name] + "_prob"] = prob[:, 1]
        predictions[FILES[name] + "_pred"] = pred
        row = model_scores(name, pipe, X_train, y_train, y_test, prob, pred)
        rows.append(row)
        report = classification_report(y_test, pred, target_names=LABELS, digits=4)
        reports.append(name + "\n" + report)
        print(reports[-1])
        matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
        draw_matrix(matrix, name, show)
    save_table(predictions.reset_index(drop=True), group + "_predictions.csv")
    (OUT / (group + "_reports.txt")).write_text("\n".join(reports), encoding="utf-8")
    return pd.DataFrame(rows).set_index("Model")


def compare(cv, test):
    cols = ["OOB ROC-AUC", "CV ROC-AUC", "Test ROC-AUC", "Test F1", "Test Recall"]
    table = cv.join(test)
    return table[cols + [c for c in table if c not in cols]]


def fit_models(models, X, y):
    return {name: make_pipeline(model).fit(X, y) for name, model in models.items()}


def save_for_analysis(fitted, cv):
    OUT.mkdir(exist_ok=True)
    name = cv.loc[[RF, GB], "CV ROC-AUC"].idxmax()
    joblib.dump(fitted[name], OUT / "best_tree_ensemble.joblib", compress=3)
    print("Для анализа признаков:", name)
