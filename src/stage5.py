"""Этап 5. Важность признаков Random Forest и ошибки Soft Voting."""
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import FIGURES, OUT, load_split


def save(name, show):
    plt.savefig(FIGURES / name, dpi=240, bbox_inches="tight", pad_inches=0.12)
    if show:
        plt.show()
    plt.close()


def plot_importance(stats, show):
    top = stats["importance"].head(15)[::-1] * 100
    fig, ax = plt.subplots(figsize=(10, 5.9))
    bars = ax.barh(top.index, top, color="#246391", height=0.71)
    labels = [f"{value:.2f} %".replace(".", ",") for value in top]
    ax.bar_label(bars, labels=labels, padding=4, fontsize=11)
    ax.tick_params(labelsize=12)
    ax.set_xlim(0, top.max() * 1.18)
    ax.set_xlabel("Относительная важность признака, %", fontsize=12)
    ax.spines[["right", "top"]].set_visible(False)
    save("06_importance.png", show)


def plot_shap(sv, test, show):
    shap.summary_plot(sv, test, rng=42, max_display=15, show=False, plot_size=(10, 6.6),
                      color_bar_label="Значение признака")
    plt.gca().set_xlabel("Вклад SHAP в вероятность спама")
    scale = plt.gcf().axes[-1]
    scale.set_yticks(scale.get_yticks(), ["Низкое", "Высокое"])
    save("07_shap.png", show)


def analyse(show=False):
    model_path = OUT / "best_tree_ensemble.joblib"
    pred_path = OUT / "ensembles_predictions.csv"
    if not model_path.exists() or not pred_path.exists():
        raise FileNotFoundError("Сначала выполните этапы 3 и 4 командой python -m src.train")

    train, test, _, y = load_split()
    pred = pd.read_csv(pred_path)
    np.testing.assert_array_equal(y, pred["spam"])
    forest = joblib.load(model_path).named_steps["model"]
    np.testing.assert_array_equal(forest.feature_names_in_, test.columns)
    FIGURES.mkdir(exist_ok=True)

    # В последней оси SHAP класс 1 соответствует спаму.
    explainer = shap.TreeExplainer(forest)
    sv = explainer.shap_values(test)[:, :, 1]
    probability = explainer.expected_value[1] + sv.sum(axis=1)
    np.testing.assert_allclose(probability, pred["forest_prob"], atol=1e-6, rtol=0)

    contributions = pd.DataFrame(sv, columns=test.columns, index=test.index)
    stats = pd.DataFrame({
        "importance": forest.feature_importances_,
        "mean_abs_SHAP": np.abs(sv).mean(axis=0)
    }, index=test.columns)
    # Сравниваем наличие и отсутствие только там, где есть обе группы.
    for j, column in enumerate(test):
        present = test[column].to_numpy() > 0
        if present.any() and (~present).any():
            stats.loc[column, "SHAP_present"] = sv[present, j].mean()
            stats.loc[column, "SHAP_absent"] = sv[~present, j].mean()
    stats = stats.sort_values("importance", ascending=False)
    stats.to_csv(OUT / "importance.csv", encoding="utf-8-sig")
    contributions.to_csv(OUT / "shap_spam.csv", index=False)
    print(stats.head(15).round(5).to_string(na_rep="-"))
    plot_importance(stats, show)
    plot_shap(sv, test, show)

    matrix = confusion_matrix(y, pred["voting_pred"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    chart = ConfusionMatrixDisplay(matrix, display_labels=["Обычное", "Спам"])
    chart.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d", text_kw={"fontsize": 18})
    ax.set_xlabel("Прогноз Soft Voting")
    ax.set_ylabel("Фактический класс")
    save("08_voting.png", show)

    seen = pd.MultiIndex.from_frame(test).isin(pd.MultiIndex.from_frame(train))
    errors = y.to_numpy() != pred["voting_pred"].to_numpy()
    for label, mask in [("Есть совпадение", seen), ("Нет совпадения", ~seen)]:
        print(f"{label}: писем {mask.sum()}, ошибок {errors[mask].sum()} "
              f"({errors[mask].mean():.2%})")
    return stats


if __name__ == "__main__":
    analyse()
