"""ЛР № 6. Вариант 8. Загрузка, разведочный анализ и подготовка данных."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import FIGURES, OUT, split_data
from src.download_data import load_data

LABELS = ["Обычные письма", "Спам"]
COLORS = ["#aaaaaa", "#252525"]


def audit(df, notebook=False):
    OUT.mkdir(exist_ok=True)
    print("Размер таблицы", df.shape)
    if notebook:
        from IPython.display import display
        display(df.head())
    else:
        print(df.head().to_string())
    X = df.drop(columns="spam")
    y = df["spam"]
    numeric = X.select_dtypes(include="number").columns
    categorical = X.columns.difference(numeric)
    print("Числовых признаков", len(numeric), "Категориальных", len(categorical))
    check = pd.DataFrame({"Тип": df.dtypes, "Пропуски": df.isna().sum(),
                          "Пропуски, %": 100 * df.isna().mean()})
    if notebook:
        display(check)
    else:
        print(check.to_string())
    check.to_csv(OUT / "columns.csv", encoding="utf-8-sig")
    counts = y.value_counts().sort_index()
    ratio = counts.min() / counts.max()
    summary = pd.Series({
        "Строки": len(df), "Столбцы": df.shape[1], "Признаки": X.shape[1],
        "Столбцы с пропусками": (df.isna().sum() > 0).sum(),
        "Повторные строки": df.duplicated().sum(),
        "Обычные письма": counts[0], "Спам": counts[1],
        "Обычные письма, %": counts[0] / len(y) * 100,
        "Спам, %": counts[1] / len(y) * 100,
        "Меньший класс / больший": ratio, "Больший класс / меньший": 1 / ratio
    })
    if notebook:
        display(summary.round(4).to_frame("Значение"))
    else:
        print(summary.round(4).to_string())
    summary.to_csv(OUT / "summary.csv", header=["Значение"], encoding="utf-8-sig")
    if len(categorical) or X.isna().any().any():
        raise ValueError("Данные изменились. Нужно пересмотреть предобработку.")
    return counts


def save_chart(fig, name, show):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=190, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# %% Этап 1. Распределение классов для всего набора
def plot_classes(counts, show):
    fig, ax = plt.subplots(figsize=(7, 3.1))
    bars = ax.barh(LABELS, counts, color=COLORS, height=0.55)
    ax.invert_yaxis()
    ax.set_xlabel("Количество писем")
    ax.set_xlim(0, 3900)
    for bar, n in zip(bars, counts):
        label = f"{n} ({n / counts.sum():.1%})".replace(".", ",")
        ax.text(n + 50, bar.get_y() + bar.get_height() / 2, label, va="center")
    ax.spines[["top", "right"]].set_visible(False)
    save_chart(fig, "01_classes.png", show)


# %% Сравнение частот по классам на обучающей выборке
def plot_presence(X_train, y_train, show):
    cols = ["char_freq_!", "char_freq_$", "word_freq_free", "word_freq_remove"]
    # Считаем долю писем с ненулевой частотой внутри каждого класса.
    presence = (X_train[cols] > 0).groupby(y_train).mean().T * 100
    presence.columns = LABELS
    presence.index = ["!", "$", "free", "remove"]
    print("Доля писем с признаком внутри класса, %")
    print(presence.round(2).to_string())
    presence.to_csv(OUT / "presence.csv", encoding="utf-8-sig")
    ax = presence.plot.bar(figsize=(8, 3.9), rot=0, width=0.74, color=COLORS)
    ax.set_ylabel("Доля писем в классе, %")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right")
    for group in ax.containers:
        labels = [f"{v:.1f}%".replace(".", ",") for v in group.datavalues]
        ax.bar_label(group, labels=labels, padding=3)
    ax.spines[["top", "right"]].set_visible(False)
    save_chart(ax.figure, "02_presence.png", show)


# %% Распределения и возможные выбросы
def analyse_numbers(X_train, y_train, show):
    stats = X_train.describe().T
    iqr = stats["75%"] - stats["25%"]
    low = stats["25%"] - 1.5 * iqr
    high = stats["75%"] + 1.5 * iqr
    stats["За границами IQR"] = ((X_train < low) | (X_train > high)).sum()
    stats.to_csv(OUT / "statistics.csv", encoding="utf-8-sig")
    col = "capital_run_length_longest"
    x = X_train[col]
    print(x.groupby(y_train).describe().to_string())
    print("Верхняя граница", high[col], "Значений выше неё", (x > high[col]).sum())
    fig, ax = plt.subplots(figsize=(8, 3.4))
    groups = [x[y_train == label] for label in [0, 1]]
    ax.boxplot(groups, orientation="horizontal", widths=0.5,
               medianprops={"color": "black", "linewidth": 2},
               flierprops={"markersize": 3, "alpha": 0.38})
    ax.set_yticks([1, 2], LABELS)
    ax.set_xscale("log")
    ticks = [1, 10, 100, 1000, 10000]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("Длина самой длинной серии заглавных букв, логарифмическая шкала")
    ax.grid(axis="x", alpha=0.25)
    for i, g in enumerate(groups, 1):
        ax.text(g.median(), i + 0.31, f"Медиана {g.median():.0f}", ha="center")
    save_chart(fig, "03_capitals.png", show)


def export_split(X_train, X_test, y_train, y_test):
    OUT.mkdir(exist_ok=True)
    for name, X_part, y_part in [("train", X_train, y_train), ("test", X_test, y_test)]:
        print(name, X_part.shape, y_part.value_counts().sort_index().to_dict())
        X_part.join(y_part).to_csv(OUT / f"{name}.csv", index=False)
    print("Отношение большего класса к меньшему на train",
          round(y_train.value_counts().max() / y_train.value_counts().min(), 3))
    # Сравниваем только признаки. Совпадение не доказывает тождество текстов.
    common = X_test.merge(X_train.drop_duplicates(), how="inner")
    print("Строк теста с совпадением всех признаков в train", len(common))


def main(show=False):
    OUT.mkdir(exist_ok=True)
    df = load_data()
    counts = audit(df)
    X_train, X_test, y_train, y_test = split_data(df)
    plot_classes(counts, show)
    plot_presence(X_train, y_train, show)
    analyse_numbers(X_train, y_train, show)
    export_split(X_train, X_test, y_train, y_test)
    print("Таблицы в results/, графики в figures/")
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = main()
