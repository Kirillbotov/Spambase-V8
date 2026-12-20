"""Общие функции подготовки данных для этапов 0–2 и обучения моделей."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from .download_data import WORK, load_data

OUT = WORK / "results"
FIGURES = WORK / "figures"


def split_data(df):
    X = df.drop(columns="spam")
    y = df["spam"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def make_pipeline(model):
    # Все признаки числовые. Деревьям не требуется изменение масштаба.
    return Pipeline([("preprocess", "passthrough"), ("model", model)])


def load_split():
    """Вернуть X_train, X_test, y_train, y_test без повторного разбиения файлов."""
    train_path, test_path = OUT / "train.csv", OUT / "test.csv"
    if not (train_path.exists() and test_path.exists()):
        return split_data(load_data())
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    y_train, y_test = train.pop("spam"), test.pop("spam")
    if (train.shape != (3680, 57) or test.shape != (921, 57)
            or not train.columns.equals(test.columns)):
        raise ValueError("Повторите подготовку выборок для варианта 8.")
    return train, test, y_train, y_test
