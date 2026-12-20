"""Spambase, UCI ID 94. Вариант 8."""
import argparse
from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo
from ucimlrepo.fetch import DatasetNotFoundError

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT
DATA = WORK / "data/spambase.csv"
URL = "https://archive.ics.uci.edu/static/public/94/data.csv"


def load_data():
    if DATA.exists():
        df = pd.read_csv(DATA)
    else:
        try:
            df = fetch_ucirepo(id=94).data.original.copy()
        except (OSError, DatasetNotFoundError):
            df = pd.read_csv(URL)
    df = df.rename(columns={"Class": "spam"})
    if df.shape != (4601, 58) or "spam" not in df or set(df["spam"].unique()) != {0, 1}:
        raise ValueError("Нужен исходный набор Spambase, UCI ID 94.")
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        df.rename(columns={"spam": "Class"}).to_csv(DATA, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка Spambase из UCI")
    parser.add_argument("--variant", choices=["V8", "8"], default="V8")
    parser.parse_args()
    print("Spambase", load_data().shape, DATA.relative_to(ROOT))
