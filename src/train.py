"""Запуск из папки GitHub: python -m src.train"""
import pandas as pd

from .common import load_split
from .metrics import root_gain
from .stage5 import analyse
from .models import BASE, decision_trees, tune_ensembles, validate
from .evaluation import (compare, draw_tree, evaluate, fit_models,
                         save_for_analysis, save_table)


def main():
    X, X_test, y, y_test = load_split()
    trees = decision_trees()
    ensembles, grid = tune_ensembles(X, y)
    save_table(grid, "validation.csv")
    tables = []
    for group, models in [("trees", trees), ("ensembles", ensembles)]:
        folds, cv = validate(models, X, y)
        save_table(folds, group + "_folds.csv")
        fitted = fit_models(models, X, y)
        if group == "trees":
            draw_tree(fitted[BASE][-1], X.columns, show=False)
            gain = root_gain(fitted["Entropy, 3"][-1])
            print(f"Информационный выигрыш в корне: {gain:.5f} бит")
        else:
            save_for_analysis(fitted, cv)
        test = evaluate(fitted, X, y, X_test, y_test, group, show=False)
        table = compare(cv, test)
        save_table(table, group + ".csv")
        tables.append(table)
    results = pd.concat(tables)
    save_table(results, "comparison.csv")
    print(results.round(4).to_string())
    analyse(show=False)
    print("Таблицы и модель в results/, графики в figures/")


if __name__ == "__main__":
    main()
