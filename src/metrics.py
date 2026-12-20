"""Метрики классификации и информационный выигрыш."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from .models import RF


def root_gain(tree):
    """Снижение неоднородности в корне. Для entropy это IG в битах."""
    nodes = tree.tree_
    left, right = nodes.children_left[0], nodes.children_right[0]
    if left == -1:
        return 0.0
    size = nodes.weighted_n_node_samples
    impurity = nodes.impurity
    after = (size[left] * impurity[left] + size[right] * impurity[right]) / size[0]
    return impurity[0] - after


def model_scores(name, pipe, X_train, y_train, y_test, prob, pred):
    model = pipe.named_steps["model"]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    recall = recall_score(y_test, pred)
    specificity = tn / (tn + fp)
    oob = np.nan
    if name == RF:
        oob = roc_auc_score(y_train, model.oob_decision_function_[:, 1])
    row = {
        "Model": name, "OOB ROC-AUC": oob,
        "Test ROC-AUC": roc_auc_score(y_test, prob[:, 1]),
        "Test F1": f1_score(y_test, pred), "Test Recall": recall,
        "Test Accuracy": accuracy_score(y_test, pred),
        "Test Precision": precision_score(y_test, pred),
        "G-mean": np.sqrt(recall * specificity),
        "Train F1": f1_score(y_train, pipe.predict(X_train)),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp
    }
    if hasattr(model, "get_depth"):
        row.update(Depth=model.get_depth(), Leaves=model.get_n_leaves())
    return row
