import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix

from src.common import load_split, OUT
from src.models import BASE, RF, GB, VOTE, decision_trees, validate
from src.metrics import root_gain


class TestModels(unittest.TestCase):
    def test_tree_settings(self):
        trees = decision_trees()
        self.assertEqual(len(trees), 4)
        self.assertEqual(trees[BASE].max_depth, 3)
        for tree in trees.values():
            if tree.max_depth is None:
                self.assertEqual(tree.min_samples_leaf, 10)

    def test_five_folds(self):
        X, _, y, _ = load_split()
        folds, cv = validate({BASE: decision_trees()[BASE]}, X, y)
        self.assertEqual(len(folds), 5)
        for metric in ["ROC-AUC", "F1", "Recall"]:
            self.assertAlmostEqual(folds[metric].mean(), cv.loc[BASE, "CV " + metric])

    @unittest.skipUnless((OUT / "comparison.csv").exists(), "Сначала выполните этапы 3 и 4")
    def test_predictions(self):
        _, _, _, y = load_split()
        table = pd.read_csv(OUT / "comparison.csv", index_col="Model")
        pred = pd.read_csv(OUT / "ensembles_predictions.csv")
        np.testing.assert_array_equal(pred.spam, y)
        np.testing.assert_allclose(pred.voting_prob, (pred.forest_prob + pred.boosting_prob) / 2)
        for name, key in [(RF, "forest"), (GB, "boosting"), (VOTE, "voting")]:
            p, label = pred[key + "_prob"], pred[key + "_pred"]
            np.testing.assert_array_equal(label, (p > 0.5).astype(int))
            self.assertAlmostEqual(roc_auc_score(y, p), table.loc[name, "Test ROC-AUC"])
            self.assertAlmostEqual(f1_score(y, label), table.loc[name, "Test F1"])
            np.testing.assert_array_equal(confusion_matrix(y, label).ravel(),
                                          table.loc[name, ["TN", "FP", "FN", "TP"]])

    def test_information_gain(self):
        tree = decision_trees()["Entropy, 3"]
        tree.fit([[0], [0], [1], [1]], [0, 0, 1, 1])
        self.assertAlmostEqual(root_gain(tree), 1.0)

    @unittest.skipUnless((OUT / "shap_spam.csv").exists(), "Сначала выполните этап 5")
    def test_explanation(self):
        _, test, _, _ = load_split()
        shap_values = pd.read_csv(OUT / "shap_spam.csv")
        stats = pd.read_csv(OUT / "importance.csv", index_col=0)
        pred = pd.read_csv(OUT / "ensembles_predictions.csv")
        self.assertEqual(shap_values.shape, test.shape)
        self.assertTrue(shap_values.columns.equals(test.columns))
        self.assertAlmostEqual(stats["importance"].sum(), 1)
        baseline = pred["forest_prob"] - shap_values.sum(axis=1)
        np.testing.assert_allclose(baseline, baseline.mean(), atol=1e-6, rtol=0)
