import unittest
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from src.common import split_data, make_pipeline


class TestPreparation(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"value": range(100), "spam": [0, 0, 0, 1, 1] * 20})
        self.train, self.test, self.y_train, self.y_test = split_data(self.df)

    def test_sizes_and_target(self):
        self.assertEqual((self.train.shape, self.test.shape), ((80, 1), (20, 1)))
        self.assertNotIn("spam", self.train.columns)
        self.assertNotIn("spam", self.test.columns)

    def test_disjoint_indices(self):
        self.assertFalse(set(self.train.index) & set(self.test.index))
        self.assertTrue(self.train.index.equals(self.y_train.index))
        self.assertTrue(self.test.index.equals(self.y_test.index))

    def test_stratification(self):
        self.assertEqual((self.y_train.sum(), self.y_test.sum()), (32, 8))

    def test_repeatable(self):
        train, test, _, _ = split_data(self.df)
        pd.testing.assert_frame_equal(train, self.train)
        pd.testing.assert_frame_equal(test, self.test)

    def test_pipeline(self):
        tree = DecisionTreeClassifier(random_state=42)
        pipe = make_pipeline(tree)
        self.assertEqual(pipe.named_steps["preprocess"], "passthrough")
        self.assertIs(pipe.named_steps["model"], tree)


if __name__ == "__main__":
    unittest.main()
