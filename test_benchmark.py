"""Regression checks for the rolling forecast protocol."""
import unittest

from benchmark import paired_metrics, split_windows
from stance_estimator import fit_text_stances
from train import synthetic_series


class ProtocolTest(unittest.TestCase):
    def test_complete_windows_and_exclusive_boundaries(self):
        data, labels = synthetic_series()
        targets, train, valid, test = split_windows(data["events"], labels, 24)
        self.assertEqual(train[0], 24)
        self.assertLessEqual(train[-1] + 24, valid[0])
        self.assertLessEqual(valid[-1] + 24, test[0])
        self.assertNotIn(23 * 24, test)
        self.assertIn(23 * 24, targets)
        self.assertIn(23 * 24, split_windows(data["events"], labels, 24, 24*24)[-1])

    def test_heldout_labels_do_not_affect_stance_estimates(self):
        data, labels = synthetic_series()
        cutoff = 144
        changed = {e["id"]: (labels[e["id"]] if e["time"] < cutoff else -labels[e["id"]])
                   for e in data["events"]}
        self.assertEqual(fit_text_stances(data, labels, cutoff, dim=8),
                         fit_text_stances(data, changed, cutoff, dim=8))

    def test_empty_or_constant_reference(self):
        self.assertIsNone(paired_metrics([], [], {})["MAE"])
        constant = paired_metrics([0, 6], [0.5, -0.5], {0: 0, 6: 0})
        self.assertEqual(constant["MAE"], 0.5)
        self.assertIsNone(constant["RAE"])


if __name__ == "__main__":
    unittest.main()
