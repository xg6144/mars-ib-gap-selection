"""Small, offline checks of the benchmark's scoring and fold definitions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import score
import review_diagnostics as diagnostics


class DecisionTests(unittest.TestCase):
    def test_prediction_ties_split_credit_and_average_loss(self):
        hit, loss, winners, chosen = score.picked_score(np.array([1., 3., 2.]), np.array([4., 4., 1.]))
        self.assertEqual((hit, loss), (.5, 1.))
        np.testing.assert_array_equal(winners, [False, True, False])
        np.testing.assert_array_equal(chosen, [True, True, False])
        self.assertEqual(score.overlap(winners, chosen), "partial")

    def test_either_observed_maximum_counts(self):
        for choice in ([2., 0., 1.], [0., 1., 2.]):
            hit, loss, _, _ = score.picked_score(np.array([1., .5, 1.]), np.array(choice))
            self.assertEqual((hit, loss), (1., 0.))

    def test_small_and_large_misses_differ(self):
        gaps = np.array([1.040, .002, 1.042])
        for choice, expected in (([2, 0, 1], .002), ([0, 2, 1], 1.040)):
            hit, loss, observed, chosen = score.picked_score(gaps, np.array(choice))
            self.assertEqual(hit, 0.)
            self.assertAlmostEqual(loss, expected)
            self.assertEqual(score.overlap(observed, chosen), "disjoint")

    def test_template_resampling(self):
        # The array indexes templates after averaging the two distractor conditions.
        mean, low, high = score.estimate([0., .5, 1.], np.array([[0, 0, 0], [2, 2, 2]]))
        self.assertEqual(mean, .5)
        self.assertAlmostEqual(low, .025)
        self.assertAlmostEqual(high, .975)

    def test_held_out_template_labels_cannot_change_its_predictions(self):
        x = np.array([[1., 0.], [3., 1.], [2., 1.], [1., 0.], [0., 3.], [1., 2.]])
        y = np.arange(6, dtype=float)
        templates = np.repeat([1, 2, 3], 2)
        held = templates == 2
        original = diagnostics.ridge_folds(x, y, templates, [1., 1.])
        y[held] += 100
        changed = diagnostics.ridge_folds(x, y, templates, [1., 1.])
        np.testing.assert_array_equal(original[held], changed[held])
        self.assertFalse(np.allclose(original[~held], changed[~held]))


if __name__ == "__main__":
    unittest.main()
