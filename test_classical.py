import itertools
import unittest

import numpy as np

from classical_baselines import (
    CLASSICAL_GRIDS, _activity_driven, _biased_assimilation, _three_body, predict_classical,
)


class ClassicalBaselinesTests(unittest.TestCase):
    def test_bias_uses_weighted_contacts_and_self_weight(self):
        x = np.array([.5, -.5, .1])
        links = [(0, 1), (0, 1), (0, 0)]
        np.testing.assert_allclose(_biased_assimilation(x, links, bias=0), [-1/6, 1/6, .1])
        # p=.75, s=.5, d=2, w_ii=1 in the first row.
        expected = 2 * (0.75 + 0.75 * 0.5) / (1 + 0.75 * 0.5 + 0.25 * 1.5) - 1
        self.assertAlmostEqual(_biased_assimilation(x, links)[0], expected)

    def test_activity_uses_union_of_direct_and_reciprocal_contacts(self):
        x = np.array([.5, -.2, .8])
        counts = np.array([1, 2, 4])
        # m=1, beta=0, n=3 gives equal choice probabilities conditional on activity.
        expected = x.copy()
        for i, xi in enumerate(x):
            signal = 0.0
            for j, xj in enumerate(x):
                if j != i:
                    p = counts[j] / 8
                    q = .5 * counts[i] / 8
                    signal += (p + q - p * q) * np.tanh(xj)
            expected[i] += .25 * (-xi + signal)
        np.testing.assert_allclose(_activity_driven(x, counts, homophily=0), expected)

    def test_three_body_matches_direct_tensor_on_overlapping_discussions(self):
        x = np.array([1., .1, -.5, -.5, 0.6, 0.])
        groups = [{0, 1, 2, 3}, {0, 1, 2, 4}, {5}, {2, 3}]
        raw = np.zeros(len(x))
        mass = np.zeros(len(x))
        for group in groups:
            for i, j, k in itertools.permutations(group, 3):
                s = np.exp(-1.3 * abs(x[j] - x[k]))
                raw[i] += s * (x[j] + x[k] - 2*x[i])
                mass[i] += 2*s
        np.testing.assert_allclose(_three_body(x, groups, -1.3, .75), x + .75 * raw / mass.max())

    def test_next_window_is_not_visible_and_readout_is_discussion_balanced(self):
        def post(i, actor, thread, time, kind="post"):
            return {"id": i, "user": actor, "thread": thread, "time": time,
                    "kind": kind, "has_text": kind != "repost", "parent": None}
        past = [post("1", "u", "A", 1), post("2", "u", "A", 2),
                post("3", "v", "B", 3), post("4", "v", "B", 4, "repost")]
        labels = {"1": 1., "2": 1., "3": -.5}
        self.assertAlmostEqual(predict_classical("three_body", past, 5, labels), .25)
        future = [post("5", "new", "C", 5), post("6", "u", "A", 6)]
        for name, grid in CLASSICAL_GRIDS.items():
            first = predict_classical(name, past, 5, labels, params=grid[0])
            second = predict_classical(name, future + past, 5, {**labels, "5": 3., "6": -1}, params=grid[0])
            self.assertAlmostEqual(first, second)
            self.assertTrue(-1 <= first <= 1)

    def test_unscored_authors_use_only_the_visible_prior(self):
        past = [dict(id="1", user="a", thread="t", time=0, kind="post", has_text=True),
                dict(id="2", user="b", thread="t", time=1, kind="reply", parent="1", has_text=True)]
        self.assertAlmostEqual(predict_classical("three_body", past, 2, {"1": .75}), .75)
        with self.assertRaisesRegex(ValueError, "No scored historical"):
            predict_classical("three_body", past, 1, {"2": .7})


if __name__ == "__main__":
    unittest.main()
