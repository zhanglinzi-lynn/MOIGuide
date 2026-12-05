"""Regression tests for the article's individual-to-topic neural baseline adapters."""
import tempfile
import unittest
from pathlib import Path

import torch

from neural_baselines import UniGO, _prefix, fit_neural_baseline
from train import synthetic_series


class NeuralBaselineTests(unittest.TestCase):
    def test_history_bins_and_text_then_thread_weighting(self):
        def post(key, time, user, thread, has_text=True):
            return dict(id=key, time=time, user=user, thread=thread, has_text=has_text)
        events = [post("a", 1, "p", "x"), post("b", 2, "p", "x"), post("c", 2, "q", "x"),
                  post("d", 3, "q", "y"), post("e", 3, "r", "y", False),
                  post("future", 4, "new", "z")]
        states = dict(a=1, b=-1, c=-1, d=1, future=1)
        graph = _prefix(events, states, 4, 1, lookback=3)
        self.assertEqual(graph.users, ("p", "q", "r"))
        torch.testing.assert_close(graph.weights, torch.tensor([1 / 3, 2 / 3, 0]))
        # p has one positive expression in the first history bin; q/r
        # inherit its contemporaneous population mean, not a future value.
        torch.testing.assert_close(graph.trajectory[:, 0], torch.ones(3))
        torch.testing.assert_close(graph.trajectory[:, -1], torch.full((3,), 0.5))

    def test_models_ignore_all_test_labels_even_on_later_prediction_origins(self):
        torch.set_num_threads(1)
        data, labels = synthetic_series()
        train, valid = [24, 48], [72, 96]
        estimates = {e["id"]: e["embedding"][2] - e["embedding"][0] for e in data["events"]}
        changed = {e["id"]: (-labels[e["id"]] if e["time"] >= 120 else labels[e["id"]])
                   for e in data["events"]}
        for name in ("sinn", "unigo"):
            with self.subTest(name=name):
                kwargs = dict(hours=24, epochs=1, seed=15, stances=estimates)
                model = fit_neural_baseline(name, data, labels, train, valid, **kwargs)
                altered = fit_neural_baseline(name, data, changed, train, valid, **kwargs)
                self.assertEqual(model.predict(168), altered.predict(168))
                self.assertTrue(-1 <= model.predict(168) <= 1)

    def test_topic_supervision_handles_completely_new_speakers(self):
        events = [dict(id=str(i), time=24*i+1, user=f"u{i}", thread=f"g{i}",
                       has_text=True, parent=None, kind="post") for i in range(4)]
        labels = {"1": -1, "2": 1, "3": 0}
        estimates = {e["id"]: 0.0 for e in events}
        model = fit_neural_baseline("unigo", {"events": events}, labels, [24], [48],
                                    hours=24, epochs=1, stances=estimates)
        self.assertEqual(model.metadata["training_windows"], 1)
        self.assertEqual(model.metadata["returning_user_window_targets"], 0)
        self.assertTrue(-1 <= model.predict(72) <= 1)

    def test_multi_horizon_transfer_reads_first_step_and_all_required_tensors(self):
        data, _ = synthetic_series()
        graph = _prefix(data["events"], {}, 24, 24)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tensors.pt"
            model = UniGO(horizon=90).eval()
            reference = model(graph)[0].detach()
            torch.save({"state_dict": {"model." + k: v for k, v in model.state_dict().items()}}, path)
            actual = UniGO.from_checkpoint(path).eval()(graph)[0].detach()
            torch.testing.assert_close(actual, reference)
            torch.save({"state_dict": {}}, path)
            with self.assertRaisesRegex(ValueError, "misses"):
                UniGO.from_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
