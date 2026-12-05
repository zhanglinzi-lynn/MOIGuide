"""Fast, offline regression tests. Run with python -m unittest -v test_moiguide."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from evaluation import forecast_errors, load_dataset, scenario_metrics, visible_edges, window_targets
from features import build_snapshot
from simulation import SimulationConfig, observed_adjacency, run_simulation
from train import run as train_forecaster


DEMO = Path(__file__).resolve().parent / "data" / "demo"


class PlatformDataTests(unittest.TestCase):
    def test_all_platform_files_have_aligned_discussions_authors_and_texts(self):
        for platform in ("weibo", "rednote", "twitter"):
            with self.subTest(platform=platform):
                data = load_dataset(DEMO / f"{platform}.json")
                self.assertEqual(data["platform"], platform)
                events = data["events"]
                ids = {e["id"] for e in events}
                self.assertEqual(len(ids), len(events))
                times = [e["time"] for e in events]
                self.assertEqual(times, sorted(times))
                users = {u["id"] for u in data["users"]}
                threads = {g["id"] for g in data["threads"]}
                self.assertTrue(all(e["user"] in users and e["thread"] in threads for e in events))
                snapshot = build_snapshot(data, max(times) + 1, embedding_dim=data["embedding_dim"])
                self.assertTrue(snapshot.has_readout)
                self.assertEqual(set(snapshot.text_ids), {e["id"] for e in events if e["has_text"]})
                self.assertEqual(snapshot.author_text._nnz(), len(snapshot.text_ids))
                self.assertEqual(snapshot.text_memberships.shape, (len(snapshot.text_ids), len(snapshot.thread_ids)))

    def test_boundary_reply_is_a_target_and_does_not_enter_prefix_features_or_edges(self):
        def event(i, user, thread, time, parent=None, has_text=True):
            return dict(id=i, user=user, thread=thread, time=time, parent=parent,
                        kind="reply" if parent else "post", has_text=has_text,
                        embedding=[1.0, 0.0] if has_text else None)

        events = [
            event("a", "alice", "one", 0),
            event("b", "bob", "one", 1, "a"),
            event("c", "carol", "one", 2, "a"),
            event("d", "dana", "two", 3),
            event("r", "reader", "one", 4, "a", has_text=False),
            event("e", "new_user", "two", 5, "d"),
        ]
        prefix = build_snapshot({"events": events}, 5, embedding_dim=2)
        self.assertNotIn("new_user", prefix.user_ids)
        self.assertEqual(set(prefix.text_ids), {"a", "b", "c", "d"})
        self.assertIn("reader", prefix.user_ids)
        edges = visible_edges(events, 5)
        self.assertCountEqual(edges, [("bob", "alice"), ("carol", "alice"), ("reader", "alice")])
        adjacency = observed_adjacency(prefix.user_ids, edges)
        self.assertEqual(adjacency.sum(), 6)
        # Three supportive messages under one root and one opposing message
        # under the other receive equal discussion weight. Silent shares do not vote.
        labels = {"a": 1, "b": 1, "c": 1, "d": -1, "r": 1, "e": -1}
        self.assertEqual(window_targets(events, labels, 5), {0: 0, 5: -1})


class EvaluationTests(unittest.TestCase):
    def test_forecast_metrics_and_constant_reference(self):
        scores = forecast_errors([1, 0, -1], [.5, -.5, 0])
        self.assertAlmostEqual(scores["MAE"], 2 / 3)
        self.assertAlmostEqual(scores["RAE"], 1.0)
        self.assertEqual(scores["windows"], 3)
        self.assertIsNone(forecast_errors([.5, .5], [.5, 0])["RAE"])
        with self.assertRaises(ValueError):
            forecast_errors([1], [0, 1])

    def test_simulated_metrics_keep_zero_denominators_out_of_the_summary(self):
        # Run 1 starts exactly at the target and neither user's initial
        # opinion differs from its discussion consensus.
        phi = [[1.0, 1.0], [0.0, .5]]
        users = [[[1, 1], [1, 1]], [[-.5, .5], [.25, .75]]]
        scores = scenario_metrics(phi, users)
        self.assertEqual(scores["defined_eta_runs"], 1)
        self.assertAlmostEqual(scores["mean_eta"], .5)
        self.assertEqual(scores["defined_zeta_user_runs"], 2)
        self.assertAlmostEqual(scores["mean_individual_zeta"], .5)
        self.assertIsNone(scenario_metrics(phi[:1], users[:1])["mu"])

    def test_training_evaluates_only_the_last_windows(self):
        args = SimpleNamespace(toy=True, labels=None, epochs=1, hidden=4, layers=1,
                               lr=.01, seed=7, hours=24, user_only=False, save=None)
        with torch.random.fork_rng(devices=[]):
            report = train_forecaster(args)
        # The fixture spans 24 days. The first day has no preceding history.
        self.assertEqual(report["split_windows"], {"train": 13, "validation": 4, "test": 6})
        self.assertEqual([p["target_start"] for p in report["test_predictions"]],
                         [24 * d for d in range(18, 24)])
        self.assertEqual(report["target_source"], "synthetic_fixture")
        predicted = [p["predicted"] for p in report["test_predictions"]]
        observed = [p["observed"] for p in report["test_predictions"]]
        self.assertEqual(report["test"], forecast_errors(observed, predicted))


class SimulationTests(unittest.TestCase):
    def test_three_person_example_and_paired_ablations(self):
        config = SimulationConfig(n_users=3, steps=1, R=1, L=1, theta=.20,
                                  strategy="degree", gamma=.20, delta=.15)
        initial = dict(initial_stances=[.6, .2, .4], stance_source="manuscript example",
                       adjacency=[[0, 1, 1], [1, 0, 0], [1, 0, 0]],
                       memberships=[[1], [1], [1]], openness=[.5, .5, .5])
        full = run_simulation(config, **initial)
        no_bots = run_simulation(replace(config, bot_interaction=False), **initial)
        no_humans = run_simulation(replace(config, human_interaction=False), **initial)
        frozen = run_simulation(replace(config, update_relations=False), **initial)
        np.testing.assert_allclose(full.opinions[-1], [.85, .40, .50])
        np.testing.assert_allclose(no_bots.opinions[-1], [.45, .40, .50])
        np.testing.assert_allclose(no_humans.opinions[-1], [1, .20, .40])
        np.testing.assert_array_equal(full.contacts, no_bots.contacts)
        np.testing.assert_array_equal(full.triggered, [[1, 0, 0]])
        self.assertFalse(no_bots.triggered.any())
        self.assertEqual(full.final_adjacency[0, 1], 1)
        self.assertAlmostEqual(no_bots.final_adjacency[0, 1], 1.2)
        np.testing.assert_array_equal(frozen.initial_adjacency, frozen.final_adjacency)

    def test_ba_ws_exposure_onset_and_seed_repeatability(self):
        for topology in ("BA", "WS"):
            with self.subTest(topology=topology):
                config = SimulationConfig(topology=topology, n_users=10, steps=4,
                                          R=2, L=3, t0=2, seed=7)
                a, b = run_simulation(config), run_simulation(config)
                self.assertEqual(a.metadata["initial_stance_source"], "synthetic_uniform_demo")
                np.testing.assert_array_equal(a.opinions, b.opinions)
                np.testing.assert_array_equal(a.contacts.sum(axis=1), [0, 0, 6, 6])
                self.assertTrue(np.all(a.triggered <= a.contacts))


if __name__ == "__main__":
    unittest.main()
