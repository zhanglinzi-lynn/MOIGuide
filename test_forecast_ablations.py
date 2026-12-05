"""Regression coverage for the fixed-text next-window observation protocol."""
import unittest

import numpy as np
import torch

from forecast_ablations import _advance, _interactions, _origin, fit_moi_rows
from simulation import SimulationConfig
from train import synthetic_series


class ForecastAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data, cls.stances = synthetic_series()
        cls.train = [24.0 * day for day in range(1, 14)]
        cls.valid = [24.0 * day for day in range(14, 18)]
        cls.test = [432.0, 456.0]
        cls.contact = {"event_id": "s17_1", "bot": "u2", "recipient": "u3",
                       "thread": "g1", "time": 410.0, "known_at": 421.0, "stance": 1.0}

    def test_confirmed_contacts_change_individual_updates_and_not_fixed_text_predictions(self):
        labels = {e["id"]: self.stances[e["id"]] for e in self.data["events"]
                  if e["time"] < self.test[0]}
        forecasts, diagnostic = fit_moi_rows(
            self.data, labels, self.train, self.valid, self.test, hours=24, epochs=1,
            seed=4, dim=8, encode=None, stances=self.stances, contacts=[self.contact], lrs=[0.01])
        for key in ("no_human", "no_bot", "fixed_network"):
            self.assertEqual(forecasts["full"], forecasts[key])
        self.assertNotEqual(forecasts["full"], forecasts["user_only"])
        first, second = diagnostic["test_origin_audits"]
        self.assertEqual(first["threshold_triggers"], 1)
        self.assertGreater(first["HH_absolute_increment"], 0.0)
        self.assertGreater(first["HB_absolute_increment"], 0.0)
        self.assertEqual(first["variants"]["fixed_network"]["strengthened_user_pairs"], 0)
        self.assertGreater(first["variants"]["full"]["strengthened_user_pairs"], 0)
        self.assertEqual(second["confirmed_contacts_used"], 0)

    def test_unconfirmed_contacts_and_future_texts_do_not_enter_user_state(self):
        start = self.test[0]
        origin = _origin(self.data, start, 8, None)
        settings = SimulationConfig(n_users=len(origin.snapshot.user_ids))
        def step(stances, contacts):
            return _interactions(origin, self.data["events"], stances, contacts, 24, 4, settings)
        reference = step(self.stances, [])
        earlier = {e["id"]: self.stances[e["id"]] for e in self.data["events"] if e["time"] < start}
        unknown = dict(self.contact, known_at=start)
        late = dict(self.contact, time=start)
        actual = step(earlier, [unknown, late])
        np.testing.assert_array_equal(actual.opinions, reference.opinions)
        np.testing.assert_array_equal(actual.human_increment, reference.human_increment)
        self.assertEqual(actual.diagnostics["confirmed_contacts_used"], 0)
        with_contact = step(earlier, [self.contact])
        for variant, retained in (("no_human", with_contact.bot_increment),
                                  ("no_bot", with_contact.human_increment)):
            after, _, _ = _advance(origin, with_contact, variant, settings)
            np.testing.assert_allclose(after, with_contact.opinions + retained)


if __name__ == "__main__":
    unittest.main()
