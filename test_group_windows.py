import copy
import math
import unittest

from evaluation import forecast_errors
from group_windows import expressed, locate_windows, measure, plan_windows, run, schedule, split_bounds


def event(i, user, thread, t=None):
    return {"id": str(i), "user": user, "thread": thread, "time": float(i if t is None else t),
            "has_text": True, "text": str(i)}


class GroupWindowsTest(unittest.TestCase):
    def test_identical_fractional_targets_have_undefined_rae(self):
        result = forecast_errors([0.1] * 3, [0.2] * 3)
        self.assertIsNone(result["RAE"])
        self.assertAlmostEqual(result["MAE"], 0.1)

    def test_equal_authors_within_equal_discussions(self):
        rows = [event(1, "a", "x"), event(2, "a", "x"), event(3, "b", "x"), event(4, "c", "y")]
        labels = {"1": 1, "2": 1, "3": -1, "4": -1}
        w = measure(rows, labels, 1, 5, 4)
        self.assertEqual((w.n_authors, w.n_threads, w.target), (3, 2, -0.5))
        self.assertIsNone(measure(rows[:3], labels, 1, 4, 3).target)
        self.assertIsNone(measure(rows, labels, 1, 5, 4, dedup={k: "same" for k in labels}).target)

    def test_count_windows_previsible_and_ties_intact(self):
        times = [0, 1, 1, 1, 3, 4, 4, 7, 8, 9]
        spans = list(schedule(times, 0, 10, "expressions", 2))
        for a, b, _ in spans:
            self.assertGreaterEqual(sum(a <= t < b for t in times), 2)
            self.assertTrue(b == math.nextafter(max(t for t in times if a <= t < b), math.inf))
        self.assertEqual(spans[0][0], math.nextafter(1.0, math.inf))
        changed = list(schedule(times[:4] + [5, 6, 6, 7, 8, 9], 0, 10, "expressions", 2))
        self.assertEqual((spans[0][0],spans[0][2]), (changed[0][0],changed[0][2]))
        self.assertTrue(all(prev[1] <= cur[0] for prev,cur in zip(spans, spans[1:])))

    def test_heldout_labels_do_not_select_schedule_or_training(self):
        events = [event(i, str(i % 4), str(i % 2)) for i in range(130)]
        data = {"events": events}
        labels = {e["id"]: (int(e["id"]) % 3) - 1 for e in events}
        split, audit = plan_windows(data, labels)
        cut = audit["time_boundaries_h"][-1]
        dev_labels = {e["id"]: labels[e["id"]] for e in events if e["time"] < cut}
        other, alt = plan_windows(data, dev_labels)
        self.assertTrue(audit["selection_supported"])
        self.assertGreater(len(split["test"]), 1)
        self.assertEqual(audit["development_comparison"], alt["development_comparison"])
        self.assertEqual(audit["selected"], alt["selected"])
        for name in ("train", "validation"):
            self.assertEqual(split[name], other[name])
        self.assertFalse(other["test"])
        for a, b in zip(("train", "validation"), ("validation", "test")):
            self.assertLessEqual(split[a][-1].end, split[b][0].start)
        windows = {w.start: w for w in split["train"]}
        assigned = locate_windows(events, windows)
        self.assertTrue(all(windows[assigned[e["id"]]].start <= e["time"] < windows[assigned[e["id"]]].end
                            for e in events if e["id"] in assigned))

    def test_all_scheduled_forecasts_invariant_to_absent_test_labels(self):
        import torch
        from measurement_sensitivity import rescore
        from train import synthetic_series
        torch.set_num_threads(1)
        data, labels = synthetic_series()
        raw = copy.deepcopy(data)
        for e in raw["events"]:
            if e["has_text"]:
                e["text"] = e["id"]
        cutoff = split_bounds(expressed(data), max(e["time"] for e in data["events"]))[2]
        dev = {e["id"]: labels[e["id"]] for e in data["events"] if e["id"] in labels and e["time"] < cutoff}
        observed = run(data, raw, labels, epochs=1)
        blind = run(data, raw, dev, epochs=1)
        self.assertEqual(observed["status"], "evaluated")
        self.assertEqual(blind["status"], "insufficient_group_windows")
        self.assertEqual(observed["scheduled_test_origins"], blind["scheduled_test_origins"])
        self.assertEqual(observed["scheduled_forecasts"], blind["scheduled_forecasts"])
        held = observed["window_protocol"]["heldout_membership"]
        reviews = {e["id"]: -labels[e["id"]] if e["id"] in labels else None for e in held}
        remeasurement = rescore(observed, reviews)
        self.assertEqual(remeasurement["common_eligible"], len(observed["split"]["test"]))
        for p, q in zip(observed["rows"]["full"]["predictions"], remeasurement["rows"]["full"]["predictions"]):
            self.assertEqual(p["predicted"], q["predicted"])
            self.assertEqual(p["observed"], -q["observed"])
        del reviews[held[0]["id"]]
        with self.assertRaises(ValueError):
            rescore(observed, reviews)
        for name, row in observed["rows"].items():
            if name.endswith("_confirmed"):
                continue
            self.assertEqual(row["windows"], len(observed["split"]["test"]))
            self.assertEqual(blind["rows"][name]["windows"], 0)


if __name__ == "__main__":
    unittest.main()
