import unittest
from drift import DriftWindow, examples, population_stability_index, report


class DriftTests(unittest.TestCase):
    def test_fixed_windows_and_reset(self):
        baseline, shifted = examples()
        window = DriftWindow(42)
        window.observe(baseline[:-1])
        self.assertEqual((window.completed, window.pending), (0, 199))
        window.observe(baseline[-1:] + shifted[:7])
        self.assertEqual((window.completed, window.pending), (1, 7))
        self.assertEqual(window.latest, [0.0, 0.0, 0.0])
        window.observe(shifted[7:])
        self.assertEqual((window.completed, window.pending), (2, 0))
        self.assertGreater(window.latest[0], .25)
        self.assertEqual(window.latest[1:], [0.0, 0.0])
        self.assertEqual(sum(map(sum, window.counts)), 0)
        window.observe(baseline)
        self.assertEqual(window.latest, [0.0, 0.0, 0.0])

    def test_identical(self):
        baseline, _ = examples()
        self.assertEqual(report(baseline, baseline)["drifted"], [])

    def test_shifted(self):
        baseline, changed = examples()
        result = report(baseline, changed)
        self.assertEqual(result["drifted"], ["normalized_amount"])
        self.assertFalse(result["automatic_retraining"])

    def test_reject_invalid(self):
        for values in ([.5] * 19, [float("nan")] * 20, [2.] * 20):
            with self.assertRaises(ValueError):
                population_stability_index(values, [.5] * 20)
