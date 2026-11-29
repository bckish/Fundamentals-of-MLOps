import unittest
from drift import examples, population_stability_index, report


class DriftTests(unittest.TestCase):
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
