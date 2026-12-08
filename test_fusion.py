import math
import unittest

from fusion import EPSILON, blend_scores


class BlendScoresTest(unittest.TestCase):
    def test_probability_exact_arithmetic(self):
        self.assertEqual(blend_scores([0.2], [0.8], "probability"), [0.5])
        self.assertEqual(blend_scores([0.0, 0.5], [1.0, 0.5], "probability"), [0.5, 0.5])

    def test_probability_endpoints(self):
        self.assertEqual(blend_scores([0.0], [0.0], "probability"), [0.0])
        self.assertEqual(blend_scores([1.0], [1.0], "probability"), [1.0])
        self.assertEqual(blend_scores([0.0], [1.0], "probability"), [0.5])
        self.assertEqual(blend_scores([1.0], [0.0], "probability"), [0.5])

    def test_logit_opposite_endpoints_midpoint(self):
        def expected(p, q):
            p = min(max(float(p), EPSILON), 1.0 - EPSILON)
            q = min(max(float(q), EPSILON), 1.0 - EPSILON)
            return 1.0 / (1.0 + math.exp(-0.5 * (math.log(p / (1.0 - p)) + math.log(q / (1.0 - q)))))

        for p, q in ((0.0, 1.0), (1.0, 0.0)):
            value = blend_scores([p], [q], "logit")[0]
            self.assertAlmostEqual(value, expected(p, q), places=15)
            self.assertAlmostEqual(value, 0.5, delta=1e-9)

    def test_logit_zero_is_epsilon_not_zero(self):
        value = blend_scores([0.0], [0.0], "logit")[0]
        self.assertGreater(value, 0.0)
        self.assertAlmostEqual(value, EPSILON, delta=1e-15)

    def test_logit_near_endpoints_bounded(self):
        low = blend_scores([1e-12], [1e-12], "logit")[0]
        high = blend_scores([1.0], [1.0], "logit")[0]
        self.assertTrue(math.isfinite(low) and math.isfinite(high))
        self.assertAlmostEqual(low, EPSILON, delta=1e-15)
        self.assertAlmostEqual(high, 1.0 - EPSILON, delta=1e-15)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)

    def test_symmetry_both_modes(self):
        a, b = [0.15, 0.9], [0.6, 0.05]
        self.assertEqual(blend_scores(a, b, "probability"), blend_scores(b, a, "probability"))
        self.assertAlmostEqual(blend_scores(a, b, "logit")[0],
                               blend_scores(b, a, "logit")[0], places=15)

    def test_identical_middle_probabilities_preserved(self):
        self.assertAlmostEqual(blend_scores([0.3], [0.3], "probability")[0], 0.3, places=15)
        self.assertAlmostEqual(blend_scores([0.3], [0.3], "logit")[0], 0.3, places=12)

    def test_empty_inputs_return_empty(self):
        self.assertEqual(blend_scores([], [], "probability"), [])
        self.assertEqual(blend_scores([], [], "logit"), [])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            blend_scores([0.5], [0.5, 0.5], "probability")
        with self.assertRaises(ValueError):
            blend_scores([0.5, 0.5], [0.5], "logit")

    def test_invalid_scores_raise(self):
        for bad in (float("nan"), float("inf"), float("-inf"), -0.1, 1.1, "0.5", None, b"0.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    blend_scores([bad], [0.5], "probability")
                with self.assertRaises(ValueError):
                    blend_scores([0.5], [bad], "logit")

    def test_none_lists_raise(self):
        with self.assertRaises(ValueError):
            blend_scores(None, [], "probability")
        with self.assertRaises(ValueError):
            blend_scores([], None, "logit")

    def test_bad_mode_raises(self):
        for mode in ("mean", "", "Probability", None, 0):
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    blend_scores([0.5], [0.5], mode)

    def test_bool_rejected_consistently(self):
        with self.assertRaises(ValueError):
            blend_scores([True], [0.5], "probability")
        with self.assertRaises(ValueError):
            blend_scores([0.5], [False], "logit")

    def test_inputs_not_mutated(self):
        baseline, encoder = [0.2, 0.9, 0.0], [0.8, 0.1, 1.0]
        baseline_copy, encoder_copy = list(baseline), list(encoder)
        blend_scores(baseline, encoder, "probability")
        blend_scores(baseline, encoder, "logit")
        self.assertEqual(baseline, baseline_copy)
        self.assertEqual(encoder, encoder_copy)

    def test_outputs_finite_in_unit_range(self):
        grid = [0.0, 1e-9, 0.01, 0.3, 0.5, 0.7, 0.99, 1.0 - 1e-9, 1.0]
        for mode in ("probability", "logit"):
            for p in grid:
                for q in grid:
                    value = blend_scores([p], [q], mode)[0]
                    self.assertTrue(math.isfinite(value), (mode, p, q))
                    self.assertGreaterEqual(value, 0.0, (mode, p, q))
                    self.assertLessEqual(value, 1.0, (mode, p, q))

    def test_output_is_list_of_floats(self):
        result = blend_scores([0.1, 0.2], [0.3, 0.4], "probability")
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(value, float) for value in result))


if __name__ == "__main__":
    unittest.main()
