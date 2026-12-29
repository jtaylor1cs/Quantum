import unittest

import numpy as np

from measurement import count_results, measure_once, measure_shots
from qubit import ONE, ZERO, make_qubit


class TestMeasurement(unittest.TestCase):
    def setUp(self):
        self.random_generator = np.random.default_rng(seed=1)

    def test_basic_states_always_give_the_same_result(self):
        zeros = measure_shots(ZERO, 100, self.random_generator)
        ones = measure_shots(ONE, 100, self.random_generator)
        self.assertEqual(count_results(zeros), {0: 100, 1: 0})
        self.assertEqual(count_results(ones), {0: 0, 1: 100})

    def test_many_shots_approach_the_exact_probability(self):
        results = measure_shots(make_qubit(3, 4), 10000, self.random_generator)
        self.assertAlmostEqual(count_results(results)[1] / 10000, 0.64, delta=0.03)

    def test_second_measurement_repeats_the_first(self):
        for _ in range(20):
            first, collapsed = measure_once(make_qubit(1, 1), self.random_generator)
            second, _ = measure_once(collapsed, self.random_generator)
            self.assertEqual(first, second)

    def test_bad_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            measure_shots(np.array([1, 1]), 10, self.random_generator)
        with self.assertRaises(ValueError):
            measure_shots(ZERO, 0, self.random_generator)


if __name__ == "__main__":
    unittest.main()
