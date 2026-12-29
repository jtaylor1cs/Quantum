import unittest

import numpy as np

from gates import H, apply_gate, is_valid_gate
from qubit import ONE, ZERO, get_probabilities, make_qubit
from superposition import run_h_twice, run_h_twice_with_middle_measurement


class TestSuperposition(unittest.TestCase):
    def setUp(self):
        self.random_generator = np.random.default_rng(seed=1)

    def test_h_is_a_valid_gate(self):
        self.assertTrue(is_valid_gate(H))

    def test_h_makes_equal_superpositions(self):
        np.testing.assert_allclose(apply_gate(H, ZERO), make_qubit(1, 1))
        np.testing.assert_allclose(apply_gate(H, ONE), make_qubit(1, -1))

    def test_h_does_not_always_give_equal_probabilities(self):
        # The amplitudes add for 0 and cancel for 1.
        probabilities = get_probabilities(apply_gate(H, make_qubit(1, 1)))
        np.testing.assert_allclose(probabilities, [1, 0], atol=1e-12)

    def test_applying_h_twice_restores_the_qubit(self):
        qubit = make_qubit(1, 2j)
        twice = apply_gate(H, apply_gate(H, qubit))
        np.testing.assert_allclose(twice, qubit)

    def test_h_twice_always_measures_zero(self):
        self.assertEqual(run_h_twice(500, self.random_generator), {0: 500, 1: 0})

    def test_middle_measurement_destroys_the_interference(self):
        counts = run_h_twice_with_middle_measurement(5000, self.random_generator)
        self.assertAlmostEqual(counts[1] / 5000, 0.5, delta=0.04)


if __name__ == "__main__":
    unittest.main()
