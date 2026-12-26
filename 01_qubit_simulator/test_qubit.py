import unittest

import numpy as np

from qubit import ONE, ZERO, get_probabilities, is_valid_qubit, make_qubit


class TestQubit(unittest.TestCase):
    def test_basic_states_have_certain_results(self):
        np.testing.assert_allclose(get_probabilities(ZERO), [1, 0])
        np.testing.assert_allclose(get_probabilities(ONE), [0, 1])

    def test_make_qubit_scales_the_amplitudes(self):
        state = make_qubit(3, 4)
        self.assertTrue(is_valid_qubit(state))
        np.testing.assert_allclose(get_probabilities(state), [0.36, 0.64])

    def test_complex_amplitudes_work(self):
        np.testing.assert_allclose(get_probabilities(make_qubit(1, 1j)), [0.5, 0.5])

    def test_unscaled_state_is_not_valid(self):
        self.assertFalse(is_valid_qubit(np.array([1, 1])))

    def test_all_zero_amplitudes_are_rejected(self):
        with self.assertRaises(ValueError):
            make_qubit(0, 0)


if __name__ == "__main__":
    unittest.main()
