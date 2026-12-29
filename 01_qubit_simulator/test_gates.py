import unittest

import numpy as np

from gates import X, Z, apply_gate, is_valid_gate
from qubit import ONE, ZERO, get_probabilities, make_qubit


class TestGates(unittest.TestCase):
    def test_x_swaps_zero_and_one(self):
        np.testing.assert_allclose(apply_gate(X, ZERO), ONE)
        np.testing.assert_allclose(apply_gate(X, ONE), ZERO)

    def test_x_swaps_the_amplitudes(self):
        new_state = apply_gate(X, make_qubit(3, 4j))
        np.testing.assert_allclose(new_state, [0.8j, 0.6])

    def test_z_flips_only_the_sign_of_the_one_amplitude(self):
        new_state = apply_gate(Z, make_qubit(3, 4))
        np.testing.assert_allclose(new_state, [0.6, -0.8])

    def test_z_does_not_change_probabilities(self):
        qubit = make_qubit(3, 4)
        np.testing.assert_allclose(
            get_probabilities(apply_gate(Z, qubit)), get_probabilities(qubit)
        )

    def test_applying_x_or_z_twice_restores_the_qubit(self):
        qubit = make_qubit(1, 2j)
        for gate in [X, Z]:
            twice = apply_gate(gate, apply_gate(gate, qubit))
            np.testing.assert_allclose(twice, qubit)

    def test_order_of_gates_matters(self):
        x_then_z = apply_gate(Z, apply_gate(X, ZERO))
        z_then_x = apply_gate(X, apply_gate(Z, ZERO))
        np.testing.assert_allclose(x_then_z, -z_then_x)

    def test_gate_validation(self):
        self.assertTrue(is_valid_gate(X))
        self.assertTrue(is_valid_gate(Z))
        self.assertFalse(is_valid_gate(np.array([[1, 1], [0, 1]])))
        self.assertFalse(is_valid_gate(np.eye(4)))

    def test_bad_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            apply_gate(np.array([[2, 0], [0, 2]]), ZERO)
        with self.assertRaises(ValueError):
            apply_gate(X, np.array([1, 1]))


if __name__ == "__main__":
    unittest.main()
