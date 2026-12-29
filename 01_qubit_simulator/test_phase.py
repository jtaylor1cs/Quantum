import unittest

import numpy as np

from gates import H, X, Z, apply_gate
from phase import apply_h_z_h
from qubit import ONE, ZERO, get_probabilities, make_qubit


class TestPhase(unittest.TestCase):
    def test_plus_and_minus_have_the_same_probabilities(self):
        plus = make_qubit(1, 1)
        minus = make_qubit(1, -1)
        np.testing.assert_allclose(get_probabilities(plus), get_probabilities(minus))

    def test_h_turns_the_hidden_phase_into_different_results(self):
        np.testing.assert_allclose(
            apply_gate(H, make_qubit(1, 1)), ZERO, atol=1e-12
        )
        np.testing.assert_allclose(
            apply_gate(H, make_qubit(1, -1)), ONE, atol=1e-12
        )

    def test_flipping_both_signs_changes_no_probabilities(self):
        qubit = make_qubit(3, 4j)
        for state in [qubit, apply_gate(H, qubit)]:
            np.testing.assert_allclose(
                get_probabilities(-state), get_probabilities(state)
            )

    def test_h_z_h_acts_like_x(self):
        for qubit in [ZERO, ONE, make_qubit(3, 4), make_qubit(1, 2j)]:
            np.testing.assert_allclose(
                apply_h_z_h(qubit), apply_gate(X, qubit), atol=1e-12
            )

    def test_h_x_h_acts_like_z(self):
        # The trick works in the other direction too.
        np.testing.assert_allclose(H @ X @ H, Z, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
