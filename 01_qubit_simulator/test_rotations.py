import unittest

import numpy as np

from gates import H, X, Z, apply_gate, is_valid_gate
from qubit import ONE, ZERO, get_probabilities, make_qubit
from rotations import rx, ry, rz


class TestRotations(unittest.TestCase):
    def test_rotations_are_valid_gates(self):
        for rotation in [rx, ry, rz]:
            for angle in [-1.0, 0, 0.3, np.pi, 5.0]:
                self.assertTrue(is_valid_gate(rotation(angle)))

    def test_zero_angle_changes_nothing(self):
        for rotation in [rx, ry, rz]:
            np.testing.assert_allclose(rotation(0), np.eye(2))

    def test_half_turns_match_x_and_z_times_minus_i(self):
        np.testing.assert_allclose(rx(np.pi), -1j * X, atol=1e-12)
        np.testing.assert_allclose(rz(np.pi), -1j * Z, atol=1e-12)

    def test_ry_half_turn_takes_zero_to_one(self):
        np.testing.assert_allclose(apply_gate(ry(np.pi), ZERO), ONE, atol=1e-12)

    def test_ry_quarter_turn_makes_an_equal_superposition(self):
        np.testing.assert_allclose(
            apply_gate(ry(np.pi / 2), ZERO), make_qubit(1, 1)
        )

    def test_rx_and_ry_probabilities_follow_the_half_angle(self):
        # A 60 degree turn gives sin(30 degrees) squared, which is 0.25.
        for rotation in [rx, ry]:
            state = apply_gate(rotation(np.radians(60)), ZERO)
            np.testing.assert_allclose(get_probabilities(state), [0.75, 0.25])

    def test_rz_is_hidden_until_h_is_applied(self):
        state = apply_gate(rz(np.radians(60)), make_qubit(1, 1))
        np.testing.assert_allclose(get_probabilities(state), [0.5, 0.5])

        revealed = apply_gate(H, state)
        np.testing.assert_allclose(get_probabilities(revealed), [0.75, 0.25])

    def test_angles_around_the_same_axis_add_up(self):
        for rotation in [rx, ry, rz]:
            np.testing.assert_allclose(rotation(0.4) @ rotation(0.3), rotation(0.7))

    def test_opposite_angle_undoes_a_rotation(self):
        qubit = make_qubit(1, 2j)
        for rotation in [rx, ry, rz]:
            rotated = apply_gate(rotation(0.8), qubit)
            restored = apply_gate(rotation(-0.8), rotated)
            np.testing.assert_allclose(restored, qubit)


if __name__ == "__main__":
    unittest.main()
