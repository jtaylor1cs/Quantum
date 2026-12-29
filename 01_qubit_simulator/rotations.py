"""Rotate a qubit by any angle.

X, Z and H each make one fixed change. Rotation gates have an angle, so they
can make a small change or a large one.

A qubit can be drawn as an arrow inside a ball, called the Bloch sphere.
The arrow points up for 0, down for 1, and sideways for an equal mix.
RX, RY and RZ turn that arrow around the x, y and z axes.

Up and down are 180 degrees apart on the ball. The matrices use half the
angle, so a 180 degree turn is what takes 0 all the way to 1.

Angles are in radians, where pi radians is 180 degrees.
"""

import numpy as np

from gates import H, X, apply_gate
from qubit import ZERO, get_probabilities, make_qubit


def rx(angle):
    """Rotate around the x axis. This mixes 0 and 1 and adds phase."""
    cosine = np.cos(angle / 2)
    sine = np.sin(angle / 2)
    return np.array([[cosine, -1j * sine],
                     [-1j * sine, cosine]], dtype=complex)


def ry(angle):
    """Rotate around the y axis. This mixes 0 and 1 using only real numbers."""
    cosine = np.cos(angle / 2)
    sine = np.sin(angle / 2)
    return np.array([[cosine, -sine],
                     [sine, cosine]], dtype=complex)


def rz(angle):
    """Rotate around the z axis. This changes only the phase."""
    return np.array([[np.exp(-1j * angle / 2), 0],
                     [0, np.exp(1j * angle / 2)]], dtype=complex)


def print_angle_table():
    """Compare how RY and RZ affect the probability of measuring 1."""
    plus = make_qubit(1, 1)
    print("Angle   RY on zero   RZ on plus   RZ on plus, then H")

    for degrees in [0, 45, 90, 135, 180]:
        angle = np.radians(degrees)
        after_ry = apply_gate(ry(angle), ZERO)
        after_rz = apply_gate(rz(angle), plus)
        after_rz_and_h = apply_gate(H, after_rz)

        print(f"{degrees:>5}"
              f"{get_probabilities(after_ry)[1]:>13.2f}"
              f"{get_probabilities(after_rz)[1]:>13.2f}"
              f"{get_probabilities(after_rz_and_h)[1]:>21.2f}")


if __name__ == "__main__":
    # RY moves the probability smoothly from 0 to 1.
    # RZ changes only the phase, so it stays hidden until H reveals it.
    print("Probability of measuring 1:")
    print_angle_table()

    # RX by 180 degrees is X multiplied by -i. That factor changes both
    # amplitudes together, so no measurement can tell the two gates apart.
    print("\nRX(180 degrees) is X times -i:", np.allclose(rx(np.pi), -1j * X))

    # Two smaller turns around the same axis add up to one larger turn.
    two_turns = ry(np.radians(60)) @ ry(np.radians(30))
    print("RY(30) then RY(60) is RY(90): ",
          np.allclose(two_turns, ry(np.radians(90))))
