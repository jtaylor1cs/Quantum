"""See phase, the part of a qubit that probabilities hide.

Each amplitude has a size and a direction. The direction is called phase.
For real numbers, the phase is just the sign: plus or minus.

Measuring only shows the sizes, so a sign change from Z is invisible at first.
A Hadamard gate combines the two amplitudes, so they add or cancel depending
on their signs. That turns the hidden phase into a result we can measure.
"""

import numpy as np

from gates import H, X, Z, apply_gate
from qubit import ZERO, make_qubit, print_qubit


def apply_h_z_h(state):
    """Apply H, then Z, then H."""
    state = apply_gate(H, state)
    state = apply_gate(Z, state)
    return apply_gate(H, state)


def print_h_z_h_steps(state):
    """Show the amplitudes and probabilities after each gate."""
    print_step("Start  ", state)

    for name, gate in [("After H", H), ("After Z", Z), ("After H", H)]:
        state = apply_gate(gate, state)
        print_step(name, state)


def print_step(name, state):
    # Adding 0 turns a rounded -0 into a plain 0.
    print_qubit(f"{name} {np.round(state, 3) + 0}", state)


if __name__ == "__main__":
    plus = make_qubit(1, 1)
    minus = make_qubit(1, -1)

    print("These two qubits differ only in phase:")
    print_qubit("Plus ", plus)
    print_qubit("Minus", minus)

    print("\nH reveals the difference:")
    print_qubit("H on plus ", apply_gate(H, plus))
    print_qubit("H on minus", apply_gate(H, minus))

    # If both amplitudes change sign together, nothing measurable changes.
    # Only the phase of one amplitude compared to the other matters.
    print_qubit("H on minus, both signs flipped", apply_gate(H, -minus))

    print("\nH, Z, H turns 0 into 1, one step at a time:")
    print_h_z_h_steps(ZERO)

    # Matrices act from right to left, so the first gate is on the right.
    # This order reads the same both ways, but most orders do not.
    h_z_h = H @ Z @ H
    print("\nH @ Z @ H as one matrix:")
    print(np.round(h_z_h.real, 3) + 0)
    print("Same as X:", np.allclose(h_z_h, X))
