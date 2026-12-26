"""Represent a single qubit with NumPy.

A qubit state is a list of two complex numbers called amplitudes:

    state = [amplitude of 0, amplitude of 1]

The probability of measuring 0 or 1 is the size of its amplitude, squared.
"""

import numpy as np

ZERO = np.array([1, 0], dtype=complex)
ONE = np.array([0, 1], dtype=complex)


def make_qubit(amplitude_0, amplitude_1):
    """Build a qubit, scaling the amplitudes so probabilities add up to 1."""
    state = np.array([amplitude_0, amplitude_1], dtype=complex)
    length = np.linalg.norm(state)

    if length == 0:
        raise ValueError("A qubit needs at least one nonzero amplitude.")

    return state / length


def is_valid_qubit(state):
    """Return True if the state has two amplitudes and total probability 1."""
    has_two_amplitudes = state.shape == (2,)
    return has_two_amplitudes and bool(np.isclose(np.linalg.norm(state), 1))


def get_probabilities(state):
    """Return [probability of 0, probability of 1]."""
    return np.abs(state) ** 2


def print_qubit(name, state):
    probability_0, probability_1 = get_probabilities(state)
    print(f"{name}: P(0) = {probability_0:.2f}, P(1) = {probability_1:.2f}")


if __name__ == "__main__":
    print_qubit("Zero state", ZERO)
    print_qubit("One state", ONE)
    print_qubit("Equal mix", make_qubit(1, 1))
    print_qubit("Mostly zero", make_qubit(2, 1))

    # The minus sign changes the state but not these probabilities.
    # That hidden difference is called phase.
    print_qubit("Equal mix, minus sign", make_qubit(1, -1))
