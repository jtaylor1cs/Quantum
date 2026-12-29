"""Change a qubit with gates.

A gate is a 2x2 matrix. Applying it means multiplying the matrix by the state:

    new state = gate @ state

A valid gate never changes the total probability, which must stay at 1.
Matrices with this property are called unitary.
"""

import numpy as np

from qubit import ONE, ZERO, is_valid_qubit, make_qubit, print_qubit

# X swaps the two amplitudes, so 0 becomes 1 and 1 becomes 0.
# It is the quantum version of a NOT gate.
X = np.array([[0, 1],
              [1, 0]], dtype=complex)

# Z keeps the amplitude of 0 and flips the sign of the amplitude of 1.
Z = np.array([[1, 0],
              [0, -1]], dtype=complex)

# H (Hadamard) turns 0 or 1 into an equal superposition of both.
# Dividing by sqrt(2) keeps the total probability at 1.
H = np.array([[1, 1],
              [1, -1]], dtype=complex) / np.sqrt(2)


def is_valid_gate(gate):
    """Return True if the gate is a 2x2 unitary matrix."""
    if gate.shape != (2, 2):
        return False

    # For a unitary matrix, the conjugate transpose undoes the gate,
    # so doing one after the other changes nothing.
    undo_gate = gate.conj().T
    return bool(np.allclose(undo_gate @ gate, np.eye(2)))


def apply_gate(gate, state):
    """Return the new state after applying a one-qubit gate."""
    if not is_valid_gate(gate):
        raise ValueError("The gate is not a 2x2 unitary matrix.")
    if not is_valid_qubit(state):
        raise ValueError("The state is not a valid qubit.")

    return gate @ state


if __name__ == "__main__":
    print_qubit("X on zero", apply_gate(X, ZERO))
    print_qubit("X on one", apply_gate(X, ONE))

    qubit = make_qubit(2, 1)
    print_qubit("\nStarting qubit", qubit)
    print_qubit("After X", apply_gate(X, qubit))
    print_qubit("After Z", apply_gate(Z, qubit))

    # Z does change the qubit, but only the sign (phase) of one amplitude.
    # Probabilities are squared sizes, so they hide the sign.
    print("\nAmplitudes before Z:", np.round(qubit, 3))
    print("Amplitudes after Z: ", np.round(apply_gate(Z, qubit), 3))
