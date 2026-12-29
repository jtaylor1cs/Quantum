"""Create a superposition with the Hadamard gate.

H turns a definite 0 into an equal mix of 0 and 1. The result looks like a
coin flip when measured, but it is not one: a second H brings back 0 for sure.

That works because amplitudes can be negative, so they can cancel out.
This is called interference. Ordinary probabilities can never cancel.
"""

import numpy as np

from gates import H, apply_gate
from measurement import count_results, measure_once, measure_shots
from qubit import ONE, ZERO, print_qubit


def run_h_twice(shots, random_generator):
    """Start at 0, apply H twice, then measure."""
    final_state = apply_gate(H, apply_gate(H, ZERO))
    return count_results(measure_shots(final_state, shots, random_generator))


def run_h_twice_with_middle_measurement(shots, random_generator):
    """Start at 0, apply H, measure, apply H again, then measure."""
    results = []

    for _ in range(shots):
        # The middle measurement collapses the qubit to 0 or 1,
        # so the second H has no superposition left to undo.
        _, collapsed_state = measure_once(apply_gate(H, ZERO), random_generator)
        final_state = apply_gate(H, collapsed_state)
        final_result, _ = measure_once(final_state, random_generator)
        results.append(final_result)

    return count_results(results)


if __name__ == "__main__":
    random_generator = np.random.default_rng(seed=7)
    shots = 1000

    print_qubit("H on zero", apply_gate(H, ZERO))
    print_qubit("H on one", apply_gate(H, ONE))

    # Same probabilities, but the sign of the second amplitude is different.
    print("\nAmplitudes of H on zero:", np.round(apply_gate(H, ZERO), 3))
    print("Amplitudes of H on one: ", np.round(apply_gate(H, ONE), 3))

    print(f"\nStart at 0 and run {shots} shots:")
    print("H, H, measure:         ", run_h_twice(shots, random_generator))
    print("H, measure, H, measure:",
          run_h_twice_with_middle_measurement(shots, random_generator))
