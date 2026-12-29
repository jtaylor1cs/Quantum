"""Simulate measuring a qubit many times.

Measuring a qubit gives a single 0 or 1, never the amplitudes themselves.
To estimate the probabilities, we prepare the same qubit again and again
and count the results. Each repeat is called a shot.
"""

import numpy as np

from qubit import get_probabilities, is_valid_qubit, make_qubit


def measure_once(state, random_generator):
    """Return (result, state after measurement)."""
    result = int(measure_shots(state, 1, random_generator)[0])

    # Measuring collapses the qubit: it is now fully in the state we saw.
    collapsed_state = make_qubit(1, 0) if result == 0 else make_qubit(0, 1)
    return result, collapsed_state


def measure_shots(state, shots, random_generator):
    """Measure a fresh copy of the qubit for every shot."""
    if not is_valid_qubit(state):
        raise ValueError("The state is not a valid qubit.")
    if shots < 1:
        raise ValueError("Use at least one shot.")

    return random_generator.choice([0, 1], size=shots, p=get_probabilities(state))


def count_results(results):
    """Return how many times 0 and 1 appeared."""
    number_of_ones = int(np.sum(results))
    return {0: len(results) - number_of_ones, 1: number_of_ones}


if __name__ == "__main__":
    # A fixed seed gives the same random results on every run.
    random_generator = np.random.default_rng(seed=7)
    qubit = make_qubit(2, 1)
    exact_probability = get_probabilities(qubit)[1]

    print(f"Exact P(1) = {exact_probability:.3f}")

    # More shots usually give a better estimate.
    for shots in [10, 100, 1000, 10000]:
        counts = count_results(measure_shots(qubit, shots, random_generator))
        print(f"{shots:>5} shots: {counts}, estimated P(1) = {counts[1] / shots:.3f}")

    first_result, collapsed_qubit = measure_once(qubit, random_generator)
    second_result, _ = measure_once(collapsed_qubit, random_generator)
    print(f"Same qubit measured twice: {first_result}, then {second_result}")
