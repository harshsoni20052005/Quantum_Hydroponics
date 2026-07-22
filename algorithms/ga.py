import numpy as np
from typing import Any
from qiskit.quantum_info import SparsePauliOp
from .utils import hamiltonian_energy

def genetic_algorithm(
    hamiltonian: SparsePauliOp,
    pop_size:   int   = 32,
    max_gen:    int   = 200,
    cx_prob:    float = 0.80,
    mut_prob:   float = 0.10,
    elite_k:    int   = 4,
    convergence_tol: float = 1e-5,
    n_qubits: int = 3
) -> dict[str, Any]:
    """
    Binary-encoded Genetic Algorithm with elitism, single-point crossover,
    and bit-flip mutation.

    Encoding: bit 0 → +1 (OFF), bit 1 → −1 (ON).
    Fitness  : −energy (maximise fitness = minimise energy).
    """
    n = n_qubits

    def decode(chromosome: np.ndarray) -> np.ndarray:
        return np.where(chromosome == 0, 1.0, -1.0).astype(np.float64)

    def fitness(chromosome: np.ndarray) -> float:
        return -hamiltonian_energy(decode(chromosome), hamiltonian)

    # Initialise population
    population = np.random.randint(0, 2, size=(pop_size, n))
    curve      = []
    conv_iter  = max_gen
    prev_best  = float("inf")

    for gen in range(1, max_gen + 1):
        fitnesses  = np.array([fitness(ind) for ind in population])
        best_idx   = int(np.argmax(fitnesses))
        best_e     = -fitnesses[best_idx]
        curve.append(best_e)

        if abs(best_e - prev_best) < convergence_tol and conv_iter == max_gen:
            conv_iter = gen
        prev_best = best_e

        # Elitism — carry top-k unchanged
        elite_idx   = np.argsort(fitnesses)[-elite_k:]
        elite       = population[elite_idx].copy()

        # Tournament selection (size 3)
        def select() -> np.ndarray:
            competitors = np.random.choice(pop_size, size=3, replace=False)
            winner      = competitors[np.argmax(fitnesses[competitors])]
            return population[winner].copy()

        new_pop = list(elite)
        while len(new_pop) < pop_size:
            parent_a, parent_b = select(), select()

            # Single-point crossover
            if np.random.rand() < cx_prob:
                point  = np.random.randint(1, n)
                child  = np.concatenate([parent_a[:point], parent_b[point:]])
            else:
                child  = parent_a.copy()

            # Bit-flip mutation
            for locus in range(n):
                if np.random.rand() < mut_prob:
                    child[locus] ^= 1

            new_pop.append(child)

        population = np.array(new_pop[:pop_size])

    # Final evaluation
    fitnesses  = np.array([fitness(ind) for ind in population])
    best_idx   = int(np.argmax(fitnesses))
    best_e     = -fitnesses[best_idx]
    best_spins = decode(population[best_idx])

    return {
        "best_energy"       : best_e,
        "best_spins"        : best_spins.tolist(),
        "convergence_iters" : conv_iter,
        "energy_curve"      : curve,
    }
