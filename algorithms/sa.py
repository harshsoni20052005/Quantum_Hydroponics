import math
import numpy as np
from typing import Any
from qiskit.quantum_info import SparsePauliOp
from .utils import hamiltonian_energy

def simulated_annealing(
    hamiltonian: SparsePauliOp,
    t_init: float = 5.0,
    t_min:  float = 1e-5,
    alpha:  float = 0.97,
    max_iter: int = 2_000,
    convergence_tol: float = 1e-5,
    n_qubits: int = 3
) -> dict[str, Any]:
    """
    Metropolis–Hastings Simulated Annealing over the Ising spin space.

    Perturbation: single random spin-flip at each step.
    Acceptance  : exp(−ΔE / T) ≥ U[0,1]
    """
    n          = n_qubits
    spins      = np.random.choice([-1, 1], size=n).astype(np.float64)
    energy     = hamiltonian_energy(spins, hamiltonian)
    best_spins = spins.copy()
    best_e     = energy
    T          = t_init

    curve      = [energy]
    conv_iter  = max_iter
    prev_best  = float("inf")

    for it in range(1, max_iter + 1):
        flip_idx            = np.random.randint(n)
        candidate           = spins.copy()
        candidate[flip_idx] *= -1
        cand_e              = hamiltonian_energy(candidate, hamiltonian)
        delta               = cand_e - energy

        if delta < 0 or np.random.rand() < math.exp(-delta / max(T, 1e-300)):
            spins  = candidate
            energy = cand_e

        if energy < best_e:
            best_e     = energy
            best_spins = spins.copy()

        curve.append(best_e)

        if abs(best_e - prev_best) < convergence_tol and conv_iter == max_iter:
            conv_iter = it
        prev_best = best_e

        T = max(T * alpha, t_min)

    return {
        "best_energy"       : best_e,
        "best_spins"        : best_spins.tolist(),
        "convergence_iters" : conv_iter,
        "energy_curve"      : curve,
    }
