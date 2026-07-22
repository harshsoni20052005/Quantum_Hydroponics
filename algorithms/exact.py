import numpy as np
from qiskit.quantum_info import SparsePauliOp
from .utils import hamiltonian_energy, all_configurations

def brute_force_minimum(hamiltonian: SparsePauliOp, n_qubits: int = 3) -> tuple[float, np.ndarray]:
    """
    Exact ground-state via exhaustive enumeration.
    Used as the reference optimum in benchmarking.
    """
    configs = all_configurations(n_qubits)
    energies = [hamiltonian_energy(c, hamiltonian) for c in configs]
    idx = int(np.argmin(energies))
    return energies[idx], configs[idx]
