import numpy as np
from qiskit.quantum_info import SparsePauliOp

def hamiltonian_energy(spins: np.ndarray, hamiltonian: SparsePauliOp) -> float:
    """
    Evaluate ⟨H⟩ for a classical spin configuration spins ∈ {+1, −1}^N.

    Parameters
    ----------
    spins       : array of shape [N_QUBITS] with values ±1
    hamiltonian : SparsePauliOp (Qiskit)

    Returns
    -------
    Float scalar — the classical energy of this configuration.
    """
    energy = 0.0
    for pauli_str, coeff in zip(
        hamiltonian.paulis.to_labels(), hamiltonian.coeffs
    ):
        term = float(coeff.real)
        for i, char in enumerate(reversed(pauli_str)):   # rightmost = qubit 0
            if char == "Z":
                term *= spins[i]
        energy += term
    return energy

def all_configurations(n: int = 3) -> list[np.ndarray]:
    """Enumerate all 2^n spin configurations ∈ {+1, -1}^n."""
    configs = []
    for mask in range(2 ** n):
        spins = np.array(
            [1 if (mask >> i) & 1 == 0 else -1 for i in range(n)],
            dtype=np.float64,
        )
        configs.append(spins)
    return configs
