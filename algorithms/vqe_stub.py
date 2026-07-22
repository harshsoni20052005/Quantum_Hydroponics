import json
from pathlib import Path
from typing import Any, Optional
from qiskit.quantum_info import SparsePauliOp

def vqe_energy_from_results(health_index: float, results_file: str = "quantum_results.json") -> Optional[float]:
    """
    Attempt to load a cached VQE result from quantum_results.json.
    Returns None if not available (triggers re-run notice).
    """
    results_path = Path(results_file)
    if not results_path.exists():
        return None
    with open(results_path) as fh:
        data = json.load(fh)
    if abs(data.get("input_health_index", -1) - health_index) < 0.01:
        return data.get("eigenvalue")
    return None

def run_vqe_direct(health_index: float, hamiltonian: SparsePauliOp) -> dict[str, Any]:
    """
    Lightweight VQE invocation for benchmark comparison.
    Wraps the simulation path from run_quantum.py.
    """
    from qiskit.circuit.library import RealAmplitudes
    from qiskit.primitives import StatevectorEstimator
    from qiskit_algorithms import VQE
    from qiskit_algorithms.optimizers import SPSA

    ansatz    = RealAmplitudes(num_qubits=3, entanglement="linear", reps=3)
    optimizer = SPSA(maxiter=300)
    estimator = StatevectorEstimator()
    vqe       = VQE(estimator=estimator, ansatz=ansatz, optimizer=optimizer)
    result    = vqe.compute_minimum_eigenvalue(hamiltonian)
    return {"best_energy": float(result.eigenvalue.real)}
