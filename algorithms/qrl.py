import numpy as np
from typing import Any
from qiskit.circuit.library import RealAmplitudes
from qiskit.quantum_info import Statevector, SparsePauliOp
from .utils import hamiltonian_energy

def decode_action(action_idx: int, n: int = 3) -> np.ndarray:
    """Decode integer 0..2^n-1 into a spin array of +1 (0 bit) and -1 (1 bit)."""
    return np.array(
        [1 if (action_idx >> i) & 1 == 0 else -1 for i in range(n)],
        dtype=np.float64
    )

def quantum_reinforcement_learning(
    hamiltonian: SparsePauliOp,
    episodes: int = 300,
    alpha: float = 0.1,
    epsilon: float = 1e-3,
    n_qubits: int = 3,
    convergence_tol: float = 1e-5
) -> dict[str, Any]:
    """
    Quantum Policy Gradient (REINFORCE) for combinatorial optimization.
    Uses a Parameterized Quantum Circuit (PQC) as the policy network.
    The objective is to maximize the expected reward R = -Energy.
    """
    ansatz = RealAmplitudes(num_qubits=n_qubits, entanglement="linear", reps=3)
    num_params = ansatz.num_parameters
    theta = np.random.uniform(-np.pi, np.pi, size=num_params)

    # Baseline for advantage calculation (reduces variance)
    baseline = 0.0
    baseline_decay = 0.9

    best_e = float("inf")
    best_spins = None
    curve = []
    conv_iter = episodes
    prev_best = float("inf")

    for ep in range(1, episodes + 1):
        # 1. Compute policy probabilities pi_theta
        qc = ansatz.assign_parameters(theta)
        sv = Statevector(qc)
        probs = sv.probabilities()

        # 2. Sample action
        # Ensure probabilities sum to 1 to avoid rounding errors in random.choice
        probs = np.clip(probs, 0, 1)
        probs /= np.sum(probs)
        action_idx = np.random.choice(len(probs), p=probs)
        spins = decode_action(action_idx, n_qubits)

        # 3. Calculate reward
        energy = hamiltonian_energy(spins, hamiltonian)
        reward = -energy

        if energy < best_e:
            best_e = energy
            best_spins = spins.copy()

        curve.append(best_e)

        # Update baseline
        if ep == 1:
            baseline = reward
        else:
            baseline = baseline_decay * baseline + (1 - baseline_decay) * reward

        advantage = reward - baseline

        # 4. Estimate gradient of log pi_theta(a) via finite differences
        grad_log_pi = np.zeros(num_params)
        for i in range(num_params):
            theta_plus = theta.copy()
            theta_plus[i] += epsilon
            qc_plus = ansatz.assign_parameters(theta_plus)
            prob_plus = Statevector(qc_plus).probabilities()[action_idx]

            theta_minus = theta.copy()
            theta_minus[i] -= epsilon
            qc_minus = ansatz.assign_parameters(theta_minus)
            prob_minus = Statevector(qc_minus).probabilities()[action_idx]

            # Avoid log(0)
            prob_plus = max(prob_plus, 1e-12)
            prob_minus = max(prob_minus, 1e-12)

            # Central difference for derivative of log prob
            grad_log_pi[i] = (np.log(prob_plus) - np.log(prob_minus)) / (2 * epsilon)

        # 5. Policy Gradient step: theta <- theta + alpha * A * grad_log_pi
        theta += alpha * advantage * grad_log_pi

        if abs(best_e - prev_best) < convergence_tol and conv_iter == episodes:
            conv_iter = ep
        prev_best = best_e

    return {
        "best_energy": best_e,
        "best_spins": best_spins.tolist() if best_spins is not None else [],
        "convergence_iters": conv_iter,
        "energy_curve": curve,
    }
