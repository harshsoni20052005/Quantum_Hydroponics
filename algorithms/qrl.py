import numpy as np
from typing import Any
from qiskit.circuit.library import RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from .utils import hamiltonian_energy

import os
import logging
from dotenv import load_dotenv

log = logging.getLogger(__name__)

def decode_action(action_idx: int, n: int = 3) -> np.ndarray:
    """Decode integer 0..2^n-1 into a spin array of +1 (0 bit) and -1 (1 bit)."""
    return np.array(
        [1 if (action_idx >> i) & 1 == 0 else -1 for i in range(n)],
        dtype=np.float64
    )

def get_sampler_and_backend():
    load_dotenv()
    IBM_TOKEN = os.getenv("IBMQ_TOKEN", "")
    IBM_BACKEND = os.getenv("IBMQ_BACKEND", "ibm_fez")
    
    if IBM_TOKEN:
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
            service = QiskitRuntimeService(channel="ibm_quantum_platform", token=IBM_TOKEN)
            backend = service.backend(IBM_BACKEND)
            sampler = Sampler(backend=backend)
            log.info("QRL: Connected to IBM Quantum backend: %s", IBM_BACKEND)
            return sampler
        except Exception as e:
            log.warning("QRL: IBM Quantum backend failed (%s). Falling back to local simulation.", e)
            
    from qiskit.primitives import StatevectorSampler
    log.info("QRL: Using local StatevectorSampler (noise-free simulation).")
    return StatevectorSampler()

def get_probabilities(sampler, qc, n_qubits):
    qc_meas = qc.copy()
    qc_meas.measure_all()
    job = sampler.run([qc_meas])
    result = job.result()
    counts = result[0].data.meas.get_counts()
    
    probs = np.zeros(2 ** n_qubits)
    total_shots = sum(counts.values())
    if total_shots == 0:
        return probs
    for bitstr, count in counts.items():
        idx = int(bitstr, 2)
        probs[idx] = count / total_shots
    return probs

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
    sampler = get_sampler_and_backend()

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
        probs = get_probabilities(sampler, qc, n_qubits)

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
            prob_plus = get_probabilities(sampler, qc_plus, n_qubits)[action_idx]

            theta_minus = theta.copy()
            theta_minus[i] -= epsilon
            qc_minus = ansatz.assign_parameters(theta_minus)
            prob_minus = get_probabilities(sampler, qc_minus, n_qubits)[action_idx]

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
        log.info(f"QRL ep {ep}/{episodes} | Energy {best_e}")

    return {
        "best_energy": best_e,
        "best_spins": best_spins.tolist() if best_spins is not None else [],
        "convergence_iters": conv_iter,
        "energy_curve": curve,
    }
