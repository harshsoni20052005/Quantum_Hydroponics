# Quantum Hardware Usage Guide

This document outlines exactly which scripts within the `Quantum-Hydroponics_Research` project actively connect to and execute jobs on real IBM Quantum hardware (e.g., `ibm_fez`) versus utilizing local simulations.

## Files Using Real Quantum Hardware

The following files establish connections to the IBM Quantum Cloud using the `qiskit-ibm-runtime` primitives (`Estimator` or `Sampler`).

### 1. `run_quantum.py`
- **When it runs:** When executed directly (e.g., `python run_quantum.py`), or whenever its `run_vqe_optimization()` function is imported and called by other scripts.
- **How it uses hardware:** It initializes a `QiskitRuntimeService` and uses the `RuntimeEstimator` primitive. It submits the hardware-efficient `RealAmplitudes` Ansatz and the biological Hamiltonian to the real quantum backend to find the ground-state energy iteratively using the SPSA optimizer.

### 2. `algorithms/qrl.py`
- **When it runs:** When the `quantum_reinforcement_learning()` function is executed as part of the quantum RL training loop.
- **How it uses hardware:** It connects to the `QiskitRuntimeService` and uses the `SamplerV2` primitive. During every episode, it submits multiple measurement circuits (for finite-difference parameter shifts) to the real quantum backend to evaluate probabilities for the REINFORCE policy gradient updates. 
- *Note: Running this on real hardware takes significant time due to the thousands of circuits generated per training run.*

### 3. `predict_all_algorithms.py`
- **When it runs:** When benchmarking all optimization algorithms against each other.
- **How it uses hardware:** It indirectly triggers the quantum hardware by importing and calling the `run_vqe()` pipeline from `run_quantum.py` for its VQE evaluation step.

### 4. `predict_next_day.py`
- **When it runs:** When generating the hardware state predictions for the next day.
- **How it uses hardware:** It imports `run_vqe()` from `run_quantum.py`, triggering a connection to the IBM Quantum service to find the optimal hardware state dynamically based on the current conditions.

### 5. `exexcuter.py`
- **When it runs:** When executing the full system pipeline.
- **How it uses hardware:** It is a master orchestrator script that uses Python's `subprocess` to execute `run_quantum.py` (which subsequently connects to the hardware) as part of its automated workflow.

---

## Files NOT Using Real Hardware
- **`algorithms/drqn_qcontrol.py`**: This is a fully classical PyTorch neural network (Deep Recurrent Q-Network). Although it solves the quantum-formulated Hamiltonian, it does not build or run quantum circuits, so it requires no quantum hardware.
- **`generate_data.py`**: A classical script used purely to generate and model synthetic biological data (the digital twin).
- **`algorithms/ga.py`, `algorithms/sa.py`, `algorithms/exact.py`**: Classical optimization algorithms (Genetic Algorithm, Simulated Annealing, Brute Force).

--predict_next_day.py does use the real quantum hardware.

Under the hood, it imports the VQE optimization routine from run_quantum.py. This means when you run it, it successfully connects to the IBM Cloud to figure out the optimal state of the hydroponic farm for the specific upcoming day.
