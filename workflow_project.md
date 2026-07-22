# Quantum-Hydroponics Workflow & Architecture

This repository contains the methodology and codebase for a **Hybrid Quantum-Classical Cyber-Physical System** designed to optimize a controlled-environment hydroponic **Tulsi** (*Ocimum tenuiflorum*) farm. 

The primary goal is to find the exact hardware operational states (Water Pump, LED Array, Cooler) that strictly minimize electricity consumption without harming the Tulsi plant's health.

Below is a precise breakdown of every script in this project, what they are responsible for, what tools/libraries they use, and what their outputs are upon execution.

---

## 1. `exexcuter.py` (The Orchestrator)
- **Responsibility:** This is the master entry-point script. It executes the core pipeline in sequential order, acting as the controller for the closed-loop system from data generation to quantum simulation and benchmarking.
- **Dependencies/Uses:** Python's standard `subprocess` and `sys` modules.
- **Result on Execution:** It sequentially runs `generate_data.py`, `run_quantum.py`, and `benchmark.py`. If all scripts exit successfully, the entire pipeline is verified working.

---

## 2. `generate_data.py` (The Digital Twin)
- **Responsibility:** Simulates the biological and environmental reality of a hydroponic Tulsi farm over a 28-day growth cycle. It mathematically models how factors like temperature, humidity, and EC affect the plant's health (Plant Health Index or PHI). 
- **Dependencies/Uses:** 
  - `pandas` (for dataframe manipulation)
  - `numpy` (for mathematical noise and bounds clipping)
  - `openpyxl` (for exporting to the final multi-sheet `.xlsx` format).
- **Result on Execution:** Generates the `tulsi_synthetic_data.xlsx` dataset containing two sheets. 
  - **Sheet 1:** Tracks hardware power usage and AC/LED/Pump discrete states alongside environmental factors.
  - **Sheet 2:** Tracks discrete timestamps alongside `TDS (ppm)` and the final scaled `PHI_Score (0-1.0)`.
  - *(Note: This data is generated for analytical reference; the downstream prescriptive optimization algorithms solve the mathematical landscape directly using the Health Index parameter).*

---

## 3. `run_quantum.py` (The Quantum Optimizer)
- **Responsibility:** This is the core prescriptive engine. Given a specific Plant Health Index (e.g., `0.72`), it constructs a mathematical QUBO (Quadratic Unconstrained Binary Optimization) problem that heavily penalizes turning off life-support systems if the plant is unhealthy. It converts this QUBO into an Ising Hamiltonian matrix and utilizes Qiskit's Variational Quantum Eigensolver (VQE) to search for the "ground state" (the lowest energy configuration).
- **Dependencies/Uses:** 
  - `qiskit` (Statevector primitive)
  - `qiskit_algorithms` (VQE, RealAmplitudes Ansatz)
  - `SPSA` (Simultaneous Perturbation Stochastic Approximation optimizer, which is robust to quantum noise).
- **Result on Execution:** Prints the exact, most energy-efficient hardware state (e.g., Pump: ON, LED: LOW, Cooler: OFF) to the terminal. It calculates the minimum eigenvalue and saves the mathematical state vector results to `quantum_results.json`.

---

## 4. `benchmark.py` (The Proving Ground)
- **Responsibility:** A rigorous testing suite designed to prove the efficacy of the Quantum Computer. It tests the exact same optimization problem across 4 different Health Index values (`0.30`, `0.50`, `0.70`, `0.90`) using five completely different computational paradigms.
- **Dependencies/Uses:** 
  - `matplotlib` (for visual charting)
  - Imports all the solver scripts located in the `algorithms/` folder.
- **Result on Execution:** Logs the accuracy ("Energy Gap" to the absolute minimum) and runtime of each algorithm to the terminal. Saves raw statistical data to `benchmark_results.json`, and generates a visual comparison bar chart named `benchmark_summary.png`.

---

## 5. The `algorithms/` Directory (The Competitors)
This module folder contains the individual algorithms that `benchmark.py` pits against each other:
- **`exact.py` (Brute Force):** A classical solver that tests all 8 possible hardware combinations. It serves as the mathematical "Ground Truth" to calculate the Energy Gap of the other heuristics.
- **`sa.py` (Simulated Annealing):** A classical physics-inspired algorithm modeled after the heating and slow cooling of metal to reach a stable state.
- **`ga.py` (Genetic Algorithm):** An evolutionary biology-inspired algorithm that mutates and "breeds" the best hardware configurations over several generations.
- **`qrl.py` (Quantum RL):** A Quantum Machine Learning agent that uses a Policy Gradient (REINFORCE) to update a parameterized quantum circuit over time to find the best state.
- **`drqn_qcontrol.py` (Deep RL):** A Deep Learning PyTorch Long Short-Term Memory (LSTM) model. It learns to optimize the system by remembering past actions and energy states, acting as an AI agent navigating a partially observable environment (POMDP).
- **`vqe_stub.py`:** A helper interface that allows `benchmark.py` to seamlessly execute or fetch results from `run_quantum.py`.
