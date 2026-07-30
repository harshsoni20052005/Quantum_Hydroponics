# Quantum Hydroponics Algorithms & Results

This directory contains a suite of optimization and quantum-inspired algorithms designed to find the minimum energy (ground state) of a given problem (represented as a Hamiltonian). They are essentially different approaches to solving a combinatorial optimization problem over Ising spins (+1 or -1).

## 1. The Algorithms

### 1.1. Genetic Algorithm (`ga.py`)
*   **How it works:** A classic evolutionary algorithm. It creates a population of random spin configurations. In each generation, it evaluates their "fitness" (which is negative energy). It selects the best individuals using tournament selection, applies a single-point crossover to combine parents, and randomly flips bits (mutation) to create the next generation. It also uses "elitism" to guarantee the absolute best individuals survive unmodified.
*   **Parameters:**
    *   `hamiltonian`: The problem to evaluate.
    *   `pop_size` (32): Number of configurations per generation.
    *   `max_gen` (200): Total generations to run.
    *   `cx_prob` (0.80) & `mut_prob` (0.10): Probabilities for crossover and mutation.
    *   `elite_k` (4): Number of top individuals carried over.
    *   `convergence_tol` (1e-5): Minimum change in energy to consider converged.
*   **Result:** A dictionary returning `best_energy`, `best_spins` (the optimal +/- 1 array), `convergence_iters` (when it stopped improving), and `energy_curve` (history of best energies).

### 1.2. Simulated Annealing (`sa.py`)
*   **How it works:** Based on the Metropolis-Hastings algorithm (inspired by cooling metals). It starts with a random spin configuration and a high "temperature". At each step, it randomly flips one spin. If the energy decreases, it keeps the change. If the energy *increases*, it might still keep the change based on a probability $\exp(-\Delta E / T)$. Over time, the temperature $T$ cools down, making it less likely to accept worse states, settling into a minimum.
*   **Parameters:**
    *   `t_init` (5.0) & `t_min` (1e-5): Starting and ending temperatures.
    *   `alpha` (0.97): The cooling rate applied per step.
    *   `max_iter` (2000): Maximum iterations.
*   **Result:** A dictionary identical to GA containing `best_energy`, `best_spins`, `convergence_iters`, and `energy_curve`.

### 1.3. Deep Recurrent Q-Network (`drqn_qcontrol.py`)
*   **How it works:** A memory-based Deep Reinforcement Learning approach. Because evaluating one step requires context, it uses an LSTM neural network to observe a sliding window history of the agent's past actions and energies. It learns to predict the expected future rewards (Q-values) for choosing different spin configurations and updates itself using Q-learning and an epsilon-greedy strategy.
*   **Parameters:**
    *   `episodes` (300): Total training iterations.
    *   `seq_len` (4): The size of the LSTM history window.
    *   Internal Hyperparameters: `hidden_size=32`, `epsilon decay`, learning rate `0.01`.
*   **Result:** A dictionary containing `best_energy`, `best_spins`, `convergence_iters`, and `energy_curve`.

### 1.4. Quantum Reinforcement Learning (`qrl.py`)
*   **How it works:** A Quantum Policy Gradient (REINFORCE) algorithm. Instead of a classic neural network, it uses a Parameterized Quantum Circuit (PQC) as its policy network (specifically `RealAmplitudes`). The algorithm evaluates the quantum state probabilities to sample actions, calculates an advantage (reward minus a baseline), and updates the quantum circuit's rotation parameters ($\theta$) using finite-difference gradient ascent to maximize the expected reward.
*   **Parameters:**
    *   `episodes` (300): Number of training steps.
    *   `alpha` (0.1): Learning rate for the gradient step.
    *   `epsilon` (1e-3): Small step used to calculate gradients via finite differences.
*   **Result:** A dictionary containing `best_energy`, `best_spins`, `convergence_iters`, and `energy_curve`.

### 1.5. Exact Brute Force (`exact.py`)
*   **How it works:** It exhaustively enumerates all $2^n$ possible spin combinations, evaluates the energy for every single one, and picks the lowest. It's used as a ground-truth baseline to see how well the other heuristic algorithms performed.
*   **Parameters:** `hamiltonian` and `n_qubits`.
*   **Result:** Directly returns a tuple of `(minimum_energy, best_spin_array)`.

### 1.6. Variational Quantum Eigensolver Stub (`vqe_stub.py`)
*   **How it works:** Provides an interface to run a lightweight Qiskit VQE simulation (`run_vqe_direct`) using a `StatevectorEstimator` and `SPSA` optimizer. It also has a helper function (`vqe_energy_from_results`) to look up previously cached VQE results from a local JSON file (`quantum_results.json`) based on a "health index" to save computation time.
*   **Parameters:** `health_index`, `hamiltonian`.
*   **Result:** Returns a dictionary containing just `{"best_energy": float}`.


## 2. Explanation of `quantum_results.json`

The file `quantum_results.json` (located in the root directory) is the direct output of the main quantum algorithm attempting to find the best hardware settings for the hydroponics system. 

### 2.1. Where it is generated from
It is generated by the **`run_quantum.py`** script.
1. When you execute `run_quantum.py`, it takes a Plant Health Index (which defaults to 0.72).
2. It builds a problem Hamiltonian based on the health index and runs Qiskit's Variational Quantum Eigensolver (VQE). This calculates the most energy-efficient hardware state for the hydroponics setup (Pump, LED, AC).
3. The `main()` function in `run_quantum.py` takes the final results and writes all that data directly into `quantum_results.json`.
4. Other parts of the system, like the `vqe_stub.py` inside the `algorithms` folder, can then read this JSON file to load the cached results instead of running the expensive quantum simulation all over again.

### 2.2. What the JSON contents mean
Here is a breakdown of what each key in `quantum_results.json` means:

#### The Final Answer
*   **`optimal_bitstring`**: `"110"`. This is the raw quantum answer. It's a 3-qubit string where each bit represents a piece of hardware. In Qiskit, bits are read right-to-left:
    *   Rightmost (`0`) = **Pump** (0 means OFF)
    *   Middle (`1`) = **LED** (1 means HIGH)
    *   Leftmost (`1`) = **AC** (1 means ON)
*   **`hardware_state`** & **`label`**: These directly translate the `110` bitstring into human-readable instructions: `Pump=OFF, LED=HIGH, AC=ON`.
*   **`estimated_power_w`**: `232.25`. This is the calculated electricity cost for running the hardware in this state (Pump standby power + LED high power + AC running power).

#### The Quantum Math
*   **`eigenvalue`**: `-0.452...` This is the "energy" of the system in its optimal state. The VQE algorithm's entire job was to minimize this number as much as possible. A lower negative number means a more optimal configuration based on the rules.
*   **`state_probabilities`**: Quantum computers deal with probabilities. At the end of the run, the algorithm has a probability distribution:
    *   `"110"` (the winner) had a **98.5%** chance of being measured.
    *   `"011"` had a **0.9%** chance, and so on.
    *   Because `110` is overwhelmingly the most probable state, the algorithm is very confident it is the best answer.

#### The Algorithm's Journey
*   **`convergence_curve`**: This is a list of exactly 300 numbers (because `SPSA_MAX_ITER` was set to 300). It shows the `eigenvalue` (energy) at every single step of the algorithm's learning process. You can see it starts poorly around `-0.079` and over 300 steps, learns to minimize the energy down to `-0.452`. If you plotted this on a graph, you'd see a learning curve dropping downwards and flattening out.

#### The Initial Inputs
*   **`input_health_index`**: `0.72`. This was the input given to the script. The system's rules (the Hamiltonian) were built around the fact that the plants are currently at 72% health.
*   **`alpha`** (`0.6`) and **`beta`** (`0.4`): These are the weights used to balance the trade-off. 60% of the algorithm's goal was to save electricity (`alpha`), and 40% was to prevent the plant health from dropping into dangerous penalty zones (`beta`).
