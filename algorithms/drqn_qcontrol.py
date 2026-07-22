import random
from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from qiskit.quantum_info import SparsePauliOp

from .utils import hamiltonian_energy

def decode_action(action_idx: int, n: int = 3) -> np.ndarray:
    """Decode integer 0..2^n-1 into a spin array of +1 (0 bit) and -1 (1 bit)."""
    return np.array(
        [1 if (action_idx >> i) & 1 == 0 else -1 for i in range(n)],
        dtype=np.float64
    )

class DRQN(nn.Module):
    """
    Deep Recurrent Q-Network using LSTM.
    """
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor, hidden=None):
        out, hidden = self.lstm(x, hidden)
        # out[:, -1, :] takes the output of the last time step
        return self.fc(out[:, -1, :]), hidden

def drqn_quantum_control(
    hamiltonian: SparsePauliOp,
    episodes: int = 300,
    seq_len: int = 4,
    n_qubits: int = 3,
    convergence_tol: float = 1e-5
) -> dict[str, Any]:
    """
    Memory-based Deep RL agent for solving the quantum control QUBO problem.
    Observes history of (action, energy) over a sliding window (POMDP).
    """
    n_actions = 2 ** n_qubits
    input_size = n_actions + 1   # one-hot action + scalar energy
    hidden_size = 32
    
    device = torch.device("cpu")
    model = DRQN(input_size, hidden_size, n_actions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    
    best_e = float("inf")
    best_spins = None
    curve = []
    conv_iter = episodes
    prev_best = float("inf")
    
    # Hyperparameters
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.95
    gamma = 0.9
    
    # History buffer for the LSTM window
    history = deque(maxlen=seq_len)
    
    # Pre-fill history with dummy actions
    for _ in range(seq_len):
        dummy_action = np.zeros(n_actions)
        dummy_action[random.randint(0, n_actions - 1)] = 1.0
        dummy_energy = 0.0
        history.append(np.concatenate([dummy_action, [dummy_energy]]))
        
    hidden = None
    
    for ep in range(1, episodes + 1):
        # 1. Prepare current state window
        state_np = np.array(history, dtype=np.float32)
        state_t = torch.tensor(state_np).unsqueeze(0).to(device) # shape: (1, seq_len, input_size)
        
        # 2. Action selection (epsilon-greedy)
        if random.random() < epsilon:
            action_idx = random.randint(0, n_actions - 1)
        else:
            with torch.no_grad():
                model.eval()
                q_values, hidden = model(state_t, hidden)
                action_idx = q_values.argmax(dim=1).item()
                
        # 3. Environment interaction
        spins = decode_action(action_idx, n_qubits)
        energy = hamiltonian_energy(spins, hamiltonian)
        reward = -energy
        
        if energy < best_e:
            best_e = energy
            best_spins = spins.copy()
            
        curve.append(best_e)
        
        # 4. Form next state window
        action_onehot = np.zeros(n_actions)
        action_onehot[action_idx] = 1.0
        next_obs = np.concatenate([action_onehot, [energy]])
        history.append(next_obs)
        
        next_state_np = np.array(history, dtype=np.float32)
        next_state_t = torch.tensor(next_state_np).unsqueeze(0).to(device)
        
        # 5. Q-learning update
        model.train()
        q_vals, _ = model(state_t, None)
        next_q_vals, _ = model(next_state_t, None)
        
        target = q_vals.clone().detach()
        target[0, action_idx] = reward + gamma * next_q_vals.max(dim=1)[0].item()
        
        loss = loss_fn(q_vals, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 6. Epsilon decay
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
        # 7. Convergence tracking
        if abs(best_e - prev_best) < convergence_tol and conv_iter == episodes:
            conv_iter = ep
        prev_best = best_e

    return {
        "best_energy": best_e,
        "best_spins": best_spins.tolist() if best_spins is not None else [],
        "convergence_iters": conv_iter,
        "energy_curve": curve,
    }
