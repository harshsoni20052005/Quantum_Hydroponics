import argparse
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp

# Import common functions and config
from run_quantum import run_vqe, decode_result, POWER_BASELINE, TOTAL_BASELINE_W, ALPHA, BETA, HEALTH_THRESHOLD

# Import all solvers
from algorithms.ga import genetic_algorithm
from algorithms.sa import simulated_annealing
from algorithms.exact import brute_force_minimum
from algorithms.qrl import quantum_reinforcement_learning
from algorithms.drqn_qcontrol import drqn_quantum_control

logging.basicConfig(level=logging.INFO, format="%(asctime)s  [%(levelname)s]  %(message)s")
log = logging.getLogger(__name__)

def build_custom_hamiltonian(health_index: float, health_diff: float) -> SparsePauliOp:
    c0 = ALPHA * (POWER_BASELINE["pump_w"] / TOTAL_BASELINE_W)
    c1 = ALPHA * (POWER_BASELINE["led_w"] / TOTAL_BASELINE_W)
    c2 = ALPHA * (POWER_BASELINE["ac_w"] / TOTAL_BASELINE_W)
    
    c01 = 0.05
    c12 = 0.05
    c02 = 0.05
    
    deficit = max(0.0, HEALTH_THRESHOLD - health_index)
    
    multiplier = 1.0
    if health_diff < 0:
        multiplier = 1.0 + (abs(health_diff) * 10.0)
    elif health_diff > 0:
        multiplier = max(0.5, 1.0 - (health_diff * 5.0))
        
    c02 += BETA * deficit * 2.5 * multiplier
    c12 += BETA * deficit * 1.5 * multiplier
    c01 += BETA * deficit * 1.0 * multiplier
    
    hamiltonian = SparsePauliOp.from_list([
        ("IIZ", c0),
        ("IZI", c1),
        ("ZII", c2),
        ("IZZ", c01),
        ("ZZI", c12),
        ("ZIZ", c02),
    ])
    return hamiltonian

def spins_to_hw(spins):
    """Convert classical spins [+1, -1] into hardware state."""
    # spin -1.0 means ON/HIGH (bit 1). spin +1.0 means OFF/LOW (bit 0).
    return {
        "pump_on": bool(spins[0] == -1.0),
        "led_high": bool(spins[1] == -1.0),
        "ac_on": bool(spins[2] == -1.0)
    }

def get_estimated_power(hw):
    return (
        (POWER_BASELINE["pump_w"] if hw["pump_on"] else POWER_BASELINE["pump_w"] * 0.05)
        + (POWER_BASELINE["led_w"] if hw["led_high"] else POWER_BASELINE["led_w"] * 0.15)
        + (POWER_BASELINE["ac_w"] if hw["ac_on"] else 0.0)
    )

def build_48_interval_arrays(hw_state):
    pump_array, led_array, ac_array = [], [], []
    for i in range(48):
        # Daytime 10:00 to 15:30 (intervals 20 to 31 inclusive)
        if 20 <= i <= 31:
            pump_array.append(bool(hw_state["pump_on"]))
            led_array.append(bool(hw_state["led_high"]))
            ac_array.append(bool(hw_state["ac_on"]))
        else:
            pump_array.append(False)
            led_array.append(False)
            ac_array.append(False)
    return pump_array, led_array, ac_array

def save_algo_result(algo_name, output, target_date, health_diff, final_health):
    output["parameters_used"] = {
        "target_date": target_date,
        "health_difference": float(health_diff),
        "final_health": float(final_health)
    }
    
    predict_file = f"predict_results_{algo_name}.json"
    with open(predict_file, "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"Saved {algo_name} results to {predict_file}")

def main(target_date: str):
    log.info(f"Analyzing data for date: {target_date}")
    
    input_file = Path("tulsi_synthetic_data.xlsx")
    if not input_file.exists():
        log.error(f"{input_file} not found! Run generate_data.py first.")
        return
        
    df_sheet2 = pd.read_excel(input_file, sheet_name='Sheet2')
    
    if 'Date' in df_sheet2.columns:
        df_sheet2['Date'] = df_sheet2['Date'].ffill()
    
    df_sheet2['Date_Str'] = pd.to_datetime(df_sheet2['Date']).dt.strftime('%Y-%m-%d')
    day_data = df_sheet2[df_sheet2['Date_Str'] == target_date]
    if day_data.empty:
        log.warning(f"No data found for {target_date}")
        return
        
    health_indices = day_data['Piant-Health-Index (0.00-1.0)'].dropna().values
    if len(health_indices) >= 2:
        health_diff = health_indices[-1] - health_indices[0]
        final_health = health_indices[-1]
    elif len(health_indices) == 1:
        health_diff = 0.0
        final_health = health_indices[0]
    else:
        health_diff = 0.0
        final_health = 0.72
        
    hamiltonian = build_custom_hamiltonian(final_health, health_diff)
    log.info(f"Daytime Hamiltonian formulated:\n{hamiltonian}")

    # 1. VQE
    log.info("Running VQE...")
    vqe_result, ansatz = run_vqe(hamiltonian)
    vqe_output = decode_result(vqe_result, ansatz)
    p_arr, l_arr, ac_arr = build_48_interval_arrays(vqe_output["hardware_state"])
    vqe_output["next_day_pump_array"] = p_arr
    vqe_output["next_day_led_array"] = l_arr
    vqe_output["next_day_ac_array"] = ac_arr
    save_algo_result("vqe", vqe_output, target_date, health_diff, final_health)

    # 2. Exact
    log.info("Running Exact Brute Force...")
    ex_energy, ex_spins = brute_force_minimum(hamiltonian)
    ex_hw = spins_to_hw(ex_spins)
    p_arr, l_arr, ac_arr = build_48_interval_arrays(ex_hw)
    ex_output = {
        "eigenvalue": float(ex_energy),
        "hardware_state": ex_hw,
        "label": f"Pump={'ON' if ex_hw['pump_on'] else 'OFF'}  LED={'HIGH' if ex_hw['led_high'] else 'LOW'}  AC={'ON' if ex_hw['ac_on'] else 'OFF'}",
        "estimated_power_w": get_estimated_power(ex_hw),
        "next_day_pump_array": p_arr,
        "next_day_led_array": l_arr,
        "next_day_ac_array": ac_arr
    }
    save_algo_result("exact", ex_output, target_date, health_diff, final_health)

    # 3. GA
    log.info("Running Genetic Algorithm...")
    ga_raw = genetic_algorithm(hamiltonian)
    ga_hw = spins_to_hw(ga_raw["best_spins"])
    p_arr, l_arr, ac_arr = build_48_interval_arrays(ga_hw)
    ga_output = {
        "eigenvalue": float(ga_raw["best_energy"]),
        "hardware_state": ga_hw,
        "label": f"Pump={'ON' if ga_hw['pump_on'] else 'OFF'}  LED={'HIGH' if ga_hw['led_high'] else 'LOW'}  AC={'ON' if ga_hw['ac_on'] else 'OFF'}",
        "estimated_power_w": get_estimated_power(ga_hw),
        "convergence_iters": ga_raw.get("convergence_iters"),
        "energy_curve": ga_raw.get("energy_curve"),
        "next_day_pump_array": p_arr,
        "next_day_led_array": l_arr,
        "next_day_ac_array": ac_arr
    }
    save_algo_result("ga", ga_output, target_date, health_diff, final_health)

    # 4. SA
    log.info("Running Simulated Annealing...")
    sa_raw = simulated_annealing(hamiltonian)
    sa_hw = spins_to_hw(sa_raw["best_spins"])
    p_arr, l_arr, ac_arr = build_48_interval_arrays(sa_hw)
    sa_output = {
        "eigenvalue": float(sa_raw["best_energy"]),
        "hardware_state": sa_hw,
        "label": f"Pump={'ON' if sa_hw['pump_on'] else 'OFF'}  LED={'HIGH' if sa_hw['led_high'] else 'LOW'}  AC={'ON' if sa_hw['ac_on'] else 'OFF'}",
        "estimated_power_w": get_estimated_power(sa_hw),
        "energy_curve": sa_raw.get("energy_curve"),
        "next_day_pump_array": p_arr,
        "next_day_led_array": l_arr,
        "next_day_ac_array": ac_arr
    }
    save_algo_result("sa", sa_output, target_date, health_diff, final_health)

    # 5. QRL
    log.info("Running Quantum Reinforcement Learning...")
    try:
        qrl_raw = quantum_reinforcement_learning(hamiltonian)
        qrl_hw = spins_to_hw(qrl_raw["best_spins"])
        p_arr, l_arr, ac_arr = build_48_interval_arrays(qrl_hw)
        qrl_output = {
            "eigenvalue": float(qrl_raw["best_energy"]),
            "hardware_state": qrl_hw,
            "label": f"Pump={'ON' if qrl_hw['pump_on'] else 'OFF'}  LED={'HIGH' if qrl_hw['led_high'] else 'LOW'}  AC={'ON' if qrl_hw['ac_on'] else 'OFF'}",
            "estimated_power_w": get_estimated_power(qrl_hw),
            "loss_curve": qrl_raw.get("loss_curve"),
            "energy_curve": qrl_raw.get("energy_curve"),
            "next_day_pump_array": p_arr,
            "next_day_led_array": l_arr,
            "next_day_ac_array": ac_arr
        }
        save_algo_result("qrl", qrl_output, target_date, health_diff, final_health)
    except Exception as e:
        log.error(f"QRL failed: {e}")

    # 6. DRQN
    log.info("Running DRQN Quantum Control...")
    try:
        drqn_raw = drqn_quantum_control(hamiltonian)
        drqn_hw = spins_to_hw(drqn_raw["best_spins"])
        p_arr, l_arr, ac_arr = build_48_interval_arrays(drqn_hw)
        drqn_output = {
            "eigenvalue": float(drqn_raw["best_energy"]),
            "hardware_state": drqn_hw,
            "label": f"Pump={'ON' if drqn_hw['pump_on'] else 'OFF'}  LED={'HIGH' if drqn_hw['led_high'] else 'LOW'}  AC={'ON' if drqn_hw['ac_on'] else 'OFF'}",
            "estimated_power_w": get_estimated_power(drqn_hw),
            "loss_curve": drqn_raw.get("loss_curve"),
            "next_day_pump_array": p_arr,
            "next_day_led_array": l_arr,
            "next_day_ac_array": ac_arr
        }
        save_algo_result("drqn", drqn_output, target_date, health_diff, final_health)
    except Exception as e:
        log.error(f"DRQN failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default="2026-07-16", help="Date in YYYY-MM-DD format")
    args = parser.parse_args()
    main(args.date)
