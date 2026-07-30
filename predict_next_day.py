import argparse
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp

# Import VQE components from existing module
from run_quantum import run_vqe, decode_result, POWER_BASELINE, TOTAL_BASELINE_W, ALPHA, BETA, HEALTH_THRESHOLD

logging.basicConfig(level=logging.INFO, format="%(asctime)s  [%(levelname)s]  %(message)s")
log = logging.getLogger(__name__)

def build_custom_hamiltonian(health_index: float, health_diff: float) -> SparsePauliOp:
    # Base costs based on updated wattages (Pump=18, LED=40, AC=3100)
    c0 = ALPHA * (POWER_BASELINE["pump_w"] / TOTAL_BASELINE_W)
    c1 = ALPHA * (POWER_BASELINE["led_w"] / TOTAL_BASELINE_W)
    c2 = ALPHA * (POWER_BASELINE["ac_w"] / TOTAL_BASELINE_W)
    
    c01 = 0.05
    c12 = 0.05
    c02 = 0.05
    
    # Standard deficit penalty
    deficit = max(0.0, HEALTH_THRESHOLD - health_index)
    
    # Custom multiplier based on health difference: if dropping, heavily penalize.
    multiplier = 1.0
    if health_diff < 0:
        multiplier = 1.0 + (abs(health_diff) * 10.0)  # scale up penalty
    elif health_diff > 0:
        multiplier = max(0.5, 1.0 - (health_diff * 5.0))
        
    c02 += BETA * deficit * 2.5 * multiplier
    c12 += BETA * deficit * 1.5 * multiplier
    c01 += BETA * deficit * 1.0 * multiplier
    
    hamiltonian = SparsePauliOp.from_list([
        ("IIZ", c0),    # Z₀ Pump
        ("IZI", c1),    # Z₁ LED
        ("ZII", c2),    # Z₂ AC
        ("IZZ", c01),
        ("ZZI", c12),
        ("ZIZ", c02),
    ])
    return hamiltonian

def main(target_date: str):
    log.info(f"Analyzing data for date: {target_date}")
    
    input_file = Path("tulsi_synthetic_data.xlsx")
    if not input_file.exists():
        log.error(f"{input_file} not found! Run generate_data.py first.")
        return
        
    df_sheet2 = pd.read_excel(input_file, sheet_name='Sheet2')
    
    # Extract health diff and states for the date
    if 'Date' in df_sheet2.columns:
        df_sheet2['Date'] = df_sheet2['Date'].ffill()
    
    # Filter by date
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
        
    log.info(f"Final Health: {final_health:.4f}, Health Diff: {health_diff:.4f}")
    
    # Build custom hamiltonian
    hamiltonian = build_custom_hamiltonian(final_health, health_diff)
    log.info(f"Daytime Hamiltonian formulated:\n{hamiltonian}")
    
    # Run VQE to determine optimal daytime hardware state
    result, ansatz = run_vqe(hamiltonian)
    output = decode_result(result, ansatz)
    
    # Construct 48-interval schedule
    # Daytime is 10:00 to 15:30 -> intervals 20 to 31 (inclusive, total 12 intervals)
    pump_array = []
    led_array = []
    ac_array = []
    
    opt_pump = output["hardware_state"]["pump_on"]
    opt_led = output["hardware_state"]["led_high"]
    opt_ac = output["hardware_state"]["ac_on"]
    
    for i in range(48):
        if 20 <= i <= 31:
            pump_array.append(opt_pump)
            led_array.append(opt_led)
            ac_array.append(opt_ac)
        else:
            # Nighttime: everything is forced OFF
            pump_array.append(False)
            led_array.append(False)
            ac_array.append(False)
            
    output["next_day_pump_array"] = pump_array
    output["next_day_led_array"] = led_array
    output["next_day_ac_array"] = ac_array
    
    output["parameters_used"] = {
        "target_date": target_date,
        "health_difference": float(health_diff),
        "final_health": float(final_health)
    }
    
    predict_file = "predict_results.json"
    with open(predict_file, "w") as f:
        json.dump(output, f, indent=2)
        
    log.info(f"Predicted state arrays saved to {predict_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default="2026-07-16", help="Date in YYYY-MM-DD format")
    args = parser.parse_args()
    main(args.date)
