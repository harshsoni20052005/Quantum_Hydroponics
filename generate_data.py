"""
1_generate_data.py
──────────────────
Hydroponic Digital Twin — Synthetic Dataset Generator

Simulates a multi-week hydroponic growth cycle for Ocimum tenuiflorum (Tulsi) by:
  • Generating realistic, correlated time-series sensor streams
  • Injecting controlled sensor dropouts and noise artefacts
  • Deriving the composite Plant Health Index (H) from chlorophyll
    and leaf-area sub-indices
  • Exporting the final dataset to a multi-sheet Excel file matching the specific
    Tulsi data format requirements.

Author  : Hybrid Quantum-Classical CPS Research Group
License : MIT
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Simulation hyper-parameters
# ─────────────────────────────────────────────
RANDOM_SEED          = 42
N_DAYS               = 28          # Growth cycle length
SAMPLES_PER_HOUR     = 2           # 2 readings per hour (30 min intervals)
DROPOUT_PROBABILITY  = 0.03        # 3 % sensor dropout rate
OUTPUT_FILE          = Path("tulsi_synthetic_data.xlsx")

# Hardware power envelopes (Watts)
PUMP_POWER_RANGE     = (25.0,  60.0)
LED_POWER_RANGE      = (80.0, 200.0)
COOLER_POWER_RANGE   = (40.0, 120.0)

# Environmental operating ranges
PH_RANGE             = (5.5,  7.0)
EC_RANGE             = (1.0,  3.5)   # mS/cm
AMBIENT_TEMP_RANGE   = (18.0, 28.0)  # °C
WATER_TEMP_RANGE     = (18.0, 24.0)  # °C
HUMIDITY_RANGE       = (55.0, 85.0)  # %

# Biological thresholds for Tulsi
CHLOROPHYLL_RANGE    = (1.5,  4.5)   # mg/g
LEAF_AREA_RANGE      = (20.0, 220.0) # cm²

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────
# Helper: smooth correlated signal
# ─────────────────────────────────────────────
def _smooth_signal(
    n: int,
    low: float,
    high: float,
    noise_std: float = 0.02,
    trend_strength: float = 0.0,
) -> np.ndarray:
    mid   = (low + high) / 2.0
    scale = (high - low) / 2.0

    innovations = np.random.normal(0, noise_std * scale, size=n)
    trend       = np.linspace(0, trend_strength * scale, n)
    raw         = np.cumsum(innovations) + mid + trend

    # Ornstein–Uhlenbeck mean reversion
    ou = np.empty(n)
    ou[0] = mid
    theta, sigma = 0.05, noise_std * scale
    for t in range(1, n):
        ou[t] = ou[t - 1] + theta * (mid - ou[t - 1]) + sigma * np.random.randn()

    return np.clip(ou, low, high)

# ─────────────────────────────────────────────
# Digital Twin: signal synthesis
# ─────────────────────────────────────────────
def simulate_growth_cycle(n_steps: int) -> pd.DataFrame:
    log.info("Simulating %d time steps (%d days)…", n_steps, N_DAYS)

    timestamps = pd.date_range(
        start="2026-07-16 10:00:00",
        periods=n_steps,
        freq="30min",
    )

    # ── Hardware (control) signals
    pump_power  = _smooth_signal(n_steps, *PUMP_POWER_RANGE,  noise_std=0.015)
    led_power   = _smooth_signal(n_steps, *LED_POWER_RANGE,   noise_std=0.020)
    cooler_power= _smooth_signal(n_steps, *COOLER_POWER_RANGE,noise_std=0.018)

    hours       = timestamps.hour.to_numpy()
    night_mask  = (hours >= 22) | (hours < 6)
    led_power   = np.where(night_mask, led_power * 0.15, led_power)

    # Convert continuous power variables to discrete states
    # Base load + 20% threshold to decide if state is 1 (ON/HIGH) or 0 (OFF/LOW)
    pump_state = np.where(pump_power > PUMP_POWER_RANGE[0] + 5, 1, 0)
    led_state = np.where(led_power > LED_POWER_RANGE[0] + 10, 1, 0)
    ac_state = np.where(cooler_power > COOLER_POWER_RANGE[0] + 10, 1, 0)

    # ── Environmental (sensor) signals
    ph          = _smooth_signal(n_steps, *PH_RANGE,          noise_std=0.010, trend_strength=0.1)
    ec          = _smooth_signal(n_steps, *EC_RANGE,           noise_std=0.015, trend_strength=-0.05)
    ambient_temp= _smooth_signal(n_steps, *AMBIENT_TEMP_RANGE, noise_std=0.012)
    water_temp  = _smooth_signal(n_steps, *WATER_TEMP_RANGE,   noise_std=0.008)
    humidity    = _smooth_signal(n_steps, *HUMIDITY_RANGE,     noise_std=0.020)

    # ── Biological metrics
    led_norm    = (led_power  - LED_POWER_RANGE[0])  / (LED_POWER_RANGE[1]  - LED_POWER_RANGE[0])
    temp_stress = np.clip((ambient_temp - 25.0) / 5.0, 0.0, 1.0)

    growth_days = np.linspace(0, 1, n_steps) ** 0.7

    chlorophyll = (
        CHLOROPHYLL_RANGE[0]
        + (CHLOROPHYLL_RANGE[1] - CHLOROPHYLL_RANGE[0])
        * (0.5 * growth_days + 0.3 * led_norm - 0.2 * temp_stress)
        + np.random.normal(0, 0.05, n_steps)
    )
    chlorophyll = np.clip(chlorophyll, *CHLOROPHYLL_RANGE)

    leaf_area   = (
        LEAF_AREA_RANGE[0]
        + (LEAF_AREA_RANGE[1] - LEAF_AREA_RANGE[0])
        * (0.6 * growth_days + 0.2 * (ec - EC_RANGE[0]) / (EC_RANGE[1] - EC_RANGE[0]))
        + np.random.normal(0, 2.5, n_steps)
    )
    leaf_area   = np.clip(leaf_area, *LEAF_AREA_RANGE)

    df = pd.DataFrame({
        "timestamp"              : timestamps,
        "pump_power_w"           : np.round(pump_power, 3),
        "led_power_w"            : np.round(led_power, 3),
        "cooler_power_w"         : np.round(cooler_power, 3),
        "pump_state"             : pump_state,
        "led_state"              : led_state,
        "ac_state"               : ac_state,
        "water_ph"               : np.round(ph, 4),
        "water_ec"               : np.round(ec, 4),
        "ambient_temp"           : np.round(ambient_temp, 3),
        "water_temp"             : np.round(water_temp, 3),
        "humidity"               : np.round(humidity, 3),
        "maceration_chlorophyll" : np.round(chlorophyll, 4),
        "leaf_area_cm2"          : np.round(leaf_area, 3),
    })

    return df

# ─────────────────────────────────────────────
# Sensor dropout injection
# ─────────────────────────────────────────────
SENSOR_COLS = [
    "water_ph", "water_ec", "ambient_temp",
    "water_temp", "humidity",
]

def inject_dropouts(df: pd.DataFrame, p: float = DROPOUT_PROBABILITY) -> pd.DataFrame:
    log.info("Injecting sensor dropouts  (p = %.2f)…", p)
    df = df.copy()
    for col in SENSOR_COLS:
        mask = np.random.rand(len(df)) < p
        df.loc[mask, col] = np.nan
    dropped = df[SENSOR_COLS].isna().sum().sum()
    log.info("  %d dropout cells introduced.", dropped)
    return df

def compute_health_index(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Computing Plant Health Index (H)…")
    chi_norm = (df["maceration_chlorophyll"] - CHLOROPHYLL_RANGE[0]) / (CHLOROPHYLL_RANGE[1] - CHLOROPHYLL_RANGE[0])
    area_norm = (df["leaf_area_cm2"] - LEAF_AREA_RANGE[0]) / (LEAF_AREA_RANGE[1] - LEAF_AREA_RANGE[0])

    chi_norm  = chi_norm.clip(0.0, 1.0)
    area_norm = area_norm.clip(0.0, 1.0)

    health_index = np.sqrt(chi_norm * area_norm)

    df = df.copy()
    df["health_index"] = np.round(health_index, 6)
    return df

# ─────────────────────────────────────────────
# Excel Exporter (Multi-sheet formatting)
# ─────────────────────────────────────────────
def export_to_excel(df: pd.DataFrame) -> None:
    log.info("Formatting data into multi-sheet Excel format…")
    
    # Format times for Sheet 1
    # Example format: "10:00 - 10:30"
    end_times = df["timestamp"] + pd.Timedelta(minutes=30)
    sheet1_time_str = df["timestamp"].dt.strftime('%H:%M') + " - " + end_times.dt.strftime('%H:%M')
    
    # Calculate energy per 30 mins (0.5 hours)
    power_usage_wh = (df["pump_power_w"] + df["led_power_w"] + df["cooler_power_w"]) * 0.5
    
    # Build Sheet 1
    sheet1 = pd.DataFrame({
        '  Date '                     : df["timestamp"].dt.strftime('%Y-%m-%d'),
        '  Time '                     : sheet1_time_str,
        'AC_State (1/0)'              : df["ac_state"],
        ' LED_State (1/0)'            : df["led_state"],
        ' Pump_State (1/0)'           : df["pump_state"],
        ' Air_Temp (degrees C)'       : df["ambient_temp"],
        'Water_Temp  (degrees C)    ' : df["water_temp"],
        ' Humidity (%)'               : df["humidity"],
        'Power_Usage (Wh)'            : np.round(power_usage_wh, 2)
    })
    
    # Convert EC (mS/cm) to TDS (ppm) approximation (x 500)
    tds_ppm = df["water_ec"] * 500
    
    # Build Sheet 2
    sheet2 = pd.DataFrame({
        'Date'              : df["timestamp"].dt.strftime('%Y-%m-%d'),
        'Time'              : df["timestamp"].dt.strftime('%H:%M:%S'),
        'Photo_No'          : [f"IMG_{i:04d}" for i in range(len(df))],
        'pH (0-14)'         : df["water_ph"],
        'TDS (ppm)'         : np.round(tds_ppm, 1),
        'Air_Temp (deg C)'  : df["ambient_temp"],
        'Humidity (%)'      : df["humidity"],
        'PHI_Score (0-1.0)' : df["health_index"]
    })
    
    # Write to Excel
    log.info("Writing %s...", OUTPUT_FILE)
    with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
        sheet1.to_excel(writer, sheet_name='Sheet1', index=False)
        sheet2.to_excel(writer, sheet_name='Sheet2', index=False)
        
    log.info("Dataset successfully saved to %s", OUTPUT_FILE)

# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def main() -> None:
    n_steps = N_DAYS * 24 * SAMPLES_PER_HOUR

    df = simulate_growth_cycle(n_steps)
    df = inject_dropouts(df)
    df = compute_health_index(df)
    
    # Note: we explicitly removed the [0,1] normalisation step because the requested
    # Excel format expects raw physical values (e.g. pH 0-14, Temp in deg C).
    
    export_to_excel(df)

if __name__ == "__main__":
    main()