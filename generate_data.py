# """
# 1_generate_data.py
# ──────────────────
# Hydroponic Digital Twin — Synthetic Dataset Generator

# Simulates a multi-week hydroponic growth cycle for Ocimum tenuiflorum (Tulsi) by:
#   • Reading the template from 'tulsi_data_file.xlsx'
#   • Generating realistic, correlated time-series sensor streams to fill the template
#   • Injecting controlled sensor dropouts and noise artefacts
#   • Deriving the composite Plant Health Index (H) using fuzzy logic 
#     (50% weight to chlorophyll, rest distributed among pH, TDS, Temp, Humidity)
#   • Exporting the final dataset to a multi-sheet Excel file matching the specific
#     Tulsi data format requirements.

# Author  : Hybrid Quantum-Classical CPS Research Group
# License : MIT
# """

# from __future__ import annotations

# import logging
# import random
# from pathlib import Path

# import numpy as np
# import pandas as pd

# # ─────────────────────────────────────────────
# # Logging
# # ─────────────────────────────────────────────
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s  [%(levelname)s]  %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S",
# )
# log = logging.getLogger(__name__)

# # ─────────────────────────────────────────────
# # Simulation hyper-parameters
# # ─────────────────────────────────────────────
# RANDOM_SEED          = 42
# DROPOUT_PROBABILITY  = 0.03        # 3 % sensor dropout rate
# INPUT_FILE           = Path("tulsi_data_file.xlsx")
# OUTPUT_FILE          = Path("tulsi_synthetic_data.xlsx")

# # Hardware power envelopes (Watts)
# PUMP_POWER_RANGE     = (25.0,  60.0)
# LED_POWER_RANGE      = (80.0, 200.0)
# AC_POWER_RANGE   = (40.0, 120.0)

# # Environmental operating ranges (optimal)
# PH_RANGE             = (5.5,  7.0)
# EC_RANGE             = (1.0,  3.5)   # mS/cm
# AMBIENT_TEMP_RANGE   = (18.0, 28.0)  # °C
# WATER_TEMP_RANGE     = (18.0, 24.0)  # °C
# HUMIDITY_RANGE       = (55.0, 85.0)  # %

# # Biological thresholds for Tulsi
# CHLOROPHYLL_RANGE    = (0.2,  0.99)  # normalized 0 to 1 score

# np.random.seed(RANDOM_SEED)
# random.seed(RANDOM_SEED)

# # ─────────────────────────────────────────────
# # Helper: smooth correlated signal
# # ─────────────────────────────────────────────
# def _smooth_signal(
#     n: int,
#     low: float,
#     high: float,
#     noise_std: float = 0.02,
#     trend_strength: float = 0.0,
# ) -> np.ndarray:
#     mid   = (low + high) / 2.0
#     scale = (high - low) / 2.0

#     innovations = np.random.normal(0, noise_std * scale, size=n)
#     trend       = np.linspace(0, trend_strength * scale, n)
#     raw         = np.cumsum(innovations) + mid + trend

#     # Ornstein–Uhlenbeck mean reversion
#     ou = np.empty(n)
#     ou[0] = mid
#     theta, sigma = 0.05, noise_std * scale
#     for t in range(1, n):
#         ou[t] = ou[t - 1] + theta * (mid - ou[t - 1]) + sigma * np.random.randn()

#     return np.clip(ou, low, high)

# # ─────────────────────────────────────────────
# # Digital Twin: signal synthesis on template
# # ─────────────────────────────────────────────
# def generate_synthetic_data(df_sheet1: pd.DataFrame, df_sheet2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
#     log.info("Generating synthetic data based on template…")

#     n_steps = len(df_sheet1)
    
#     # Leave Date untouched on Sheet1
        
#     # Generate time series for Sheet 1
#     pump_power  = _smooth_signal(n_steps, *PUMP_POWER_RANGE,  noise_std=0.015)
#     led_power   = _smooth_signal(n_steps, *LED_POWER_RANGE,   noise_std=0.020)
#     ac_power= _smooth_signal(n_steps, *AC_POWER_RANGE,noise_std=0.018)

#     # For realistic led power, let's just make it lower periodically
#     led_power = np.where(np.arange(n_steps) % 48 < 16, led_power * 0.15, led_power)

#     pump_state = np.where(pump_power > PUMP_POWER_RANGE[0] + 5, 1, 0)
#     led_state = np.where(led_power > LED_POWER_RANGE[0] + 10, 1, 0)
#     ac_state = np.where(ac_power > AC_POWER_RANGE[0] + 10, 1, 0)

#     ambient_temp = _smooth_signal(n_steps, *AMBIENT_TEMP_RANGE, noise_std=0.012)
#     water_temp   = _smooth_signal(n_steps, *WATER_TEMP_RANGE,   noise_std=0.008)
#     humidity     = _smooth_signal(n_steps, *HUMIDITY_RANGE,     noise_std=0.020)
    
#     power_usage_wh = (pump_power + led_power + ac_power) * 0.5

#     df_sheet1["AC_State (1/0)"] = ac_state
#     df_sheet1[" LED_State (1/0)"] = led_state
#     df_sheet1[" Pump_State (1/0)"] = pump_state
#     df_sheet1[" Air_Temp (degrees C)"] = np.round(ambient_temp, 3)
#     df_sheet1["Water_Temp  (degrees C)    "] = np.round(water_temp, 3)
#     df_sheet1[" Humidity (%)"] = np.round(humidity, 3)
#     df_sheet1["Power_Usage (Wh)"] = np.round(power_usage_wh, 2)
    
#     # Dropouts for sheet 1
#     for col in [" Air_Temp (degrees C)", "Water_Temp  (degrees C)    ", " Humidity (%)"]:
#         mask = np.random.rand(n_steps) < DROPOUT_PROBABILITY
#         df_sheet1.loc[mask, col] = np.nan

#     # Now for Sheet 2
#     n_steps_2 = len(df_sheet2)
    
#     # Leave Date untouched on Sheet2
        
#     ph = _smooth_signal(n_steps_2, *PH_RANGE, noise_std=0.010, trend_strength=0.1)
#     ec = _smooth_signal(n_steps_2, *EC_RANGE, noise_std=0.015, trend_strength=-0.05)
#     tds_ppm = ec * 500
    
#     air_temp_2 = _smooth_signal(n_steps_2, *AMBIENT_TEMP_RANGE, noise_std=0.012)
#     humidity_2 = _smooth_signal(n_steps_2, *HUMIDITY_RANGE, noise_std=0.020)
    
#     # Growth trend for chlorophyll
#     growth_days = np.linspace(0, 1, n_steps_2) ** 0.7
#     chlorophyll = (
#         CHLOROPHYLL_RANGE[0]
#         + (CHLOROPHYLL_RANGE[1] - CHLOROPHYLL_RANGE[0]) * (0.8 * growth_days + 0.2)
#         + np.random.normal(0, 0.02, n_steps_2)
#     )
#     chlorophyll = np.clip(chlorophyll, *CHLOROPHYLL_RANGE)
    
#     # Photo number remains untouched from the template
    
#     df_sheet2["pH (0-14)"] = np.round(ph, 4)
#     df_sheet2["TDS (ppm)"] = np.round(tds_ppm, 1)
#     df_sheet2["Air_Temp (deg C)"] = np.round(air_temp_2, 3)
#     df_sheet2["Humidity (%)"] = np.round(humidity_2, 3)
#     df_sheet2["Chlorophyll Score(0.00-0.99)"] = np.round(chlorophyll, 4)

#     # Fuzzy Plant Health Index
#     # pH optimal around 6.25 (range 5.5 to 7.0, let's normalize distance from 6.25 max delta 1.5)
#     ph_score = np.clip(1.0 - np.abs(ph - 6.25) / 1.5, 0.0, 1.0)
#     # TDS optimal around 1125 (EC 2.25)
#     tds_score = np.clip(1.0 - np.abs(tds_ppm - 1125) / 750, 0.0, 1.0)
#     # Air Temp optimal around 23
#     temp_score = np.clip(1.0 - np.abs(air_temp_2 - 23.0) / 10.0, 0.0, 1.0)
#     # Humidity optimal around 70
#     hum_score = np.clip(1.0 - np.abs(humidity_2 - 70.0) / 25.0, 0.0, 1.0)
    
#     # 50% weight to chlorophyll, rest 12.5% each
#     health_index = (
#         0.500 * chlorophyll + 
#         0.125 * ph_score + 
#         0.125 * tds_score + 
#         0.125 * temp_score + 
#         0.125 * hum_score
#     )
#     df_sheet2["Piant-Health-Index (0.00-1.0)"] = np.round(health_index, 4)
    
#     # Dropouts for sheet 2
#     for col in ["pH (0-14)", "TDS (ppm)", "Air_Temp (deg C)", "Humidity (%)"]:
#         mask = np.random.rand(n_steps_2) < DROPOUT_PROBABILITY
#         df_sheet2.loc[mask, col] = np.nan

#     return df_sheet1, df_sheet2

# # ─────────────────────────────────────────────
# # Entry point
# # ─────────────────────────────────────────────
# def main() -> None:
#     if not INPUT_FILE.exists():
#         log.error("Template file %s not found!", INPUT_FILE)
#         return
        
#     log.info("Loading template %s...", INPUT_FILE)
#     df_sheet1 = pd.read_excel(INPUT_FILE, sheet_name='Sheet1')
#     df_sheet2 = pd.read_excel(INPUT_FILE, sheet_name='Sheet2')
    
#     df_sheet1, df_sheet2 = generate_synthetic_data(df_sheet1, df_sheet2)
    
#     log.info("Writing synthetic dataset to %s...", OUTPUT_FILE)
#     with pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl') as writer:
#         df_sheet1.to_excel(writer, sheet_name='Sheet1', index=False)
#         df_sheet2.to_excel(writer, sheet_name='Sheet2', index=False)
        
#     log.info("Dataset successfully saved to %s", OUTPUT_FILE)

# if __name__ == "__main__":
#     main()