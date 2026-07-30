import json
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s  [%(levelname)s]  %(message)s")
log = logging.getLogger(__name__)

# Output files
CONV_FIG = "benchmark_convergence.png"
SCHED_FIG = "benchmark_schedules.png"
COMP_FIG = "benchmark_comparison.png"

# The algorithms we expect
ALGOS = {
    "vqe": "VQE",
    "exact": "Exact",
    "ga": "GA",
    "sa": "SA",
    "qrl": "QRL",
    "drqn": "DRQN"
}

def load_results():
    results = {}
    for algo, label in ALGOS.items():
        filepath = Path(f"predict_results_{algo}.json")
        if filepath.exists():
            with open(filepath, "r") as f:
                results[algo] = json.load(f)
            log.info(f"Loaded {filepath}")
        else:
            log.warning(f"File {filepath} not found. Skipping {label}.")
    return results

def plot_convergence(results):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Algorithm Convergence & Energy Trajectories", fontsize=16, fontweight="bold")
    
    axes = axes.flatten()
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]
    
    for idx, (algo, label) in enumerate(ALGOS.items()):
        ax = axes[idx]
        if algo not in results:
            ax.set_visible(False)
            continue
            
        data = results[algo]
        
        # Determine the curve to plot
        curve = None
        ylabel = "Energy"
        if "convergence_curve" in data and data["convergence_curve"]:
            curve = data["convergence_curve"]
        elif "energy_curve" in data and data["energy_curve"]:
            curve = data["energy_curve"]
        elif "loss_curve" in data and data["loss_curve"]:
            curve = data["loss_curve"]
            ylabel = "Loss"
            
        if curve:
            ax.plot(curve, color=colors[idx % len(colors)], linewidth=2, label=label)
            ax.set_title(f"{label} - {ylabel}")
            ax.set_xlabel("Iterations")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend()
        else:
            # Exact algorithm or no curve
            ax.text(0.5, 0.5, "No Convergence Curve", ha='center', va='center', alpha=0.5)
            ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
            
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(CONV_FIG, dpi=200, bbox_inches="tight")
    log.info(f"Saved {CONV_FIG}")

def plot_schedules(results):
    # Determine grid size based on available results
    num_algos = len(results)
    if num_algos == 0:
        return
        
    cols = 2
    rows = (num_algos + 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 4))
    fig.suptitle("Predicted Hardware Schedules (48 Intervals)", fontsize=16, fontweight="bold")
    
    if num_algos > 1:
        axes = axes.flatten()
    else:
        axes = [axes]
        
    x = np.arange(48)
    
    for idx, (algo, data) in enumerate(results.items()):
        ax = axes[idx]
        
        pump = data.get("next_day_pump_array", [])
        led = data.get("next_day_led_array", [])
        ac = data.get("next_day_ac_array", [])
        
        if not pump:
            continue
            
        # We step plot them with offsets so they don't overlap completely
        ax.step(x, np.array(pump, dtype=int) * 0.8 + 2, where='post', label="Pump", color="#4C72B0", linewidth=2.5)
        ax.step(x, np.array(led, dtype=int) * 0.8 + 1, where='post', label="LED", color="#DD8452", linewidth=2.5)
        ax.step(x, np.array(ac, dtype=int) * 0.8, where='post', label="AC", color="#55A868", linewidth=2.5)
        
        ax.set_title(ALGOS[algo])
        ax.set_yticks([0.4, 1.4, 2.4])
        ax.set_yticklabels(["AC", "LED", "Pump"])
        ax.set_xlabel("Time Interval (30 min blocks)")
        ax.set_ylim(-0.2, 3.2)
        ax.set_xlim(0, 48)
        
        # Shade the daytime (intervals 20 to 31)
        ax.axvspan(20, 31, color='gold', alpha=0.1, label='Daytime Window')
        
        ax.grid(axis='x', alpha=0.3)
        if idx == 0:
            ax.legend(loc='upper right')

    # Hide any empty subplots
    for idx in range(len(results), len(axes)):
        axes[idx].set_visible(False)
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(SCHED_FIG, dpi=200, bbox_inches="tight")
    log.info(f"Saved {SCHED_FIG}")

def plot_comparisons(results):
    if not results:
        return
        
    labels = [ALGOS[a] for a in results.keys()]
    energies = [data["eigenvalue"] for data in results.values()]
    powers = [data["estimated_power_w"] for data in results.values()]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Algorithm Performance Comparison", fontsize=16, fontweight="bold")
    
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]
    
    # Plot Energy
    bars1 = ax1.bar(labels, energies, color=colors[:len(labels)], alpha=0.8)
    ax1.set_title("Ground-State Energy (Lower is Better)")
    ax1.set_ylabel("Eigenvalue")
    ax1.grid(axis='y', alpha=0.3)
    ax1.axhline(0, color='black', linewidth=1)
    
    # Plot Power
    bars2 = ax2.bar(labels, powers, color=colors[:len(labels)], alpha=0.8)
    ax2.set_title("Estimated Day Power (Watts)")
    ax2.set_ylabel("Power (W)")
    ax2.grid(axis='y', alpha=0.3)
    
    # Add exact values on top of bars
    for bar in bars1:
        yval = bar.get_height()
        offset = 0.05 if yval > 0 else -0.05
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + offset, f"{yval:.4f}", ha='center', va='bottom' if yval > 0 else 'top', fontsize=10)
        
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 50, f"{yval:.1f}W", ha='center', va='bottom', fontsize=10)
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(COMP_FIG, dpi=200, bbox_inches="tight")
    log.info(f"Saved {COMP_FIG}")

def main():
    log.info("Starting benchmark plotting engine...")
    results = load_results()
    
    if not results:
        log.error("No predict_results files found! Run predict_all_algorithms.py first.")
        return
        
    plot_convergence(results)
    plot_schedules(results)
    plot_comparisons(results)
    log.info("All graphs generated successfully.")

if __name__ == "__main__":
    main()