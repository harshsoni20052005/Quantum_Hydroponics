"""
4_benchmark.py
───────────────
Classical vs Quantum Benchmark — Optimization Algorithm Comparison

Rigorously benchmarks the VQE framework against classical heuristics:
  • Simulated Annealing  (SA)
  • Genetic Algorithm    (GA)

All algorithms solve the same 3-qubit Ising Hamiltonian for a range of
health-index inputs. Modular implementations are in the `algorithms/` package.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt
import numpy as np

from run_quantum import build_hamiltonian   # type: ignore[import]
from qiskit.quantum_info import SparsePauliOp

from algorithms.exact import brute_force_minimum
from algorithms.sa import simulated_annealing
from algorithms.ga import genetic_algorithm
from algorithms.vqe_stub import vqe_energy_from_results, run_vqe_direct
from algorithms.qrl import quantum_reinforcement_learning
from algorithms.drqn_qcontrol import drqn_quantum_control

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
# Configuration
# ─────────────────────────────────────────────
RESULTS_FILE     = Path("benchmark_results.json")
FIGURE_FILE      = Path("benchmark_summary.png")

HEALTH_TEST_VALS = [0.30, 0.50, 0.70, 0.90]    # range of H to benchmark
N_RUNS           = 5                             # runs per algorithm per H (variance analysis)
RANDOM_SEED      = 42

np.random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────
# Single benchmark run
# ─────────────────────────────────────────────
def _timed_run(fn: Callable, *args, **kwargs) -> tuple[dict[str, Any], float]:
    t0     = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0

def benchmark_one(
    health_index: float,
    hamiltonian:  SparsePauliOp,
) -> dict[str, Any]:
    """
    Run all configured algorithms on a single Hamiltonian and return comparative stats.
    """
    exact_energy, _ = brute_force_minimum(hamiltonian)
    log.info("  Exact ground-state energy: %.6f", exact_energy)

    results = {}

    # ── Simulated Annealing ───────────────────────────────────────────────
    sa_energies, sa_times, sa_conv = [], [], []
    for run in range(N_RUNS):
        np.random.seed(RANDOM_SEED + run)
        res, t  = _timed_run(simulated_annealing, hamiltonian)
        sa_energies.append(res["best_energy"])
        sa_times.append(t)
        sa_conv.append(res["convergence_iters"])

    results["simulated_annealing"] = {
        "best_energy"       : float(np.min(sa_energies)),
        "energy_mean"       : float(np.mean(sa_energies)),
        "energy_std"        : float(np.std(sa_energies)),
        "wall_time_s_mean"  : float(np.mean(sa_times)),
        "convergence_mean"  : float(np.mean(sa_conv)),
        "energy_gap_to_exact": float(np.min(sa_energies) - exact_energy),
    }
    log.info("  SA  best=%.6f  gap=%.6f", results["simulated_annealing"]["best_energy"],
             results["simulated_annealing"]["energy_gap_to_exact"])

    # ── Genetic Algorithm ─────────────────────────────────────────────────
    ga_energies, ga_times, ga_conv = [], [], []
    for run in range(N_RUNS):
        np.random.seed(RANDOM_SEED + run)
        res, t  = _timed_run(genetic_algorithm, hamiltonian)
        ga_energies.append(res["best_energy"])
        ga_times.append(t)
        ga_conv.append(res["convergence_iters"])

    results["genetic_algorithm"] = {
        "best_energy"       : float(np.min(ga_energies)),
        "energy_mean"       : float(np.mean(ga_energies)),
        "energy_std"        : float(np.std(ga_energies)),
        "wall_time_s_mean"  : float(np.mean(ga_times)),
        "convergence_mean"  : float(np.mean(ga_conv)),
        "energy_gap_to_exact": float(np.min(ga_energies) - exact_energy),
    }
    log.info("  GA  best=%.6f  gap=%.6f", results["genetic_algorithm"]["best_energy"],
             results["genetic_algorithm"]["energy_gap_to_exact"])

    # ── QRL ───────────────────────────────────────────────────────────────
    qrl_energies, qrl_times, qrl_conv = [], [], []
    for run in range(N_RUNS):
        np.random.seed(RANDOM_SEED + run)
        res, t  = _timed_run(quantum_reinforcement_learning, hamiltonian)
        qrl_energies.append(res["best_energy"])
        qrl_times.append(t)
        qrl_conv.append(res["convergence_iters"])

    results["qrl"] = {
        "best_energy"       : float(np.min(qrl_energies)),
        "energy_mean"       : float(np.mean(qrl_energies)),
        "energy_std"        : float(np.std(qrl_energies)),
        "wall_time_s_mean"  : float(np.mean(qrl_times)),
        "convergence_mean"  : float(np.mean(qrl_conv)),
        "energy_gap_to_exact": float(np.min(qrl_energies) - exact_energy),
    }
    log.info("  QRL best=%.6f  gap=%.6f", results["qrl"]["best_energy"],
             results["qrl"]["energy_gap_to_exact"])

    # ── DRQN ──────────────────────────────────────────────────────────────
    drqn_energies, drqn_times, drqn_conv = [], [], []
    for run in range(N_RUNS):
        np.random.seed(RANDOM_SEED + run)
        res, t  = _timed_run(drqn_quantum_control, hamiltonian)
        drqn_energies.append(res["best_energy"])
        drqn_times.append(t)
        drqn_conv.append(res["convergence_iters"])

    results["drqn"] = {
        "best_energy"       : float(np.min(drqn_energies)),
        "energy_mean"       : float(np.mean(drqn_energies)),
        "energy_std"        : float(np.std(drqn_energies)),
        "wall_time_s_mean"  : float(np.mean(drqn_times)),
        "convergence_mean"  : float(np.mean(drqn_conv)),
        "energy_gap_to_exact": float(np.min(drqn_energies) - exact_energy),
    }
    log.info("  DRQN best=%.6f gap=%.6f", results["drqn"]["best_energy"],
             results["drqn"]["energy_gap_to_exact"])

    # ── VQE ───────────────────────────────────────────────────────────────
    cached_vqe = vqe_energy_from_results(health_index)
    if cached_vqe is not None:
        vqe_energy = cached_vqe
        vqe_time   = 0.0
        log.info("  VQE  energy=%.6f  (loaded from cache)", vqe_energy)
    else:
        log.info("  Running VQE live for H=%.2f…", health_index)
        res, vqe_time = _timed_run(run_vqe_direct, health_index, hamiltonian)
        vqe_energy    = res["best_energy"]

    results["vqe"] = {
        "best_energy"        : vqe_energy,
        "wall_time_s"        : vqe_time,
        "energy_gap_to_exact": vqe_energy - exact_energy,
    }
    log.info("  VQE best=%.6f  gap=%.6f", vqe_energy, results["vqe"]["energy_gap_to_exact"])

    results["exact_energy"]    = exact_energy
    results["health_index"]    = health_index

    # ── Comparative deltas ────────────────────────────────────────────────
    results["vqe_vs_sa_delta"] = float(
        vqe_energy - results["simulated_annealing"]["best_energy"]
    )
    results["vqe_vs_ga_delta"] = float(
        vqe_energy - results["genetic_algorithm"]["best_energy"]
    )
    results["vqe_vs_qrl_delta"] = float(
        vqe_energy - results["qrl"]["best_energy"]
    )
    results["vqe_vs_drqn_delta"] = float(
        vqe_energy - results["drqn"]["best_energy"]
    )
    return results


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────
def plot_benchmark(all_results: list[dict[str, Any]]) -> None:
    health_vals = [r["health_index"]    for r in all_results]
    
    # ── Extraction ────────────────────────────────────────────────────────
    vqe_gaps    = [r["vqe"]["energy_gap_to_exact"]                          for r in all_results]
    sa_gaps     = [r["simulated_annealing"]["energy_gap_to_exact"]          for r in all_results]
    ga_gaps     = [r["genetic_algorithm"]["energy_gap_to_exact"]            for r in all_results]
    qrl_gaps    = [r["qrl"]["energy_gap_to_exact"]                          for r in all_results]
    drqn_gaps   = [r["drqn"]["energy_gap_to_exact"]                         for r in all_results]
    
    vqe_times   = [r["vqe"]["wall_time_s"]                                  for r in all_results]
    sa_times    = [r["simulated_annealing"]["wall_time_s_mean"]             for r in all_results]
    ga_times    = [r["genetic_algorithm"]["wall_time_s_mean"]               for r in all_results]
    qrl_times   = [r["qrl"]["wall_time_s_mean"]                             for r in all_results]
    drqn_times  = [r["drqn"]["wall_time_s_mean"]                            for r in all_results]
    
    sa_conv     = [r["simulated_annealing"]["convergence_mean"]             for r in all_results]
    ga_conv     = [r["genetic_algorithm"]["convergence_mean"]               for r in all_results]
    qrl_conv    = [r["qrl"]["convergence_mean"]                             for r in all_results]
    drqn_conv   = [r["drqn"]["convergence_mean"]                            for r in all_results]
    
    sa_std      = [r["simulated_annealing"]["energy_std"]                   for r in all_results]
    ga_std      = [r["genetic_algorithm"]["energy_std"]                     for r in all_results]
    qrl_std     = [r["qrl"]["energy_std"]                                   for r in all_results]
    drqn_std    = [r["drqn"]["energy_std"]                                  for r in all_results]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Quantum vs Classical Benchmark — Comprehensive Analysis",
                 fontsize=16, fontweight="bold")
    
    x  = np.arange(len(health_vals))
    w  = 0.15
    colors = {"VQE": "#4C72B0", "SA": "#DD8452", "GA": "#55A868", "QRL": "#C44E52", "DRQN": "#8172B2"}

    # ── Panel 1: Energy gap to exact ground state ─────────────────────────
    ax = axes[0, 0]
    ax.bar(x - 2*w, vqe_gaps,  width=w, label="VQE",                color=colors["VQE"], alpha=0.9)
    ax.bar(x - 1*w, sa_gaps,   width=w, label="Simulated Annealing", color=colors["SA"], alpha=0.9)
    ax.bar(x,       ga_gaps,   width=w, label="Genetic Algorithm",   color=colors["GA"], alpha=0.9)
    ax.bar(x + 1*w, qrl_gaps,  width=w, label="QRL",                 color=colors["QRL"], alpha=0.9)
    ax.bar(x + 2*w, drqn_gaps, width=w, label="DRQN",                color=colors["DRQN"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"H={h}" for h in health_vals])
    ax.set_ylabel("Energy Gap to Exact Minimum (lower = better)")
    ax.set_title("Solution Quality (Accuracy)")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.grid(axis="y", alpha=0.3)

    # ── Panel 2: Wall-clock time ───────────────────────────────────────────
    ax = axes[0, 1]
    ax.bar(x - 2*w, vqe_times,  width=w, label="VQE",                color=colors["VQE"], alpha=0.9)
    ax.bar(x - 1*w, sa_times,   width=w, label="Simulated Annealing", color=colors["SA"], alpha=0.9)
    ax.bar(x,       ga_times,   width=w, label="Genetic Algorithm",   color=colors["GA"], alpha=0.9)
    ax.bar(x + 1*w, qrl_times,  width=w, label="QRL",                 color=colors["QRL"], alpha=0.9)
    ax.bar(x + 2*w, drqn_times, width=w, label="DRQN",                color=colors["DRQN"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"H={h}" for h in health_vals])
    ax.set_ylabel("Wall-clock Time (seconds)")
    ax.set_title("Computational Overhead (Speed)")
    ax.grid(axis="y", alpha=0.3)

    # ── Panel 3: Convergence Iterations ────────────────────────────────────
    ax = axes[1, 0]
    ax.bar(x - 1.5*w, sa_conv,   width=w, label="Simulated Annealing", color=colors["SA"], alpha=0.9)
    ax.bar(x - 0.5*w, ga_conv,   width=w, label="Genetic Algorithm",   color=colors["GA"], alpha=0.9)
    ax.bar(x + 0.5*w, qrl_conv,  width=w, label="QRL",                 color=colors["QRL"], alpha=0.9)
    ax.bar(x + 1.5*w, drqn_conv, width=w, label="DRQN",                color=colors["DRQN"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"H={h}" for h in health_vals])
    ax.set_ylabel("Iterations to Converge")
    ax.set_title("Algorithmic Efficiency (Convergence)")
    ax.grid(axis="y", alpha=0.3)
    
    # ── Panel 4: Standard Deviation (Stability) ───────────────────────────
    ax = axes[1, 1]
    ax.bar(x - 1.5*w, sa_std,   width=w, label="Simulated Annealing", color=colors["SA"], alpha=0.9)
    ax.bar(x - 0.5*w, ga_std,   width=w, label="Genetic Algorithm",   color=colors["GA"], alpha=0.9)
    ax.bar(x + 0.5*w, qrl_std,  width=w, label="QRL",                 color=colors["QRL"], alpha=0.9)
    ax.bar(x + 1.5*w, drqn_std, width=w, label="DRQN",                color=colors["DRQN"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"H={h}" for h in health_vals])
    ax.set_ylabel("Energy Standard Deviation (lower = better)")
    ax.set_title("Reproducibility (Stability)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURE_FILE, dpi=200, bbox_inches="tight")
    log.info("Comprehensive benchmark figure saved → %s", FIGURE_FILE)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
def main() -> None:
    log.info("Starting benchmark over %d health-index values…", len(HEALTH_TEST_VALS))
    all_results = []

    for h in HEALTH_TEST_VALS:
        log.info("═══  H = %.2f  ═══════════════════════════════════", h)
        hamiltonian = build_hamiltonian(h)
        result      = benchmark_one(h, hamiltonian)
        all_results.append(result)

    # ── Summary table ─────────────────────────────────────────────────────
    log.info("\n%s", "=" * 98)
    log.info("%-6s  %-10s  %-10s  %-10s  %-10s  %-10s  %-12s  %-12s  %-12s",
             "H", "VQE_gap", "SA_gap", "GA_gap", "QRL_gap", "DRQN_gap", "VQE_vs_SA", "VQE_vs_GA", "VQE_vs_QRL")
    log.info("-" * 98)
    for r in all_results:
        log.info(
            "%-6.2f  %-10.6f  %-10.6f  %-10.6f  %-10.6f  %-10.6f  %-12.6f  %-12.6f  %-12.6f",
            r["health_index"],
            r["vqe"]["energy_gap_to_exact"],
            r["simulated_annealing"]["energy_gap_to_exact"],
            r["genetic_algorithm"]["energy_gap_to_exact"],
            r["qrl"]["energy_gap_to_exact"],
            r["drqn"]["energy_gap_to_exact"],
            r["vqe_vs_sa_delta"],
            r["vqe_vs_ga_delta"],
            r["vqe_vs_qrl_delta"],
        )
    log.info("=" * 98)

    # ── Persist results ───────────────────────────────────────────────────
    with open(RESULTS_FILE, "w") as fh:
        json.dump(all_results, fh, indent=2)
    log.info("Benchmark results saved → %s", RESULTS_FILE)

    plot_benchmark(all_results)

if __name__ == "__main__":
    main()