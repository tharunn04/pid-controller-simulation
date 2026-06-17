"""
All matplotlib plotting for the PID simulator.

    plot_simulation  – response vs setpoint, control signal, tracking error
    plot_bode        – open-loop gain & phase vs frequency
    plot_comparison  – P vs PI vs PID responses overlaid on one axis
"""

from __future__ import annotations

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import control as ct

from report import SimulationResult
from systems import System


def plot_simulation(
    result: SimulationResult,
    system: System,
    gains: dict[str, float],
    show: bool = True,
):
    """Three stacked panels: system response, control signal, tracking error."""
    fig = plt.figure(figsize=(12, 8))
    fig.suptitle(
        f"PID Control — {system.name.title()} System  |  "
        f"Kp={gains['kp']}  Ki={gains['ki']}  Kd={gains['kd']}",
        fontsize=13,
        fontweight="bold",
    )
    gs = gridspec.GridSpec(3, 1, hspace=0.45)
    unit = f" ({system.output_unit})" if system.output_unit else ""

    # --- System response ---
    ax1 = fig.add_subplot(gs[0])
    ax1.axhline(
        result.setpoint, color="red", linewidth=1.4, linestyle="--",
        label=f"Setpoint ({result.setpoint:g})",
    )
    ax1.plot(result.times, result.measurements, color="steelblue",
             linewidth=1.8, label=system.output_label)
    ax1.set_ylabel(f"{system.output_label}{unit}")
    ax1.set_title("System Response")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)

    # --- Control signal ---
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(result.times, result.controls, color="darkorange", linewidth=1.6)
    ax2.set_ylabel(system.control_label)
    ax2.set_title("Control Signal")
    lo, hi = system.output_limits
    margin = 0.05 * (hi - lo)
    ax2.set_ylim(lo - margin, hi + margin)
    ax2.grid(True, alpha=0.3)

    # --- Tracking error ---
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(result.times, result.errors, color="mediumpurple", linewidth=1.6)
    ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax3.set_ylabel(f"Error{unit}")
    ax3.set_xlabel("Time (s)")
    ax3.set_title("Tracking Error")
    ax3.grid(True, alpha=0.3)

    if show:
        plt.show()
    return fig


def plot_bode(system: System, show: bool = True):
    """Open-loop Bode plot (gain in dB and phase in degrees) of the plant."""
    tf = system.transfer_function()

    # Sample the frequency response over a sensible decade range.
    omega = np.logspace(-3, 2, 800)
    mag, phase, omega = ct.frequency_response(tf, omega)
    mag_db = 20 * np.log10(mag)
    phase_deg = np.degrees(np.unwrap(phase))

    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(
        f"Bode Plot — {system.name.title()} System (open loop)",
        fontsize=13, fontweight="bold",
    )

    ax_mag.semilogx(omega, mag_db, color="steelblue", linewidth=1.8)
    ax_mag.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_title("Gain")
    ax_mag.grid(True, which="both", alpha=0.3)

    ax_phase.semilogx(omega, phase_deg, color="darkorange", linewidth=1.8)
    ax_phase.set_ylabel("Phase (degrees)")
    ax_phase.set_xlabel("Frequency (rad/s)")
    ax_phase.set_title("Phase")
    ax_phase.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_comparison(
    results: dict[str, SimulationResult],
    system: System,
    show: bool = True,
):
    """Overlay several controller responses (e.g. P vs PI vs PID) on one axis.

    ``results`` maps a label ("P", "PI", "PID", ...) to its SimulationResult.
    """
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.suptitle(
        f"Controller Comparison — {system.name.title()} System",
        fontsize=13, fontweight="bold",
    )
    unit = f" ({system.output_unit})" if system.output_unit else ""

    # Setpoint reference (identical across runs).
    any_result = next(iter(results.values()))
    ax.axhline(
        any_result.setpoint, color="red", linewidth=1.4, linestyle="--",
        label=f"Setpoint ({any_result.setpoint:g})",
    )

    colors = ["steelblue", "seagreen", "darkorange", "mediumpurple"]
    for (label, result), color in zip(results.items(), colors):
        ax.plot(result.times, result.measurements, linewidth=1.8,
                color=color, label=label)

    ax.set_ylabel(f"{system.output_label}{unit}")
    ax.set_xlabel("Time (s)")
    ax.legend(loc="best", title="Controller", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if show:
        plt.show()
    return fig
