"""
Metrics, CSV export and text reporting.

Defines the :class:`SimulationResult` container used across the project and
the step-response performance metrics every control engineer cares about:
overshoot, rise time, settling time and steady-state error.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np


@dataclass
class SimulationResult:
    """Time-series output of one closed-loop run.

    All arrays share the same length and time base.
    """

    times: np.ndarray        # seconds
    setpoints: np.ndarray     # commanded value
    measurements: np.ndarray  # process variable (system output)
    controls: np.ndarray      # actuator signal sent to the plant
    errors: np.ndarray        # setpoint - measurement

    @property
    def initial_value(self) -> float:
        return float(self.measurements[0])

    @property
    def setpoint(self) -> float:
        # Setpoint is constant in these simulations.
        return float(self.setpoints[-1])


def compute_metrics(result: SimulationResult) -> dict[str, float]:
    """Compute standard step-response metrics from a simulation result.

    Returns a dict with:
        overshoot_pct      peak excursion past setpoint, % of the step size
        rise_time_s        10 % → 90 % rise time of the step
        settling_time_s    time to enter and stay within a ±2 % band
        steady_state_error residual error averaged over the final 5 % of time
        peak_value         maximum process value reached
    """
    t = result.times
    y = result.measurements
    sp = result.setpoint
    y0 = result.initial_value
    step = sp - y0  # size (and sign) of the commanded change

    metrics: dict[str, float] = {}

    # --- Peak / overshoot --------------------------------------------------
    if step >= 0:
        peak = float(np.max(y))
        overshoot = (peak - sp) / step * 100.0 if step != 0 else 0.0
    else:
        peak = float(np.min(y))
        overshoot = (sp - peak) / abs(step) * 100.0 if step != 0 else 0.0
    metrics["peak_value"] = peak
    metrics["overshoot_pct"] = max(0.0, overshoot)

    # --- Steady-state error: average over the last 5 % of the run ----------
    tail = max(1, int(0.05 * len(y)))
    steady_value = float(np.mean(y[-tail:]))
    metrics["steady_state_error"] = sp - steady_value

    # --- Rise time: 10 % → 90 % of the step -------------------------------
    metrics["rise_time_s"] = _rise_time(t, y, y0, step)

    # --- Settling time: last exit from a ±2 % band around setpoint --------
    metrics["settling_time_s"] = _settling_time(t, y, sp, step)

    return metrics


def _rise_time(t: np.ndarray, y: np.ndarray, y0: float, step: float) -> float:
    """Time for the response to travel from 10 % to 90 % of the step."""
    if step == 0:
        return float("nan")
    y10 = y0 + 0.1 * step
    y90 = y0 + 0.9 * step

    # For a rising step we look for upward crossings; for falling, downward.
    if step > 0:
        idx10 = np.argmax(y >= y10)
        idx90 = np.argmax(y >= y90)
    else:
        idx10 = np.argmax(y <= y10)
        idx90 = np.argmax(y <= y90)

    # argmax returns 0 if the threshold is never crossed — treat as "never".
    if idx90 <= idx10:
        return float("nan")
    return float(t[idx90] - t[idx10])


def _settling_time(t: np.ndarray, y: np.ndarray, sp: float, step: float) -> float:
    """Last time the response is outside a ±2 % (of step) band around sp."""
    if step == 0:
        return float("nan")
    band = 0.02 * abs(step)
    outside = np.abs(y - sp) > band
    if not np.any(outside):
        return 0.0
    last_outside = int(np.max(np.nonzero(outside)))
    # Settling occurs one sample after the final excursion outside the band.
    if last_outside + 1 < len(t):
        return float(t[last_outside + 1])
    return float("nan")  # never settled within the simulation horizon


def export_csv(result: SimulationResult, path: str) -> None:
    """Write the full time series to a CSV file."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["time_s", "setpoint", "output", "error", "control_signal"]
        )
        rows = zip(
            result.times,
            result.setpoints,
            result.measurements,
            result.errors,
            result.controls,
        )
        for t, sp, y, e, u in rows:
            writer.writerow(
                [f"{t:.4f}", f"{sp:.4f}", f"{y:.4f}", f"{e:.4f}", f"{u:.4f}"]
            )


def build_report(
    result: SimulationResult,
    gains: dict[str, float],
    system_name: str,
    output_unit: str = "",
) -> str:
    """Render a human-readable performance summary as text."""
    m = compute_metrics(result)
    unit = f" {output_unit}".rstrip()

    def fmt(value: float, suffix: str = "") -> str:
        return "n/a" if np.isnan(value) else f"{value:.3f}{suffix}"

    lines = [
        "=" * 52,
        f" PID PERFORMANCE REPORT — {system_name.upper()} SYSTEM",
        "=" * 52,
        f" Gains      : Kp={gains['kp']}  Ki={gains['ki']}  Kd={gains['kd']}",
        f" Setpoint   : {result.setpoint:.3f}{unit}",
        f" Start value: {result.initial_value:.3f}{unit}",
        "-" * 52,
        f" Overshoot          : {fmt(m['overshoot_pct'], ' %')}",
        f" Rise time (10-90%) : {fmt(m['rise_time_s'], ' s')}",
        f" Settling time (±2%): {fmt(m['settling_time_s'], ' s')}",
        f" Steady-state error : {fmt(m['steady_state_error'], unit)}",
        f" Peak value         : {fmt(m['peak_value'], unit)}",
        "=" * 52,
    ]
    return "\n".join(lines)
