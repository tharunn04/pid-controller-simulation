"""
Ziegler-Nichols auto-tuning (the open-loop / step-response method).

The idea: give the system a step input, watch how it responds, and fit a simple
model to that response (gain K, delay L, time constant T). Then the
Ziegler-Nichols table gives you starting values for Kp, Ki and Kd.

I find K, L and T by drawing a tangent line at the steepest part of the
response curve, which is the classic way to do it by hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from systems import System


@dataclass
class FOPDTModel:
    """Identified first-order-plus-dead-time parameters."""

    K: float  # process gain (output units per % input)
    L: float  # dead time [s]
    T: float  # time constant [s]


@dataclass
class ZNGains:
    """A recommended gain set for one controller type."""

    controller: str          # "P", "PI" or "PID"
    kp: float
    ki: float
    kd: float

    def as_dict(self) -> dict[str, float]:
        return {"kp": self.kp, "ki": self.ki, "kd": self.kd}


def identify_fopdt(
    system: System,
    step_input: float | None = None,
    duration: float | None = None,
    dt: float = 0.05,
) -> FOPDTModel:
    """Run an open-loop step test and fit an FOPDT model to the response.

    The step is applied from rest; ``duration`` defaults to long enough for a
    first-order lag to reach steady state (~8 time constants is plenty).
    """
    system.reset()

    # Drive the actuator to full scale for a clear, well-excited response.
    if step_input is None:
        step_input = system.output_limits[1]
    if duration is None:
        duration = 200.0  # generous; trimmed implicitly once at steady state

    n = int(duration / dt) + 1
    t = np.zeros(n)
    y = np.zeros(n)

    y0 = system.measurement
    for i in range(n):
        t[i] = i * dt
        y[i] = system.measurement
        system.step(step_input, dt)

    return _fit_tangent(t, y, y0, step_input)


def _fit_tangent(
    t: np.ndarray, y: np.ndarray, y0: float, step_input: float
) -> FOPDTModel:
    """Tangent-at-inflection fit of K, L, T from a reaction curve."""
    y_ss = float(np.mean(y[-max(1, len(y) // 20):]))  # final 5 % average
    delta_y = y_ss - y0
    K = delta_y / step_input if step_input != 0 else 0.0

    # Inflection point = sample of maximum slope.
    slopes = np.gradient(y, t)
    infl = int(np.argmax(np.abs(slopes)))
    max_slope = slopes[infl]

    if max_slope == 0:
        # Degenerate (no response) — return a safe, sluggish model.
        return FOPDTModel(K=K or 1e-6, L=t[1] if len(t) > 1 else 0.1, T=1.0)

    # Tangent line through (t[infl], y[infl]) with slope max_slope:
    #   crosses y = y0  at  t = L            (dead time)
    #   crosses y = y_ss at t = L + T        → T = delta_y / max_slope
    L = t[infl] - (y[infl] - y0) / max_slope
    T = delta_y / max_slope

    # Numerical guards: keep parameters physical / positive.
    L = max(L, t[1] if len(t) > 1 else 1e-3)
    T = max(T, 1e-3)
    return FOPDTModel(K=K, L=L, T=T)


def ziegler_nichols(model: FOPDTModel) -> dict[str, ZNGains]:
    """Apply the Z–N open-loop table to an FOPDT model.

    Returns recommended P, PI and PID gain sets.  The table is expressed in
    terms of controller gain Kc and integral/derivative times Ti, Td; we
    convert to the parallel-form gains used by :class:`PIDController`
    (Ki = Kc/Ti,  Kd = Kc·Td).
    """
    K, L, T = model.K, model.L, model.T
    # Reaction rate parameter; KL/T appears in every row of the Z–N table.
    base = T / (K * L) if (K * L) != 0 else 0.0

    def make(name: str, kc: float, ti: float, td: float) -> ZNGains:
        ki = kc / ti if ti else 0.0
        kd = kc * td
        return ZNGains(name, round(kc, 4), round(ki, 4), round(kd, 4))

    return {
        "P": make("P", 1.0 * base, float("inf"), 0.0),
        "PI": make("PI", 0.9 * base, 3.0 * L, 0.0),
        "PID": make("PID", 1.2 * base, 2.0 * L, 0.5 * L),
    }


def autotune(system: System, dt: float = 0.05) -> tuple[FOPDTModel, dict[str, ZNGains]]:
    """Convenience wrapper: identify the plant, then recommend gains."""
    model = identify_fopdt(system, dt=dt)
    return model, ziegler_nichols(model)


def format_recommendations(model: FOPDTModel, gains: dict[str, ZNGains]) -> str:
    """Pretty-print the identified model and recommended gains."""
    lines = [
        "Ziegler–Nichols auto-tune (open-loop reaction curve)",
        "-" * 52,
        f"  Identified FOPDT model:  K={model.K:.4f}  "
        f"L={model.L:.3f}s  T={model.T:.3f}s",
        "-" * 52,
        f"  {'Type':<5}{'Kp':>12}{'Ki':>12}{'Kd':>12}",
    ]
    for g in gains.values():
        lines.append(f"  {g.controller:<5}{g.kp:>12}{g.ki:>12}{g.kd:>12}")
    lines.append("-" * 52)
    return "\n".join(lines)
