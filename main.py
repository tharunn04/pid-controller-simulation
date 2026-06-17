"""
PID Controller Simulation — command-line entry point.

Examples
--------
Run the motor system with explicit gains and show all plots:
    python main.py --system motor --kp 2.0 --ki 0.5 --kd 1.0

Auto-tune gains with Ziegler–Nichols, then simulate with them:
    python main.py --system temperature --autotune

Compare P vs PI vs PID on one graph and export the PID run to CSV:
    python main.py --system tank --compare --csv tank_run.csv

Add a Bode plot of the open-loop plant:
    python main.py --system motor --bode
"""

from __future__ import annotations

import argparse

import numpy as np

import plotting
from pid_controller import PIDController
from report import SimulationResult, build_report, export_csv
from systems import SYSTEMS, System, make_system
from tuning import autotune, format_recommendations


def run_simulation(
    system: System,
    pid: PIDController,
    duration: float,
    dt: float,
    noise: float = 0.0,
) -> SimulationResult:
    """Run one closed-loop simulation and collect the time series.

    The discrete control loop each step is:
        1. read the current output  y_k  (+ sensor noise, if any)
        2. compute control          u_k = PID(y_k)
        3. apply it to the plant     y_{k+1} = system.step(u_k)

    ``noise`` is the standard deviation of Gaussian sensor noise added to the
    reading the controller sees, which makes the simulation more realistic
    (real sensors are never perfectly clean).
    """
    system.reset()
    pid.reset()

    times: list[float] = []
    setpoints: list[float] = []
    measurements: list[float] = []
    controls: list[float] = []
    errors: list[float] = []

    t = 0.0
    while t <= duration:
        # The controller only ever sees the (noisy) sensor reading.
        y = system.measurement
        if noise > 0.0:
            y += np.random.normal(0.0, noise)
        u = pid.compute(y, dt)

        times.append(t)
        setpoints.append(pid.setpoint)
        measurements.append(y)
        controls.append(u)
        errors.append(pid.setpoint - y)

        system.step(u, dt)
        t = round(t + dt, 10)  # guard against floating-point drift

    return SimulationResult(
        times=np.array(times),
        setpoints=np.array(setpoints),
        measurements=np.array(measurements),
        controls=np.array(controls),
        errors=np.array(errors),
    )


def run_comparison(
    system: System,
    kp: float,
    ki: float,
    kd: float,
    setpoint: float,
    duration: float,
    dt: float,
    noise: float = 0.0,
) -> dict[str, SimulationResult]:
    """Run P-only, PI and full PID with the same gains for an apples-to-apples
    comparison.  Each variant simply zeroes the terms it doesn't use."""
    variants = {
        "P only": (kp, 0.0, 0.0),
        "PI": (kp, ki, 0.0),
        "PID": (kp, ki, kd),
    }
    results: dict[str, SimulationResult] = {}
    for label, (p, i, d) in variants.items():
        pid = PIDController(p, i, d, setpoint, system.output_limits)
        results[label] = run_simulation(system, pid, duration, dt, noise)
    return results


def _save_fig(fig, system_name: str, kind: str) -> str:
    """Save a figure to '<system>_<kind>.png' and return the filename."""
    filename = f"{system_name}_{kind}.png"
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    return filename


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate and tune PID controllers on several plants.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--system", choices=list(SYSTEMS), default="temperature",
                        help="Which plant to control")
    parser.add_argument("--kp", type=float, default=2.0, help="Proportional gain")
    parser.add_argument("--ki", type=float, default=0.5, help="Integral gain")
    parser.add_argument("--kd", type=float, default=1.0, help="Derivative gain")
    parser.add_argument("--setpoint", type=float, default=None,
                        help="Target value (defaults to the system's own)")
    parser.add_argument("--duration", type=float, default=60.0,
                        help="Simulation duration (s)")
    parser.add_argument("--dt", type=float, default=0.1, help="Timestep (s)")
    parser.add_argument("--noise", type=float, default=0.0, metavar="STD",
                        help="Std-dev of Gaussian sensor noise (0 = clean)")

    parser.add_argument("--autotune", action="store_true",
                        help="Auto-tune gains with Ziegler–Nichols, then run")
    parser.add_argument("--compare", action="store_true",
                        help="Overlay P vs PI vs PID on one graph")
    parser.add_argument("--bode", action="store_true",
                        help="Also show an open-loop Bode plot")
    parser.add_argument("--csv", type=str, default=None, metavar="FILE",
                        help="Export the PID run's time series to CSV")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip interactive plots (still prints report)")
    parser.add_argument("--save", action="store_true",
                        help="Save plots as PNG files instead of opening windows")
    args = parser.parse_args()

    # When saving to PNG, switch matplotlib to a non-interactive backend so no
    # blocking windows open. Must happen before pyplot draws anything.
    if args.save:
        import matplotlib
        matplotlib.use("Agg")

    # Fixed seed so noisy runs are reproducible from one run to the next.
    np.random.seed(0)

    system = make_system(args.system)
    setpoint = args.setpoint if args.setpoint is not None else system.default_setpoint
    show = not args.no_plot and not args.save

    kp, ki, kd = args.kp, args.ki, args.kd
    saved_files: list[str] = []

    # --- Optional Ziegler–Nichols auto-tuning -----------------------------
    if args.autotune:
        model, recommendations = autotune(system)
        print(format_recommendations(model, recommendations))
        pid_gains = recommendations["PID"]
        kp, ki, kd = pid_gains.kp, pid_gains.ki, pid_gains.kd
        print(f"\nUsing PID recommendation: Kp={kp}  Ki={ki}  Kd={kd}\n")

    # --- Comparison mode ---------------------------------------------------
    if args.compare:
        results = run_comparison(system, kp, ki, kd, setpoint,
                                 args.duration, args.dt, args.noise)
        fig = plotting.plot_comparison(results, system, show=show)
        if args.save:
            saved_files.append(_save_fig(fig, args.system, "comparison"))
        # Report on the full-PID variant.
        result = results["PID"]
    else:
        pid = PIDController(kp, ki, kd, setpoint, system.output_limits)
        result = run_simulation(system, pid, args.duration, args.dt, args.noise)
        fig = plotting.plot_simulation(result, system,
                                       {"kp": kp, "ki": ki, "kd": kd}, show=show)
        if args.save:
            saved_files.append(_save_fig(fig, args.system, "response"))

    # --- Bode plot (optional) ---------------------------------------------
    if args.bode:
        fig = plotting.plot_bode(system, show=show)
        if args.save:
            saved_files.append(_save_fig(fig, args.system, "bode"))

    # --- CSV export (optional) --------------------------------------------
    if args.csv:
        export_csv(result, args.csv)
        print(f"Saved simulation data to '{args.csv}'")

    # --- Performance report ------------------------------------------------
    print(build_report(result, {"kp": kp, "ki": ki, "kd": kd},
                        system.name, system.output_unit))

    if saved_files:
        print("\nSaved plots:")
        for path in saved_files:
            print(f"  {path}")


if __name__ == "__main__":
    main()
