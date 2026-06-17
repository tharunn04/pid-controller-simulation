# PID Controller Simulation

A Python project I built to learn how PID controllers work. It simulates three
different systems (temperature, a DC motor, and a water tank) and lets you tune
the controller, plot the results, and compare different setups.

## What it does

- Simulates **3 systems**: temperature (heater), DC motor speed, water tank level
- A **PID controller** with the usual P, I, D terms plus anti-windup
- **Ziegler–Nichols auto-tuning** to suggest Kp, Ki, Kd automatically
- Plots: system response vs setpoint, control signal, error, and Bode plots
- Compare **P vs PI vs PID** on the same graph
- Export results to **CSV** and print a summary report (overshoot, rise time, etc.)

## Files

- `main.py` – command line entry point
- `pid_controller.py` – the PID class
- `systems.py` – the 3 system models
- `tuning.py` – Ziegler–Nichols tuning
- `plotting.py` – the plots
- `report.py` – metrics and CSV export

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

```bash
# motor with your own gains
python main.py --system motor --kp 2.0 --ki 0.5 --kd 1.0

# temperature with auto-tuning
python main.py --system temperature --autotune

# compare P vs PI vs PID and save to CSV
python main.py --system tank --compare --csv tank.csv

# add a Bode plot
python main.py --system motor --bode
```

Add `--save` to write the plots as PNG files instead of opening windows, or
`--no-plot` to just print the report. Run `python main.py --help` to see all
the options.

## Some results

Temperature control after auto-tuning:

![Temperature response](docs/temperature_response.png)

P vs PI vs PID on the water tank (P alone never reaches the target):

![Controller comparison](docs/tank_comparison.png)

Bode plot of the motor:

![Motor Bode plot](docs/motor_bode.png)

## Notes

Each system is modeled as a simple first-order system and updated step by step.
The PID uses anti-windup so the integral term doesn't blow up when the output
is maxed out. Built with numpy, scipy, matplotlib and the python-control library.
