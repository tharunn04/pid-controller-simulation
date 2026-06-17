# PID Controller Simulation

A Python project I built to learn how PID controllers work. It simulates three
different systems (temperature, a DC motor, and a water tank) and lets you tune
the controller, plot the results, and compare different setups.

![Demo](docs/demo.gif)

## What it does

- Simulates **3 systems**: temperature (heater), DC motor speed, water tank level
- A **PID controller** with the usual P, I, D terms plus anti-windup
- **Ziegler–Nichols auto-tuning** to suggest Kp, Ki, Kd automatically
- Plots: system response vs setpoint, control signal, error, and Bode plots
- Compare **P vs PI vs PID** on the same graph
- Optional **sensor noise** to make the simulation more realistic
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

# add realistic sensor noise (standard deviation 0.6)
python main.py --system temperature --noise 0.6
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

Temperature control with sensor noise turned on (`--noise 0.6`) — the reading
is jittery but the controller still tracks the setpoint:

![Noisy run](docs/noise_demo.png)

## What I learned

This project was mostly about understanding *why* each part of a PID controller
exists. The short version:

- **P (Proportional)** reacts to the current error. Bigger error → bigger push.
  On its own it's fast but always leaves a gap (steady-state error) — you can
  see this clearly in the tank comparison, where P-only flattens out well below
  the target.
- **I (Integral)** adds up past error over time, so even a tiny remaining error
  keeps building correction until it's gone. This is what kills the steady-state
  error that P leaves behind.
- **D (Derivative)** looks at how fast the error is changing and pushes back,
  which damps overshoot and reduces oscillation. The downside is it amplifies
  sensor noise — visible in the noisy control signal above.

**Ziegler–Nichols** is a recipe for picking starting gains instead of guessing.
You poke the system with a step input, measure how it reacts (its gain, delay,
and how fast it responds), then look up Kp/Ki/Kd from a standard table. It
doesn't give perfect tuning, but it gets you in the right ballpark quickly.

**Anti-windup** solves a subtle problem: when the output is maxed out (e.g. the
heater is already at 100%), the integral term keeps growing even though it can't
do anything. Later, when the error finally reverses, that built-up integral
causes a big overshoot. The fix here is to stop accumulating the integral while
the output is saturated.

## Recording a demo GIF

The GIF at the top was made by animating a simulation run with matplotlib's
`FuncAnimation` and saving it with the Pillow writer (see the project history).

To record your own from the live plot windows instead, you can use a screen
recorder:

- **macOS**: press `Cmd + Shift + 5`, record the plot window, then convert the
  `.mov` to a GIF (e.g. with `ffmpeg -i demo.mov demo.gif` or an online tool).
- **Windows**: use the Xbox Game Bar (`Win + G`) or ScreenToGif.
- **Linux**: use Peek or `byzanz-record`.

## Future work

Some things I'd like to add later:

- More tuning methods to compare against Ziegler–Nichols (e.g. Cohen–Coon or a
  simple optimization that minimizes the error).
- A small live/interactive mode with sliders to drag Kp, Ki, Kd and watch the
  response update in real time.
- Disturbance testing — push the system off target mid-run and see how fast the
  controller recovers.
- A few unit tests for the controller and the metrics.

## Notes

Each system is modeled as a simple first-order system and updated step by step.
The PID uses anti-windup so the integral term doesn't blow up when the output
is maxed out. Built with numpy, scipy, matplotlib and the python-control library.

---

**Built by Tharun Pranav** | B.Tech, Electronics and Instrumentation | NIT Rourkela
