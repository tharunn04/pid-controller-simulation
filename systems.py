"""
The three systems we can control: temperature, DC motor, and water tank.

They all share the same System base class so the rest of the code can treat
them the same way. Each one is a simple first-order system with a small time
delay added (real sensors/actuators always have some lag). The delay also makes
the Ziegler-Nichols tuning more realistic.

Each system has:
    step(control, dt)      move the system forward one timestep
    reset()                go back to the starting state
    transfer_function()    used for the Bode plot
"""

from __future__ import annotations

from collections import deque

import control as ct


class System:
    """Common interface shared by every plant model.

    Subclasses set the metadata attributes, implement ``_dynamics`` (the
    first-order lag) and ``transfer_function``.  Dead-time handling and the
    integration bookkeeping live here so subclasses stay focused on physics.
    """

    name: str = "system"
    output_label: str = "Output"        # y-axis for the process variable
    output_unit: str = ""
    control_label: str = "Control"      # y-axis for the actuator signal
    default_setpoint: float = 1.0
    output_limits: tuple[float, float] = (0.0, 100.0)
    dead_time: float = 0.0              # transport delay in seconds

    # Name of the attribute each subclass stores its output in.
    _state_attr: str = ""

    def __init__(self) -> None:
        self._delay_buffer: deque[float] = deque()
        self._buffer_len: int | None = None

    @property
    def measurement(self) -> float:
        """Current process variable (the output the controller observes)."""
        return float(getattr(self, self._state_attr))

    # --- dead-time delay line ---------------------------------------------
    def _delayed(self, control_output: float, dt: float) -> float:
        """Return the control value delayed by ``dead_time`` seconds.

        Implemented as a FIFO of past control samples.  Until the buffer
        fills, the actuator effectively sees zero (the loop hasn't "felt"
        the input yet), which is the correct behaviour for a pure delay.
        """
        if self.dead_time <= 0:
            return control_output
        if self._buffer_len is None:
            self._buffer_len = max(1, round(self.dead_time / dt))
        self._delay_buffer.append(control_output)
        if len(self._delay_buffer) <= self._buffer_len:
            return 0.0
        return self._delay_buffer.popleft()

    def _reset_delay(self) -> None:
        self._delay_buffer.clear()
        self._buffer_len = None

    def _pade_delay(self, order: int = 1) -> ct.TransferFunction:
        """Padé rational approximation of e^{-dead_time·s} for Bode plots."""
        if self.dead_time <= 0:
            return ct.TransferFunction([1.0], [1.0])
        num, den = ct.pade(self.dead_time, order)
        return ct.TransferFunction(num, den)

    # --- to be implemented by subclasses ----------------------------------
    def step(self, control_output: float, dt: float) -> float:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def transfer_function(self) -> ct.TransferFunction:
        raise NotImplementedError


class TemperatureSystem(System):
    """First-order thermal model of a heated enclosure (oven/room) + delay.

    Physics:  thermal_mass * dT/dt = heat_in - heat_loss * (T - T_ambient)

    The actuator is a heater driven 0–100 % of its rated power.
    As a transfer function (about the ambient operating point) this is a
    first-order lag with transport delay:  G(s) = K·e^{-Ls} / (tau*s + 1).
    """

    name = "temperature"
    output_label = "Temperature"
    output_unit = "°C"
    control_label = "Heater Output (%)"
    default_setpoint = 75.0
    output_limits = (0.0, 100.0)
    dead_time = 2.0  # thermometer / transport lag [s]
    _state_attr = "temp"

    def __init__(
        self,
        initial_temp: float = 20.0,
        ambient_temp: float = 20.0,
        thermal_mass: float = 5.0,   # °C·s/W  — larger = slower response
        heat_loss: float = 0.5,      # W/°C    — heat leaking to environment
        heater_power: float = 50.0,  # W at 100 % duty cycle
    ):
        super().__init__()
        self.initial_temp = initial_temp
        self.ambient = ambient_temp
        self.thermal_mass = thermal_mass
        self.heat_loss = heat_loss
        self.heater_power = heater_power
        self.temp = initial_temp

    def step(self, control_output: float, dt: float) -> float:
        u = self._delayed(control_output, dt)
        heat_in = (u / 100.0) * self.heater_power
        heat_out = self.heat_loss * (self.temp - self.ambient)
        self.temp += ((heat_in - heat_out) / self.thermal_mass) * dt
        return self.temp

    def reset(self) -> None:
        self.temp = self.initial_temp
        self._reset_delay()

    def transfer_function(self) -> ct.TransferFunction:
        # K   = (heater_power / 100) / heat_loss   [°C per % duty]
        # tau = thermal_mass / heat_loss           [s]
        k = (self.heater_power / 100.0) / self.heat_loss
        tau = self.thermal_mass / self.heat_loss
        return ct.TransferFunction([k], [tau, 1.0]) * self._pade_delay()


class MotorSystem(System):
    """First-order DC-motor speed model + small delay.

    For speed control the electrical time constant is usually negligible
    next to the mechanical one, giving the classic first-order relation

        omega(s) / V(s) = K·e^{-Ls} / (tau_m * s + 1)

    The actuator here is the applied armature voltage as a 0–100 % command.
    """

    name = "motor"
    output_label = "Speed"
    output_unit = "rad/s"
    control_label = "Voltage Command (%)"
    default_setpoint = 50.0
    output_limits = (0.0, 100.0)
    dead_time = 0.05  # amplifier / sampling lag [s]
    _state_attr = "speed"

    def __init__(
        self,
        gain: float = 0.8,            # rad/s per % command at steady state
        time_constant: float = 3.0,   # mechanical time constant tau_m [s]
        initial_speed: float = 0.0,
    ):
        super().__init__()
        self.gain = gain
        self.time_constant = time_constant
        self.initial_speed = initial_speed
        self.speed = initial_speed

    def step(self, control_output: float, dt: float) -> float:
        u = self._delayed(control_output, dt)
        # tau * dω/dt = K*u - ω   →   forward Euler integration
        d_speed = (self.gain * u - self.speed) / self.time_constant
        self.speed += d_speed * dt
        return self.speed

    def reset(self) -> None:
        self.speed = self.initial_speed
        self._reset_delay()

    def transfer_function(self) -> ct.TransferFunction:
        g = ct.TransferFunction([self.gain], [self.time_constant, 1.0])
        return g * self._pade_delay()


class WaterTankSystem(System):
    """Liquid-level model of a tank with gravity-fed outflow (linearised).

    Mass balance:  A * dh/dt = Qin - Qout,  with linear outflow Qout = h / R.
    The pump (actuator) delivers inflow proportional to its 0–100 % command.

        A*R * dh/dt + h = R * inflow_gain * u
        G(s) = (R * inflow_gain)·e^{-Ls} / (A*R * s + 1)
    """

    name = "tank"
    output_label = "Level"
    output_unit = "m"
    control_label = "Pump Output (%)"
    default_setpoint = 5.0
    output_limits = (0.0, 100.0)
    dead_time = 1.0  # pipe transport lag [s]
    _state_attr = "level"

    def __init__(
        self,
        area: float = 1.0,                # tank cross-sectional area A [m^2]
        outflow_resistance: float = 2.0,  # R: level/flow [m per (m^3/s)]
        inflow_gain: float = 0.05,        # m^3/s per % pump command
        initial_level: float = 0.0,
    ):
        super().__init__()
        self.area = area
        self.resistance = outflow_resistance
        self.inflow_gain = inflow_gain
        self.initial_level = initial_level
        self.level = initial_level

    def step(self, control_output: float, dt: float) -> float:
        u = self._delayed(control_output, dt)
        q_in = self.inflow_gain * u
        q_out = self.level / self.resistance
        self.level += ((q_in - q_out) / self.area) * dt
        self.level = max(0.0, self.level)  # level cannot go negative
        return self.level

    def reset(self) -> None:
        self.level = self.initial_level
        self._reset_delay()

    def transfer_function(self) -> ct.TransferFunction:
        k = self.resistance * self.inflow_gain
        tau = self.area * self.resistance
        return ct.TransferFunction([k], [tau, 1.0]) * self._pade_delay()


# Registry used by the CLI to map --system names to classes.
SYSTEMS: dict[str, type[System]] = {
    "temperature": TemperatureSystem,
    "motor": MotorSystem,
    "tank": WaterTankSystem,
}


def make_system(name: str) -> System:
    """Instantiate a system by its registry name."""
    try:
        return SYSTEMS[name]()
    except KeyError:
        valid = ", ".join(SYSTEMS)
        raise ValueError(f"Unknown system '{name}'. Choose from: {valid}")
