"""
PID controller core.

A discrete-time PID controller with output saturation and anti-windup.
The controller is system-agnostic: it only ever sees a measurement and a
timestep, and returns a control signal clamped to the configured limits.
"""

from __future__ import annotations


class PIDController:
    """Discrete PID controller with clamping anti-windup.

    The control law (parallel form) is:

        u(t) = Kp * e(t) + Ki * ∫e(t)dt + Kd * de(t)/dt

    where e(t) = setpoint - measurement.

    Anti-windup
    -----------
    When the output saturates against ``output_limits`` the integrator can
    keep accumulating error it cannot act on ("integral windup"), producing
    large overshoot once the error finally reverses.  We prevent this with
    *conditional integration*: the integral term is only committed when the
    unsaturated output lies strictly inside the limits.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        setpoint: float,
        output_limits: tuple[float, float] = (0.0, 100.0),
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.output_min, self.output_max = output_limits

        # Internal state, reset between runs.
        self._integral: float = 0.0
        self._prev_error: float = 0.0

    def compute(self, measurement: float, dt: float) -> float:
        """Return the control output for the current measurement and timestep.

        Parameters
        ----------
        measurement : float
            The latest process variable (e.g. temperature, speed, level).
        dt : float
            Timestep in seconds since the previous call.
        """
        error = self.setpoint - measurement

        # Derivative on the error.  Guard against dt == 0.
        derivative = (error - self._prev_error) / dt if dt > 0 else 0.0

        p_term = self.kp * error
        d_term = self.kd * derivative

        # Tentatively advance the integral, then decide whether to keep it.
        tentative_integral = self._integral + error * dt
        i_term = self.ki * tentative_integral

        output = p_term + i_term + d_term

        # Conditional integration: only accumulate while we are not saturated.
        if self.output_min < output < self.output_max:
            self._integral = tentative_integral

        self._prev_error = error

        # Saturate the output to the actuator's physical range.
        return max(self.output_min, min(self.output_max, output))

    def reset(self) -> None:
        """Clear integral and derivative history (call before a fresh run)."""
        self._integral = 0.0
        self._prev_error = 0.0

    @property
    def gains(self) -> dict[str, float]:
        return {"kp": self.kp, "ki": self.ki, "kd": self.kd}

    def __repr__(self) -> str:
        return (
            f"PIDController(kp={self.kp}, ki={self.ki}, kd={self.kd}, "
            f"setpoint={self.setpoint})"
        )
