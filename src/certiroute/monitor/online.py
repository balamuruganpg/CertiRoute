"""Online score-shift monitor over consecutive, non-overlapping windows of live scores.

Each declared horizon tests at most ``horizon_windows`` windows of ``window_size``
router scores against a frozen reference with ``score_shift``, so the union bound
spends ``alpha`` once per horizon. Under IID traffic with no score shift, the
probability of any alert within one horizon is at most ``alpha``. Autocorrelated
traffic does not inherit that bound, and a score-only test can miss label drift.

States:

- ``observing``: windows are being collected; routing is unchanged.
- ``alert``: a window exceeded the threshold. Cheap routing stops until an operator
  resets the monitor or the process restarts with a new reference.
- ``horizon_exhausted``: every declared window ran without an alert. The horizon's
  false-alarm budget is spent, so cheap routing stops until a new horizon begins.

State is per process and in memory. It is not shared between workers and does not
survive a restart; a restart starts a new horizon.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from math import isfinite
from typing import Literal

from certiroute.monitor.drift import can_alert, score_shift, shift_threshold

MonitorState = Literal["observing", "alert", "horizon_exhausted"]

BLOCKING_REASONS: dict[MonitorState, str | None] = {
    "observing": None,
    "alert": "drift_alert",
    "horizon_exhausted": "monitor_horizon_exhausted",
}


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class ScoreMonitor:
    """Finite-horizon DKW monitor. Call it from one thread (the gateway's event loop)."""

    def __init__(
        self,
        reference: Sequence[float],
        *,
        window_size: int,
        horizon_windows: int,
        alpha: float,
        reference_id: str,
        calibration_id: str,
    ) -> None:
        scores = [float(score) for score in reference]
        if not scores or any(not isfinite(score) or not 0 <= score <= 1 for score in scores):
            raise ValueError("Reference scores must be nonempty, finite and in [0,1].")
        if not can_alert(len(scores), window_size, alpha=alpha, windows=horizon_windows):
            # The statistic is at most 1, so this monitor could never alert.
            raise ValueError("Monitor threshold is at least 1; enlarge the reference or window.")
        self._reference = sorted(scores)
        self.window_size = window_size
        self.horizon_windows = horizon_windows
        self.alpha = alpha
        self.reference_id = reference_id
        self.calibration_id = calibration_id
        self.threshold = shift_threshold(
            len(scores), window_size, alpha=alpha, windows=horizon_windows
        )
        self.horizon = 0
        self.alerts_total = 0
        self._start_horizon()

    def _start_horizon(self) -> None:
        self.horizon += 1
        self.state: MonitorState = "observing"
        self._window: list[float] = []
        self.windows_completed = 0
        self.horizon_started_at = _now()
        self.last_window: dict[str, object] | None = None
        self.alert: dict[str, object] | None = None

    @property
    def blocking_reason(self) -> str | None:
        """Routing reason that replaces cheap routing, or None while observing."""
        return BLOCKING_REASONS[self.state]

    def observe(self, score: float) -> None:
        """Add one live router score; test the window once it is full."""
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Scores must be finite and in [0,1].")
        if self.state != "observing":
            return
        self._window.append(score)
        if len(self._window) < self.window_size:
            return
        result = score_shift(
            self._reference, self._window, alpha=self.alpha, windows=self.horizon_windows
        )
        self._window = []
        self.windows_completed += 1
        self.last_window = {
            "index": self.windows_completed,
            "statistic": result["statistic"],
            "threshold": result["threshold"],
            "detected": result["detected"],
            "completed_at": _now(),
        }
        if result["detected"]:
            self.state = "alert"
            self.alerts_total += 1
            self.alert = dict(self.last_window)
        elif self.windows_completed >= self.horizon_windows:
            self.state = "horizon_exhausted"

    def reset(self) -> None:
        """Begin a new declared horizon. Each horizon spends a fresh ``alpha``."""
        self._start_horizon()

    def status(self) -> dict[str, object]:
        return {
            "state": self.state,
            "blocking_reason": self.blocking_reason,
            "reference_id": self.reference_id,
            "calibration_id": self.calibration_id,
            "reference_size": len(self._reference),
            "window_size": self.window_size,
            "horizon_windows": self.horizon_windows,
            "alpha": self.alpha,
            "threshold": self.threshold,
            "horizon": self.horizon,
            "horizon_started_at": self.horizon_started_at,
            "windows_completed": self.windows_completed,
            "current_window_observations": len(self._window),
            "last_window": self.last_window,
            "alert": self.alert,
            "alerts_total": self.alerts_total,
        }
