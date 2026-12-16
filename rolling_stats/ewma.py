"""A single exponential moving average."""

from __future__ import annotations

from typing import Optional


class Ewma:
    """``value = value + alpha * (sample - value)``, seeded by the first sample."""

    def __init__(self, alpha: float) -> None:
        alpha = float(alpha)
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0.0, 1.0], got %r" % (alpha,))
        self.alpha = alpha
        self._value: Optional[float] = None

    @classmethod
    def from_half_life(cls, samples: float) -> "Ewma":
        """Alpha that halves the weight of a sample after ``samples`` updates."""
        samples = float(samples)
        if samples <= 0.0:
            raise ValueError("samples must be positive")
        return cls(1.0 - 0.5 ** (1.0 / samples))

    def update(self, value: float) -> float:
        sample = float(value)
        if self._value is None:
            self._value = sample
        else:
            self._value += self.alpha * (sample - self._value)
        return self._value

    @property
    def value(self) -> float:
        if self._value is None:
            raise ValueError("no samples yet")
        return self._value

    @property
    def initialized(self) -> bool:
        return self._value is not None

    def reset(self) -> None:
        self._value = None

    def __repr__(self) -> str:
        state = "empty" if self._value is None else "%.6f" % self._value
        return "Ewma(alpha=%g, value=%s)" % (self.alpha, state)
