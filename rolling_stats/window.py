"""A fixed-capacity rolling window with running statistics.

The mean and the sum of squares are kept incrementally, so a push costs the same
whether the window holds 4 samples or 400. The minimum and maximum are rescanned
when the evicted sample was one of them, because keeping them incrementally needs
a monotonic deque and that is more machinery than this needs.

Float caveat, stated plainly: variance is computed as ``sumsq / n - mean ** 2``,
which loses precision when the values are large and the spread is small. The
result is clamped at zero so a tiny negative value never escapes. If a signal has
a large offset and a small variation, subtract the offset before pushing.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional


class RollingWindow:
    """The last ``capacity`` samples."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._samples: Deque[float] = deque()
        self._sum = 0.0
        self._sum_squares = 0.0

    # -- contents ----------------------------------------------------------

    def push(self, value: float) -> Optional[float]:
        """Add a sample, returning the one evicted or None if none was."""
        sample = float(value)
        evicted = None
        if len(self._samples) == self.capacity:
            evicted = self._samples.popleft()
            self._sum -= evicted
            self._sum_squares -= evicted * evicted
        self._samples.append(sample)
        self._sum += sample
        self._sum_squares += sample * sample
        return evicted

    def clear(self) -> None:
        self._samples.clear()
        self._sum = 0.0
        self._sum_squares = 0.0

    def values(self) -> List[float]:
        """A copy of the window, oldest first."""
        return list(self._samples)

    @property
    def count(self) -> int:
        return len(self._samples)

    @property
    def full(self) -> bool:
        return len(self._samples) == self.capacity

    # -- statistics --------------------------------------------------------

    def mean(self) -> float:
        if not self._samples:
            raise ValueError("the window is empty")
        return self._sum / len(self._samples)

    def variance(self, sample: bool = False) -> float:
        """Population variance by default; ``sample=True`` for n-1."""
        n = len(self._samples)
        if n == 0:
            raise ValueError("the window is empty")
        if sample and n < 2:
            raise ValueError("sample variance needs at least 2 samples")
        mean = self._sum / n
        value = self._sum_squares / n - mean * mean
        if value < 0.0:
            value = 0.0
        if sample:
            value *= n / (n - 1)
        return value

    def stddev(self, sample: bool = False) -> float:
        return self.variance(sample=sample) ** 0.5

    def minimum(self) -> float:
        if not self._samples:
            raise ValueError("the window is empty")
        return min(self._samples)

    def maximum(self) -> float:
        if not self._samples:
            raise ValueError("the window is empty")
        return max(self._samples)

    def range(self) -> float:
        return self.maximum() - self.minimum()

    def __len__(self) -> int:
        return len(self._samples)

    def __repr__(self) -> str:
        return "RollingWindow(capacity=%d, count=%d)" % (self.capacity, len(self._samples))
