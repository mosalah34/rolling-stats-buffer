"""A fixed-capacity window with running statistics, plus an EWMA.

``RollingWindow`` keeps the last N samples and answers mean, variance and range
over exactly that window. ``Ewma`` is the other half of the usual pair: a single
exponential average that needs no buffer at all.

Pure Python, no dependencies.
"""

from .ewma import Ewma
from .window import RollingWindow

__all__ = ["RollingWindow", "Ewma"]

__version__ = "0.1.0"
