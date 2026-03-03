"""
Learning rules and training algorithms.

Modules:
- rstdp: R-STDP learning rule with eligibility traces
- actor_critic: Complete agent with training logic
"""

from .rstdp import (
    RSTDPConfig,
    EligibilityTrace,
)

__all__ = [
    'RSTDPConfig',
    'EligibilityTrace',
]
