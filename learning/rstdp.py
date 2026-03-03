"""
Reward-Modulated Spike-Timing-Dependent Plasticity (R-STDP)

Implements the three-factor learning rule:
    dw/dt = learning_rate * modulatory_signal * eligibility_trace

The eligibility trace is updated via STDP:
- Pre-before-post: positive eligibility (LTP)
- Post-before-pre: negative eligibility (LTD)

This creates a credit assignment mechanism where synapses that contributed
to recent activity are eligible for modification when reward arrives.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class RSTDPConfig:
    """Configuration for R-STDP learning rule."""
    # STDP timing parameters
    tau_plus: float = 20.0      # Time constant for LTP (ms)
    tau_minus: float = 20.0     # Time constant for LTD (ms)
    A_plus: float = 1.0         # Amplitude of LTP
    A_minus: float = 1.0        # Amplitude of LTD (will be negative)

    # Eligibility trace parameters
    tau_eligibility: float = 100.0  # Eligibility trace decay (ms)

    # Learning parameters
    learning_rate: float = 0.001
    weight_min: float = -1.0     # Minimum weight
    weight_max: float = 1.0      # Maximum weight

    # Timestep
    dt: float = 1.0

    def __post_init__(self):
        # Compute decay factors
        self.decay_plus = np.exp(-self.dt / self.tau_plus)
        self.decay_minus = np.exp(-self.dt / self.tau_minus)
        self.decay_eligibility = np.exp(-self.dt / self.tau_eligibility)


class EligibilityTrace:
    """
    Maintains eligibility traces for a weight matrix.

    The eligibility trace represents how much each synapse "deserves"
    credit for recent network activity. It's updated by STDP and
    decays over time.
    """

    def __init__(self, n_pre: int, n_post: int, config: RSTDPConfig):
        self.n_pre = n_pre
        self.n_post = n_post
        self.config = config

        # Eligibility trace matrix (same shape as weight matrix)
        # Shape: (n_post, n_pre) to match weight matrix
        self.trace = np.zeros((n_post, n_pre), dtype=np.float32)

        # Pre and post synaptic traces for STDP
        # These track recent spiking activity
        self.pre_trace = np.zeros(n_pre, dtype=np.float32)
        self.post_trace = np.zeros(n_post, dtype=np.float32)

    def reset(self):
        """Reset all traces to zero."""
        self.trace = np.zeros((self.n_post, self.n_pre), dtype=np.float32)
        self.pre_trace = np.zeros(self.n_pre, dtype=np.float32)
        self.post_trace = np.zeros(self.n_post, dtype=np.float32)

    def update(self, pre_spikes: np.ndarray, post_spikes: np.ndarray, decay_eligibility: bool = True):
        """
        Update eligibility traces based on pre and post synaptic activity.

        Uses a simplified correlation-based rule suitable for policy gradient:
        - Eligibility = correlation between pre trace (recent pre activity) and post signal
        - Post signal can be signed (positive for chosen action, negative for others)

        This implements the gradient of log π(a|s) when post_spikes encodes the
        policy gradient direction.

        Args:
            pre_spikes: Array of presynaptic spikes (shape: n_pre,)
            post_spikes: Array of postsynaptic activity (shape: n_post,) - can be signed
        """
        # Decay the eligibility trace
        if decay_eligibility:
            self.trace *= self.config.decay_eligibility

        # Decay pre trace (exponential memory of recent activity)
        self.pre_trace *= self.config.decay_plus

        # Update pre trace with current activity
        self.pre_trace += pre_spikes * self.config.A_plus

        # Update eligibility with correlation: post_signal * pre_trace
        # This accumulates credit for synapses where pre was recently active
        # The sign of post_spikes determines direction (reinforce vs suppress)
        if np.any(post_spikes != 0):
            self.trace += np.outer(post_spikes, self.pre_trace)

    def get_trace(self) -> np.ndarray:
        """Return current eligibility trace."""
        return self.trace.copy()
