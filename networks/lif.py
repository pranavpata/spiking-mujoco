"""
Leaky Integrate-and-Fire (LIF) Neuron Model

Implements discrete-time LIF neurons with configurable parameters.
The membrane potential evolves as:
    V(t+1) = V(t) * decay + I(t)
where decay = exp(-dt/tau_m)

When V exceeds threshold, the neuron spikes and resets.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class LIFConfig:
    """Configuration for LIF neuron population."""
    n_neurons: int
    tau_m: float = 20.0        # Membrane time constant (ms)
    v_rest: float = 0.0        # Resting potential
    v_reset: float = 0.0       # Reset potential after spike
    v_threshold: float = 1.0   # Spike threshold
    dt: float = 1.0            # Simulation timestep (ms)
    refractory_period: int = 0 # Refractory period in timesteps

    def __post_init__(self):
        # Compute decay factor from time constant
        self.decay = np.exp(-self.dt / self.tau_m)


class LIFLayer:
    """
    Population of Leaky Integrate-and-Fire neurons.

    Maintains membrane potentials and handles spike generation.
    Designed for use in spiking neural network layers.
    """

    def __init__(self, config: LIFConfig):
        self.config = config
        self.n_neurons = config.n_neurons

        # State variables (use first-order LIF per-neuron, vectorized)
        self.v = np.full(self.n_neurons, config.v_rest, dtype=np.float32)
        self.spikes = np.zeros(self.n_neurons, dtype=np.float32)
        # refractory_time in same units as dt (timesteps)
        self.refractory_time = np.zeros(self.n_neurons, dtype=np.float32)

        # Spike history for STDP (stores recent spike times)
        self.last_spike_time = np.full(self.n_neurons, -np.inf, dtype=np.float32)
        self.current_time = 0

        # Map LIFConfig names to first-order parameters
        # tau_rc: membrane time constant (in timesteps units)
        self.tau_rc = config.tau_m
        # tau_ref: refractory period (timesteps)
        self.tau_ref = float(config.refractory_period)

    def reset(self):
        """Reset all state variables to initial conditions."""
        self.v = np.full(self.n_neurons, self.config.v_rest, dtype=np.float32)
        self.spikes = np.zeros(self.n_neurons, dtype=np.float32)
        self.refractory_time = np.zeros(self.n_neurons, dtype=np.float32)
        self.last_spike_time = np.full(self.n_neurons, -np.inf, dtype=np.float32)
        self.current_time = 0

    def step(self, input_current: np.ndarray) -> np.ndarray:
        """
        Advance the neuron population by one timestep.

        Args:
            input_current: Input current to each neuron (shape: n_neurons,)

        Returns:
            spikes: Binary spike array (1 if neuron spiked, 0 otherwise)
        """

        # Decrease refractory_time by dt
        dt = self.config.dt
        self.refractory_time -= dt

        # Integrate only neurons not in refractory period
        not_refractory = self.refractory_time <= 0.0

        # Previous implementation used exponential decay and added input_current directly.
        # Restore that form for comparable firing rates:
        # v <- v * decay + input_current + (1 - decay) * v_rest
        if np.any(not_refractory):
            self.v[not_refractory] = (
                self.v[not_refractory] * self.config.decay
                + input_current[not_refractory]
                + (1.0 - self.config.decay) * self.config.v_rest
            )

        # Spike when threshold exceeded
        spiked = self.v >= self.config.v_threshold
        self.spikes = spiked.astype(np.float32)

        # Update spike times
        if np.any(spiked):
            self.last_spike_time[spiked] = self.current_time

        # Reset potential and set refractory_time for spiked neurons
        if np.any(spiked):
            self.v[spiked] = self.config.v_reset
            self.refractory_time[spiked] = self.tau_ref

        # Advance time counter
        self.current_time += 1

        return self.spikes.copy()

    def get_membrane_potentials(self) -> np.ndarray:
        """Return current membrane potentials."""
        return self.v.copy()

    def get_time_since_spike(self) -> np.ndarray:
        """Return time since last spike for each neuron."""
        return self.current_time - self.last_spike_time

class ReadoutLayer:
    """
    Non-spiking readout layer that accumulates spikes and produces continuous output.

    Used for actor (action selection) and critic (value estimation) outputs.
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        tau_filter: float = 20.0,
        weight_scale: float = 0.1,
        seed: Optional[int] = None
    ):
        self.n_input = n_input
        self.n_output = n_output
        self.tau_filter = tau_filter
        self.decay = np.exp(-1.0 / tau_filter)

        # Initialize weights
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(
            0, weight_scale / np.sqrt(n_input),
            size=(n_output, n_input)
        ).astype(np.float32)
        self.bias = np.zeros(n_output, dtype=np.float32)

        # Filtered output (low-pass filtered spike counts)
        self.filtered_output = np.zeros(n_output, dtype=np.float32)

        # Accumulated spike counts for this episode
        self.spike_counts = np.zeros(n_input, dtype=np.float32)

        # Simple first-order synapse to filter input spikes (vectorized)
        # Use tau_s similar to tau_filter by default
        self.tau_s = tau_filter
        self.synapse_output = np.zeros(n_input, dtype=np.float32)

    def reset(self):
        """Reset layer state."""
        self.filtered_output = np.zeros(self.n_output, dtype=np.float32)
        self.spike_counts = np.zeros(self.n_input, dtype=np.float32)

    def step(self, input_spikes: np.ndarray) -> np.ndarray:
        """
        Process one timestep of input spikes.

        Args:
            input_spikes: Binary input spike array

        Returns:
            output: Filtered output values
        """
        # Accumulate spike counts
        self.spike_counts += input_spikes

        # First-order synaptic filtering of input spikes (Euler update)
        dt = 1.0  # input_spikes are per-timestep; dt consistent with encoder
        alpha = dt / self.tau_s if self.tau_s > 0 else 1.0
        self.synapse_output = self.synapse_output * (1.0 - alpha) + input_spikes * alpha

        # Compute raw output using filtered synaptic inputs
        raw_output = self.weights @ self.synapse_output + self.bias

        # Apply exponential filter on outputs
        self.filtered_output = self.decay * self.filtered_output + (1 - self.decay) * raw_output

        return self.filtered_output.copy()

    def get_output(self) -> np.ndarray:
        """Return current filtered output."""
        return self.filtered_output.copy()
