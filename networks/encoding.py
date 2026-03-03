"""
State Encoding for Spiking Neural Networks

Converts continuous state values to spike trains using population coding.
Each state dimension is encoded by a population of neurons with overlapping
receptive fields (Gaussian tuning curves).
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class PopulationConfig:
    """Configuration for a population encoder for one state dimension."""
    n_neurons: int = 10           # Number of neurons in the population
    min_val: float = -1.0         # Minimum expected value
    max_val: float = 1.0          # Maximum expected value
    sigma_scale: float = 2.0      # Tuning curve width as fraction of spacing
    max_rate: float = 100.0       # Maximum firing rate (Hz)
    dt: float = 1.0               # Timestep (ms)


class GaussianPopulationEncoder:
    """
    Encodes a scalar value using a population of neurons with Gaussian tuning curves.

    Each neuron has a preferred value (center) and fires at a rate proportional
    to how close the input is to its preferred value.

    Supports sparse encoding via winner-take-all (WTA) competition, which is
    biologically plausible (lateral inhibition in cortex) and creates more
    distinctive representations for different input values.
    """

    def __init__(self, config: PopulationConfig, seed: Optional[int] = None,
                 sparse_k: Optional[int] = None):
        """
        Args:
            config: Population encoding configuration
            seed: Random seed
            sparse_k: If set, only top-k neurons (by response) can fire (winner-take-all)
        """
        self.config = config
        self.n_neurons = config.n_neurons
        self.rng = np.random.default_rng(seed)
        self.sparse_k = sparse_k  # Number of winners in WTA (None = no WTA)

        # Compute neuron centers (evenly spaced across the range)
        self.centers = np.linspace(
            config.min_val, config.max_val, config.n_neurons
        ).astype(np.float32)

        # Compute tuning curve width
        if config.n_neurons > 1:
            spacing = (config.max_val - config.min_val) / (config.n_neurons - 1)
        else:
            spacing = config.max_val - config.min_val
        self.sigma = spacing * config.sigma_scale

        # Convert max rate to probability per timestep
        self.max_prob = config.max_rate * config.dt / 1000.0

    def encode(self, value: float) -> np.ndarray:
        """
        Encode a scalar value as spike probabilities.

        Args:
            value: Scalar value to encode

        Returns:
            probs: Spike probability for each neuron
        """
        # Compute Gaussian response for each neuron
        responses = np.exp(-0.5 * ((value - self.centers) / self.sigma) ** 2)

        # Apply winner-take-all if enabled (biologically: lateral inhibition)
        if self.sparse_k is not None and self.sparse_k < self.n_neurons:
            # Find threshold to keep only top-k responses
            threshold = np.partition(responses, -self.sparse_k)[-self.sparse_k]
            # Zero out responses below threshold
            responses = np.where(responses >= threshold, responses, 0.0)

        # Convert to spike probabilities
        probs = responses * self.max_prob

        return probs.astype(np.float32)

    def generate_spikes(self, value: float) -> np.ndarray:
        """
        Generate spikes for one timestep based on encoded value.

        Args:
            value: Scalar value to encode

        Returns:
            spikes: Binary spike array (1 if spiked, 0 otherwise)
        """
        probs = self.encode(value)
        spikes = (self.rng.random(self.n_neurons) < probs).astype(np.float32)
        return spikes


class StateEncoder:
    """
    Complete state encoder for multi-dimensional states.

    Creates a population encoder for each state dimension and concatenates
    the resulting spike patterns.
    """

    def __init__(
        self,
        state_ranges: List[Tuple[float, float]],
        neurons_per_dim: int = 10,
        sigma_scale: float = 2.0,
        max_rate: float = 100.0,
        dt: float = 1.0,
        sparse_k: Optional[int] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize state encoder.

        Args:
            state_ranges: List of (min, max) tuples for each state dimension
            neurons_per_dim: Number of neurons per state dimension
            sigma_scale: Width of tuning curves relative to spacing
            max_rate: Maximum firing rate (Hz)
            dt: Simulation timestep (ms)
            sparse_k: If set, only top-k neurons per dimension can fire (WTA)
            seed: Random seed for reproducibility
        """
        self.state_dim = len(state_ranges)
        self.neurons_per_dim = neurons_per_dim
        self.n_neurons = self.state_dim * neurons_per_dim
        self.sparse_k = sparse_k

        # Create encoder for each dimension
        self.encoders = []
        rng = np.random.default_rng(seed)

        for i, (min_val, max_val) in enumerate(state_ranges):
            config = PopulationConfig(
                n_neurons=neurons_per_dim,
                min_val=min_val,
                max_val=max_val,
                sigma_scale=sigma_scale,
                max_rate=max_rate,
                dt=dt
            )
            encoder = GaussianPopulationEncoder(
                config,
                seed=rng.integers(0, 2**31) if seed is not None else None,
                sparse_k=sparse_k
            )
            self.encoders.append(encoder)

    def encode(self, state: np.ndarray) -> np.ndarray:
        """
        Encode a state vector as spike probabilities.

        Args:
            state: State vector (shape: state_dim,)

        Returns:
            probs: Concatenated spike probabilities (shape: n_neurons,)
        """
        probs = []
        for i, encoder in enumerate(self.encoders):
            probs.append(encoder.encode(state[i]))
        return np.concatenate(probs)

    def generate_spikes(self, state: np.ndarray) -> np.ndarray:
        """
        Generate spikes for one timestep based on state.

        Args:
            state: State vector (shape: state_dim,)

        Returns:
            spikes: Concatenated binary spike array (shape: n_neurons,)
        """
        spikes = []
        for i, encoder in enumerate(self.encoders):
            spikes.append(encoder.generate_spikes(state[i]))
        return np.concatenate(spikes)


class PendulumEncoder(StateEncoder):
    """
    Specialized encoder for Pendulum-v1 environment.

    Pendulum state (3D):
    - cos(theta): Cosine of angle [-1, 1]
    - sin(theta): Sine of angle [-1, 1]
    - theta_dot: Angular velocity [-8, 8]
    """

    DEFAULT_RANGES = [
        (-1.0, 1.0),   # cos(theta)
        (-1.0, 1.0),   # sin(theta)
        (-8.0, 8.0),   # theta_dot
    ]

    def __init__(
        self,
        neurons_per_dim: int = 20,
        sigma_scale: float = 1.5,
        max_rate: float = 200.0,
        dt: float = 1.0,
        state_ranges: Optional[List[Tuple[float, float]]] = None,
        sparse_k: int = 5,
        seed: Optional[int] = None,
    ):
        ranges = state_ranges if state_ranges is not None else self.DEFAULT_RANGES
        super().__init__(
            state_ranges=ranges,
            neurons_per_dim=neurons_per_dim,
            sigma_scale=sigma_scale,
            max_rate=max_rate,
            dt=dt,
            sparse_k=sparse_k,
            seed=seed,
        )


class ReacherEncoder(StateEncoder):
    """
    Specialized encoder for MuJoCo Reacher-v5 environment.

    Reacher-v5 state (10D):
    - cos(theta1), cos(theta2): Cosines of joint angles [-1, 1]
    - sin(theta1), sin(theta2): Sines of joint angles [-1, 1]
    - target_x, target_y: Target position [-0.2, 0.2]
    - theta1_dot, theta2_dot: Angular velocities [-10, 10]
    - fingertip_x - target_x, fingertip_y - target_y: Vector to target [-0.4, 0.4]

    Note: v5 removed the z-coordinate (always 0) that was in v4.

    Uses sparse encoding with winner-take-all for biologically plausible
    representations.
    """

    DEFAULT_RANGES = [
        (-1.0, 1.0),    # cos(theta1)
        (-1.0, 1.0),    # cos(theta2)
        (-1.0, 1.0),    # sin(theta1)
        (-1.0, 1.0),    # sin(theta2)
        (-0.25, 0.25),  # target_x
        (-0.25, 0.25),  # target_y
        (-10.0, 10.0),  # theta1_dot
        (-10.0, 10.0),  # theta2_dot
        (-0.4, 0.4),    # fingertip_x - target_x
        (-0.4, 0.4),    # fingertip_y - target_y
    ]

    def __init__(
        self,
        neurons_per_dim: int = 15,
        sigma_scale: float = 1.5,
        max_rate: float = 200.0,
        dt: float = 1.0,
        state_ranges: Optional[List[Tuple[float, float]]] = None,
        sparse_k: int = 6,  # More active neurons per dimension for richer input
        seed: Optional[int] = None,
    ):
        """
        Initialize Reacher encoder.

        Args:
            neurons_per_dim: Neurons per state dimension
            sigma_scale: Tuning curve width
            max_rate: Maximum firing rate (Hz)
            dt: Simulation timestep (ms)
            state_ranges: Override default ranges
            sparse_k: WTA winners per dimension
            seed: Random seed
        """
        ranges = state_ranges if state_ranges is not None else self.DEFAULT_RANGES
        super().__init__(
            state_ranges=ranges,
            neurons_per_dim=neurons_per_dim,
            sigma_scale=sigma_scale,
            max_rate=max_rate,
            dt=dt,
            sparse_k=sparse_k,
            seed=seed,
        )


