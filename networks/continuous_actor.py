"""
Continuous Spiking Actor for continuous action spaces.

Outputs continuous action values instead of discrete action probabilities.
Uses deterministic policy with exploration noise (like DDPG/TD3).
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List

from .recurrent import RecurrentSpikingNetwork, RecurrentNetworkConfig
from learning.rstdp import RSTDPConfig, EligibilityTrace


@dataclass
class ContinuousActorConfig:
    n_input: int
    n_actions: int = 2  # Number of continuous action dimensions
    n_neurons: int = 256

    connection_prob: float = 0.15
    excitatory_fraction: float = 0.8

    tau_m: float = 20.0
    v_threshold: float = 0.5
    refractory_period: int = 2

    tau_readout: float = 20.0

    input_weight_scale: float = 1.5  # Higher to drive activity
    recurrent_weight_scale: float = 0.3
    output_weight_scale: float = 1.0  # Higher for meaningful outputs

    learning_rate: float = 0.02  # Higher learning rate
    tau_eligibility: float = 150.0  # Faster eligibility decay
    weight_min: float = -3.0
    weight_max: float = 3.0
    delta_w_max: float = 0.1  # Allow larger weight changes

    dt: float = 1.0
    n_steps: int = 20

    # Exploration noise
    noise_std: float = 0.3  # Gaussian noise std for exploration
    noise_decay: float = 0.999  # Decay per episode
    min_noise_std: float = 0.05  # Minimum exploration noise

    # Lateral inhibition
    lateral_inhibition: bool = True
    pool_sparse_k: int = 80  # More active neurons for richer learning signal


class ContinuousSpikingActor:
    """
    Spiking actor network for continuous action spaces.

    Outputs continuous actions bounded to [-1, 1] via tanh.
    Uses exploration noise for learning.
    """

    def __init__(self, config: ContinuousActorConfig, seed: Optional[int] = None):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.current_noise_std = config.noise_std

        net_cfg = RecurrentNetworkConfig(
            n_input=config.n_input,
            n_neurons=config.n_neurons,
            n_output=config.n_actions,
            connection_prob=config.connection_prob,
            excitatory_fraction=config.excitatory_fraction,
            tau_m=config.tau_m,
            v_threshold=config.v_threshold,
            refractory_period=config.refractory_period,
            dt=config.dt,
            input_weight_scale=config.input_weight_scale,
            recurrent_weight_scale=config.recurrent_weight_scale,
            output_weight_scale=config.output_weight_scale,
            tau_readout=config.tau_readout,
            lateral_inhibition=config.lateral_inhibition,
            sparse_k=config.pool_sparse_k,
        )
        self.network = RecurrentSpikingNetwork(net_cfg, seed=seed)

        self._build_eligibility()

        # Store last action for eligibility computation
        self.last_mean_action = None
        self.last_noisy_action = None

    def _build_eligibility(self):
        cfg = RSTDPConfig(
            tau_eligibility=self.config.tau_eligibility,
            learning_rate=self.config.learning_rate,
            weight_min=self.config.weight_min,
            weight_max=self.config.weight_max,
            dt=self.config.dt,
        )
        self.input_eligibility = EligibilityTrace(
            self.config.n_input, self.config.n_neurons, cfg
        )
        self.recurrent_eligibility = EligibilityTrace(
            self.config.n_neurons, self.config.n_neurons, cfg
        )
        self.output_eligibility = EligibilityTrace(
            self.config.n_neurons, self.config.n_actions, cfg
        )

    def reset(self):
        self.network.reset()
        self.input_eligibility.reset()
        self.recurrent_eligibility.reset()
        self.output_eligibility.reset()
        self.last_mean_action = None
        self.last_noisy_action = None

    def simulate(self, input_spikes_seq: np.ndarray) -> Tuple[np.ndarray, list]:
        """
        Simulate the network for a sequence of input spikes.

        Returns:
            output: Raw action values (before tanh)
            infos: List of info dicts for each timestep
        """
        raw_output, infos = self.network.simulate(input_spikes_seq)
        return raw_output, infos

    def select_action(
        self, input_spikes_seq: np.ndarray, add_noise: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Select continuous action.

        Args:
            input_spikes_seq: Input spike sequence (n_steps, n_input)
            add_noise: Whether to add exploration noise

        Returns:
            action: Selected action with noise, clipped to [-1, 1]
            mean_action: Mean action (without noise)
            infos: Step info dicts
        """
        raw_output, infos = self.simulate(input_spikes_seq)

        # Apply tanh to bound actions to [-1, 1]
        mean_action = np.tanh(raw_output)

        if add_noise:
            noise = self.rng.normal(0, self.current_noise_std, size=mean_action.shape)
            action = np.clip(mean_action + noise, -1.0, 1.0)
        else:
            action = mean_action.copy()

        # Store for eligibility computation
        self.last_mean_action = mean_action.copy()
        self.last_noisy_action = action.copy()

        return action, mean_action, infos

    def update_eligibility(
        self,
        input_spikes: np.ndarray,
        info: dict,
        action_taken: np.ndarray,
        mean_action: np.ndarray,
        decay_eligibility: bool = True,
    ):
        """
        Update eligibilities for continuous actions.

        For continuous policy gradient, the eligibility is weighted by
        how much the action deviated from the mean (exploration direction).
        This is analogous to the score function gradient for Gaussian policies.

        Args:
            input_spikes: Input spike array
            info: Dict with 'pool_spikes' from forward pass
            action_taken: The actual action taken (with noise)
            mean_action: The mean action (without noise)
            decay_eligibility: Whether to decay traces
        """
        pool_spikes = info["pool_spikes"]

        # Update input and recurrent eligibility (Hebbian)
        self.input_eligibility.update(
            input_spikes, pool_spikes, decay_eligibility=decay_eligibility
        )
        self.recurrent_eligibility.update(
            pool_spikes, pool_spikes, decay_eligibility=decay_eligibility
        )

        # Decay eligibility trace
        if decay_eligibility:
            self.output_eligibility.trace *= self.output_eligibility.config.decay_eligibility

        # Decay and update pre-trace
        self.output_eligibility.pre_trace *= self.output_eligibility.config.decay_plus
        self.output_eligibility.pre_trace += pool_spikes

        # For continuous actions, weight by action deviation
        # This is the "exploration direction" - similar to score function
        # If action_taken > mean_action, and reward is positive, strengthen
        # connections that led to higher output
        action_deviation = action_taken - mean_action  # Shape: (n_actions,)

        # Simple outer product eligibility: neurons that spiked get credit
        # weighted by how much each action deviated
        # This is more robust than the complex credit assignment
        for a in range(self.config.n_actions):
            deviation_weight = action_deviation[a]

            # Hebbian: pre-synaptic activity (pool_spikes) correlated with
            # post-synaptic "activity" (deviation direction for this action)
            # Sign of deviation determines if we strengthen or weaken
            self.output_eligibility.trace[a, :] += (
                deviation_weight * self.output_eligibility.pre_trace * pool_spikes
            )

    def _apply_update(
        self, weights: np.ndarray, elig: np.ndarray, mask: Optional[np.ndarray] = None, normalize: bool = True
    ) -> Tuple[np.ndarray, float]:
        """Apply weight update and return new weights and drift."""
        if normalize:
            # Use max-norm instead of sum-norm to preserve relative magnitudes
            # This prevents the learning signal from being diluted across many synapses
            max_elig = np.abs(elig).max() + 1e-8
            dw = self.config.learning_rate * elig / max_elig
        else:
            dw = self.config.learning_rate * elig

        dw = np.clip(dw, -self.config.delta_w_max, self.config.delta_w_max)
        if mask is not None:
            dw *= mask

        new_weights = np.clip(
            weights + dw, self.config.weight_min, self.config.weight_max
        )
        actual_delta = new_weights - weights
        delta_norm = np.sum(np.abs(actual_delta))

        return new_weights, delta_norm

    def apply_learning(self, advantage: float) -> dict:
        """
        Apply R-STDP weight updates modulated by advantage.

        Args:
            advantage: Normalized advantage signal (dopamine-like)

        Returns:
            dict with weight change statistics
        """
        # Biologically-inspired saturating dopamine signal
        # Prevents extreme TD errors from causing large weight updates
        advantage = np.tanh(advantage / 1.0)

        # Update all weight matrices
        self.network.input_weights, input_drift = self._apply_update(
            self.network.input_weights,
            advantage * self.input_eligibility.trace,
            self.network.input_connectivity,
        )

        self.network.recurrent_weights, recurrent_drift = self._apply_update(
            self.network.recurrent_weights,
            advantage * self.recurrent_eligibility.trace,
            self.network.connectivity_mask,
        )

        self.network.readout.weights, output_drift = self._apply_update(
            self.network.readout.weights,
            advantage * self.output_eligibility.trace,
            normalize=False,
        )

        return {
            "total_drift": input_drift + recurrent_drift + output_drift,
            "input_drift": input_drift,
            "recurrent_drift": recurrent_drift,
            "output_drift": output_drift,
            "advantage": advantage,
        }

    def decay_noise(self):
        """Decay exploration noise."""
        self.current_noise_std = max(
            self.config.min_noise_std,
            self.current_noise_std * self.config.noise_decay,
        )

    def get_weights(self) -> List[np.ndarray]:
        w = self.network.get_weights()
        return [w["input_weights"], w["recurrent_weights"], w["output_weights"], w["bias"]]

    def set_weights(self, weight_list: List[np.ndarray]):
        keys = ["input_weights", "recurrent_weights", "output_weights", "bias"]
        weights = {k: weight_list[i] for i, k in enumerate(keys) if i < len(weight_list)}
        self.network.set_weights(weights)

    def get_weight_stats(self) -> dict:
        return self.network.get_weight_stats()
