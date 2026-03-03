"""
Spiking Actor-Critic Agent for Continuous Action Spaces

Combines spiking actor and critic networks with R-STDP learning
for continuous control tasks like MuJoCo Reacher.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

from networks.encoding import ReacherEncoder, PendulumEncoder, StateEncoder
from networks.continuous_actor import ContinuousSpikingActor, ContinuousActorConfig
from networks.critic import SpikingCritic, CriticConfig


@dataclass
class ContinuousAgentConfig:
    """Configuration for continuous spiking actor-critic agent."""

    # Environment
    state_dim: int = 10  # Reacher-v5 has 10D state
    n_actions: int = 2  # Reacher has 2 continuous actions

    # Encoding
    neurons_per_dim: int = 15
    encoding_sigma: float = 1.5
    max_firing_rate: float = 200.0

    # Network
    n_neurons: int = 256
    connection_prob: float = 0.15
    excitatory_fraction: float = 0.8

    # LIF parameters
    tau_m: float = 20.0
    v_threshold: float = 0.5
    refractory_period: int = 2

    # R-STDP parameters
    actor_lr: float = 0.02  # Higher learning rate for faster learning
    critic_lr: float = 0.02
    tau_eligibility: float = 150.0  # Faster eligibility decay
    weight_min: float = -3.0
    weight_max: float = 3.0
    delta_w_max: float = 0.1  # Allow larger weight changes

    # RL parameters
    gamma: float = 0.99
    baseline_decay: float = 0.99

    # Simulation
    dt: float = 1.0
    n_steps: int = 20

    # Exploration
    noise_std: float = 0.3
    noise_decay: float = 0.9995
    min_noise_std: float = 0.05

    # Learning stability
    value_smooth_alpha: float = 0.9
    signal_norm_decay: float = 0.95
    signal_clip: float = 2.0

    # Sparse coding
    encoding_sparse_k: int = 6  # More active encoding neurons
    pool_sparse_k: int = 80  # More active pool neurons for richer learning signal
    lateral_inhibition: bool = True


class SpikingActorCriticContinuous:
    """
    Spiking neural network actor-critic for continuous control.

    Uses separate recurrent spiking networks for policy and value,
    trained via reward-modulated STDP with eligibility traces.
    """

    def __init__(
        self,
        config: ContinuousAgentConfig,
        state_ranges: Optional[List[Tuple[float, float]]] = None,
        seed: Optional[int] = None,
    ):
        self.config = config
        self.rng = np.random.default_rng(seed)

        # Build encoder
        self.n_input = config.state_dim * config.neurons_per_dim

        if state_ranges is None:
            # Use environment-specific encoder based on state_dim
            if config.state_dim == 3:
                # Pendulum
                self.encoder = PendulumEncoder(
                    neurons_per_dim=config.neurons_per_dim,
                    sigma_scale=config.encoding_sigma,
                    max_rate=config.max_firing_rate,
                    dt=config.dt,
                    sparse_k=config.encoding_sparse_k,
                    seed=self.rng.integers(0, 2**31) if seed is not None else None,
                )
            elif config.state_dim == 10:
                # Reacher-v5
                self.encoder = ReacherEncoder(
                    neurons_per_dim=config.neurons_per_dim,
                    sigma_scale=config.encoding_sigma,
                    max_rate=config.max_firing_rate,
                    dt=config.dt,
                    sparse_k=config.encoding_sparse_k,
                    seed=self.rng.integers(0, 2**31) if seed is not None else None,
                )
            else:
                raise ValueError(f"No default encoder for state_dim={config.state_dim}. Provide state_ranges.")
        else:
            self.encoder = StateEncoder(
                state_ranges=state_ranges,
                neurons_per_dim=config.neurons_per_dim,
                sigma_scale=config.encoding_sigma,
                max_rate=config.max_firing_rate,
                dt=config.dt,
                sparse_k=config.encoding_sparse_k,
                seed=self.rng.integers(0, 2**31) if seed is not None else None,
            )

        # Build actor
        actor_config = ContinuousActorConfig(
            n_input=self.n_input,
            n_actions=config.n_actions,
            n_neurons=config.n_neurons,
            connection_prob=config.connection_prob,
            excitatory_fraction=config.excitatory_fraction,
            tau_m=config.tau_m,
            v_threshold=config.v_threshold,
            refractory_period=config.refractory_period,
            learning_rate=config.actor_lr,
            tau_eligibility=config.tau_eligibility,
            weight_min=config.weight_min,
            weight_max=config.weight_max,
            delta_w_max=config.delta_w_max,
            dt=config.dt,
            n_steps=config.n_steps,
            noise_std=config.noise_std,
            noise_decay=config.noise_decay,
            min_noise_std=config.min_noise_std,
            lateral_inhibition=config.lateral_inhibition,
            pool_sparse_k=config.pool_sparse_k,
        )
        self.actor = ContinuousSpikingActor(
            actor_config,
            seed=self.rng.integers(0, 2**31) if seed is not None else None,
        )

        # Build critic
        critic_config = CriticConfig(
            n_input=self.n_input,
            n_neurons=config.n_neurons,
            connection_prob=config.connection_prob,
            excitatory_fraction=config.excitatory_fraction,
            tau_m=config.tau_m,
            v_threshold=config.v_threshold,
            refractory_period=config.refractory_period,
            learning_rate=config.critic_lr,
            tau_eligibility=config.tau_eligibility,
            weight_min=config.weight_min,
            weight_max=config.weight_max,
            delta_w_max=config.delta_w_max,
            dt=config.dt,
            lateral_inhibition=config.lateral_inhibition,
            pool_sparse_k=config.pool_sparse_k,
        )
        self.critic = SpikingCritic(
            critic_config,
            seed=self.rng.integers(0, 2**31) if seed is not None else None,
        )

        # Training state
        self.reward_baseline = 0.0
        self.smoothed_value = 0.0

        # Running statistics for signal normalization
        self.running_mean_td = 0.0
        self.running_var_td = 1.0

        # Episode tracking
        self.episode_rewards = []
        self.episode_values = []
        self.episode_td_errors = []
        self.episode_actions = []

        # Cumulative drift tracking
        self._cumulative_weight_drift = 0.0
        self._episode_actor_drift = 0.0
        self._episode_critic_drift = 0.0

        # Training stats
        self.training_stats = {
            "episode_rewards": [],
            "episode_lengths": [],
            "mean_td_error": [],
            "noise_std": [],
            "cumulative_weight_drift": [],
        }

    def reset_episode(self):
        """Reset for a new episode."""
        self.actor.reset()
        self.critic.reset()

        self.episode_rewards = []
        self.episode_values = []
        self.episode_td_errors = []
        self.episode_actions = []

        self.smoothed_value = 0.0

        self._episode_actor_drift = 0.0
        self._episode_critic_drift = 0.0

    def encode_state(self, state: np.ndarray) -> np.ndarray:
        """Encode state as spike train."""
        spikes = np.zeros((self.config.n_steps, self.n_input), dtype=np.float32)
        for t in range(self.config.n_steps):
            spikes[t] = self.encoder.generate_spikes(state)
        return spikes

    def select_action(
        self, state: np.ndarray, add_noise: bool = True
    ) -> Tuple[np.ndarray, dict]:
        """
        Select continuous action for given state.

        Args:
            state: Environment state
            add_noise: Whether to add exploration noise

        Returns:
            action: Continuous action array
            info: Additional information
        """
        spikes = self.encode_state(state)

        # Get action from actor
        action, mean_action, actor_info = self.actor.select_action(
            spikes, add_noise=add_noise
        )

        # Get value from critic
        raw_value, critic_info = self.critic.estimate_value(spikes)

        # Temporal smoothing for critic
        alpha = self.config.value_smooth_alpha
        self.smoothed_value = alpha * self.smoothed_value + (1 - alpha) * raw_value
        value = self.smoothed_value

        self.episode_values.append(value)

        return action, {
            "mean_action": mean_action,
            "value": value,
            "raw_value": raw_value,
            "spikes": spikes,
            "actor_info": actor_info,
            "critic_info": critic_info,
        }

    def _normalize_signal(self, signal: float) -> float:
        """Normalize TD error signal."""
        decay = self.config.signal_norm_decay
        eps = 1e-8

        self.running_mean_td = decay * self.running_mean_td + (1 - decay) * signal
        self.running_var_td = (
            decay * self.running_var_td
            + (1 - decay) * (signal - self.running_mean_td) ** 2
        )
        std = np.sqrt(self.running_var_td + eps)
        scaled = (signal - self.running_mean_td) / (std + 0.1)

        return np.clip(scaled, -self.config.signal_clip, self.config.signal_clip)

    def step(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        info: dict,
    ):
        """
        Process one environment step.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            info: Info from select_action
        """
        self.episode_rewards.append(reward)
        self.episode_actions.append(action.copy())

        current_value = info["value"]

        # Get next value
        if done:
            next_value = 0.0
        else:
            next_spikes = self.encode_state(next_state)
            raw_next_value, _ = self.critic.estimate_value(next_spikes)
            alpha = self.config.value_smooth_alpha
            next_value = alpha * self.smoothed_value + (1 - alpha) * raw_next_value

        # TD error
        td_error = reward + self.config.gamma * next_value - current_value
        self.episode_td_errors.append(td_error)

        # Update eligibility traces
        spikes = info["spikes"]
        actor_infos = info["actor_info"]
        critic_infos = info["critic_info"]
        mean_action = info["mean_action"]

        for t in range(self.config.n_steps):
            actor_step_info = (
                actor_infos[t] if isinstance(actor_infos, list) else actor_infos
            )
            critic_step_info = (
                critic_infos[t] if isinstance(critic_infos, list) else critic_infos
            )

            self.actor.update_eligibility(
                spikes[t],
                actor_step_info,
                action_taken=action,
                mean_action=mean_action,
                decay_eligibility=True,
            )
            self.critic.update_eligibility(
                spikes[t], critic_step_info, decay_eligibility=True
            )

    def end_episode(self) -> dict:
        """
        Process end of episode and apply learning.

        Returns:
            Episode statistics
        """
        total_reward = sum(self.episode_rewards)
        episode_length = len(self.episode_rewards)

        # Update baseline
        self.reward_baseline = (
            self.config.baseline_decay * self.reward_baseline
            + (1 - self.config.baseline_decay) * total_reward
        )

        # Compute episode signal (relative performance)
        baseline = self.reward_baseline if abs(self.reward_baseline) > 1.0 else -40.0
        relative_performance = (total_reward - baseline) / (abs(baseline) + 1.0)
        episode_signal = np.clip(relative_performance, -1.0, 1.0)

        # Apply learning if signal is meaningful
        if abs(episode_signal) > 0.01:
            actor_drift_info = self.actor.apply_learning(episode_signal)
            self._episode_actor_drift = actor_drift_info["total_drift"]
            self._cumulative_weight_drift += self._episode_actor_drift

            critic_drift_info = self.critic.apply_learning(episode_signal)
            self._episode_critic_drift = critic_drift_info["total_drift"]
            self._cumulative_weight_drift += self._episode_critic_drift

        # Decay exploration noise
        self.actor.decay_noise()

        # Reset eligibility traces
        self.actor.input_eligibility.reset()
        self.actor.recurrent_eligibility.reset()
        self.actor.output_eligibility.reset()
        self.critic.input_eligibility.reset()
        self.critic.recurrent_eligibility.reset()
        self.critic.output_eligibility.reset()

        # Compute stats
        mean_td_error = (
            np.mean(self.episode_td_errors) if self.episode_td_errors else 0.0
        )

        stats = {
            "reward": total_reward,
            "length": episode_length,
            "mean_value": np.mean(self.episode_values) if self.episode_values else 0,
            "mean_td_error": mean_td_error,
            "noise_std": self.actor.current_noise_std,
            "episode_signal": episode_signal,
            "actor_drift": self._episode_actor_drift,
            "critic_drift": self._episode_critic_drift,
            "cumulative_drift": self._cumulative_weight_drift,
            "actor_weights": self.actor.get_weight_stats(),
            "critic_weights": self.critic.get_weight_stats(),
        }

        # Store in training stats
        self.training_stats["episode_rewards"].append(total_reward)
        self.training_stats["episode_lengths"].append(episode_length)
        self.training_stats["mean_td_error"].append(mean_td_error)
        self.training_stats["noise_std"].append(self.actor.current_noise_std)
        self.training_stats["cumulative_weight_drift"].append(
            self._cumulative_weight_drift
        )

        return stats

    def get_training_stats(self) -> dict:
        """Return accumulated training statistics."""
        return self.training_stats.copy()

    def save_weights(self, filepath: str):
        """Save network weights to file."""
        save_dict = {
            "noise_std": self.actor.current_noise_std,
            "reward_baseline": self.reward_baseline,
            "n_actor_layers": len(self.actor.get_weights()),
            "n_critic_layers": len(self.critic.get_weights()),
        }
        for i, w in enumerate(self.actor.get_weights()):
            save_dict[f"actor_w_{i}"] = w
        for i, w in enumerate(self.critic.get_weights()):
            save_dict[f"critic_w_{i}"] = w

        save_dict["actor_connectivity"] = self.actor.network.connectivity_mask
        save_dict["actor_input_connectivity"] = self.actor.network.input_connectivity
        save_dict["actor_neuron_types"] = self.actor.network.neuron_types
        save_dict["critic_connectivity"] = self.critic.network.connectivity_mask
        save_dict["critic_input_connectivity"] = self.critic.network.input_connectivity
        save_dict["critic_neuron_types"] = self.critic.network.neuron_types

        np.savez(filepath, **save_dict)

    def load_weights(self, filepath: str):
        """Load network weights from file."""
        data = np.load(filepath, allow_pickle=True)

        n_actor = int(data["n_actor_layers"])
        actor_weights = [data[f"actor_w_{i}"] for i in range(n_actor)]
        self.actor.set_weights(actor_weights)

        n_critic = int(data["n_critic_layers"])
        critic_weights = [data[f"critic_w_{i}"] for i in range(n_critic)]
        self.critic.set_weights(critic_weights)

        if "actor_connectivity" in data:
            self.actor.network.connectivity_mask = data["actor_connectivity"]
            self.actor.network.input_connectivity = data["actor_input_connectivity"]
            self.actor.network.neuron_types = data["actor_neuron_types"]
        if "critic_connectivity" in data:
            self.critic.network.connectivity_mask = data["critic_connectivity"]
            self.critic.network.input_connectivity = data["critic_input_connectivity"]
            self.critic.network.neuron_types = data["critic_neuron_types"]

        self.actor.current_noise_std = float(data["noise_std"])
        self.reward_baseline = float(data["reward_baseline"])
