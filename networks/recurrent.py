import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

from .lif import LIFConfig, LIFLayer, ReadoutLayer


@dataclass
class RecurrentNetworkConfig:
    n_input: int
    n_neurons: int = 128
    n_output: int = 2
    connection_prob: float = 0.2
    input_connection_prob: float = 0.15  # Moderate input connectivity for responsive neurons
    self_connections: bool = False
    tau_m: float = 20.0
    v_threshold: float = 0.5  # Lower threshold for more spiking activity
    refractory_period: int = 2
    dt: float = 1.0
    input_weight_scale: float = 1.5  # Higher to compensate for sparse connectivity
    recurrent_weight_scale: float = 0.3
    output_weight_scale: float = 0.3
    excitatory_fraction: float = 0.8
    tau_readout: float = 20.0
    # Lateral inhibition for sparse coding (biologically plausible)
    lateral_inhibition: bool = True
    inhibition_strength: float = 0.3  # How much active neurons suppress others
    sparse_k: int = 40  # Max number of neurons that can be active (WTA) - increased for richer representations


class RecurrentSpikingNetwork:
    def __init__(self, config: RecurrentNetworkConfig, seed: Optional[int] = None):
        self.config = config
        self.rng = np.random.default_rng(seed)

        lif_cfg = LIFConfig(
            n_neurons=config.n_neurons,
            tau_m=config.tau_m,
            v_threshold=config.v_threshold,
            refractory_period=config.refractory_period,
            dt=config.dt
        )
        self.neurons = LIFLayer(lif_cfg)

        self._init_connectivity()
        self._init_weights()

        self.readout = ReadoutLayer(
            n_input=config.n_neurons,
            n_output=config.n_output,
            tau_filter=config.tau_readout,
            weight_scale=config.output_weight_scale,
            seed=self.rng.integers(0, 2**31)
        )

        self.pool_spikes = np.zeros(config.n_neurons, dtype=np.float32)
        self.input_spikes_stored = np.zeros(config.n_input, dtype=np.float32)

    def _init_connectivity(self):
        n = self.config.n_neurons
        self.connectivity_mask = (self.rng.random((n, n)) < self.config.connection_prob).astype(np.float32)
        if not self.config.self_connections:
            np.fill_diagonal(self.connectivity_mask, 0)

        n_excitatory = int(self.config.excitatory_fraction * n)
        self.neuron_types = np.ones(n, dtype=np.float32)
        inhibitory_idx = self.rng.choice(n, size=n - n_excitatory, replace=False)
        self.neuron_types[inhibitory_idx] = -1

        self.input_connectivity = (self.rng.random((n, self.config.n_input)) < self.config.input_connection_prob).astype(np.float32)

    def _init_weights(self):
        n, n_in = self.config.n_neurons, self.config.n_input

        self.input_weights = (
            self.rng.normal(0, self.config.input_weight_scale / np.sqrt(n_in), size=(n, n_in)).astype(np.float32)
            * self.input_connectivity
        )

        base_weights = self.rng.normal(0, self.config.recurrent_weight_scale / np.sqrt(n), size=(n, n)).astype(np.float32)
        self.recurrent_weights = np.abs(base_weights) * self.connectivity_mask
        self.recurrent_weights *= self.neuron_types[np.newaxis, :]  # Dale's law

        self.bias = self.rng.normal(0, 0.1, size=n).astype(np.float32)

    def reset(self):
        self.neurons.reset()
        self.readout.reset()
        self.pool_spikes.fill(0)
        self.input_spikes_stored.fill(0)

    def step(self, input_spikes: np.ndarray) -> Tuple[np.ndarray, dict]:
        self.input_spikes_stored = input_spikes.astype(np.float32)

        input_current = self.input_weights @ input_spikes
        recurrent_current = self.recurrent_weights @ self.pool_spikes
        total_current = input_current + recurrent_current + self.bias

        self.pool_spikes = self.neurons.step(total_current)

        # Apply lateral inhibition (biologically plausible sparse coding)
        # This implements winner-take-all dynamics where only the most active
        # neurons can spike, creating distinctive representations
        if self.config.lateral_inhibition and self.pool_spikes.sum() > 0:
            self.pool_spikes = self._apply_lateral_inhibition(self.pool_spikes)

        output = self.readout.step(self.pool_spikes)

        return output, {
            'input_spikes': self.input_spikes_stored.copy(),
            'pool_spikes': self.pool_spikes.copy(),
            'membrane_potentials': self.neurons.get_membrane_potentials()
        }

    def _apply_lateral_inhibition(self, spikes: np.ndarray) -> np.ndarray:
        """
        Apply lateral inhibition to enforce sparse activity.

        This is biologically plausible - cortical circuits use lateral inhibition
        via interneurons to enforce competition between neurons. Only the most
        active neurons "win" and suppress the others.

        Args:
            spikes: Binary spike array

        Returns:
            Inhibited spikes (sparse)
        """
        if spikes.sum() <= self.config.sparse_k:
            return spikes  # Already sparse enough

        # Neurons that spiked compete - use spike status + small noise to break ties
        # This is biologically plausible: neurons with stronger drive win
        activity = spikes * (1.0 + 0.1 * self.rng.random(len(spikes)))

        # Keep only top sparse_k active neurons
        threshold_idx = np.argsort(activity)[-self.config.sparse_k]
        threshold_val = activity[threshold_idx]

        return np.where(activity >= threshold_val, spikes, 0.0).astype(np.float32)

    def simulate(self, input_sequence: np.ndarray) -> Tuple[np.ndarray, list]:
        step_info = []
        output = np.zeros(self.config.n_output, dtype=np.float32)
        for t in range(len(input_sequence)):
            output, info = self.step(input_sequence[t])
            step_info.append(info)
        return output, step_info

    def get_weights(self) -> dict:
        return {
            'input_weights': self.input_weights.copy(),
            'recurrent_weights': self.recurrent_weights.copy(),
            'output_weights': self.readout.weights.copy(),
            'bias': self.bias.copy()
        }

    def set_weights(self, weights: dict):
        if 'input_weights' in weights: self.input_weights = weights['input_weights'].copy()
        if 'recurrent_weights' in weights: self.recurrent_weights = weights['recurrent_weights'].copy()
        if 'output_weights' in weights: self.readout.weights = weights['output_weights'].copy()
        if 'bias' in weights: self.bias = weights['bias'].copy()

    def get_connectivity_stats(self) -> dict:
        n = self.config.n_neurons
        total_possible = n * n - (n if not self.config.self_connections else 0)
        actual_connections = self.connectivity_mask.sum()
        return {
            'n_neurons': n,
            'n_connections': int(actual_connections),
            'connection_density': actual_connections / total_possible,
            'n_excitatory': int((self.neuron_types == 1).sum()),
            'n_inhibitory': int((self.neuron_types == -1).sum()),
            'mean_input_degree': self.input_connectivity.sum(axis=1).mean(),
            'mean_recurrent_in_degree': self.connectivity_mask.sum(axis=1).mean(),
            'mean_recurrent_out_degree': self.connectivity_mask.sum(axis=0).mean()
        }

    def get_weight_stats(self) -> dict:
        all_weights = np.concatenate([self.input_weights.flatten(), self.recurrent_weights.flatten(), self.readout.weights.flatten()])
        return {
            'mean': float(np.mean(all_weights)),
            'std': float(np.std(all_weights)),
            'min': float(np.min(all_weights)),
            'max': float(np.max(all_weights)),
            'abs_mean': float(np.mean(np.abs(all_weights)))
        }
