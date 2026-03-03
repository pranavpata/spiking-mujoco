import numpy as np
from dataclasses import dataclass
from typing import Optional

from .recurrent import RecurrentSpikingNetwork, RecurrentNetworkConfig
from learning.rstdp import RSTDPConfig, EligibilityTrace


@dataclass
class CriticConfig:
    n_input: int
    n_neurons: int = 128

    connection_prob: float = 0.2
    excitatory_fraction: float = 0.8

    tau_m: float = 20.0
    v_threshold: float = 1.0
    refractory_period: int = 2

    tau_readout: float = 20.0

    input_weight_scale: float = 1.5  # Higher to drive activity
    recurrent_weight_scale: float = 0.3
    output_weight_scale: float = 1.0  # Higher for meaningful values

    learning_rate: float = 0.02  # Higher learning rate
    tau_eligibility: float = 150.0
    weight_min: float = -3.0
    weight_max: float = 3.0
    delta_w_max: float = 0.1  # Allow larger weight changes
    dt: float = 1.0
    n_steps: int = 20
    gamma: float = 0.99

    # Sparse coding (biologically plausible lateral inhibition)
    lateral_inhibition: bool = True
    pool_sparse_k: int = 80  # More active neurons for richer learning signal


class SpikingCritic:
    def __init__(self, config: CriticConfig, seed: Optional[int] = None):
        self.config = config
        self.rng = np.random.default_rng(seed)

        net_cfg = RecurrentNetworkConfig(
            n_input=config.n_input,
            n_neurons=config.n_neurons,
            n_output=1,  # scalar V(s)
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

        cfg = RSTDPConfig(
            tau_eligibility=config.tau_eligibility,
            learning_rate=config.learning_rate,
            weight_min=config.weight_min,
            weight_max=config.weight_max,
            dt=config.dt,
        )

        self.e_in = EligibilityTrace(config.n_input, config.n_neurons, cfg)
        self.e_rec = EligibilityTrace(config.n_neurons, config.n_neurons, cfg)
        self.input_eligibility = EligibilityTrace(config.n_input, config.n_neurons, cfg)
        self.recurrent_eligibility = EligibilityTrace(config.n_neurons, config.n_neurons, cfg)
        self.output_eligibility = EligibilityTrace(config.n_neurons, 1, cfg)

        # Backwards compatible aliases
        self.e_in = self.input_eligibility
        self.e_rec = self.recurrent_eligibility
        self.e_out = self.output_eligibility

    def reset(self):
        self.network.reset()
        self.input_eligibility.reset()
        self.recurrent_eligibility.reset()
        self.output_eligibility.reset()

    def evaluate(self, input_spikes_seq):
        value, _ = self.network.simulate(input_spikes_seq)
        return value.item()

    def update_eligibility(self, input_spikes, info, decay_eligibility: bool = True):
        """Update eligibilities; allow skipping eligibility decay during episode accumulation."""
        pool_spikes = info["pool_spikes"]
        self.input_eligibility.update(input_spikes, pool_spikes, decay_eligibility=decay_eligibility)
        self.recurrent_eligibility.update(pool_spikes, pool_spikes, decay_eligibility=decay_eligibility)
        self.output_eligibility.update(pool_spikes, np.array([1.0], dtype=np.float32), decay_eligibility=decay_eligibility)

    def apply_learning(self, td_error: float) -> dict:
        """
        Apply R-STDP weight updates modulated by TD error.

        Args:
            td_error: Normalized TD error signal (dopamine)

        Returns:
            dict with weight change statistics:
                - total_drift: Sum of absolute weight changes across all layers
                - input_drift: Weight change in input layer
                - recurrent_drift: Weight change in recurrent layer
                - output_drift: Weight change in output layer
        """
        # Biologically-inspired saturating dopamine signal
        # Real dopamine neurons saturate rather than scaling linearly
        td_error = np.tanh(td_error / 1.0)

        def upd(w, e, m=None):
            # Use max-norm instead of sum-norm to preserve relative magnitudes
            max_e = np.abs(e).max() + 1e-8
            dw = self.config.learning_rate * td_error * e / max_e
            dw = np.clip(dw, -self.config.delta_w_max, self.config.delta_w_max)
            if m is not None:
                dw *= m
            new_w = np.clip(w + dw, self.config.weight_min, self.config.weight_max)
            # Compute actual change (accounts for clipping at bounds)
            actual_delta = new_w - w
            delta_norm = np.sum(np.abs(actual_delta))
            return new_w, delta_norm

        self.network.input_weights, input_drift = upd(
            self.network.input_weights, self.e_in.trace, self.network.input_connectivity
        )
        self.network.recurrent_weights, recurrent_drift = upd(
            self.network.recurrent_weights, self.e_rec.trace, self.network.connectivity_mask
        )
        self.network.readout.weights, output_drift = upd(
            self.network.readout.weights, self.e_out.trace
        )

        return {
            'total_drift': input_drift + recurrent_drift + output_drift,
            'input_drift': input_drift,
            'recurrent_drift': recurrent_drift,
            'output_drift': output_drift,
            'td_error': td_error
        }
    
    # Weight helpers expected by agent
    def get_weights(self) -> list:
        w = self.network.get_weights()
        return [w['input_weights'], w['recurrent_weights'], w['output_weights'], w['bias']]

    def set_weights(self, weight_list: list):
        keys = ['input_weights', 'recurrent_weights', 'output_weights', 'bias']
        weights = {k: weight_list[i] for i, k in enumerate(keys) if i < len(weight_list)}
        self.network.set_weights(weights)

    def get_weight_stats(self) -> dict:
        return self.network.get_weight_stats()

    def estimate_value(self, input_spikes_seq):
        """
        Simulate critic network and return value + info dict.

        Args:
            input_spikes_seq: Array of spikes (n_steps, n_input)

        Returns:
            value: Scalar V(s)
            infos: List of dicts with 'pool_spikes' for eligibility updates (one per timestep)
        """
        value, infos = self.network.simulate(input_spikes_seq)
        # Ensure 'pool_spikes' exists in each step info
        if isinstance(infos, list):
            for info in infos:
                if isinstance(info, dict) and 'pool_spikes' not in info:
                    info['pool_spikes'] = info.get('recurrent_spikes', None)
        return value.item(), infos
    
    def forward(self, input_spikes: np.ndarray):
        """
        Forward pass for a single timestep.

        Args:
            input_spikes: Array of shape (n_input,)

        Returns:
            value: Scalar value for this timestep
            info: dict containing 'pool_spikes' for eligibility updates
        """
        input_seq = input_spikes.reshape(1, -1)
        value, infos = self.network.simulate(input_seq)
        info = infos[-1] if isinstance(infos, list) and len(infos) > 0 else infos
        return value.item(), info
